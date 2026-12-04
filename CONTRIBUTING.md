# Contributing

## Building

### Obtain Git Submodules

The following dependencies require Git submodules to be initialized and updated. If you cloned the repository without the `--recurse-submodules` option, you need to initialize and update the submodules:

```bash
git submodule update --init --recursive
```

**When adding or removing a Git submodule, update every place that hardcodes the submodule list to match `.gitmodules`.** Submodules are third-party code outside the Ariadne codebase under change, and several tools have to be told explicitly to skip them. Audit checklist:

- `pom.xml`—Spotless `<format>` blocks (search for `<!-- Exclude Git submodules -->`).
- `.github/workflows/continuous-integration.yml`—the `black --fast --check --extend-exclude ... .` invocation under "Check formatting with Black."
- `.github/codeql/codeql-config-java-kotlin.yml`—the `paths-ignore` block at the top.
- Install steps in `continuous-integration.yml` and `codeql.yml`—the build needs each submodule installed as a local Maven artifact (or otherwise made available), so renames/removals propagate here too.

To verify completeness, list current submodule paths and confirm each appears (or no longer appears) in every site above:

```bash
git config --file .gitmodules --get-regexp path | awk '{print $2}'
```

### Installing Jython 3

You must install the `jython-dev.jar` to your local maven repository.

1. Change directory to the cloned local Git repo: `cd jython3`.
1. Build Jython 3: `ant`. That will produce the file `jython3/dist/jython-dev.jar`.
1. Install the `jython-dev.jar` into your local maven repo (see [this post][SO post]):

	```bash
	mvn install:install-file \
	-Dfile=./jython-dev.jar \
	-DgroupId="org.python" \
	-DartifactId="jython3" \
	-Dversion="0.0.2" \
	-Dpackaging="jar" \
	-DgeneratePom=true
	```
### Installing IDE

1. Change directory to `IDE/com.ibm.wala.cast.lsp` (the IDE code lives in a Git submodule at `IDE/`, per `.gitmodules`): `cd IDE/com.ibm.wala.cast.lsp`
1. Build (without installing): `mvn package -DskipTests`
1. Install at the non-SNAPSHOT coordinate `0.0.1` (the `cast.lsp` POM declares `0.0.1-SNAPSHOT`, but the release-plugin rejects SNAPSHOT deps; we install under a release coordinate locally so Ariadne's `release:prepare` runs in batch mode without `-DignoreSnapshots`):

	```bash
	mvn install:install-file \
	-Dfile=target/com.ibm.wala.cast.lsp-0.0.1-SNAPSHOT.jar \
	-DgroupId="com.ibm.wala" \
	-DartifactId="com.ibm.wala.cast.lsp" \
	-Dversion="0.0.1" \
	-Dpackaging="jar" \
	-DgeneratePom=true
	```

### Building WALA/ML

Build and install to your local Maven repo: `mvn install`

## Cutting a Release

Releases are cut by a maintainer via a dispatched workflow. See [`RELEASING.md`](RELEASING.md).

## Commit Messages

- End commit messages with a period.
- Use backticks (fences) for code entities (e.g., class names, file names). For example: "Refactor `Input` definition in `tensorflow.xml` to correct package."

## Code Style

The repo ships a [pre-commit](https://pre-commit.com) configuration at `.pre-commit-config.yaml` that runs `mvn spotless:apply` and `black --fast` automatically before each commit. Install once after cloning:

```bash
pip install pre-commit && pre-commit install
```

After install, every `git commit` triggers `mvn spotless:apply` (which formats the whole repo) and `black --fast` (which formats touched Python files), so CI's `spotless:check` and `black --check` stay green. To run all hooks ad-hoc against the whole tree: `pre-commit run --all-files`.

If you prefer to run the formatters manually instead, the equivalent commands from the project root are:

```bash
mvn compile
mvn spotless:apply
black --fast .
```

## Diagnostic Logging

Write analysis diagnostics at `FINE`/`FINER` directly (do not add them at `INFO` and demote later).

**Never concatenate a pointer-analysis or call-graph value straight into a log message or an exception message.** `PointsToSetVariable`, `PointerKey`, `CGNode`, `InstanceKey`, `AllocationSiteInNode`, and `OrdinalSet<InstanceKey>` all render their enclosing WALA `Context` in `toString()`, which can reference itself cyclically and recurse until the heap is exhausted on large graphs (e.g., nlpgnn). Route every such value through the context-free `Loggables.describe(...)` renderer (statically imported as `describe`):

```java
// Wrong — can OOM on a cyclic-context graph:
LOGGER.fine("visiting " + node);
// Right:
LOGGER.fine(() -> "visiting " + describe(node));
```

This class of bug is invisible in CI (which logs at `WARNING`, so the message strings are never built) and only surfaces under local `FINEST`, so review is the main line of defense—flag any bare render of the types above. See wala/ML#697 for the incident and wala/WALA#1992 for the upstream root cause (the missing cycle detection in `Context.toString()`).

## Python Testing

- Always verify that newly created Python test files run to completion using `python3.10`.
- Always add `assert` statements in Python test files for tensor `shape` and `dtype`.
- Keep `assert` statements in Python test files in sync with the corresponding JUnit test cases—in both directions. Mismatches between the two are a red flag.
- For full DL training scripts (e.g., `tensorflow_gan_tutorial.py`), running to completion with `python3.10` may be impractical. Run with a short timeout, confirm no `AssertionError`, and document the limitation in the JUnit Javadoc or commit message.

## Tensor Type Generators

When writing a new `TensorGenerator` subclass in `com.ibm.wala.cast.python.ml.client`, uphold the lattice conventions for shapes and dtypes so downstream analysis can distinguish "unknown tensor" (⊤) from "not a tensor" (⊥). The class-level Javadoc on `TensorGenerator` is the source of truth; the summary below is the quick version.

### Shapes—`getDefaultShapes`

| Return value | Meaning |
|---|---|
| `null` | ⊤—the generator produces a tensor, but its shape cannot be determined. |
| empty set (`Collections.emptySet()`) | ⊥—the variable is provably not a tensor. |
| non-empty set | The set of concrete shapes the tensor may take. |

Within a single shape, a known-rank-but-unknown-size dimension is one of two sentinels, chosen by TensorFlow's own static shape ([wala/ML#721](https://github.com/wala/ML/issues/721)): `DynamicDim.INSTANCE` iff the runtime `TensorShape` would report `None` there (a feed-dependent batch axis, an explicit `None` declaration), and `UnresolvedDim.INSTANCE` for a fixed runtime integer the analysis could not compute (a config-file value, unfoldable arithmetic, a non-literal Python scalar). Dimension arithmetic taints toward `Dynamic`: a fold over any `Dynamic` factor stays `Dynamic`; it degrades to `Unresolved` only when no factor carries `None`-evidence. (`new SymbolicDim("?")` is the reshape family's inferred-`-1` placeholder and carries no runtime-`None` guarantee either way.) A `null` shape *list* means even the rank is unknown.

### Dtypes—`getDefaultDTypes`

| Return value | Meaning |
|---|---|
| `EnumSet.of(DType.UNKNOWN)` | ⊤—the generator produces a tensor, but its dtype cannot be determined. |
| empty set | ⊥—the variable is provably not a tensor. |
| non-empty set of concrete `DType`s | The set of possible dtypes. |

Never return a bare empty set to mean "unknown dtype"—that collides with the "not a tensor" signal.

### Tensor Types—`getTensorTypes`

Shapes and dtypes are orthogonal. When the shape is unknown but the dtype is known, `getTensorTypes` emits `TensorType` instances with `null` dims so dtype information is preserved. `TensorType` is null-dims-safe; any code that consumes `TensorType`s must handle `getDims() == null`.

The per-variable result aggregated from the per-axis lattice tables above follows its own lattice on the returned `Set<TensorType>`:

| Return value | Meaning |
|---|---|
| `null` | Defensive fallback for contract violation (dtype set is `null`/empty rather than `EnumSet.of(DType.UNKNOWN)`, and shape is also `null`). Under contract-compliant generators this case shouldn't occur. |
| empty set | ⊥—the variable is provably not a tensor. |
| non-empty set | The variable has at least one possible `TensorType`. ⊤ at the variable level (known to be a tensor, shape and dtype unknown) is encoded here too, as a non-empty Set containing `TensorType(UNKNOWN, null)`. Individual elements may still carry `getDims() == null` (shape-⊤) or `getDType() == DType.UNKNOWN` (dtype-⊤). |

Downstream consumers iterating aggregated state (e.g., `TensorTypeAnalysis.iterator()`) filter to `state != null && !state.isEmpty()`. Under contract-compliant generators this filters out ⊥ (empty Set); ⊤ at the variable level remains visible to the iterator as a non-empty Set with `TensorType(UNKNOWN, null)` inside. A non-empty entry may carry shape-⊤ or dtype-⊤ on individual `TensorType` instances, which consumers must handle.

### Partial Results—`ShapeResult` (wala/ML#718)

The legacy `null`/empty-set convention cannot express a *partially* resolved value set (some members concrete, some unknown), so a read over, e.g., a loop-carried φ used to collapse entirely on one unknown member. The `ShapeResult` record makes the remainder explicit: `members` holds the resolvable shapes and `hasUnknown` marks the unresolvable remainder, mirroring how dtype sets already carry `DType.UNKNOWN` in band. Key rules:

- **Read modes.** Exact reads (`getShapeResult(builder, node, vn, true)` and friends) never drop an unresolvable member—it becomes `hasUnknown`. Default-mode reads keep the pre-existing "resolvable subset" contract: the legacy view of a partial returns its `members`. Consumers that fold per-member facts (subscripts, slices, products) must read exactly; dataflow seeding may read the default mode.
- **Record-override pairing.** `getShapes`/`getDefaultShapes` legacy methods and their `getShapeResult`/`getDefaultShapeResult` record counterparts dispatch independently. A subclass that overrides a legacy method on a base whose record method does NOT route through it (e.g., `Reshape`'s subclasses, or shape-transformers under `PassThroughUnaryTensorGenerator`'s identity record path) MUST pair the override—either with the member-wise transform over `members()` or with the collapse-safe `ShapeResult.fromLegacy(this.getDefaultShapes(builder))`. An unpaired override is silently bypassed for record consumers (this bit `NpReshape` during the wala/ML#718 work).
- **Member-wise transforms.** When upgrading a transformer, apply the transform per resolvable member and let the input's `hasUnknown` ride through to the output; a member the transform cannot apply to joins the remainder rather than collapsing the whole result.

### Checklist When Adding a New Generator

- [ ] Audit every final-fallback return in `getDefaultShapes` and `getDefaultDTypes` against the tables above.
- [ ] Prefer `null` over `Collections.emptySet()` when the intended meaning is "we know it's a tensor, we just can't figure out the shape."
- [ ] Prefer `EnumSet.of(DType.UNKNOWN)` over `EnumSet.noneOf(DType.class)`/`Collections.emptySet()` for unknown dtypes.
- [ ] If your generator's result is accumulated into a `ret` set inside a loop, verify the final `return ret` cannot return an empty set when you actually meant "unknown." Add `return ret.isEmpty() ? null : ret;` if it can.
- [ ] If the op's result is a generic `Ltensorflow/python/framework/ops/Tensor` allocation, register the generator in `TensorGenerator.createManualGenerator` so producer-side delegation can reach it; an unregistered producer dead-ends the resolution of every value it feeds.
- [ ] If you override a legacy shape method on a record-capable base, pair it per "Partial Results" above.

## Modeling APIs in `tensorflow.xml`

When adding or modifying an API summary in `tensorflow.xml`/`numpy.xml`:

- **Allocating ops**—APIs that return a fresh tensor (e.g., `tf.matmul`, `tf.nn.sigmoid`, `tf.nn.softmax`, `tf.sparse.add`, `tf.nn.sparse_softmax_cross_entropy_with_logits`, `np.array`, `np.reshape`) should use `<new def="res" class="..."/>` followed by `<return value="res"/>`. Pair the XML with a `TensorGenerator` subclass that computes the output shape/dtype from the inputs. **Never** use `<return value="param"/>` for an allocating op—that aliases the call's result with an input and silently propagates the wrong shape/dtype downstream (this is a recurring bug class; see closed wala/ML#412 and predecessors).
- **Allocation-class convention for `<new>` results**—picking the right `class="..."` depends on the API kind. The asymmetric rule is documented in the header comment at the top of `tensorflow.xml`; the short version: function-typed APIs that return a tensor (e.g., `tf.math.sigmoid`, `tf.math.add`, `tf.reshape`) use canonical `Ltensorflow/python/framework/ops/Tensor`; object-typed APIs and callback-bearing wrappers (e.g., `Variable`, `Estimator`, `SparseTensor`, Estimator's `train` method class) use the per-op class because class identity is load-bearing for the result's method surface or for virtual dispatch on stored callbacks. See wala/ML#459 (the migration that established this) and wala/ML#465 (the convention's documentation).
- **Genuinely pass-through ops**—only methods that semantically return one of their inputs unchanged (e.g., builder-style `Dataset.shuffle`/`batch` chain that returns the same dataset object, or identity-like ops) should use `<return value="param"/>`. Document the choice with a comment.
- **Allocatable classes**—`<new class="L..."/>` requires the target class to be declared `<class name="..." allocatable="true">` somewhere in the XML, otherwise `HeapModel.getInstanceKeyForAllocation` returns `null` and the iKey never reaches the caller (see wala/WALA#1889 history). When a new `<new>` target class is added, audit existing ones in the same area for the declaration.
- **`numArgs`/`paramNames` consistency**—every `<method numArgs="N" paramNames="...">` must have exactly `N` whitespace-separated names in `paramNames`. Mismatches silently break parameter resolution; audit when changing signatures.
- **Reading a summary**—a summary's body is IR in the call graph, like a program function's, and an analysis reads it through the node a call resolves to.

## Pinning Shapes/Blocking PA Leaks

When the PA assignment graph propagates a tensor type into a destination that semantically isn't a tensor, use one of these `TensorTypeAnalysis` mechanisms (both threaded through `PythonTensorAnalysisEngine.performAnalysis`):

- **`setCalls`** (consumed as `set_shapes` in `TensorTypeAnalysis`)—pins a destination's shape to a specific value. Use for intentional shape overrides like `tf.set_shape`, slice-results, or subscript-results that need their receiver's shape blocked from leaking through (precedent: wala/ML#405).
- **`drops`**—pins a destination's tensor-type set to **empty + FIXED** via a `DropOp` edge transfer. Use for slots that are never tensors at runtime but get aliased to one through the PA graph (precedent: wala/ML#409—`enumerate(...)`'s integer-index field).

## Java Testing

- Run the tests you add or change before pushing. CI runs the full suite on every push, and a PR merges only when it is green.
- Add JUnit test cases for any new functionality or bug fixes implemented in the Java codebase.
- Use descriptive names for JUnit test methods that clearly indicate the purpose of the test.
- If you change any of the summary files (e.g., `tensorflow.xml`), ensure that you add or update JUnit test cases to cover the changes made. Also, you must run `mvn clean` to ensure that the changes are correctly reflected in the build for summary (XML) files.
- When a test would fail because of a known precision/correctness gap, **prefer encoding the *observed* (current, imprecise) behavior in the assertion itself** with a `TODO: https://github.com/wala/ML/issues/N;` comment that names the precise post-fix form. When the fix lands, the actual result changes and the test starts failing with a clear "expected observed-form, got precise-form" diff—that's the cue to update the assertion. Write the issue as its full URL at the start of the `TODO`, in a Javadoc or a line comment alike, so that a search for the URL finds every test waiting on it. For example:

	```java
	/**
	 * ...test description, including why the result is currently imprecise...
	 *
	 * <p>TODO: https://github.com/wala/ML/issues/380; when the per-Model collapse is fixed, narrow the assertion to
	 * {@code Set.of(TENSOR_64_5_FLOAT32, TENSOR_5_FLOAT32)}.
	 */
	@Test
	public void testModelAttributesMultiModelWrapped() {
		test(..., Map.of(2, Set.of(TENSOR_64_5_FLOAT32, TENSOR_5_FLOAT32, TENSOR_64_7_FLOAT32, TENSOR_7_FLOAT32)));
	}
	```

	The fallback is `@Test(expected = AssertionError.class)`, which inverts the pass/fail signal—when the fix lands the test silently passes through an unrelated assertion (or fails because no `AssertionError` was thrown). Use it only when the precise post-fix shape is not yet known or not yet expressible in `TensorType`. When you do use it, always add a `TODO:` line to the test's Javadoc naming the blocking issue. For example:

	```java
	/**
	 * Test https://github.com/wala/ML/issues/210.
	 *
	 * <p>TODO: https://github.com/wala/ML/issues/210; remove {@code expected = AssertionError.class} once it is fixed.
	 */
	@Test(expected = AssertionError.class)
	public void testModule70() { ... }
	```

	Without the `TODO` keyword a suppressed failure is indistinguishable from an intentional positive negative-assertion (see `testDecoratedMethod9`), and IDE task-list/`grep TODO` tooling will not surface it as temporary. The only legitimate exception is when the `AssertionError` is itself the expected positive outcome (e.g., "this function doesn't exist, so the test should fail"); those should be documented in the Javadoc as intentional.

	When more than one fixed result would be acceptable, use the observed-behavior form, not the fallback: assert what the analysis reads now (often ⊤), with a `TODO` naming the issue and the readings acceptable once it's fixed. An expected failure can name only one of them, and it stays green on any change, including a fix that gives the wrong answer or a regression to ⊥.

- When you close an issue, search the tests for the `TODO`s that name it and update them: narrow the observed-form assertion, or remove `expected = AssertionError.class`.

### Testing Diagnostics

The errors the analysis reports, the ones `PythonTensorAnalysisEngine.getErrors()` gives to the linter and the language server, are tested in `TestDiagnostics` (wala/ML#1392). Each test checks one case:

1. Add a fixture for the case under `com.ibm.wala.cast.python.test/data/`, for example `tf2_test_add_error.py` for an operation that must be reported or `tf2_test_add_no_error.py` for one that must not. Put the case in a top-level function and call it at the end of the file. The fixture must run to completion like any other: assert a valid operation's shape and dtype, and wrap an operation that must fail in a `try` that asserts the exception TensorFlow raises.
2. On the line before an operation that should be reported, write a comment stating the error, as `# expect <severity>: <message>`, where the severity is `Error`, `Warning`, `Information` or `Hint`:

	```python
	def reshape_mismatch():
		x = tf.ones([2, 3])
		try:
			# expect Warning: Cannot reshape float32[2][3] to float32[4][2]
			y = tf.reshape(x, [4, 2])
		except tf.errors.InvalidArgumentError:
			return
		raise AssertionError("Reshaping 6 values to 8 must fail.")
	```

	A line without such a comment expects no error, so a case that must not be reported has none.
3. Add a test method to `TestDiagnostics` that names the fixture and the function:

	```java
	@Test
	public void testAddMismatch() throws ClassHierarchyException, CancelException, IOException {
		testErrors("tf2_test_add_error.py", "add_mismatch");
	}
	```

	`testErrors` checks that the analysis reached the function, then that the errors reported in it, as line, severity and message, are exactly the ones its comments state.

For a check that does not exist yet, write the case with the comment the check should satisfy: the test fails until the check reports it, which is the test-first order. A known gap in an existing check is pinned the usual way (see above): the comment states what the analysis reports now, and a `TODO` comment on the line above names the issue and what is expected once it's fixed.

[SO post]: https://stackoverflow.com/questions/4955635/how-to-add-local-jar-files-to-a-maven-project#answer-4955635
