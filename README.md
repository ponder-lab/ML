# [Ariadne](https://wala.github.io/ariadne/)

[![Continuous integration](https://github.com/ponder-lab/ML/actions/workflows/continuous-integration.yml/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/continuous-integration.yml) [![CodeQL](https://github.com/ponder-lab/ML/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/github-code-scanning/codeql) [![Automatic Dependency Submission](https://github.com/ponder-lab/ML/actions/workflows/dependency-graph/auto-submission/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/dependency-graph/auto-submission) [![Dependabot Updates](https://github.com/ponder-lab/ML/actions/workflows/dependabot/dependabot-updates/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/dependabot/dependabot-updates) [![codecov](https://codecov.io/gh/ponder-lab/ML/graph/badge.svg)](https://codecov.io/gh/ponder-lab/ML)

This is the top level repository for Ariadne code. More information on using the Ariadne tools can be found [here](https://wala.github.io/ariadne/). This repository is code to analyze machine learning code with [WALA]. Currently, the code consists of the analysis of Python ([`com.ibm.wala.cast.python`](com.ibm.wala.cast.python)), analysis focused on machine learning in Python ([`com.ibm.wala.cast.python.ml`](com.ibm.wala.cast.python.ml)), support for using the analysis via J2EE WebSockets ([`com.ibm.wala.cast.python.ml.j2ee`](com.ibm.wala.cast.python.ml.j2ee)) and their associated test projects.

To build Ariadne from source, follow the instructions in [CONTRIBUTING.md].

To test, for example, run [`TestCalls`](com.ibm.wala.cast.python.test/source/com/ibm/wala/cast/python/test/TestCalls.java) in the [`com.ibm.wala.cast.python.test`](com.ibm.wala.cast.python.test) project.

## Running the Ariadne Standalone CLI

Download the self-contained `com.ibm.wala.cast.python.ml-<version>-fat.jar`
from [Ariadne's GitHub releases](https://github.com/ponder-lab/ML/releases).
You can run it with `java -jar` without building from source. File mode works
with the first release that includes [the file-mode fix](https://github.com/ponder-lab/ML/pull/1325).

If you are building from source, follow the [build instructions](CONTRIBUTING.md#building).
The existing `mvn install` step also produces
`com.ibm.wala.cast.python.ml/target/com.ibm.wala.cast.python.ml-<version>-fat.jar`.
The JAR's main class is [`com.ibm.wala.cast.python.ml.driver.Ariadne`](com.ibm.wala.cast.python.ml/source/com/ibm/wala/cast/python/ml/driver/Ariadne.java).

Run `java -jar` with that JAR and pass Python input files after `--`. File
paths are relative to the directory where you run the command. For example,
save this as `my_shape_mistake.py` beside the downloaded JAR (or in the repository root if you built from source):

```python
import tensorflow as tf

tensor = tf.ones([2, 3])
result = tf.reshape(tensor, [4, 2])
```

If you downloaded the JAR, place it beside the Python file and run this from that directory:

```bash
java -jar com.ibm.wala.cast.python.ml-*-fat.jar --mode linter --format pretty --related 0 -- my_shape_mistake.py
```

If you built from source, run from the repository root:

```bash
java -jar com.ibm.wala.cast.python.ml/target/com.ibm.wala.cast.python.ml-*-fat.jar --mode linter --format pretty --related 0 -- my_shape_mistake.py
```

Ariadne reports `Cannot reshape float32[2][3] to float32[4][2]`.

Use `--help` to see the available options:

- `--mode`: `linter` (default), `server`, `daemon`, `client`, or `stdio`.
- `--port`: a TCP port for `server`, `daemon`, or `client` mode.
- `--format`: `pretty` (default) or `json`.
- `--severity`: a case-sensitive, comma-separated list of `Error`, `Warning`, `Information`, or `Hint`; defaults to `Error,Warning`.
- `--related`: how many related locations to print under each diagnostic, such as where a mismatched shape came from; a number, `0` to print none, or `unlimited` (default, also spelled `all`).
- `--help`: print usage information.

`--format`, `--severity`, and `--related` apply to linter mode.

## Type Annotation Sidecars

Tensor values loaded from data files (`np.load`, `pickle.load`, `tf.io.read_file`) have types the analysis cannot compute from code. A project may declare them in a sidecar file named `ariadne-types.json` at a Python-path root, or in the file named by the `ariadne.typeAnnotations.file` [system property](#jvm-system-properties):

```json
{
	"types": [
		{
			"module": "datas/loader.py",
			"function": "Planetoid.load",
			"variable": "allx",
			"dtype": "float32",
			"shape": "1708 3703",
			"attribution": "Extent of the pickled Cora feature matrix."
		}
	]
}
```

`module` is the root-relative script path; `function` is the dotted qualified name within the module, omitted or empty for module level; `variable` is the source-level name of the annotated binding. `dtype` and `shape` are each optional (an absent axis stays unknown). The shape is a whitespace-separated dimension string of integers or symbolic names; `...` alone declares an unknown rank, and the empty string declares rank 0. The optional `attribution` cites the evidence that the value is content-dependent and is echoed in every report about the entry.

Annotations extend the analysis but never override it. An entry seeds a binding only where inference produced no type; a disagreement with an inferred type is reported, and the annotation is not applied. Entries that match no analyzed binding are also reported. Applied seeds carry a dedicated `ANNOTATION` provenance, keeping evidence that rests on user-supplied facts auditable downstream. See [wala/ML#370](https://github.com/wala/ML/issues/370).

## Values a Loop Feeds Back

Inside a loop, the analysis may read a value before the loop's iterations have given it one. An unknown shape computed from such a value is held back until the type resolver settles, so it does not stay beside the shapes the loop's values have. This is on by default. Passing `-Dariadne.typeResolution.withholdInterimUnknown=false` to the JVM restores the earlier behavior, in which such an unknown shape is kept. See [wala/ML#680](https://github.com/wala/ML/issues/680).

## JVM System Properties

Pass these to the JVM with `-D<name>=<value>`, as in `java -Dariadne.typeAnnotations.file=types.json -jar ...`. Settings change what the analysis computes. Diagnostics only log or check its work, for investigating the analysis itself, and leave its results unchanged.

| Property | Kind | Values | Default | Effect |
|---|---|---|---|---|
| `ariadne.typeAnnotations.file` | Setting | A file path | Unset | Reads type annotations from this file instead of searching the Python-path roots for `ariadne-types.json`; see [Type Annotation Sidecars](#type-annotation-sidecars). |
| `ariadne.typeResolution.withholdInterimUnknown` | Setting | `true`, `false` | `true` | Holds back an unknown shape computed from a value a loop has not yet fed back; see [Values a Loop Feeds Back](#values-a-loop-feeds-back). |
| `ariadne.typeResolution.settlementSkip` | Setting | `true`, `false` | `true` | Lets the type resolver's settlement pass keep a cyclic query's settled value without recomputing it when nothing the query read has been written since; `false` recomputes every cyclic query on every pass. |
| `ariadne.typeResolution.restrictSettlement` | Setting | `true`, `false` | `true` | Limits the settlement and promotion walks to the readers, transitively, of what changed; `false` walks the whole query graph. With `settlementSkip` off, each pass's first sweep walks the whole graph regardless. |
| `ariadne.typeResolution.checkSettlementSkips` | Diagnostic | `true`, `false` | `false` | Also recomputes each query the settlement pass skips, and checks that the skip was safe. |
| `ariadne.typeResolution.checkTrackedValues` | Diagnostic | `true`, `false` | `false` | Also recomputes each value the type resolver reuses, and checks that it is unchanged. |
| `ariadne.typeResolution.reverseSeeds` | Diagnostic | `true`, `false` | `false` | Reverses the order in which the type resolver takes its starting values, to test that results do not depend on that order. The `ARIADNE_REVERSE_SEEDS` environment variable has the same effect. |
| `ariadne.typeResolution.shuffleCycles` | Diagnostic | A `long` seed | Unset | Shuffles the type resolver's evaluation orders with this seed, to test that results do not depend on them. Falls back to the `ARIADNE_SHUFFLE_CYCLES` environment variable. |
| `ariadne.typeResolution.dumpFilter` | Diagnostic | A substring | Unset | Logs the settled value and dependencies of each query whose key contains it. Falls back to the `ARIADNE_WORKLIST_DUMP` environment variable. |
| `ariadne.typeResolution.replayFilter` | Diagnostic | Substrings separated by `;` | Unset | Re-runs the matching settled shape queries after resolution and logs each one's per-member results. Falls back to the `ARIADNE_REPLAY_FILTER` environment variable. |
| `ariadne.typeResolution.canonProbe` | Diagnostic | A substring | Unset | Logs the settlement pass's recomputations of the queries whose key contains it. |
| `wala.ml.import.binding.trace` | Diagnostic | `true`, `false` | `false` | Also prints the trace of how plain imports are bound to standard error, for test harnesses that do not show the log. |

[WALA]: https://github.com/wala/WALA
[CONTRIBUTING.md]: CONTRIBUTING.md#building
