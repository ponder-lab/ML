# [Ariadne](https://wala.github.io/ariadne/)

[![Continuous integration](https://github.com/ponder-lab/ML/actions/workflows/continuous-integration.yml/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/continuous-integration.yml) [![CodeQL](https://github.com/ponder-lab/ML/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/github-code-scanning/codeql) [![Automatic Dependency Submission](https://github.com/ponder-lab/ML/actions/workflows/dependency-graph/auto-submission/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/dependency-graph/auto-submission) [![Dependabot Updates](https://github.com/ponder-lab/ML/actions/workflows/dependabot/dependabot-updates/badge.svg)](https://github.com/ponder-lab/ML/actions/workflows/dependabot/dependabot-updates) [![codecov](https://codecov.io/gh/ponder-lab/ML/graph/badge.svg)](https://codecov.io/gh/ponder-lab/ML)

This is the top level repository for Ariadne code. More information on using the Ariadne tools can be found [here](https://wala.github.io/ariadne/). This repository is code to analyze machine learning code with [WALA]. Currently, the code consists of the analysis of Python (`com.ibm.wala.cast.python`), analysis focused on machine learning in Python (`com.ibm.wala.cast.python.ml`), support for using the analysis via J2EE WebSockets (`com.ibm.wala.cast.python.ml.j2ee`) and their associated test projects.

To build Ariadne from source, follow the instructions in [CONTRIBUTING.md].

To test, for example, run `TestCalls` in the `com.ibm.wala.cast.python.test` project.

## Running the Ariadne Standalone CLI

Download the self-contained `com.ibm.wala.cast.python.ml-<version>-fat.jar`
from [Ariadne's GitHub releases](https://github.com/ponder-lab/ML/releases).
You can run it with `java -jar` without building from source. File mode works
with the first release that includes [the file-mode fix](https://github.com/ponder-lab/ML/pull/1325).

If you are building from source, follow the [build instructions](CONTRIBUTING.md#building).
The existing `mvn install` step also produces
`com.ibm.wala.cast.python.ml/target/com.ibm.wala.cast.python.ml-<version>-fat.jar`.
The JAR's main class is `com.ibm.wala.cast.python.ml.driver.Ariadne`.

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
- `--related`: a number or `unlimited` (default).
- `--help`: print usage information.

`--format`, `--severity`, and `--related` apply to linter mode.

## Type Annotation Sidecars

Tensor values loaded from data files (`np.load`, `pickle.load`, `tf.io.read_file`) have types the analysis cannot compute from code. A project may declare them in a sidecar file named `ariadne-types.json` at a Python-path root, or in the file named by the `ariadne.typeAnnotations.file` system property:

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

[WALA]: https://github.com/wala/WALA
[CONTRIBUTING.md]: CONTRIBUTING.md#building
