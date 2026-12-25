package com.ibm.wala.cast.python.ml.types;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.BOOL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.COMPLEX128;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.COMPLEX64;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT64;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT64;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UINT8;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Types found in the TensorFlow library.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class TensorFlowTypes extends PythonTypes {

  /**
   * Defined data types used in TensorFlow.
   *
   * @see <a href="https://www.tensorflow.org/api_docs/python/tf/dtypes#other-members">TensorFlow
   *     dtypes</a>.
   */
  public enum DType {
    FLOAT32(true, true, false, 32),
    FLOAT64(true, true, false, 64),
    INT32(true, false, false, 32),
    INT64(true, false, false, 64),
    UINT8(true, false, false, 8),
    // `complex64` is 2x float32 and `complex128` is 2x float64. Modeled with a dedicated `complex`
    // flag (rather than reusing `floatingPoint`) so that a real value can widen into a complex one
    // but a complex value never narrows back to a real, and a complex only widens to a wider
    // complex. See wala/ML#637.
    COMPLEX64(true, false, true, 64),
    COMPLEX128(true, false, true, 128),
    BOOL(false, false, false, 1),
    STRING(false, false, false, 0),
    // numpy `object` dtype: an ndarray of variable-length Python sequences (e.g. `reuters`/`imdb`
    // `x_train`). Non-numeric, so `canConvertTo` only matches itself — it does not auto-convert to
    // numeric dtypes, matching numpy's strict semantics. See wala/ML#488.
    OBJECT(false, false, false, 0),
    UNKNOWN(false, false, false, 0);

    private boolean numeric;

    private boolean floatingPoint;

    private boolean complex;

    private int precision;

    DType(boolean numeric, boolean floatingPoint, boolean complex, int precision) {
      this.numeric = numeric;
      this.floatingPoint = floatingPoint;
      this.complex = complex;
      this.precision = precision;
    }

    /**
     * Whether this is a numeric dtype, i.e. one arithmetic can widen and narrow.
     *
     * @return {@code true} iff this dtype is numeric.
     */
    public boolean isNumeric() {
      return this.numeric;
    }

    /**
     * Whether this is a floating-point dtype, as opposed to an integral or non-numeric one.
     *
     * @return {@code true} iff this dtype is floating-point.
     */
    public boolean isFloatingPoint() {
      return this.floatingPoint;
    }

    /**
     * Whether this is an integral dtype, i.e. numeric but neither floating-point nor complex.
     * Promotion rules distinguish these from floating-point dtypes, since an integral operand
     * combined with a floating-point one widens to the floating-point type while a floating-point
     * operand keeps its own precision.
     *
     * @return {@code true} iff this dtype is integral.
     */
    public boolean isIntegral() {
      return this.numeric && !this.floatingPoint && !this.complex;
    }

    public boolean canConvertTo(DType other) {
      if (other == null) return false;

      if (!this.numeric || !other.numeric) return this == other;

      // Complex is a distinct kind: a complex value never narrows to a real (int/float) one, a real
      // value widens into any complex, and a complex only widens to a complex of at least its
      // precision.
      if (this.complex || other.complex) {
        if (this.complex && !other.complex) return false;
        if (!this.complex && other.complex) return true;
        return this.precision <= other.precision;
      }

      if (this.floatingPoint && !other.floatingPoint) return false;

      return this.precision <= other.precision;
    }
  }

  public static final String TENSORFLOW = "tensorflow";

  public static final TypeReference TENSORFLOW_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow"));

  /** The package of Keras, whose summaries declare the layer bases and the layers' methods. */
  public static final TypeReference KERAS_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/keras"));

  public static final TypeReference NUMPY_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lnumpy"));

  public static final String DATA_PACKAGE_PREFIX = "Ltensorflow/data/";

  public static final TypeReference DATASET =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "Dataset"));

  public static final String DATASET_SIGNATURE = "tf.data.Dataset()";

  /**
   * Represents the TensorFlow data type.
   *
   * @see <a href="https://www.tensorflow.org/api_docs/python/tf/dtypes/DType">TensorFlow DType</a>.
   */
  public static final TypeReference D_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/dtypes/DType"));

  public static final TypeReference TENSOR_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/framework/ops/Tensor"));

  public static final TypeReference TENSOR_FUNCTIONS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/functions/Tensor"));

  public static final TypeReference CONVERT_TO_TENSOR_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/python/framework/ops/convert_to_tensor"));

  public static final TypeReference NDARRAY_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/framework/ops/ndarray"));

  public static final TypeReference OPERATION =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/framework/ops/Operation"));

  public static final TypeReference FEATURE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/objects/feature"));

  public static final TypeReference CONSTANT_OP_CONSTANT =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/framework/constant_op/constant"));

  public static final FieldReference CONSTANT_VALUE =
      FieldReference.findOrCreate(CONSTANT_OP_CONSTANT, findOrCreateAsciiAtom("value"), Root);

  public static final FieldReference CONSTANT_DTYPE =
      FieldReference.findOrCreate(CONSTANT_OP_CONSTANT, findOrCreateAsciiAtom("dtype"), Root);

  public static final TypeReference SPARSE_TENSOR_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/python/framework/sparse_tensor/SparseTensor"));

  public static final TypeReference SPARSE_TENSOR_FUNCTIONS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/functions/SparseTensor"));

  public static final TypeReference LINALG_OPS_EYE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/linalg_ops/eye"));

  public static final TypeReference ARRAY_OPS_ZEROS =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/array_ops/zeros"));

  public static final TypeReference ARRAY_OPS_RESHAPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/array_ops/reshape"));

  public static final TypeName TF_RESHAPE = TypeName.findOrCreate("Ltensorflow/functions/reshape");

  public static final TypeReference RAGGED_MATH_OPS_RANGE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/python/ops/ragged/ragged_math_ops/range"));

  public static final TypeReference RAGGED_FACTORY_OPS_CONSTANT =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/python/ops/ragged/ragged_factory_ops/constant"));

  public static final TypeReference VARIABLES_VARIABLE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/variables/Variable"));

  /**
   * Modeled type for {@code tf.newaxis} (see {@code tensorflow.xml}). At Python runtime {@code
   * tf.newaxis is None}, but WALA represents attribute access as a synthetic allocation, so we give
   * it a distinct sentinel class that {@link
   * com.ibm.wala.cast.python.ml.client.NdarraySubscriptOperation#classifyField} can match.
   */
  public static final TypeReference NEWAXIS =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/newaxis"));

  /**
   * {@code tf.experimental.ExtensionType}, whose metaclass generates a constructor for each
   * subclass that stores the fields it declares (wala/ML#1524).
   */
  public static final TypeReference EXTENSION_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/experimental/ExtensionType"));

  public static final TypeReference DATASET_SHUFFLE_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/shuffle"));

  public static final String DATASET_SHUFFLE_SIGNATURE = "tf.data.Dataset.shuffle()";

  public static final TypeReference DATASET_BATCH_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/batch"));

  public static final String DATASET_BATCH_SIGNATURE = "tf.data.Dataset.batch()";

  public static final TypeReference DATASET_PADDED_BATCH_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/padded_batch"));

  public static final String DATASET_PADDED_BATCH_SIGNATURE = "tf.data.Dataset.padded_batch()";

  /**
   * The element a dataset iterator's {@code __next__} allocates (wala/ML#1010): the value a loop
   * over a dataset binds, typed from the dataset's element structure.
   */
  public static final TypeReference DATASET_ELEMENT_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element"));

  /**
   * The classes of a dataset iterator's {@code __next__} and {@code next} methods, which allocate
   * the element of a dataset whose element is not mirrored (wala/ML#1190).
   */
  public static final Set<TypeReference> DATASET_ITERATOR_NEXT_METHODS =
      Set.of(
          TypeReference.findOrCreate(
              pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "iterator/__next__")),
          TypeReference.findOrCreate(
              pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "iterator/next")));

  /** The summary class whose call mirrors a structure into a dataset's element (wala/ML#1190). */
  public static final TypeReference DATASET_ELEMENT_MIRROR =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_mirror"));

  /**
   * The summary class whose call makes the element of an enumerated dataset, a tuple of an index
   * and the receiver's mirrored element (wala/ML#1190).
   */
  public static final TypeReference DATASET_ELEMENT_ENUMERATE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_enumerate"));

  /**
   * The summary class whose call mirrors a structure of datasets into a zip's element, each dataset
   * replaced by its own element (wala/ML#164).
   */
  public static final TypeReference DATASET_ELEMENT_ZIP =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_zip"));

  /**
   * The summary class whose call returns the nesting of a structure of datasets with, in each
   * dataset's place, the element structure its method objects carry (wala/ML#1280), which a zip's
   * method objects carry in turn.
   */
  public static final TypeReference DATASET_ZIP_STRUCTURE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "zip_structure"));

  /**
   * The summary class whose call joins the elements of a sequence of datasets into one dataset's
   * element, any one of theirs (wala/ML#1215).
   */
  public static final TypeReference DATASET_ELEMENT_JOIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_join"));

  /**
   * The summary class whose call mirrors the structure a dataset declares, its {@code
   * output_signature} or else its {@code output_types}, into its element (wala/ML#164).
   */
  public static final TypeReference DATASET_ELEMENT_DECLARED =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_declared"));

  /**
   * The summary class whose call makes a dataset's element an {@code (input, label)} pair where the
   * call of {@code tfds.load} passes the literal {@code True} as {@code as_supervised}
   * (wala/ML#164).
   */
  public static final TypeReference DATASET_ELEMENT_SUPERVISED =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_supervised"));

  /**
   * The classes a dataset's element is built from as structure: tuples, dicts and namedtuples, each
   * of whose members {@code tf.data} reads as a component, where a list is converted to a tensor.
   * The element's mirror copies these as structure (wala/ML#1190), and a reader of the element
   * skips a dataset that holds one at a path (wala/ML#1200), so the two agree on what a leaf is.
   */
  public static final Set<TypeReference> DATASET_ELEMENT_STRUCTURE_TYPES =
      Set.of(
          PythonTypes.tuple,
          PythonTypes.dict,
          PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE);

  /**
   * The summary class whose call spreads a dataset's element into the arguments of {@code map}'s
   * function (wala/ML#164).
   */
  public static final TypeReference DATASET_MAP_SPREAD =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "map_spread"));

  /** The holder of {@code map}'s function's arguments (wala/ML#164). */
  public static final TypeReference DATASET_MAP_ARGUMENTS =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "map_arguments"));

  /** The class of a leaf of a dataset's mirrored element, a tensor (wala/ML#1190). */
  public static final TypeReference DATASET_ELEMENT_LEAF =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_leaf"));

  /** How many components of a dataset element the iterator's {@code __next__} allocates. */
  public static final int DATASET_ELEMENT_COMPONENTS = 4;

  /**
   * The allocation types of a dataset element's components, one per index the iterator's {@code
   * __next__} allocates (wala/ML#1010).
   */
  public static final Set<TypeReference> DATASET_ELEMENT_COMPONENT_TYPES =
      IntStream.range(0, DATASET_ELEMENT_COMPONENTS)
          .mapToObj(
              i ->
                  TypeReference.findOrCreate(
                      pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "element_" + i)))
          .collect(Collectors.toUnmodifiableSet());

  /**
   * The index of a dataset element component's allocation type, or {@code -1} for any other type
   * (wala/ML#1010): the iterator's {@code __next__} allocates one class per index.
   *
   * @param type An allocation type.
   * @return The component index, or {@code -1}.
   */
  public static int datasetElementComponentIndex(TypeReference type) {
    String name = type.getName().toString();
    String prefix = DATA_PACKAGE_PREFIX + "element_";
    if (!name.startsWith(prefix)) return -1;
    try {
      int index = Integer.parseInt(name.substring(prefix.length()));
      return index >= 0 && index < DATASET_ELEMENT_COMPONENTS ? index : -1;
    } catch (NumberFormatException e) {
      return -1;
    }
  }

  /**
   * The class of a window of a dataset, which {@code window} yields: a dataset of its receiver's
   * elements (wala/ML#1201).
   */
  public static final TypeReference DATASET_WINDOW_DATASET =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "window_dataset"));

  /**
   * The class of a window of a component of a dataset's tuple element (wala/ML#1221): a dataset of
   * that component's values. Its position is the field {@code window} read the component from.
   */
  public static final TypeReference DATASET_WINDOW_COMPONENT =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate(DATA_PACKAGE_PREFIX + "window_component"));

  /** {@link #datasetWindowComponent}'s reading of a window of the whole element. */
  public static final int DATASET_WINDOW_WHOLE = -1;

  /**
   * {@link #datasetWindowComponent}'s reading of a window of a component, whose position is the
   * field {@code window} read the component from.
   */
  public static final int DATASET_WINDOW_OF_COMPONENT = -2;

  /**
   * Which part of its receiver's element a window holds, by its allocation type (wala/ML#1201,
   * wala/ML#1221).
   *
   * @param type An allocation type.
   * @return {@link #DATASET_WINDOW_WHOLE} for a window of the whole element, {@link
   *     #DATASET_WINDOW_OF_COMPONENT} for a window of a tuple element's component, and {@code null}
   *     for any type that is no window.
   */
  public static Integer datasetWindowComponent(TypeReference type) {
    if (type.equals(DATASET_WINDOW_DATASET)) return DATASET_WINDOW_WHOLE;
    if (type.equals(DATASET_WINDOW_COMPONENT)) return DATASET_WINDOW_OF_COMPONENT;
    return null;
  }

  /**
   * Which part of its receiver's element the window a summary class makes holds (wala/ML#1201,
   * wala/ML#1221): {@code window} calls {@code make_window} for the window of the whole element and
   * {@code make_window_component} for the window of each of a tuple element's components, with the
   * component's position, each allocating and returning its window, so a window's node allocates no
   * other dataset.
   *
   * @param type A summary class.
   * @return {@link #DATASET_WINDOW_WHOLE} for {@code make_window}, {@link
   *     #DATASET_WINDOW_OF_COMPONENT} for {@code make_window_component}, or {@code null} for any
   *     other class.
   */
  public static Integer datasetWindowMakerComponent(TypeReference type) {
    String name = type.getName().toString();
    if (name.equals(DATA_PACKAGE_PREFIX + "make_window")) return DATASET_WINDOW_WHOLE;
    if (name.equals(DATA_PACKAGE_PREFIX + "make_window_component"))
      return DATASET_WINDOW_OF_COMPONENT;
    return null;
  }

  public static final TypeReference DATASET_MAP_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/map"));

  public static final String DATASET_MAP_SIGNATURE = "tf.data.Dataset.map()";

  /**
   * The summary class of {@code tf.data.Dataset.flat_map}, whose element is any element of the
   * datasets its function returns (wala/ML#1214).
   */
  public static final TypeReference DATASET_FLAT_MAP_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/flat_map"));

  public static final String DATASET_FLAT_MAP_SIGNATURE = "tf.data.Dataset.flat_map()";

  /**
   * The summary class of {@code tf.data.Dataset.interleave}, whose element is any element of the
   * datasets its function returns, as {@code flat_map}'s is (wala/ML#1214).
   */
  public static final TypeReference DATASET_INTERLEAVE_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/interleave"));

  public static final String DATASET_INTERLEAVE_SIGNATURE = "tf.data.Dataset.interleave()";

  /**
   * The summary class of {@code tf.data.Dataset.group_by_window}, whose element is any element of
   * the datasets its {@code reduce_func} returns, as {@code flat_map}'s is (wala/ML#1214).
   */
  public static final TypeReference DATASET_GROUP_BY_WINDOW_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/group_by_window"));

  public static final String DATASET_GROUP_BY_WINDOW_SIGNATURE =
      "tf.data.Dataset.group_by_window()";

  /**
   * The summary class of the window {@code tf.data.Dataset.group_by_window} hands its {@code
   * reduce_func}: some of the receiver's elements, how many is not counted (wala/ML#1214).
   */
  public static final TypeReference DATASET_GROUP_WINDOW_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/group_window"));

  /**
   * The summary class of the transformation {@code tf.data.experimental.bucket_by_sequence_length}
   * returns, which calls the dataset's own {@code bucket_by_sequence_length} with the arguments it
   * was made with when {@code apply} hands it the dataset (wala/ML#1214).
   */
  public static final TypeReference EXPERIMENTAL_BUCKET_BY_SEQUENCE_LENGTH_FN_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/data/experimental_bucket_by_sequence_length_fn"));

  public static final TypeReference DATASET_REPEAT_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/repeat"));

  public static final String DATASET_REPEAT_SIGNATURE = "tf.data.Dataset.repeat()";

  public static final TypeReference DATASET_PREFETCH_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/prefetch"));

  public static final String DATASET_PREFETCH_SIGNATURE = "tf.data.Dataset.prefetch()";

  /**
   * The summary class of {@code tf.data.Dataset.skip}, a pass-through of its receiver's element
   * (wala/ML#1214).
   */
  public static final TypeReference DATASET_SKIP_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/skip"));

  public static final String DATASET_SKIP_SIGNATURE = "tf.data.Dataset.skip()";

  /**
   * The summary class of {@code tf.data.Dataset.shard}, a pass-through of its receiver's element
   * (wala/ML#1214).
   */
  public static final TypeReference DATASET_SHARD_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/shard"));

  public static final String DATASET_SHARD_SIGNATURE = "tf.data.Dataset.shard()";

  /**
   * The summary class of {@code tf.data.Dataset.cache}, a pass-through of its receiver's element
   * (wala/ML#1214).
   */
  public static final TypeReference DATASET_CACHE_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/cache"));

  public static final String DATASET_CACHE_SIGNATURE = "tf.data.Dataset.cache()";

  /**
   * The summary class of {@code tf.data.Dataset.unbatch}, whose element is a row of its receiver's
   * (wala/ML#1214).
   */
  public static final TypeReference DATASET_UNBATCH_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/unbatch"));

  public static final String DATASET_UNBATCH_SIGNATURE = "tf.data.Dataset.unbatch()";

  /**
   * The summary class of {@code tf.data.Dataset.apply}, which returns what its function returns for
   * the dataset (wala/ML#1214).
   */
  public static final TypeReference DATASET_APPLY_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/apply"));

  public static final String DATASET_APPLY_SIGNATURE = "tf.data.Dataset.apply()";

  /**
   * The summary class of {@code tf.data.Dataset.rejection_resample}, whose element pairs an int32
   * class with its receiver's element (wala/ML#1214).
   */
  public static final TypeReference DATASET_REJECTION_RESAMPLE_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/rejection_resample"));

  public static final String DATASET_REJECTION_RESAMPLE_SIGNATURE =
      "tf.data.Dataset.rejection_resample()";

  /**
   * The summary class of {@code tf.data.Dataset.bucket_by_sequence_length}, whose element is a
   * padded batch of its receiver's (wala/ML#1214).
   */
  public static final TypeReference DATASET_BUCKET_BY_SEQUENCE_LENGTH_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/bucket_by_sequence_length"));

  public static final String DATASET_BUCKET_BY_SEQUENCE_LENGTH_SIGNATURE =
      "tf.data.Dataset.bucket_by_sequence_length()";

  public static final TypeReference DATASET_WINDOW_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/window"));

  public static final String DATASET_WINDOW_SIGNATURE = "tf.data.Dataset.window()";

  public static final TypeReference DATASET_SCAN_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/scan"));

  public static final String DATASET_SCAN_SIGNATURE = "tf.data.Dataset.scan()";

  public static final TypeReference DATASET_TAKE_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/take"));

  public static final String DATASET_TAKE_SIGNATURE = "tf.data.Dataset.take()";

  public static final TypeReference DATASET_WITH_OPTIONS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/with_options"));

  public static final String DATASET_WITH_OPTIONS_SIGNATURE = "tf.data.Dataset.with_options()";

  public static final TypeReference DATASET_CONCATENATE_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/concatenate"));

  public static final String DATASET_CONCATENATE_SIGNATURE = "tf.data.Dataset.concatenate()";

  public static final TypeReference DATASET_CHOOSE_FROM_DATASETS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/choose_from_datasets"));

  public static final TypeReference DATASET_ENUMERATE_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/enumerate"));

  public static final String DATASET_ENUMERATE_SIGNATURE = "tf.data.Dataset.enumerate()";

  public static final TypeReference DATASET_REDUCE_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/reduce"));

  public static final String DATASET_REDUCE_SIGNATURE = "tf.data.Dataset.reduce()";

  public static final TypeReference DATASET_FILTER_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltensorflow/data/filter"));

  public static final String DATASET_FILTER_SIGNATURE = "tf.data.Dataset.filter()";

  public static final TypeReference IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/keras/preprocessing/image/flow_from_directory"));

  public static final String FLOW_FROM_DIRECTORY_SIGNATURE =
      "tf.keras.preprocessing.image.ImageDataGenerator.flow_from_directory()";

  /**
   * One output of a Keras model's {@code predict}, a NumPy array (<a
   * href="https://github.com/wala/ML/issues/1535">wala/ML#1535</a>).
   */
  public static final TypeReference KERAS_PREDICT_OUTPUT_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/models/predict_output"));

  /** The signature of {@link #KERAS_PREDICT_OUTPUT_TYPE}. */
  public static final String KERAS_PREDICT_OUTPUT_SIGNATURE = "tf.keras.Model.predict()";

  /**
   * The Keras utility {@code pad_sequences}, exported as both {@code
   * tf.keras.preprocessing.sequence.pad_sequences} and {@code tf.keras.utils.pad_sequences} (<a
   * href="https://github.com/wala/ML/issues/1390">wala/ML#1390</a>).
   */
  public static final TypeReference PAD_SEQUENCES_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/keras/preprocessing/sequence/pad_sequences"));

  public static final String PAD_SEQUENCES_SIGNATURE = "tf.keras.utils.pad_sequences()";

  /**
   * The image position (field 0) of the {@code (x, y)} batch tuple a {@code DirectoryIterator}
   * yields. Allocated in {@code flow_from_directory}'s summary; see wala/ML#830.
   */
  public static final TypeReference DIRECTORY_ITERATOR_IMAGES_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/keras/preprocessing/image/directory_iterator_images"));

  /**
   * The instance {@code tf.keras.losses.CategoricalCrossentropy(...)} allocates (wala/ML#920): the
   * shape-constrained consumer whose call fixes the class axis of categorical labels from the
   * predictions beside them. Named as the class, not the family: the sparse and binary variants
   * constrain no class axis and must not match.
   */
  public static final TypeReference KERAS_CATEGORICAL_CROSSENTROPY_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.findOrCreate("Ltensorflow/keras/losses/CategoricalCrossentropy"));

  /**
   * The {@code __call__} of a {@code tf.keras.losses.SparseCategoricalCrossentropy} instance
   * (wala/ML#951), whose result {@code SparseCategoricalCrossentropyCall} types.
   */
  public static final MethodReference SPARSE_CATEGORICAL_CROSSENTROPY_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/keras/losses/SparseCategoricalCrossentropy/"
                      + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  /**
   * The label position (field 1) of the {@code (x, y)} batch tuple a {@code DirectoryIterator}
   * yields. Allocated in {@code flow_from_directory}'s summary; see wala/ML#830.
   */
  public static final TypeReference DIRECTORY_ITERATOR_LABELS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/keras/preprocessing/image/directory_iterator_labels"));

  /**
   * The type of `tf.data.Dataset.from_generator`.
   *
   * @see <a
   *     href="https://www.tensorflow.org/api_docs/python/tf/data/Dataset#from_generator">tf.data.Dataset.from_generator</a>
   */
  public static final TypeReference DATASET_FROM_GENERATOR_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/from_generator"));

  public static final String DATASET_FROM_GENERATOR_SIGNATURE = "tf.data.Dataset.from_generator()";

  public static final TypeReference DATASET_ZIP_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/zip"));

  public static final String DATASET_ZIP_SIGNATURE = "tf.data.Dataset.zip()";

  public static final TypeReference DATASET_RANDOM_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/random"));

  public static final String DATASET_RANDOM_SIGNATURE = "tf.data.Dataset.random()";

  public static final TypeReference DATASET_SAMPLE_FROM_DATASETS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/sample_from_datasets"));

  public static final String DATASET_SAMPLE_FROM_DATASETS_SIGNATURE =
      "tf.data.Dataset.sample_from_datasets()";

  public static final String DATASET_CHOOSE_FROM_DATASETS_SIGNATURE =
      "tf.data.Dataset.choose_from_datasets()";

  /**
   * The type of `tf.TensorSpec`.
   *
   * @see <a href="https://www.tensorflow.org/api_docs/python/tf/TensorSpec">tf.TensorSpec</a>
   */
  public static final TypeReference TENSOR_SPEC =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/TensorSpec"));

  public static final String TENSOR_SPEC_SIGNATURE = "tf.TensorSpec()";

  /**
   * The type of `tf.RaggedTensorSpec`.
   *
   * @see <a
   *     href="https://www.tensorflow.org/api_docs/python/tf/RaggedTensorSpec">tf.RaggedTensorSpec</a>
   */
  public static final TypeReference RAGGED_TENSOR_SPEC =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/RaggedTensorSpec"));

  public static final String RAGGED_TENSOR_SPEC_SIGNATURE = "tf.RaggedTensorSpec()";

  /** https://www.tensorflow.org/api_docs/python/tf/TensorShape. */
  public static final TypeReference TENSOR_SHAPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/TensorShape"));

  /**
   * The shape a tensor's {@code shape} attribute reads, a type of its own apart from a {@link
   * #TENSOR_SHAPE} the program constructs (<a
   * href="https://github.com/wala/ML/issues/1104">wala/ML#1104</a>).
   */
  public static final TypeReference STATIC_TENSOR_SHAPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/StaticTensorShape"));

  /** The {@code as_list} method of a {@link #STATIC_TENSOR_SHAPE} (wala/ML#1104). */
  public static final TypeReference STATIC_TENSOR_SHAPE_AS_LIST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/StaticTensorShape/as_list"));

  /**
   * The {@code get_shape} method of a tensor, whose call returns a {@link #STATIC_TENSOR_SHAPE} (<a
   * href="https://github.com/wala/ML/issues/1280">wala/ML#1280</a>).
   */
  public static final TypeReference STATIC_TENSOR_SHAPE_GET_SHAPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/framework/StaticTensorShape/get_shape"));

  static {
    // The static shape and its methods are for points-to clients only (wala/ML#1104). Registering
    // them as the types load, rather than when an engine is built, makes the generators' filter
    // independent of which engine a JVM builds first.
    Util.registerClientOnlyType(STATIC_TENSOR_SHAPE);
    Util.registerClientOnlyType(STATIC_TENSOR_SHAPE_AS_LIST);
    Util.registerClientOnlyType(STATIC_TENSOR_SHAPE_GET_SHAPE);
  }

  /** The {@code dims} argument the {@code TensorShape} constructor stores (wala/ML#789). */
  public static final FieldReference TENSOR_SHAPE_DIMS =
      FieldReference.findOrCreate(TENSOR_SHAPE, findOrCreateAsciiAtom("dims"), Root);

  public static final FieldReference SPEC_SHAPE =
      FieldReference.findOrCreate(TENSOR_SPEC, findOrCreateAsciiAtom("shape"), Root);

  public static final FieldReference SPEC_DTYPE =
      FieldReference.findOrCreate(TENSOR_SPEC, findOrCreateAsciiAtom("dtype"), Root);

  public static final FieldReference RAGGED_SPEC_SHAPE =
      FieldReference.findOrCreate(RAGGED_TENSOR_SPEC, findOrCreateAsciiAtom("shape"), Root);

  public static final FieldReference RAGGED_SPEC_DTYPE =
      FieldReference.findOrCreate(RAGGED_TENSOR_SPEC, findOrCreateAsciiAtom("dtype"), Root);

  public static final TypeReference DATASET_RANGE_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/range"));

  public static final String DATASET_RANGE_SIGNATURE = "tf.data.Dataset.range()";

  public static final TypeReference TEXT_LINE_DATASET_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/TextLineDataset"));

  public static final String TEXT_LINE_DATASET_SIGNATURE = "tf.data.TextLineDataset()";

  /** Serialized-record elements are 0-D string tensors; see {@code TFRecordDatasetGenerator}. */
  public static final TypeReference TFRECORD_DATASET_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/TFRecordDataset"));

  public static final String TFRECORD_DATASET_SIGNATURE = "tf.data.TFRecordDataset()";

  /**
   * A dataset TensorFlow Datasets' {@code tfds.load} returns (wala/ML#1155), whose elements are
   * tensors of the named dataset's features; see {@code TfdsDatasetGenerator}.
   */
  public static final TypeReference TFDS_DATASET_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/TfdsDataset"));

  public static final String TFDS_DATASET_SIGNATURE = "tfds.load()";

  /** The {@code tf.data.Dataset.list_files} function class, for source-side dispatch. */
  public static final TypeReference DATASET_LIST_FILES_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/list_files"));

  public static final String DATASET_LIST_FILES_SIGNATURE = "tf.data.Dataset.list_files()";

  /**
   * The dataset allocated by {@code list_files}' summary, distinct from the generic {@code Dataset}
   * so producer delegation can recover its filename-string element type (the wala/ML#618
   * distinct-class treatment); see {@code ListFilesDatasetGenerator}.
   */
  public static final TypeReference LIST_FILES_DATASET_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/ListFilesDataset"));

  public static final TypeReference DATASET_FROM_TENSOR_SLICES_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/from_tensor_slices"));

  public static final String DATASET_FROM_TENSOR_SLICES_SIGNATURE =
      "tf.data.Dataset.from_tensor_slices()";

  public static final TypeReference DATASET_FROM_TENSORS_TYPE =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/data/Dataset/from_tensors"));

  public static final String DATASET_FROM_TENSORS_SIGNATURE = "tf.data.Dataset.from_tensors()";

  /** https://www.tensorflow.org/api_docs/python/tf/ones. */
  public static final MethodReference ONES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/ones")),
          AstMethodReference.fnSelector);

  private static final String ONES_SIGNATURE = "tf.ones()";

  /**
   * The step an optimizer passes to its learning-rate schedule (wala/ML#1050), allocated by the
   * summaries of the Keras optimizers when they apply gradients.
   */
  public static final MethodReference LEARNING_RATE_STEP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/optimizers/step")),
          AstMethodReference.fnSelector);

  private static final String LEARNING_RATE_STEP_SIGNATURE =
      "tf.keras.optimizers.Optimizer._decayed_lr/step";

  /**
   * The optimizer's step count that a {@code TensorBoard} callback passes to the learning-rate
   * schedule (wala/ML#1341), allocated by the summary of the callback's {@code on_epoch_end}.
   */
  public static final MethodReference OPTIMIZER_ITERATIONS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/optimizers/iterations")),
          AstMethodReference.fnSelector);

  private static final String OPTIMIZER_ITERATIONS_SIGNATURE =
      "tf.keras.optimizers.Optimizer.iterations";

  /**
   * The tensors a {@code tf.lite.Interpreter} keeps, allocated when it is constructed
   * (wala/ML#1489).
   *
   * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lite/Interpreter">
   *     tf.lite.Interpreter</a>
   */
  public static final TypeReference INTERPRETER_TENSORS =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName("Ltensorflow/lite/python/interpreter/Interpreter/buffer"));

  /**
   * The method {@code tf.lite.Interpreter.get_tensor}, which returns a copy of a tensor the
   * interpreter keeps (wala/ML#1489).
   */
  public static final TypeReference INTERPRETER_GET_TENSOR =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName("Ltensorflow/lite/python/interpreter/Interpreter/get_tensor"));

  /**
   * The {@code shape} of a tensor's details, as {@code tf.lite.Interpreter.get_input_details}
   * returns them (wala/ML#1489).
   */
  public static final TypeReference INTERPRETER_DETAILS_SHAPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName("Ltensorflow/lite/python/interpreter/Interpreter/shape"));

  /** https://www.tensorflow.org/api_docs/python/tf/constant. */
  public static final MethodReference CONSTANT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/constant")),
          AstMethodReference.fnSelector);

  /**
   * https://www.tensorflow.org/api_docs/python/tf/keras/backend/floatx. Its {@code do} node
   * allocates the {@code DType} token the dtype-argument resolver recognizes as {@code float32}
   * (wala/ML#870).
   */
  public static final MethodReference FLOATX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/floatx")),
          AstMethodReference.fnSelector);

  /**
   * https://www.tensorflow.org/api_docs/python/tf/keras/backend/set_floatx. Changes the backend
   * default float dtype program-wide, so its reachability makes {@code floatx()}'s value statically
   * unknowable (wala/ML#871).
   */
  public static final MethodReference SET_FLOATX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/set_floatx")),
          AstMethodReference.fnSelector);

  private static final String CONSTANT_SIGNATURE = "tf.constant()";

  /** https://www.tensorflow.org/api_docs/python/tf/keras/Input. */
  public static final MethodReference INPUT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/layers/Input")),
          AstMethodReference.fnSelector);

  private static final String INPUT_SIGNATURE = "tf.keras.Input()";

  /** https://www.tensorflow.org/api_docs/python/tf/range. */
  public static final MethodReference RANGE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/range")),
          AstMethodReference.fnSelector);

  private static final String RANGE_SIGNATURE = "tf.range()";

  /** https://www.tensorflow.org/api_docs/python/tf/random/uniform. */
  public static final MethodReference UNIFORM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/uniform")),
          AstMethodReference.fnSelector);

  public static final TypeReference UNIFORM_OP =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/random_ops/uniform"));

  private static final String UNIFORM_SIGNATURE = "tf.random.uniform()";

  /** https://www.tensorflow.org/api_docs/python/tf/random/normal. */
  public static final MethodReference NORMAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/normal")),
          AstMethodReference.fnSelector);

  public static final TypeReference NORMAL_OP =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/random_ops/normal"));

  /**
   * https://www.tensorflow.org/api_docs/python/tf/keras/initializers/RandomNormal#__call__.
   *
   * <p>The {@code __call__} method on a {@code tf.initializers.RandomNormal} instance: {@code
   * instance(shape, dtype=None)} returns a tensor of the requested shape drawn from the normal
   * distribution.
   */
  public static final MethodReference RANDOM_NORMAL_INIT_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/initializers/RandomNormal/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String NORMAL_SIGNATURE = "tf.random.normal()";

  /** Method name used in {@code tensorflow.xml} for {@link #TRUNCATED_NORMAL}. */
  public static final String TRUNCATED_NORMAL_METHOD_NAME = "truncated_normal";

  /** https://www.tensorflow.org/api_docs/python/tf/random/truncated_normal. */
  public static final MethodReference TRUNCATED_NORMAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/truncated_normal")),
          AstMethodReference.fnSelector);

  public static final TypeReference TRUNCATED_NORMAL_OP =
      TypeReference.findOrCreate(
          pythonLoader,
          TypeName.findOrCreate("Ltensorflow/python/ops/random_ops/truncated_normal"));

  private static final String TRUNCATED_NORMAL_SIGNATURE = "tf.random.truncated_normal()";

  /** https://www.tensorflow.org/api_docs/python/tf/zeros. */
  public static final MethodReference ZEROS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/zeros")),
          AstMethodReference.fnSelector);

  private static final String ZEROS_SIGNATURE = "tf.zeros()";

  /** https://www.tensorflow.org/api_docs/python/tf/zeros_like. */
  public static final MethodReference ZEROS_LIKE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/zeros_like")),
          AstMethodReference.fnSelector);

  private static final String ZEROS_LIKE_SIGNATURE = "tf.zeros_like()";

  /** https://www.tensorflow.org/api_docs/python/tf/ones_like. */
  public static final MethodReference ONES_LIKE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/ones_like")),
          AstMethodReference.fnSelector);

  private static final String ONES_LIKE_SIGNATURE = "tf.ones_like()";

  /** https://www.tensorflow.org/api_docs/python/tf/scatter_nd. */
  public static final MethodReference SCATTER_ND =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/scatter_nd")),
          AstMethodReference.fnSelector);

  private static final String SCATTER_ND_SIGNATURE = "tf.scatter_nd()";

  /** https://www.tensorflow.org/api_docs/python/tf/fill. */
  public static final MethodReference FILL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/fill")),
          AstMethodReference.fnSelector);

  public static final MethodReference SHAPE_OF =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/shape")),
          AstMethodReference.fnSelector);

  private static final String FILL_SIGNATURE = "tf.fill()";

  private static final String SHAPE_OF_SIGNATURE = "tf.shape()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/Tensor#set_shape. The method a
   * tensor allocation carries as its {@code set_shape} field; it returns its receiver.
   */
  public static final MethodReference SET_SHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/set_shape")),
          AstMethodReference.fnSelector);

  private static final String SET_SHAPE_SIGNATURE = "tf.Tensor.set_shape()";

  private static final String FLOATX_SIGNATURE = "tf.keras.backend.floatx()";

  private static final String SET_FLOATX_SIGNATURE = "tf.keras.backend.set_floatx()";

  /** https://www.tensorflow.org/api_docs/python/tf/linspace. */
  public static final MethodReference LINSPACE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/linspace")),
          AstMethodReference.fnSelector);

  private static final String LINSPACE_SIGNATURE = "tf.linspace()";

  /** https://www.tensorflow.org/api_docs/python/tf/broadcast_to. */
  public static final MethodReference BROADCAST_TO =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/broadcast_to")),
          AstMethodReference.fnSelector);

  private static final String BROADCAST_TO_SIGNATURE = "tf.broadcast_to()";

  /** https://www.tensorflow.org/api_docs/python/tf/convert_to_tensor. */
  public static final MethodReference CONVERT_TO_TENSOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/convert_to_tensor")),
          AstMethodReference.fnSelector);

  private static final String CONVERT_TO_TENSOR_SIGNATURE = "tf.convert_to_tensor()";

  /** https://www.tensorflow.org/api_docs/python/tf/one_hot. */
  public static final MethodReference ONE_HOT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/one_hot")),
          AstMethodReference.fnSelector);

  private static final String ONE_HOT_SIGNATURE = "tf.one_hot()";

  /** https://www.tensorflow.org/api_docs/python/tf/eye. */
  public static final MethodReference EYE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/eye")),
          AstMethodReference.fnSelector);

  private static final String EYE_SIGNATURE = "tf.eye()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/SparseTensor. */
  public static final MethodReference SPARSE_TENSOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/SparseTensor")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_TENSOR_SIGNATURE = "tf.sparse.SparseTensor";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/eye. */
  public static final MethodReference SPARSE_EYE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_eye")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_EYE_SIGNATURE = "tf.sparse.eye()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/add. */
  public static final MethodReference SPARSE_ADD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_add")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_ADD_SIGNATURE = "tf.sparse.add()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/from_dense. */
  public static final MethodReference SPARSE_FROM_DENSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_from_dense")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_FROM_DENSE_SIGNATURE = "tf.sparse.from_dense()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/to_dense. */
  public static final MethodReference SPARSE_TO_DENSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_to_dense")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_TO_DENSE_SIGNATURE = "tf.sparse.to_dense()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/reorder. */
  public static final MethodReference SPARSE_REORDER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_reorder")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_REORDER_SIGNATURE = "tf.sparse.reorder()";

  /** https://www.tensorflow.org/api_docs/python/tf/sparse/sparse_dense_matmul. */
  public static final MethodReference SPARSE_DENSE_MATMUL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_dense_matmul")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_DENSE_MATMUL_SIGNATURE = "tf.sparse.sparse_dense_matmul()";

  /** https://www.tensorflow.org/api_docs/python/tf/io/VarLenFeature. */
  public static final MethodReference VAR_LEN_FEATURE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/VarLenFeature")),
          AstMethodReference.fnSelector);

  private static final String VAR_LEN_FEATURE_SIGNATURE = "tf.io.VarLenFeature()";

  /** https://www.tensorflow.org/api_docs/python/tf/io/FixedLenFeature. */
  public static final MethodReference FIXED_LEN_FEATURE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/FixedLenFeature")),
          AstMethodReference.fnSelector);

  private static final String FIXED_LEN_FEATURE_SIGNATURE = "tf.io.FixedLenFeature()";

  /** https://www.tensorflow.org/api_docs/python/tf/gamma. */
  public static final MethodReference GAMMA =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/gamma")),
          AstMethodReference.fnSelector);

  public static final TypeReference GAMMA_OP =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/random_ops/gamma"));

  private static final String GAMMA_SIGNATURE = "tf.random.gamma()";

  /** https://www.tensorflow.org/api_docs/python/tf/poisson. */
  public static final MethodReference POISSON =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/poisson")),
          AstMethodReference.fnSelector);

  public static final TypeReference POISSON_OP =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/python/ops/random_ops/poisson"));

  private static final String POISSON_SIGNATURE = "tf.random.poisson()";

  /**
   * The data a Keras training, evaluation or prediction call packs for its step: slot 0 is {@code
   * x} and slot 1 is {@code y}, as {@code Model.fit} hands them to {@code train_step}
   * (wala/ML#997).
   */
  public static final TypeReference FIT_DATA_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/FitData"));

  private static final String FIT_DATA_SIGNATURE = "tf.keras.Model.fit()";

  /**
   * The summary classes of a Keras model's {@code fit}, {@code evaluate} and {@code predict}, whose
   * methods pack the data for the model's step (wala/ML#997, wala/ML#1367).
   */
  public static final List<TypeReference> MODEL_PACKING_METHODS =
      List.of(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/fit")),
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/evaluate")),
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/predict")));

  /**
   * The batches a Keras training, evaluation or prediction call cuts a value it packs for its step
   * into: its {@code source} field holds the value (wala/ML#1367).
   */
  public static final TypeReference FIT_BATCH_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/FitBatch"));

  /**
   * The inputs a Keras step unpacks from its data: the data's first member when it is a tuple or a
   * list, and the data itself otherwise (wala/ML#997).
   */
  public static final TypeReference STEP_INPUTS_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/StepInputs"));

  /**
   * The result of {@code tf.keras.utils.unpack_x_y_sample_weight(data)}: slot 0 is {@code data},
   * and index {@code i} of the result is {@code data}'s component {@code i} when {@code data} is a
   * tuple and {@code data} itself at index 0 otherwise (wala/ML#997).
   */
  public static final TypeReference UNPACKED_DATA_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/UnpackedData"));

  private static final String UNPACKED_DATA_SIGNATURE = "tf.keras.utils.unpack_x_y_sample_weight()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/utils/unpack_x_y_sample_weight.
   */
  public static final MethodReference UNPACK_X_Y_SAMPLE_WEIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/utils/unpack_x_y_sample_weight")),
          AstMethodReference.fnSelector);

  /** https://www.tensorflow.org/api_docs/python/tf/Variable. */
  public static final MethodReference VARIABLE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/Variable")),
          AstMethodReference.fnSelector);

  private static final String VARIABLE_SIGNATURE = "tf.Variable()";

  /** https://www.tensorflow.org/api_docs/python/tf/ragged/constant. */
  public static final MethodReference RAGGED_CONSTANT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/ragged_constant")),
          AstMethodReference.fnSelector);

  private static final String RAGGED_CONSTANT_SIGNATURE = "tf.ragged.constant()";

  /** https://www.tensorflow.org/api_docs/python/tf/ragged/range. */
  public static final MethodReference RAGGED_RANGE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/ragged_range")),
          AstMethodReference.fnSelector);

  private static final String RAGGED_RANGE_SIGNATURE = "tf.ragged.range()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_value_rowids. */
  public static final MethodReference FROM_VALUE_ROWIDS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_value_rowids")),
          AstMethodReference.fnSelector);

  private static final String FROM_VALUE_ROWIDS_SIGNATURE = "tf.RaggedTensor.from_value_rowids()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_row_starts. */
  public static final MethodReference FROM_ROW_STARTS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_row_starts")),
          AstMethodReference.fnSelector);

  private static final String FROM_ROW_STARTS_SIGNATURE = "tf.RaggedTensor.from_row_starts()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_row_splits. */
  public static final MethodReference FROM_ROW_SPLITS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_row_splits")),
          AstMethodReference.fnSelector);

  private static final String FROM_ROW_SPLITS_SIGNATURE = "tf.RaggedTensor.from_row_splits()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_row_lengths. */
  public static final MethodReference FROM_ROW_LENGTHS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_row_lengths")),
          AstMethodReference.fnSelector);

  private static final String FROM_ROW_LENGTHS_SIGNATURE = "tf.RaggedTensor.from_row_lengths()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_row_limits. */
  public static final MethodReference FROM_ROW_LIMITS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_row_limits")),
          AstMethodReference.fnSelector);

  private static final String FROM_ROW_LIMITS_SIGNATURE = "tf.RaggedTensor.from_row_limits()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_nested_row_lengths. */
  public static final MethodReference FROM_NESTED_ROW_LENGTHS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_nested_row_lengths")),
          AstMethodReference.fnSelector);

  private static final String FROM_NESTED_ROW_LENGTHS_SIGNATURE =
      "tf.RaggedTensor.from_nested_row_lengths()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_nested_row_splits. */
  public static final MethodReference FROM_NESTED_ROW_SPLITS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_nested_row_splits")),
          AstMethodReference.fnSelector);

  private static final String FROM_NESTED_ROW_SPLITS_SIGNATURE =
      "tf.RaggedTensor.from_nested_row_splits()";

  /** https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_nested_value_rowids. */
  public static final MethodReference FROM_NESTED_VALUE_ROWIDS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/from_nested_value_rowids")),
          AstMethodReference.fnSelector);

  private static final String FROM_NESTED_VALUE_ROWIDS_SIGNATURE =
      "tf.RaggedTensor.from_nested_value_rowids()";

  public static final MethodReference MULTIPLY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/multiply")),
          AstMethodReference.fnSelector);

  private static final String MULTIPLY_SIGNATURE = "tf.multiply()";

  public static final MethodReference ADD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/add")),
          AstMethodReference.fnSelector);

  private static final String ADD_SIGNATURE = "tf.add()";

  public static final MethodReference SUBTRACT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/subtract")),
          AstMethodReference.fnSelector);

  private static final String SUBTRACT_SIGNATURE = "tf.subtract()";

  public static final MethodReference DIVIDE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/divide")),
          AstMethodReference.fnSelector);

  private static final String DIVIDE_SIGNATURE = "tf.divide()";

  public static final MethodReference REDUCE_MEAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_mean")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_MEAN_SIGNATURE = "tf.reduce_mean()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_max. */
  public static final MethodReference REDUCE_MAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_max")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_MAX_SIGNATURE = "tf.reduce_max()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_prod. */
  public static final MethodReference REDUCE_PROD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_prod")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_PROD_SIGNATURE = "tf.reduce_prod()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_logsumexp. */
  public static final MethodReference REDUCE_LOGSUMEXP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/math/reduce_logsumexp")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_LOGSUMEXP_SIGNATURE = "tf.reduce_logsumexp()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/unsorted_segment_sum. */
  public static final MethodReference UNSORTED_SEGMENT_SUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/math/unsorted_segment_sum")),
          AstMethodReference.fnSelector);

  private static final String UNSORTED_SEGMENT_SUM_SIGNATURE = "tf.math.unsorted_segment_sum()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/unsorted_segment_max. */
  public static final MethodReference UNSORTED_SEGMENT_MAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/math/unsorted_segment_max")),
          AstMethodReference.fnSelector);

  private static final String UNSORTED_SEGMENT_MAX_SIGNATURE = "tf.math.unsorted_segment_max()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/unsorted_segment_mean. */
  public static final MethodReference UNSORTED_SEGMENT_MEAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/math/unsorted_segment_mean")),
          AstMethodReference.fnSelector);

  private static final String UNSORTED_SEGMENT_MEAN_SIGNATURE = "tf.math.unsorted_segment_mean()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/segment_sum. */
  public static final MethodReference SEGMENT_SUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/segment_sum")),
          AstMethodReference.fnSelector);

  private static final String SEGMENT_SUM_SIGNATURE = "tf.math.segment_sum()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/segment_max. */
  public static final MethodReference SEGMENT_MAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/segment_max")),
          AstMethodReference.fnSelector);

  private static final String SEGMENT_MAX_SIGNATURE = "tf.math.segment_max()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/segment_mean. */
  public static final MethodReference SEGMENT_MEAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/segment_mean")),
          AstMethodReference.fnSelector);

  private static final String SEGMENT_MEAN_SIGNATURE = "tf.math.segment_mean()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/segment_min. */
  public static final MethodReference SEGMENT_MIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/segment_min")),
          AstMethodReference.fnSelector);

  private static final String SEGMENT_MIN_SIGNATURE = "tf.math.segment_min()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/segment_prod. */
  public static final MethodReference SEGMENT_PROD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/segment_prod")),
          AstMethodReference.fnSelector);

  private static final String SEGMENT_PROD_SIGNATURE = "tf.math.segment_prod()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/cumsum. */
  public static final MethodReference CUMSUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/cumsum")),
          AstMethodReference.fnSelector);

  private static final String CUMSUM_SIGNATURE = "tf.math.cumsum()";

  /** https://www.tensorflow.org/api_docs/python/tf/argsort. */
  public static final MethodReference ARGSORT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/argsort")),
          AstMethodReference.fnSelector);

  private static final String ARGSORT_SIGNATURE = "tf.argsort()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_all. */
  public static final MethodReference REDUCE_ALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_all")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_ALL_SIGNATURE = "tf.reduce_all()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_any. */
  public static final MethodReference REDUCE_ANY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_any")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_ANY_SIGNATURE = "tf.reduce_any()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/is_nan. */
  public static final MethodReference IS_NAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/is_nan")),
          AstMethodReference.fnSelector);

  private static final String IS_NAN_SIGNATURE = "tf.math.is_nan()";

  /** https://www.tensorflow.org/api_docs/python/tf/distribute/Strategy#reduce. */
  public static final MethodReference STRATEGY_REDUCE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/distribute/run/reduce")),
          AstMethodReference.fnSelector);

  private static final String STRATEGY_REDUCE_SIGNATURE = "tf.distribute.Strategy.reduce()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/logical_not. */
  public static final MethodReference LOGICAL_NOT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/logical_not")),
          AstMethodReference.fnSelector);

  private static final String LOGICAL_NOT_SIGNATURE = "tf.math.logical_not()";

  public static final MethodReference MODEL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/models/Model")),
          AstMethodReference.fnSelector);

  /**
   * The modeled class of a Keras layer, {@code tf.keras.layers.Layer}: the class every modeled
   * built-in layer, such as {@code Dense}, and every program subclass of it extends (<a
   * href="https://github.com/wala/ML/issues/1165">wala/ML#1165</a>). Check a value's {@linkplain
   * com.ibm.wala.cast.python.util.Util#allocatedClass allocated class} against it with the class
   * hierarchy. The modeled {@link #KERAS_MODEL_TYPE} doesn't extend it, although a Keras model is a
   * layer at run time, so a check for any Keras layer or model checks both.
   */
  public static final TypeReference KERAS_LAYER_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/layers/Layer"));

  /**
   * The modeled class of a Keras model, {@code tf.keras.Model}, which {@code tf.keras.Model},
   * {@code tf.keras.models.Model} and their aliases resolve to, and which every program subclass of
   * them extends (<a href="https://github.com/wala/ML/issues/1165">wala/ML#1165</a>). See {@link
   * #KERAS_LAYER_TYPE}.
   */
  public static final TypeReference KERAS_MODEL_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/models/Model"));

  public static final TypeReference MODEL_ATTRIBUTE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/keras/Model/attribute"));

  private static final String MODEL_SIGNATURE = "tf.keras.Model()";

  public static final MethodReference MODEL_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String MODEL_CALL_SIGNATURE =
      "tf.keras.models.Model." + CALLABLE_METHOD_NAME + "()";

  /**
   * The {@code tf.keras.Model} summary's {@code call}, which an instance of a subclass that does
   * not override {@code call} is applied through (wala/ML#1128).
   */
  public static final MethodReference MODEL_KERAS_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/call")),
          AstMethodReference.fnSelector);

  private static final String MODEL_KERAS_CALL_SIGNATURE = "tf.keras.models.Model.call()";

  /**
   * The {@code tf.keras.Model} summary's {@code __init__}, which a subclass's {@code
   * super().__init__(...)} reaches (wala/ML#1128).
   */
  public static final MethodReference MODEL_INIT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/__init__")),
          AstMethodReference.fnSelector);

  /** The {@code tf.keras.Sequential} constructor's synthetic class (wala/ML#817). */
  public static final MethodReference SEQUENTIAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Sequential")),
          AstMethodReference.fnSelector);

  private static final String SEQUENTIAL_SIGNATURE = "tf.keras.Sequential()";

  /** A {@code Sequential} instance's call node (wala/ML#817), beside {@link #MODEL_CALL}. */
  public static final MethodReference SEQUENTIAL_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/keras/models/Sequential/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String SEQUENTIAL_CALL_SIGNATURE =
      "tf.keras.models.Sequential." + CALLABLE_METHOD_NAME + "()";

  public static final MethodReference TENSOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/Tensor")),
          AstMethodReference.fnSelector);

  private static final String TENSOR_SIGNATURE = "tf.Tensor()";

  public static final MethodReference NDARRAY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/ndarray")),
          AstMethodReference.fnSelector);

  private static final String NDARRAY_SIGNATURE = "tf.ndarray()";

  public static final MethodReference READ_DATA_SETS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/examples/tutorials/mnist/read_data_sets")),
          AstMethodReference.fnSelector);

  private static final String READ_DATA_SETS_SIGNATURE =
      "tf.contrib.learn.datasets.mnist.read_data_sets()";

  /**
   * The arrays the Keras dataset loaders' summaries allocate (wala/ML#1009). Each is a class of its
   * own in the summaries, carrying the array methods, and a NumPy array at run time, so arithmetic
   * on one is arithmetic on an array. {@code TestNdarrayAttributes} checks this set against every
   * summary allocation that carries the array methods.
   */
  public static final Set<TypeReference> KERAS_DATASET_ARRAYS = kerasDatasetArrays();

  private static Set<TypeReference> kerasDatasetArrays() {
    Set<TypeReference> ret = new java.util.LinkedHashSet<>();
    for (String dataset :
        List.of(
            "mnist", "fashion_mnist", "cifar10", "cifar100", "imdb", "reuters", "boston_housing"))
      for (String part : List.of("x_train", "y_train", "x_test", "y_test"))
        ret.add(
            TypeReference.findOrCreate(
                pythonLoader,
                TypeName.findOrCreate("Ltensorflow/keras/datasets/" + dataset + "/" + part)));
    return java.util.Collections.unmodifiableSet(ret);
  }

  public static final TypeReference MNIST_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/mnist/x_train"));

  public static final String MNIST_X_TRAIN_SIGNATURE = "tf.keras.datasets.mnist.load_data/x_train";

  public static final TypeReference MNIST_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/mnist/y_train"));

  public static final String MNIST_Y_TRAIN_SIGNATURE = "tf.keras.datasets.mnist.load_data/y_train";

  public static final TypeReference MNIST_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/mnist/x_test"));

  public static final String MNIST_X_TEST_SIGNATURE = "tf.keras.datasets.mnist.load_data/x_test";

  public static final TypeReference MNIST_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/mnist/y_test"));

  public static final String MNIST_Y_TEST_SIGNATURE = "tf.keras.datasets.mnist.load_data/y_test";

  public static final TypeReference CIFAR10_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar10/x_train"));

  public static final String CIFAR10_X_TRAIN_SIGNATURE =
      "tf.keras.datasets.cifar10.load_data/x_train";

  public static final TypeReference CIFAR10_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar10/y_train"));

  public static final String CIFAR10_Y_TRAIN_SIGNATURE =
      "tf.keras.datasets.cifar10.load_data/y_train";

  public static final TypeReference CIFAR10_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar10/x_test"));

  public static final String CIFAR10_X_TEST_SIGNATURE =
      "tf.keras.datasets.cifar10.load_data/x_test";

  public static final TypeReference CIFAR10_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar10/y_test"));

  public static final String CIFAR10_Y_TEST_SIGNATURE =
      "tf.keras.datasets.cifar10.load_data/y_test";

  public static final TypeReference IMDB_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/imdb/x_train"));

  public static final String IMDB_X_TRAIN_SIGNATURE = "tf.keras.datasets.imdb.load_data/x_train";

  public static final TypeReference IMDB_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/imdb/y_train"));

  public static final String IMDB_Y_TRAIN_SIGNATURE = "tf.keras.datasets.imdb.load_data/y_train";

  public static final TypeReference IMDB_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/imdb/x_test"));

  public static final String IMDB_X_TEST_SIGNATURE = "tf.keras.datasets.imdb.load_data/x_test";

  public static final TypeReference IMDB_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/imdb/y_test"));

  public static final String IMDB_Y_TEST_SIGNATURE = "tf.keras.datasets.imdb.load_data/y_test";
  public static final TypeReference FASHION_MNIST_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/fashion_mnist/x_train"));

  public static final String FASHION_MNIST_X_TRAIN_SIGNATURE =
      "tf.keras.datasets.fashion_mnist.load_data/x_train";

  public static final TypeReference FASHION_MNIST_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/fashion_mnist/y_train"));

  public static final String FASHION_MNIST_Y_TRAIN_SIGNATURE =
      "tf.keras.datasets.fashion_mnist.load_data/y_train";

  public static final TypeReference FASHION_MNIST_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/fashion_mnist/x_test"));

  public static final String FASHION_MNIST_X_TEST_SIGNATURE =
      "tf.keras.datasets.fashion_mnist.load_data/x_test";

  public static final TypeReference FASHION_MNIST_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/fashion_mnist/y_test"));

  public static final String FASHION_MNIST_Y_TEST_SIGNATURE =
      "tf.keras.datasets.fashion_mnist.load_data/y_test";

  public static final TypeReference CIFAR100_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar100/x_train"));

  public static final String CIFAR100_X_TRAIN_SIGNATURE =
      "tf.keras.datasets.cifar100.load_data/x_train";

  public static final TypeReference CIFAR100_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar100/y_train"));

  public static final String CIFAR100_Y_TRAIN_SIGNATURE =
      "tf.keras.datasets.cifar100.load_data/y_train";

  public static final TypeReference CIFAR100_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar100/x_test"));

  public static final String CIFAR100_X_TEST_SIGNATURE =
      "tf.keras.datasets.cifar100.load_data/x_test";

  public static final TypeReference CIFAR100_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/cifar100/y_test"));

  public static final String CIFAR100_Y_TEST_SIGNATURE =
      "tf.keras.datasets.cifar100.load_data/y_test";

  public static final TypeReference REUTERS_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/reuters/x_train"));

  public static final String REUTERS_X_TRAIN_SIGNATURE =
      "tf.keras.datasets.reuters.load_data/x_train";

  public static final TypeReference REUTERS_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/reuters/y_train"));

  public static final String REUTERS_Y_TRAIN_SIGNATURE =
      "tf.keras.datasets.reuters.load_data/y_train";

  public static final TypeReference REUTERS_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/reuters/x_test"));

  public static final String REUTERS_X_TEST_SIGNATURE =
      "tf.keras.datasets.reuters.load_data/x_test";

  public static final TypeReference REUTERS_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/reuters/y_test"));

  public static final String REUTERS_Y_TEST_SIGNATURE =
      "tf.keras.datasets.reuters.load_data/y_test";

  public static final TypeReference BOSTON_HOUSING_X_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/boston_housing/x_train"));

  public static final String BOSTON_HOUSING_X_TRAIN_SIGNATURE =
      "tf.keras.datasets.boston_housing.load_data/x_train";

  public static final TypeReference BOSTON_HOUSING_Y_TRAIN =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/boston_housing/y_train"));

  public static final String BOSTON_HOUSING_Y_TRAIN_SIGNATURE =
      "tf.keras.datasets.boston_housing.load_data/y_train";

  public static final TypeReference BOSTON_HOUSING_X_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/boston_housing/x_test"));

  public static final String BOSTON_HOUSING_X_TEST_SIGNATURE =
      "tf.keras.datasets.boston_housing.load_data/x_test";

  public static final TypeReference BOSTON_HOUSING_Y_TEST =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("Ltensorflow/keras/datasets/boston_housing/y_test"));

  public static final String BOSTON_HOUSING_Y_TEST_SIGNATURE =
      "tf.keras.datasets.boston_housing.load_data/y_test";

  /**
   * The methods of a {@code tf.TensorArray} that read tensors back from it, by the classes {@code
   * tensorflow.xml} models them as. Each body reads the array's {@code dtype} into a local, which
   * {@link com.ibm.wala.cast.python.ml.client.TensorArrayRead} reads.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/TensorArray">tf.TensorArray</a>
   */
  public static final Set<TypeReference> TENSOR_ARRAY_READS =
      Set.of(
          tensorArrayMethod("stack"),
          tensorArrayMethod("read"),
          tensorArrayMethod("gather"),
          tensorArrayMethod("concat"));

  /**
   * The {@code stack} method of a {@code tf.TensorArray}, whose result has the array's size as its
   * leading dimension and its element shape after it (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   */
  public static final TypeReference TENSOR_ARRAY_STACK = tensorArrayMethod("stack");

  /**
   * The {@code read} method of a {@code tf.TensorArray}, whose result has the array's element shape
   * (<a href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   */
  public static final TypeReference TENSOR_ARRAY_READ = tensorArrayMethod("read");

  private static TypeReference tensorArrayMethod(String name) {
    return TypeReference.findOrCreate(
        PythonTypes.pythonLoader,
        TypeName.string2TypeName("Ltensorflow/python/ops/tensor_array_ops/TensorArray/" + name));
  }

  /**
   * The {@code lookup} methods of the {@code tf.lookup} tables, by the classes {@code
   * tensorflow.xml} models them as (wala/ML#1361). A {@code StaticHashTable}'s body reads its
   * table's initializer into a local, which {@link
   * com.ibm.wala.cast.python.ml.client.LookupTableRead} reads.
   *
   * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lookup">tf.lookup</a>
   */
  public static final TypeReference STATIC_HASH_TABLE_LOOKUP =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName("Ltensorflow/python/ops/lookup_ops/StaticHashTable/lookup"));

  /**
   * A {@code tf.lookup.StaticVocabularyTable}'s {@code lookup}, which gives {@code int64} ids
   * (wala/ML#1361).
   */
  public static final TypeReference STATIC_VOCABULARY_TABLE_LOOKUP =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName(
              "Ltensorflow/python/ops/lookup_ops/StaticVocabularyTable/lookup"));

  /** The {@code lookup} methods of the {@code tf.lookup} tables (wala/ML#1361). */
  public static final Set<TypeReference> LOOKUP_TABLE_READS =
      Set.of(STATIC_HASH_TABLE_LOOKUP, STATIC_VOCABULARY_TABLE_LOOKUP);

  /** https://www.tensorflow.org/api_docs/python/tf/placeholder. */
  public static final MethodReference PLACEHOLDER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/placeholder")),
          AstMethodReference.fnSelector);

  private static final String PLACEHOLDER_SIGNATURE = "tf.placeholder()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/argmax. */
  public static final MethodReference ARGMAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/argmax")),
          AstMethodReference.fnSelector);

  private static final String ARGMAX_SIGNATURE = "tf.argmax()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/argmin. */
  public static final MethodReference ARGMIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/argmin")),
          AstMethodReference.fnSelector);

  private static final String ARGMIN_SIGNATURE = "tf.argmin()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/tensordot. */
  public static final MethodReference TENSORDOT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/tensordot")),
          AstMethodReference.fnSelector);

  private static final String TENSORDOT_SIGNATURE = "tf.linalg.tensordot()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/trace. */
  public static final MethodReference TRACE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/trace")),
          AstMethodReference.fnSelector);

  private static final String TRACE_SIGNATURE = "tf.linalg.trace()";

  /** https://www.tensorflow.org/api_docs/python/tf/transpose. */
  public static final MethodReference TRANSPOSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/transpose")),
          AstMethodReference.fnSelector);

  private static final String TRANSPOSE_SIGNATURE = "tf.transpose()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/diag. */
  public static final MethodReference DIAG =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/diag")),
          AstMethodReference.fnSelector);

  private static final String DIAG_SIGNATURE = "tf.linalg.diag()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/diag_part. */
  public static final MethodReference DIAG_PART =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/diag_part")),
          AstMethodReference.fnSelector);

  private static final String DIAG_PART_SIGNATURE = "tf.linalg.diag_part()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/matrix_transpose. */
  public static final MethodReference MATRIX_TRANSPOSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/math/matrix_transpose")),
          AstMethodReference.fnSelector);

  private static final String MATRIX_TRANSPOSE_SIGNATURE = "tf.linalg.matrix_transpose()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/adjoint. */
  public static final MethodReference ADJOINT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/adjoint")),
          AstMethodReference.fnSelector);

  private static final String ADJOINT_SIGNATURE = "tf.linalg.adjoint()";

  /** https://www.tensorflow.org/api_docs/python/tf/tile. */
  public static final MethodReference TILE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/tile")),
          AstMethodReference.fnSelector);

  private static final String TILE_SIGNATURE = "tf.tile()";

  /** https://www.tensorflow.org/api_docs/python/tf/tensor_scatter_nd_update. */
  public static final MethodReference TENSOR_SCATTER_ND_UPDATE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/tensor_scatter_nd_update")),
          AstMethodReference.fnSelector);

  private static final String TENSOR_SCATTER_ND_UPDATE_SIGNATURE = "tf.tensor_scatter_nd_update()";

  /** https://www.tensorflow.org/api_docs/python/tf/sequence_mask. */
  public static final MethodReference SEQUENCE_MASK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sequence_mask")),
          AstMethodReference.fnSelector);

  private static final String SEQUENCE_MASK_SIGNATURE = "tf.sequence_mask()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/embedding_lookup. */
  public static final MethodReference EMBEDDING_LOOKUP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/embedding_lookup")),
          AstMethodReference.fnSelector);

  private static final String EMBEDDING_LOOKUP_SIGNATURE = "tf.nn.embedding_lookup()";

  /** https://www.tensorflow.org/api_docs/python/tf/gather. */
  public static final MethodReference GATHER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/gather")),
          AstMethodReference.fnSelector);

  private static final String GATHER_SIGNATURE = "tf.gather()";

  /** https://www.tensorflow.org/api_docs/python/tf/gather_nd. */
  public static final MethodReference GATHER_ND =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/gather_nd")),
          AstMethodReference.fnSelector);

  private static final String GATHER_ND_SIGNATURE = "tf.gather_nd()";

  /** https://www.tensorflow.org/api_docs/python/tf/boolean_mask. */
  public static final MethodReference BOOLEAN_MASK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/boolean_mask")),
          AstMethodReference.fnSelector);

  private static final String BOOLEAN_MASK_SIGNATURE = "tf.boolean_mask()";

  /** https://www.tensorflow.org/api_docs/python/tf/slice. */
  public static final MethodReference SLICE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/slice")),
          AstMethodReference.fnSelector);

  private static final String SLICE_SIGNATURE = "tf.slice()";

  /** https://www.tensorflow.org/api_docs/python/tf/squeeze. */
  public static final MethodReference SQUEEZE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/squeeze")),
          AstMethodReference.fnSelector);

  private static final String SQUEEZE_SIGNATURE = "tf.squeeze()";

  /** The {@code RNN} summary's internal step op (wala/ML#973); bound on no module. */
  public static final MethodReference RNN_STEP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/rnn_step")),
          AstMethodReference.fnSelector);

  private static final String RNN_STEP_SIGNATURE = "tf.keras.layers.RNN step";

  /**
   * The {@code tf.nest} summaries' internal class whose call returns its first argument once its
   * second holds anything (wala/ML#1067); bound on no module.
   */
  public static final TypeReference NEST_WHEN_PRESENT =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/nest/when_present"));

  /**
   * The {@code tf.nest} summaries' internal class whose call returns the nesting of its first
   * argument with its later arguments' values in the leaves' places (wala/ML#1280); bound on no
   * module.
   */
  public static final TypeReference NEST_REBUILD =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/nest/rebuild"));

  /**
   * The {@code tf.nest} summaries' internal class whose call returns the leaves of a nested
   * structure (wala/ML#1067); bound on no module.
   */
  public static final TypeReference NEST_LEAVES =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/nest/leaves"));

  /**
   * The {@code RNN} summary's internal class whose call makes the state list the layer hands its
   * cell from an initial state (wala/ML#1265); bound on no module.
   */
  public static final TypeReference RNN_STATES =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/rnn_states"));

  /** The {@code RNN} summary's internal sequence op (wala/ML#973); bound on no module. */
  public static final MethodReference RNN_SEQUENCE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/rnn_sequence")),
          AstMethodReference.fnSelector);

  private static final String RNN_SEQUENCE_SIGNATURE = "tf.keras.layers.RNN()";

  /**
   * The built-in recurrent cells' internal step op: one call of a {@code SimpleRNNCell}, {@code
   * GRUCell}, or {@code LSTMCell} on a step input; bound on no module.
   */
  public static final MethodReference RNN_CELL_STEP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/rnn_cell_step")),
          AstMethodReference.fnSelector);

  private static final String RNN_CELL_STEP_SIGNATURE = "tf.keras.layers.SimpleRNNCell()";

  /** https://www.tensorflow.org/api_docs/python/tf/reverse_sequence. */
  public static final MethodReference REVERSE_SEQUENCE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/reverse_sequence")),
          AstMethodReference.fnSelector);

  private static final String REVERSE_SEQUENCE_SIGNATURE = "tf.reverse_sequence()";

  /** https://www.tensorflow.org/api_docs/python/tf/split. */
  public static final MethodReference SPLIT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/split")),
          AstMethodReference.fnSelector);

  private static final String SPLIT_SIGNATURE = "tf.split()";

  /** https://www.tensorflow.org/api_docs/python/tf/unstack. */
  public static final MethodReference UNSTACK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/unstack")),
          AstMethodReference.fnSelector);

  private static final String UNSTACK_SIGNATURE = "tf.unstack()";

  /**
   * The element {@code tf.map_fn} passes its {@code fn}, modeled as a call in the summary
   * (wala/ML#942).
   */
  public static final MethodReference MAP_FN_ELEMENT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/map_fn_element")),
          AstMethodReference.fnSelector);

  private static final String MAP_FN_ELEMENT_SIGNATURE = "tf.map_fn() element";

  /**
   * The summary that builds the argument {@code tf.data.Dataset.map} passes its function: the
   * receiver dataset joined with a fresh {@code dict} (wala/ML#1088). Its allocations have no
   * generator.
   */
  public static final TypeReference MAP_ARGUMENT_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/map_argument"));

  /**
   * The summary of {@code tf.executing_eagerly()}, which a branch fold reads as {@code True} in a
   * module's own body (wala/ML#1110).
   */
  public static final TypeReference EXECUTING_EAGERLY_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName("Ltensorflow/functions/executing_eagerly"));

  /** https://www.tensorflow.org/api_docs/python/tf/image/extract_patches. */
  public static final MethodReference EXTRACT_PATCHES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/extract_patches")),
          AstMethodReference.fnSelector);

  private static final String EXTRACT_PATCHES_SIGNATURE = "tf.image.extract_patches()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/random_crop. */
  public static final MethodReference RANDOM_CROP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/random_crop")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_CROP_SIGNATURE = "tf.image.random_crop()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/random_flip_left_right. */
  public static final MethodReference RANDOM_FLIP_LEFT_RIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/random_flip_left_right")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_FLIP_LEFT_RIGHT_SIGNATURE =
      "tf.image.random_flip_left_right()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/flip_left_right. */
  public static final MethodReference FLIP_LEFT_RIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/flip_left_right")),
          AstMethodReference.fnSelector);

  private static final String FLIP_LEFT_RIGHT_SIGNATURE = "tf.image.flip_left_right()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/flip_up_down. */
  public static final MethodReference FLIP_UP_DOWN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/flip_up_down")),
          AstMethodReference.fnSelector);

  private static final String FLIP_UP_DOWN_SIGNATURE = "tf.image.flip_up_down()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/adjust_contrast. */
  public static final MethodReference ADJUST_CONTRAST =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/adjust_contrast")),
          AstMethodReference.fnSelector);

  private static final String ADJUST_CONTRAST_SIGNATURE = "tf.image.adjust_contrast()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/adjust_brightness. */
  public static final MethodReference ADJUST_BRIGHTNESS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/adjust_brightness")),
          AstMethodReference.fnSelector);

  private static final String ADJUST_BRIGHTNESS_SIGNATURE = "tf.image.adjust_brightness()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/adjust_saturation. */
  public static final MethodReference ADJUST_SATURATION =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/adjust_saturation")),
          AstMethodReference.fnSelector);

  private static final String ADJUST_SATURATION_SIGNATURE = "tf.image.adjust_saturation()";

  /** https://www.tensorflow.org/api_docs/python/tf/image/adjust_hue. */
  public static final MethodReference ADJUST_HUE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/image/adjust_hue")),
          AstMethodReference.fnSelector);

  private static final String ADJUST_HUE_SIGNATURE = "tf.image.adjust_hue()";

  // Tier-A math ops (continued, wala/ML#422). Most are shape and dtype passthrough on their primary
  // tensor argument (named `x` for most unary ops; `features` for `softplus` / `softsign`). The
  // binary ops `atan2` / `maximum` / `minimum` are the exception: they're routed through
  // `ElementWiseOperation`, which derives dtype from the `x` parameter at position 0 and computes
  // broadcast shape from both operands &mdash; not passthrough.

  /** https://www.tensorflow.org/api_docs/python/tf/math/tan. */
  public static final MethodReference TAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/tan")),
          AstMethodReference.fnSelector);

  private static final String TAN_SIGNATURE = "tf.math.tan()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/asin. */
  public static final MethodReference ASIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/asin")),
          AstMethodReference.fnSelector);

  private static final String ASIN_SIGNATURE = "tf.math.asin()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/atan. */
  public static final MethodReference ATAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/atan")),
          AstMethodReference.fnSelector);

  private static final String ATAN_SIGNATURE = "tf.math.atan()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/sinh. */
  public static final MethodReference SINH =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/sinh")),
          AstMethodReference.fnSelector);

  private static final String SINH_SIGNATURE = "tf.math.sinh()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/cosh. */
  public static final MethodReference COSH =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/cosh")),
          AstMethodReference.fnSelector);

  private static final String COSH_SIGNATURE = "tf.math.cosh()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/asinh. */
  public static final MethodReference ASINH =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/asinh")),
          AstMethodReference.fnSelector);

  private static final String ASINH_SIGNATURE = "tf.math.asinh()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/acosh. */
  public static final MethodReference ACOSH =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/acosh")),
          AstMethodReference.fnSelector);

  private static final String ACOSH_SIGNATURE = "tf.math.acosh()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/atanh. */
  public static final MethodReference ATANH =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/atanh")),
          AstMethodReference.fnSelector);

  private static final String ATANH_SIGNATURE = "tf.math.atanh()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/log1p. */
  public static final MethodReference LOG1P =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/log1p")),
          AstMethodReference.fnSelector);

  private static final String LOG1P_SIGNATURE = "tf.math.log1p()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/expm1. */
  public static final MethodReference EXPM1 =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/expm1")),
          AstMethodReference.fnSelector);

  private static final String EXPM1_SIGNATURE = "tf.math.expm1()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/round. */
  public static final MethodReference ROUND =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/round")),
          AstMethodReference.fnSelector);

  private static final String ROUND_SIGNATURE = "tf.math.round()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reciprocal. */
  public static final MethodReference RECIPROCAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reciprocal")),
          AstMethodReference.fnSelector);

  private static final String RECIPROCAL_SIGNATURE = "tf.math.reciprocal()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/softplus. */
  public static final MethodReference SOFTPLUS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/softplus")),
          AstMethodReference.fnSelector);

  private static final String SOFTPLUS_SIGNATURE = "tf.math.softplus()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/softsign. */
  public static final MethodReference SOFTSIGN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/softsign")),
          AstMethodReference.fnSelector);

  private static final String SOFTSIGN_SIGNATURE = "tf.math.softsign()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/square. */
  public static final MethodReference SQUARE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/square")),
          AstMethodReference.fnSelector);

  private static final String SQUARE_SIGNATURE = "tf.math.square()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/erf. */
  public static final MethodReference ERF =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/erf")),
          AstMethodReference.fnSelector);

  private static final String ERF_SIGNATURE = "tf.math.erf()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/erfc. */
  public static final MethodReference ERFC =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/erfc")),
          AstMethodReference.fnSelector);

  private static final String ERFC_SIGNATURE = "tf.math.erfc()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/atan2. */
  public static final MethodReference ATAN2 =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/atan2")),
          AstMethodReference.fnSelector);

  private static final String ATAN2_SIGNATURE = "tf.math.atan2()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/maximum. */
  public static final MethodReference MAXIMUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/maximum")),
          AstMethodReference.fnSelector);

  private static final String MAXIMUM_SIGNATURE = "tf.math.maximum()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/minimum. */
  public static final MethodReference MINIMUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/minimum")),
          AstMethodReference.fnSelector);

  private static final String MINIMUM_SIGNATURE = "tf.math.minimum()";

  /** https://www.tensorflow.org/api_docs/python/tf/linalg/einsum. */
  public static final MethodReference EINSUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/einsum")),
          AstMethodReference.fnSelector);

  private static final String EINSUM_SIGNATURE = "tf.einsum()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/relu. */
  public static final MethodReference RELU =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/relu")),
          AstMethodReference.fnSelector);

  private static final String RELU_SIGNATURE = "tf.nn.relu()";

  /** https://www.tensorflow.org/api_docs/python/tf/repeat. */
  public static final MethodReference REPEAT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/repeat")),
          AstMethodReference.fnSelector);

  private static final String REPEAT_SIGNATURE = "tf.repeat()";

  /** https://www.tensorflow.org/api_docs/python/tf/expand_dims. */
  public static final MethodReference EXPAND_DIMS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/expand_dims")),
          AstMethodReference.fnSelector);

  private static final String EXPAND_DIMS_SIGNATURE = "tf.expand_dims()";

  /** https://www.tensorflow.org/api_docs/python/tf/clip_by_value. */
  public static final MethodReference CLIP_BY_VALUE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/clip_by_value")),
          AstMethodReference.fnSelector);

  private static final String CLIP_BY_VALUE_SIGNATURE = "tf.clip_by_value()";

  /** https://www.tensorflow.org/api_docs/python/tf/strings/as_string. */
  public static final MethodReference AS_STRING =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/strings/as_string")),
          AstMethodReference.fnSelector);

  private static final String AS_STRING_SIGNATURE = "tf.strings.as_string()";

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/io/decode_raw (wala/ML#1365). */
  public static final MethodReference DECODE_RAW =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/io/decode_raw")),
          AstMethodReference.fnSelector);

  private static final String DECODE_RAW_SIGNATURE = "tf.io.decode_raw()";

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/split (wala/ML#1001). */
  public static final MethodReference STRINGS_SPLIT = stringsOp("split");

  private static final String STRINGS_SPLIT_SIGNATURE = "tf.strings.split()";

  /**
   * The {@code tf.strings} hashing ops, which give {@code int64} bucket ids of their input's shape
   * (wala/ML#1001).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/to_hash_bucket_fast">tf.strings.to_hash_bucket_fast</a>
   */
  public static final MethodReference STRINGS_TO_HASH_BUCKET_FAST =
      stringsOp("to_hash_bucket_fast");

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/to_hash_bucket. */
  public static final MethodReference STRINGS_TO_HASH_BUCKET = stringsOp("to_hash_bucket");

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/to_hash_bucket_strong. */
  public static final MethodReference STRINGS_TO_HASH_BUCKET_STRONG =
      stringsOp("to_hash_bucket_strong");

  /**
   * A ragged tensor's {@code to_tensor} method, which the summaries that give a ragged tensor
   * attach (wala/ML#1001).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/RaggedTensor#to_tensor">tf.RaggedTensor.to_tensor</a>
   */
  public static final TypeReference RAGGED_TO_TENSOR =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName(
              "Ltensorflow/python/ops/ragged/ragged_tensor/RaggedTensor/to_tensor"));

  /**
   * The body that each summary giving a ragged tensor calls on its result for the tensor's {@code
   * values} attribute (wala/ML#1368). No program calls it, so it is one of {@link
   * #NOT_API_CLASSES}.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/RaggedTensor#values">tf.RaggedTensor.values</a>
   */
  public static final TypeReference RAGGED_VALUES =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader,
          TypeName.string2TypeName(
              "Ltensorflow/python/ops/ragged/ragged_tensor/RaggedTensor/values"));

  private static MethodReference stringsOp(String name) {
    return MethodReference.findOrCreate(
        TypeReference.findOrCreate(
            PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/strings/" + name)),
        AstMethodReference.fnSelector);
  }

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/random/categorical. */
  public static final MethodReference RANDOM_CATEGORICAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/categorical")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_CATEGORICAL_SIGNATURE = "tf.random.categorical()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/top_k. */
  public static final MethodReference TOP_K =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/top_k")),
          AstMethodReference.fnSelector);

  private static final String TOP_K_SIGNATURE = "tf.math.top_k()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/ctc_decode (<a
   * href="https://github.com/wala/ML/issues/1468">wala/ML#1468</a>).
   */
  public static final MethodReference CTC_DECODE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/ctc_decode")),
          AstMethodReference.fnSelector);

  private static final String CTC_DECODE_SIGNATURE = "tf.keras.backend.ctc_decode()";

  /** https://www.tensorflow.org/api_docs/python/tf/meshgrid. */
  public static final MethodReference MESHGRID =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/meshgrid")),
          AstMethodReference.fnSelector);

  private static final String MESHGRID_SIGNATURE = "tf.meshgrid()";

  /** https://www.tensorflow.org/api_docs/python/tf/where. */
  public static final MethodReference WHERE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/where")),
          AstMethodReference.fnSelector);

  private static final String WHERE_SIGNATURE = "tf.where()";

  /** https://www.tensorflow.org/api_docs/python/tf/while_loop. */
  public static final MethodReference WHILE_LOOP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/while_loop")),
          AstMethodReference.fnSelector);

  /** https://www.tensorflow.org/api_docs/python/tf/nn/leaky_relu. */
  public static final MethodReference LEAKY_RELU =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/leaky_relu")),
          AstMethodReference.fnSelector);

  private static final String LEAKY_RELU_SIGNATURE = "tf.nn.leaky_relu()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_min. */
  public static final MethodReference REDUCE_MIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_min")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_MIN_SIGNATURE = "tf.reduce_min()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/pow. */
  public static final MethodReference POW =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/pow")),
          AstMethodReference.fnSelector);

  private static final String POW_SIGNATURE = "tf.math.pow()";

  /** https://www.tensorflow.org/api_docs/python/tf/concat. */
  public static final MethodReference CONCAT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/concat")),
          AstMethodReference.fnSelector);

  private static final String CONCAT_SIGNATURE = "tf.concat()";

  /** https://www.tensorflow.org/api_docs/python/tf/stack. */
  public static final MethodReference STACK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/stack")),
          AstMethodReference.fnSelector);

  private static final String STACK_SIGNATURE = "tf.stack()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/abs. */
  public static final MethodReference ABS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/abs")),
          AstMethodReference.fnSelector);

  private static final String ABS_SIGNATURE = "tf.math.abs()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/sqrt. */
  public static final MethodReference SQRT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/sqrt")),
          AstMethodReference.fnSelector);

  private static final String SQRT_SIGNATURE = "tf.math.sqrt()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/negative. */
  public static final MethodReference NEGATIVE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/negative")),
          AstMethodReference.fnSelector);

  private static final String NEGATIVE_SIGNATURE = "tf.math.negative()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/sin. */
  public static final MethodReference SIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/sin")),
          AstMethodReference.fnSelector);

  private static final String SIN_SIGNATURE = "tf.math.sin()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/cos. */
  public static final MethodReference COS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/cos")),
          AstMethodReference.fnSelector);

  private static final String COS_SIGNATURE = "tf.math.cos()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/floor. */
  public static final MethodReference FLOOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/floor")),
          AstMethodReference.fnSelector);

  private static final String FLOOR_SIGNATURE = "tf.math.floor()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/ceil. */
  public static final MethodReference CEIL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/ceil")),
          AstMethodReference.fnSelector);

  private static final String CEIL_SIGNATURE = "tf.math.ceil()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/sign. */
  public static final MethodReference SIGN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/sign")),
          AstMethodReference.fnSelector);

  private static final String SIGN_SIGNATURE = "tf.math.sign()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/equal. */
  public static final MethodReference EQUAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/equal")),
          AstMethodReference.fnSelector);

  private static final String EQUAL_SIGNATURE = "tf.equal()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/not_equal. */
  public static final MethodReference NOT_EQUAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/not_equal")),
          AstMethodReference.fnSelector);

  private static final String NOT_EQUAL_SIGNATURE = "tf.not_equal()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/less. */
  public static final MethodReference LESS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/less")),
          AstMethodReference.fnSelector);

  private static final String LESS_SIGNATURE = "tf.less()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/less_equal. */
  public static final MethodReference LESS_EQUAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/less_equal")),
          AstMethodReference.fnSelector);

  private static final String LESS_EQUAL_SIGNATURE = "tf.less_equal()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/greater. */
  public static final MethodReference GREATER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/greater")),
          AstMethodReference.fnSelector);

  private static final String GREATER_SIGNATURE = "tf.greater()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/greater_equal. */
  public static final MethodReference GREATER_EQUAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/greater_equal")),
          AstMethodReference.fnSelector);

  private static final String GREATER_EQUAL_SIGNATURE = "tf.greater_equal()";

  /** https://www.tensorflow.org/api_docs/python/tf/cast. */
  public static final MethodReference CAST =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/cast")),
          AstMethodReference.fnSelector);

  private static final String CAST_SIGNATURE = "tf.cast()";

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/numpy_function. */
  public static final MethodReference NUMPY_FUNCTION =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/numpy_function")),
          AstMethodReference.fnSelector);

  private static final String NUMPY_FUNCTION_SIGNATURE = "tf.numpy_function()";

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/py_function. */
  public static final MethodReference PY_FUNCTION =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/py_function")),
          AstMethodReference.fnSelector);

  private static final String PY_FUNCTION_SIGNATURE = "tf.py_function()";

  /** https://www.tensorflow.org/api_docs/python/tf/io/read_file. */
  public static final MethodReference READ_FILE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/read_file")),
          AstMethodReference.fnSelector);

  private static final String READ_FILE_SIGNATURE = "tf.io.read_file()";

  /** https://www.tensorflow.org/api_docs/python/tf/io/decode_jpeg. */
  public static final MethodReference DECODE_JPEG =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/decode_jpeg")),
          AstMethodReference.fnSelector);

  private static final String DECODE_JPEG_SIGNATURE = "tf.io.decode_jpeg()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/softmax_cross_entropy_with_logits. */
  public static final MethodReference SOFTMAX_CROSS_ENTROPY_WITH_LOGITS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/softmax_cross_entropy_with_logits")),
          AstMethodReference.fnSelector);

  private static final String SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_SIGNATURE =
      "tf.nn.softmax_cross_entropy_with_logits()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/sparse_softmax_cross_entropy_with_logits. */
  public static final MethodReference SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/functions/sparse_softmax_cross_entropy_with_logits")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_SIGNATURE =
      "tf.nn.sparse_softmax_cross_entropy_with_logits()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/categorical_crossentropy
   * (wala/ML#1373).
   */
  public static final MethodReference CATEGORICAL_CROSSENTROPY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/categorical_crossentropy")),
          AstMethodReference.fnSelector);

  private static final String CATEGORICAL_CROSSENTROPY_SIGNATURE =
      "tf.keras.losses.categorical_crossentropy()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/sparse_categorical_crossentropy
   * (wala/ML#1373).
   */
  public static final MethodReference SPARSE_CATEGORICAL_CROSSENTROPY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/sparse_categorical_crossentropy")),
          AstMethodReference.fnSelector);

  private static final String SPARSE_CATEGORICAL_CROSSENTROPY_SIGNATURE =
      "tf.keras.losses.sparse_categorical_crossentropy()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/binary_crossentropy
   * (wala/ML#1373).
   */
  public static final MethodReference BINARY_CROSSENTROPY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/binary_crossentropy")),
          AstMethodReference.fnSelector);

  private static final String BINARY_CROSSENTROPY_SIGNATURE =
      "tf.keras.losses.binary_crossentropy()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/log. */
  public static final MethodReference LOG =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/log")),
          AstMethodReference.fnSelector);

  private static final String LOG_SIGNATURE = "tf.math.log()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/mean (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_MEAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_mean")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_MEAN_SIGNATURE = "tf.keras.backend.mean()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/var (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_VAR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_var")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_VAR_SIGNATURE = "tf.keras.backend.var()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/std (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_STD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_std")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_STD_SIGNATURE = "tf.keras.backend.std()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/sum (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_SUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_sum")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_SUM_SIGNATURE = "tf.keras.backend.sum()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/max (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_MAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_max")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_MAX_SIGNATURE = "tf.keras.backend.max()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/min (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_MIN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_min")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_MIN_SIGNATURE = "tf.keras.backend.min()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/prod (<a
   * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
   */
  public static final MethodReference KERAS_BACKEND_PROD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_prod")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_PROD_SIGNATURE = "tf.keras.backend.prod()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/reshape (<a
   * href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
   */
  public static final MethodReference KERAS_BACKEND_RESHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_reshape")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_RESHAPE_SIGNATURE = "tf.keras.backend.reshape()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/flatten (<a
   * href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
   */
  public static final MethodReference KERAS_BACKEND_FLATTEN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_flatten")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_FLATTEN_SIGNATURE = "tf.keras.backend.flatten()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/softmax (<a
   * href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
   */
  public static final MethodReference KERAS_BACKEND_SOFTMAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/backend_softmax")),
          AstMethodReference.fnSelector);

  private static final String KERAS_BACKEND_SOFTMAX_SIGNATURE = "tf.keras.backend.softmax()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/reduce_sum. */
  public static final MethodReference REDUCE_SUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/reduce_sum")),
          AstMethodReference.fnSelector);

  private static final String REDUCE_SUM_SIGNATURE = "tf.reduce_sum()";

  /** https://www.tensorflow.org/api_docs/python/tf/matmul. */
  public static final MethodReference MATMUL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/matmul")),
          AstMethodReference.fnSelector);

  private static final String MATMUL_SIGNATURE = "tf.matmul()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid. */
  public static final MethodReference SIGMOID =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/sigmoid")),
          AstMethodReference.fnSelector);

  private static final String SIGMOID_SIGNATURE = "tf.nn.sigmoid()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/exp. */
  public static final MethodReference EXP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/exp")),
          AstMethodReference.fnSelector);

  private static final String EXP_SIGNATURE = "tf.math.exp()";

  /** https://www.tensorflow.org/api_docs/python/tf/math/rsqrt. */
  public static final MethodReference RSQRT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/rsqrt")),
          AstMethodReference.fnSelector);

  private static final String RSQRT_SIGNATURE = "tf.math.rsqrt()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/log_softmax. */
  public static final MethodReference LOG_SOFTMAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/math/log_softmax")),
          AstMethodReference.fnSelector);

  private static final String LOG_SOFTMAX_SIGNATURE = "tf.nn.log_softmax()";

  /**
   * https://www.tensorflow.org/api_docs/python/tf/data/Dataset#cardinality, which also serves
   * {@code tf.data.experimental.cardinality} (wala/ML#1072).
   */
  public static final MethodReference DATASET_CARDINALITY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/data/cardinality")),
          AstMethodReference.fnSelector);

  private static final String DATASET_CARDINALITY_SIGNATURE = "tf.data.Dataset.cardinality()";

  /** https://www.tensorflow.org/api_docs/python/tf/rank. */
  public static final MethodReference RANK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/rank")),
          AstMethodReference.fnSelector);

  private static final String RANK_SIGNATURE = "tf.rank()";

  /** https://www.tensorflow.org/api_docs/python/tf/size. */
  public static final MethodReference SIZE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/size")),
          AstMethodReference.fnSelector);

  private static final String SIZE_SIGNATURE = "tf.size()";

  /** https://www.tensorflow.org/api_docs/python/tf/identity. */
  public static final MethodReference IDENTITY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/identity")),
          AstMethodReference.fnSelector);

  private static final String IDENTITY_SIGNATURE = "tf.identity()";

  /** https://www.tensorflow.org/api_docs/python/tf/stop_gradient. */
  public static final MethodReference STOP_GRADIENT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/stop_gradient")),
          AstMethodReference.fnSelector);

  private static final String STOP_GRADIENT_SIGNATURE = "tf.stop_gradient()";

  /** https://www.tensorflow.org/api_docs/python/tf/GradientTape#gradient. */
  public static final MethodReference GRADIENT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/gradient")),
          AstMethodReference.fnSelector);

  private static final String GRADIENT_SIGNATURE = "tf.GradientTape.gradient()";

  /**
   * https://www.tensorflow.org/api_docs/python/tf/gradients, which {@code
   * tf.keras.backend.gradients} shares (<a
   * href="https://github.com/wala/ML/issues/1144">wala/ML#1144</a>).
   */
  public static final MethodReference GRADIENTS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/gradients")),
          AstMethodReference.fnSelector);

  private static final String GRADIENTS_SIGNATURE = "tf.gradients()";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/softmax. */
  public static final MethodReference SOFTMAX =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/softmax")),
          AstMethodReference.fnSelector);

  private static final String SOFTMAX_SIGNATURE = "tf.nn.softmax()";

  /** https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D. */
  public static final MethodReference CONV2D_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/layers/Conv2D/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String CONV2D_CALL_SIGNATURE =
      "tf.keras.layers.Conv2D." + CALLABLE_METHOD_NAME + "()";

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Conv1D} instance
   * (wala/ML#840): the output keeps the batch axis, rewrites the temporal axis through the
   * convolution window, and takes its channel axis from the declared filter count. Dispatches to
   * {@link com.ibm.wala.cast.python.ml.client.Conv1DCall}.
   */
  public static final MethodReference CONV1D_CALL = kerasLayerCall("Conv1D");

  private static final String CONV1D_CALL_SIGNATURE =
      "tf.keras.layers.Conv1D." + CALLABLE_METHOD_NAME + "()";

  /**
   * https://github.com/keras-team/keras/blob/f6c4ac55692c132cd16211f4877fac6dbeead749/keras/src/layers/core/dense.py#L149-L155.
   */
  public static final MethodReference DENSE_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/layers/Dense/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String DENSE_CALL_SIGNATURE =
      "tf.keras.layers.Dense." + CALLABLE_METHOD_NAME + "()";

  /** https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Layer#add_weight. */
  public static final MethodReference ADD_WEIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/layers/Layer/add_weight")),
          AstMethodReference.fnSelector);

  private static final String ADD_WEIGHT_SIGNATURE = "tf.keras.layers.Layer.add_weight()";

  /**
   * https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/Model#add_weight. The model
   * shell's own copy of {@link #ADD_WEIGHT}: a model is a layer at run time, but the model shell
   * does not extend the layer shell, so it declares the method itself (wala/ML#938).
   */
  public static final MethodReference MODEL_ADD_WEIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/models/Model/add_weight")),
          AstMethodReference.fnSelector);

  private static final String MODEL_ADD_WEIGHT_SIGNATURE = "tf.keras.Model.add_weight()";

  /** https://www.tensorflow.org/api_docs/python/tf/layers/flatten. */
  public static final MethodReference FLATTEN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/flatten")),
          AstMethodReference.fnSelector);

  private static final String FLATTEN_SIGNATURE = "tf.layers.flatten()";

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Flatten} instance.
   *
   * @see <a
   *     href="https://www.tensorflow.org/api_docs/python/tf/keras/layers/Flatten">tf.keras.layers.Flatten</a>
   */
  public static final MethodReference FLATTEN_LAYER_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/layers/Flatten/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.applications} model instance
   * (wala/ML#896): every constructor of that package allocates this one callable, whose output rank
   * follows the stored {@code include_top} and {@code pooling}. Dispatches to {@link
   * com.ibm.wala.cast.python.ml.client.KerasApplicationCall}.
   */
  public static final MethodReference KERAS_APPLICATION_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/keras/applications/Application/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  /**
   * The {@code __call__} synthetic methods on the Keras layer instances whose output has the same
   * shape and dtype as their input (wala/ML#840). All dispatch to {@link
   * com.ibm.wala.cast.python.ml.client.ShapePreservingLayerCall}.
   */
  public static final List<MethodReference> SHAPE_PRESERVING_LAYER_CALLS =
      List.of(
          kerasLayerCall("BatchNormalization"),
          kerasLayerCall("ReLU"),
          kerasLayerCall("LeakyReLU"),
          kerasLayerCall("Softmax"),
          kerasLayerCall("Masking"),
          kerasLayerCall("Activation"));

  /**
   * The {@code __call__} synthetic methods on the 2-D window-pooling Keras layer instances
   * (wala/ML#840): the output keeps the batch and channel axes and rewrites the two spatial axes
   * from the pooling window stored on the instance. All dispatch to {@link
   * com.ibm.wala.cast.python.ml.client.Pooling2DCall}.
   */
  public static final List<MethodReference> POOLING_2D_LAYER_CALLS =
      List.of(kerasLayerCall("MaxPool2D"), kerasLayerCall("AveragePooling2D"));

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Conv2DTranspose} instance
   * (wala/ML#840): the output keeps the batch axis, rewrites the two spatial axes upward from the
   * upsampling window stored on the instance, and takes its channel axis from the declared filter
   * count. Dispatches to {@link com.ibm.wala.cast.python.ml.client.Conv2DTransposeCall}.
   */
  public static final MethodReference CONV2D_TRANSPOSE_CALL = kerasLayerCall("Conv2DTranspose");

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.ZeroPadding2D} instance
   * (wala/ML#840): the output keeps the batch and channel axes and grows the two spatial axes by
   * the padding stored on the instance. Dispatches to {@link
   * com.ibm.wala.cast.python.ml.client.ZeroPadding2DCall}.
   */
  public static final MethodReference ZERO_PADDING_2D_CALL = kerasLayerCall("ZeroPadding2D");

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.GlobalMaxPooling1D} instance
   * (wala/ML#840).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/GlobalMaxPool1D">tf.keras.layers.GlobalMaxPooling1D</a>
   */
  public static final MethodReference GLOBAL_MAX_POOLING_1D_CALL =
      kerasLayerCall("GlobalMaxPooling1D");

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.GlobalMaxPooling2D} instance
   * (wala/ML#840).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/GlobalMaxPool2D">tf.keras.layers.GlobalMaxPooling2D</a>
   */
  public static final MethodReference GLOBAL_MAX_POOLING_2D_CALL =
      kerasLayerCall("GlobalMaxPooling2D");

  /**
   * The {@code __call__} synthetic methods on the recurrent Keras layer instances (wala/ML#840):
   * the declared {@code units} becomes the output's last axis, and {@code return_sequences} decides
   * whether the temporal axis survives. All dispatch to {@link
   * com.ibm.wala.cast.python.ml.client.RecurrentLayerCall}. {@code Bidirectional} is deliberately
   * not among them: its parameters live on the wrapped layer, so it dispatches to {@link
   * com.ibm.wala.cast.python.ml.client.BidirectionalCall} via {@link #BIDIRECTIONAL_LAYER_CALL}.
   */
  public static final List<MethodReference> RECURRENT_LAYER_CALLS =
      List.of(kerasLayerCall("LSTM"), kerasLayerCall("GRU"), kerasLayerCall("SimpleRNN"));

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Bidirectional} instance
   * (wala/ML#840).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Bidirectional">tf.keras.layers.Bidirectional</a>
   */
  public static final MethodReference BIDIRECTIONAL_LAYER_CALL = kerasLayerCall("Bidirectional");

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Concatenate} instance
   * (wala/ML#840).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Concatenate">tf.keras.layers.Concatenate</a>
   */
  public static final MethodReference CONCATENATE_LAYER_CALL = kerasLayerCall("Concatenate");

  /**
   * The functional {@code tf.keras.layers.concatenate} spelling (wala/ML#840); its default axis is
   * {@code -1} where {@code tf.concat}'s is {@code 0}, so it carries its own summary and generator.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/concatenate">tf.keras.layers.concatenate</a>
   */
  public static final MethodReference KERAS_CONCATENATE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/concatenate")),
          AstMethodReference.fnSelector);

  /** The type name prefix of a built-in Keras layer's summary methods. */
  private static final String KERAS_LAYER_METHOD_PREFIX = "Ltensorflow/keras/layers/";

  /**
   * The type a built-in Keras layer's {@code call} summary dispatches its generator as: the same
   * layer's {@code __call__}. A built-in layer's {@code __call__} runs its {@code call} on the same
   * inputs, so the two give one type, and only {@code __call__} has a generator registered. A
   * program class reaches the {@code call} without the {@code __call__} when it inherits {@code
   * call} from a built-in layer it subclasses, or overrides it and calls {@code super().call}
   * (wala/ML#1108).
   *
   * @param type The sanitized type of a called function.
   * @return The layer's {@code __call__} type when {@code type} is a built-in layer's {@code call},
   *     and {@code type} otherwise.
   */
  public static TypeReference layerCallAsDunderCall(TypeReference type) {
    String name = type.getName().toString();
    String suffix = "/" + CALLABLE_METHOD_NAME_FOR_KERAS_MODELS;
    if (!name.startsWith(KERAS_LAYER_METHOD_PREFIX) || !name.endsWith(suffix)) return type;
    String layer =
        name.substring(KERAS_LAYER_METHOD_PREFIX.length(), name.length() - suffix.length());
    if (layer.isEmpty() || layer.contains("/")) return type;
    return kerasLayerCall(layer).getDeclaringClass();
  }

  /**
   * Builds the {@code __call__} method reference for a Keras layer class by its simple name.
   *
   * @param simpleName The layer class's simple name, as {@code tf.keras.layers} spells it.
   * @return The {@code __call__} synthetic method on that layer.
   */
  private static MethodReference kerasLayerCall(String simpleName) {
    return MethodReference.findOrCreate(
        TypeReference.findOrCreate(
            PythonTypes.pythonLoader,
            TypeName.string2TypeName(
                "Ltensorflow/keras/layers/" + simpleName + "/" + CALLABLE_METHOD_NAME)),
        AstMethodReference.fnSelector);
  }

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.GlobalAveragePooling1D}
   * instance.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/GlobalAveragePooling1D">tf.keras.layers.GlobalAveragePooling1D</a>
   */
  public static final MethodReference GLOBAL_AVERAGE_POOLING_1D_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/keras/layers/GlobalAveragePooling1D/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String GLOBAL_AVERAGE_POOLING_1D_CALL_SIGNATURE =
      "tf.keras.layers.GlobalAveragePooling1D." + CALLABLE_METHOD_NAME + "()";

  /**
   * The {@code __call__} synthetic method on a {@code tf.keras.layers.Embedding} instance.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Embedding">tf.keras.layers.Embedding</a>
   */
  public static final MethodReference EMBEDDING_LAYER_CALL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName(
                  "Ltensorflow/keras/layers/Embedding/" + CALLABLE_METHOD_NAME)),
          AstMethodReference.fnSelector);

  private static final String EMBEDDING_LAYER_CALL_SIGNATURE =
      "tf.keras.layers.Embedding." + CALLABLE_METHOD_NAME + "()";

  /**
   * The function a {@code tf.keras.layers.Embedding}'s {@code __init__} calls to allocate the
   * layer's {@code embeddings} weight, reached from a subclass's {@code super().__init__(...)}.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Embedding">tf.keras.layers.Embedding</a>
   */
  public static final MethodReference EMBEDDING_WEIGHT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/keras/layers/Embedding/weight")),
          AstMethodReference.fnSelector);

  private static final String EMBEDDING_WEIGHT_SIGNATURE = "tf.keras.layers.Embedding.embeddings";

  /** https://www.tensorflow.org/api_docs/python/tf/nn/max_pool. */
  public static final MethodReference MAX_POOL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/max_pool")),
          AstMethodReference.fnSelector);

  private static final String MAX_POOL_SIGNATURE = "tf.nn.max_pool()";

  /** https://www.tensorflow.org/api_docs/python/tf/train/AdamOptimizer. */
  public static final MethodReference ADAM_OPTIMIZER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/AdamOptimizer")),
          AstMethodReference.fnSelector);

  private static final String ADAM_OPTIMIZER_SIGNATURE = "tf.train.AdamOptimizer()";

  /** https://www.tensorflow.org/api_docs/python/tf/train/GradientDescentOptimizer. */
  public static final MethodReference GRADIENT_DESCENT_OPTIMIZER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/GradientDescentOptimizer")),
          AstMethodReference.fnSelector);

  private static final String GRADIENT_DESCENT_OPTIMIZER_SIGNATURE =
      "tf.train.GradientDescentOptimizer()";

  public static final MethodReference RESHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/reshape")),
          AstMethodReference.fnSelector);

  private static final String RESHAPE_SIGNATURE = "tf.reshape()";

  /** {@code tf.pad} (wala/ML#1009). */
  public static final MethodReference PAD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/pad")),
          AstMethodReference.fnSelector);

  private static final String PAD_SIGNATURE = "tf.pad()";

  /** {@code tf.ensure_shape}: the input with the declared static shape. */
  public static final MethodReference ENSURE_SHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/ensure_shape")),
          AstMethodReference.fnSelector);

  private static final String ENSURE_SHAPE_SIGNATURE = "tf.ensure_shape()";

  /**
   * {@code tf.keras.backend.int_shape}: the input's static shape as a Python tuple, never a tensor.
   */
  public static final MethodReference INT_SHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/int_shape")),
          AstMethodReference.fnSelector);

  private static final String INT_SHAPE_SIGNATURE = "tf.keras.backend.int_shape()";

  public static final MethodReference DATASET_BATCH =
      MethodReference.findOrCreate(DATASET, AstMethodReference.fnSelector);

  public static final MethodReference DATASET_SHUFFLE =
      MethodReference.findOrCreate(DATASET, AstMethodReference.fnSelector);

  public static final MethodReference DATASET_MAP =
      MethodReference.findOrCreate(DATASET, AstMethodReference.fnSelector);

  public static final MethodReference DATASET_FROM_TENSOR_SLICES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/data/Dataset/from_tensor_slices")),
          AstMethodReference.fnSelector);

  /**
   * The type of a summary class, by its name, for a {@link #TYPE_REFERENCE_TO_SIGNATURE} entry of a
   * class no other member here refers to.
   *
   * @param name The class's type name, such as {@code Ltensorflow/functions/map_fn}.
   * @return The type.
   */
  private static TypeReference summaryClass(String name) {
    return TypeReference.findOrCreate(PythonTypes.pythonLoader, TypeName.string2TypeName(name));
  }

  /**
   * The summary classes that model no API a program calls, so {@link
   * com.ibm.wala.cast.python.ml.client.TensorFlowApis} never names them even when {@link
   * #TYPE_REFERENCE_TO_SIGNATURE} gives them a signature or their class path looks like an API's:
   *
   * <ul>
   *   <li>operations internal to other summaries, such as a recurrent layer's step and sequence and
   *       {@code fit}'s data pack, whose signatures name the API that uses them;
   *   <li>allocation types, which are never called, such as a dataset's or a directory iterator's;
   *   <li>classes shared by several APIs, such as every Keras application's model;
   *   <li>classes whose signature names no API that exists, such as a TensorFlow 1 tutorial reader.
   * </ul>
   */
  public static final Set<TypeReference> NOT_API_CLASSES =
      Set.of(
          RNN_CELL_STEP.getDeclaringClass(),
          RNN_SEQUENCE.getDeclaringClass(),
          RNN_STEP.getDeclaringClass(),
          summaryClass("Ltensorflow/functions/map_fn_element"),
          summaryClass("Ltensorflow/keras/FitData"),
          summaryClass("Ltensorflow/keras/FitBatch"),
          summaryClass("Ltensorflow/keras/UnpackedData"),
          summaryClass("Ltensorflow/functions/ndarray"),
          summaryClass("Ltensorflow/examples/tutorials/mnist/read_data_sets"),
          summaryClass("Ltensorflow/data/Dataset"),
          summaryClass("Ltensorflow/data/ListFilesDataset"),
          summaryClass("Ltensorflow/keras/preprocessing/image/directory_iterator_images"),
          summaryClass("Ltensorflow/keras/preprocessing/image/directory_iterator_labels"),
          summaryClass("Ltensorflow/keras/applications/Application/__call__"),
          summaryClass("Ltensorflow/keras/applications/Application/call"),
          summaryClass("Ltensorflow/keras/layers/Embedding/weight"),
          RAGGED_VALUES);

  /**
   * A mapping from a {@link TypeReference} to its associated TensorFlow signature. A signature of
   * the form {@code tf.name()} also names the API the class models, which {@link
   * com.ibm.wala.cast.python.ml.client.TensorFlowApis} reports to clients, so it must be the API's
   * canonical Python name; a class that models no API a program calls belongs in {@link
   * #NOT_API_CLASSES}.
   */
  public static final Map<TypeReference, String> TYPE_REFERENCE_TO_SIGNATURE =
      Map.ofEntries(
          Map.entry(summaryClass("Ltensorflow/functions/map_fn"), "tf.map_fn()"),
          Map.entry(summaryClass("Ltensorflow/functions/cond"), "tf.cond()"),
          Map.entry(summaryClass("Ltensorflow/functions/while_loop"), "tf.while_loop()"),
          Map.entry(summaryClass("Ltensorflow/functions/conv2d"), "tf.nn.conv2d()"),
          Map.entry(summaryClass("Ltensorflow/functions/conv3d"), "tf.nn.conv3d()"),
          Map.entry(summaryClass("Ltensorflow/functions/bias_add"), "tf.nn.bias_add()"),
          Map.entry(summaryClass("Ltensorflow/functions/sort"), "tf.sort()"),
          Map.entry(summaryClass("Ltensorflow/functions/TensorArray"), "tf.TensorArray()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/dynamic_partition"), "tf.dynamic_partition()"),
          Map.entry(summaryClass("Ltensorflow/functions/dynamic_stitch"), "tf.dynamic_stitch()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/clip_by_global_norm"),
              "tf.clip_by_global_norm()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/assert_equal"), "tf.debugging.assert_equal()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/executing_eagerly"), "tf.executing_eagerly()"),
          Map.entry(summaryClass("Ltensorflow/functions/group"), "tf.group()"),
          Map.entry(summaryClass("Ltensorflow/functions/no_op"), "tf.no_op()"),
          Map.entry(summaryClass("Ltensorflow/functions/print"), "tf.print()"),
          Map.entry(summaryClass("Ltensorflow/functions/eigh"), "tf.linalg.eigh()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/parse_single_example"),
              "tf.io.parse_single_example()"),
          Map.entry(summaryClass("Ltensorflow/functions/shuffle"), "tf.random.shuffle()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/shuffle_batch"), "tf.train.shuffle_batch()"),
          Map.entry(summaryClass("Ltensorflow/functions/Graph"), "tf.Graph()"),
          Map.entry(summaryClass("Ltensorflow/math/tanh"), "tf.math.tanh()"),
          Map.entry(summaryClass("Ltensorflow/math/acos"), "tf.math.acos()"),
          Map.entry(summaryClass("Ltensorflow/math/add_n"), "tf.math.add_n()"),
          Map.entry(summaryClass("Ltensorflow/math/l2_normalize"), "tf.math.l2_normalize()"),
          Map.entry(summaryClass("Ltensorflow/framework/TensorShape"), "tf.TensorShape()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/write"),
              "tf.TensorArray.write()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/read"),
              "tf.TensorArray.read()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/stack"),
              "tf.TensorArray.stack()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/unstack"),
              "tf.TensorArray.unstack()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/gather"),
              "tf.TensorArray.gather()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/scatter"),
              "tf.TensorArray.scatter()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/tensor_array_ops/TensorArray/concat"),
              "tf.TensorArray.concat()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/StaticHashTable"), "tf.lookup.StaticHashTable()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/StaticVocabularyTable"),
              "tf.lookup.StaticVocabularyTable()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/KeyValueTensorInitializer"),
              "tf.lookup.KeyValueTensorInitializer()"),
          Map.entry(
              summaryClass("Ltensorflow/functions/TextFileInitializer"),
              "tf.lookup.TextFileInitializer()"),
          Map.entry(STATIC_HASH_TABLE_LOOKUP, "tf.lookup.StaticHashTable.lookup()"),
          Map.entry(STATIC_VOCABULARY_TABLE_LOOKUP, "tf.lookup.StaticVocabularyTable.lookup()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/assign"),
              "tf.Variable.assign()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/assign_add"),
              "tf.Variable.assign_add()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/assign_sub"),
              "tf.Variable.assign_sub()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/scatter_add"),
              "tf.Variable.scatter_add()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/scatter_sub"),
              "tf.Variable.scatter_sub()"),
          Map.entry(
              summaryClass("Ltensorflow/python/ops/variables/Variable/scatter_update"),
              "tf.Variable.scatter_update()"),
          Map.entry(DATASET, DATASET_SIGNATURE),
          Map.entry(DATASET_BATCH_TYPE, DATASET_BATCH_SIGNATURE),
          Map.entry(DATASET_PADDED_BATCH_TYPE, DATASET_PADDED_BATCH_SIGNATURE),
          Map.entry(DATASET_SHUFFLE_TYPE, DATASET_SHUFFLE_SIGNATURE),
          Map.entry(DATASET_MAP_TYPE, DATASET_MAP_SIGNATURE),
          Map.entry(DATASET_FLAT_MAP_TYPE, DATASET_FLAT_MAP_SIGNATURE),
          Map.entry(DATASET_INTERLEAVE_TYPE, DATASET_INTERLEAVE_SIGNATURE),
          Map.entry(DATASET_GROUP_BY_WINDOW_TYPE, DATASET_GROUP_BY_WINDOW_SIGNATURE),
          Map.entry(DATASET_REPEAT_TYPE, DATASET_REPEAT_SIGNATURE),
          Map.entry(DATASET_PREFETCH_TYPE, DATASET_PREFETCH_SIGNATURE),
          Map.entry(DATASET_SKIP_TYPE, DATASET_SKIP_SIGNATURE),
          Map.entry(DATASET_SHARD_TYPE, DATASET_SHARD_SIGNATURE),
          Map.entry(DATASET_CACHE_TYPE, DATASET_CACHE_SIGNATURE),
          Map.entry(DATASET_UNBATCH_TYPE, DATASET_UNBATCH_SIGNATURE),
          Map.entry(DATASET_APPLY_TYPE, DATASET_APPLY_SIGNATURE),
          Map.entry(DATASET_REJECTION_RESAMPLE_TYPE, DATASET_REJECTION_RESAMPLE_SIGNATURE),
          Map.entry(
              DATASET_BUCKET_BY_SEQUENCE_LENGTH_TYPE, DATASET_BUCKET_BY_SEQUENCE_LENGTH_SIGNATURE),
          Map.entry(DATASET_WINDOW_TYPE, DATASET_WINDOW_SIGNATURE),
          Map.entry(DATASET_SCAN_TYPE, DATASET_SCAN_SIGNATURE),
          Map.entry(DATASET_TAKE_TYPE, DATASET_TAKE_SIGNATURE),
          Map.entry(DATASET_WITH_OPTIONS_TYPE, DATASET_WITH_OPTIONS_SIGNATURE),
          Map.entry(DATASET_CONCATENATE_TYPE, DATASET_CONCATENATE_SIGNATURE),
          Map.entry(DATASET_ENUMERATE_TYPE, DATASET_ENUMERATE_SIGNATURE),
          Map.entry(DATASET_REDUCE_TYPE, DATASET_REDUCE_SIGNATURE),
          Map.entry(DATASET_FILTER_TYPE, DATASET_FILTER_SIGNATURE),
          Map.entry(DATASET_FROM_TENSOR_SLICES_TYPE, DATASET_FROM_TENSOR_SLICES_SIGNATURE),
          Map.entry(DATASET_RANGE_TYPE, DATASET_RANGE_SIGNATURE),
          Map.entry(TEXT_LINE_DATASET_TYPE, TEXT_LINE_DATASET_SIGNATURE),
          Map.entry(TFRECORD_DATASET_TYPE, TFRECORD_DATASET_SIGNATURE),
          Map.entry(TFDS_DATASET_TYPE, TFDS_DATASET_SIGNATURE),
          Map.entry(DATASET_LIST_FILES_TYPE, DATASET_LIST_FILES_SIGNATURE),
          Map.entry(LIST_FILES_DATASET_TYPE, DATASET_LIST_FILES_SIGNATURE),
          Map.entry(IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE, FLOW_FROM_DIRECTORY_SIGNATURE),
          Map.entry(PAD_SEQUENCES_TYPE, PAD_SEQUENCES_SIGNATURE),
          Map.entry(KERAS_PREDICT_OUTPUT_TYPE, KERAS_PREDICT_OUTPUT_SIGNATURE),
          Map.entry(DIRECTORY_ITERATOR_IMAGES_TYPE, FLOW_FROM_DIRECTORY_SIGNATURE),
          Map.entry(DIRECTORY_ITERATOR_LABELS_TYPE, FLOW_FROM_DIRECTORY_SIGNATURE),
          Map.entry(DATASET_FROM_GENERATOR_TYPE, DATASET_FROM_GENERATOR_SIGNATURE),
          Map.entry(DATASET_FROM_TENSORS_TYPE, DATASET_FROM_TENSORS_SIGNATURE),
          Map.entry(DATASET_CHOOSE_FROM_DATASETS_TYPE, DATASET_CHOOSE_FROM_DATASETS_SIGNATURE),
          Map.entry(DATASET_SAMPLE_FROM_DATASETS_TYPE, DATASET_SAMPLE_FROM_DATASETS_SIGNATURE),
          Map.entry(DATASET_ZIP_TYPE, DATASET_ZIP_SIGNATURE),
          Map.entry(DATASET_RANDOM_TYPE, DATASET_RANDOM_SIGNATURE),
          Map.entry(TENSOR_SPEC, TENSOR_SPEC_SIGNATURE),
          Map.entry(RAGGED_TENSOR_SPEC, RAGGED_TENSOR_SPEC_SIGNATURE),
          Map.entry(RESHAPE.getDeclaringClass(), RESHAPE_SIGNATURE),
          Map.entry(PAD.getDeclaringClass(), PAD_SIGNATURE),
          Map.entry(ENSURE_SHAPE.getDeclaringClass(), ENSURE_SHAPE_SIGNATURE),
          Map.entry(INT_SHAPE.getDeclaringClass(), INT_SHAPE_SIGNATURE),
          Map.entry(CONSTANT.getDeclaringClass(), CONSTANT_SIGNATURE),
          Map.entry(RANGE.getDeclaringClass(), RANGE_SIGNATURE),
          Map.entry(NORMAL.getDeclaringClass(), NORMAL_SIGNATURE),
          Map.entry(TRUNCATED_NORMAL.getDeclaringClass(), TRUNCATED_NORMAL_SIGNATURE),
          Map.entry(ZEROS_LIKE.getDeclaringClass(), ZEROS_LIKE_SIGNATURE),
          Map.entry(ONES_LIKE.getDeclaringClass(), ONES_LIKE_SIGNATURE),
          Map.entry(FILL.getDeclaringClass(), FILL_SIGNATURE),
          Map.entry(SHAPE_OF.getDeclaringClass(), SHAPE_OF_SIGNATURE),
          Map.entry(SET_SHAPE.getDeclaringClass(), SET_SHAPE_SIGNATURE),
          Map.entry(FLOATX.getDeclaringClass(), FLOATX_SIGNATURE),
          Map.entry(SET_FLOATX.getDeclaringClass(), SET_FLOATX_SIGNATURE),
          Map.entry(SCATTER_ND.getDeclaringClass(), SCATTER_ND_SIGNATURE),
          Map.entry(LINSPACE.getDeclaringClass(), LINSPACE_SIGNATURE),
          Map.entry(BROADCAST_TO.getDeclaringClass(), BROADCAST_TO_SIGNATURE),
          Map.entry(CONVERT_TO_TENSOR.getDeclaringClass(), CONVERT_TO_TENSOR_SIGNATURE),
          Map.entry(EYE.getDeclaringClass(), EYE_SIGNATURE),
          Map.entry(SPARSE_TENSOR.getDeclaringClass(), SPARSE_TENSOR_SIGNATURE),
          Map.entry(SPARSE_EYE.getDeclaringClass(), SPARSE_EYE_SIGNATURE),
          Map.entry(SPARSE_ADD.getDeclaringClass(), SPARSE_ADD_SIGNATURE),
          Map.entry(SPARSE_FROM_DENSE.getDeclaringClass(), SPARSE_FROM_DENSE_SIGNATURE),
          Map.entry(SPARSE_TO_DENSE.getDeclaringClass(), SPARSE_TO_DENSE_SIGNATURE),
          Map.entry(SPARSE_REORDER.getDeclaringClass(), SPARSE_REORDER_SIGNATURE),
          Map.entry(SPARSE_DENSE_MATMUL.getDeclaringClass(), SPARSE_DENSE_MATMUL_SIGNATURE),
          Map.entry(VAR_LEN_FEATURE.getDeclaringClass(), VAR_LEN_FEATURE_SIGNATURE),
          Map.entry(FIXED_LEN_FEATURE.getDeclaringClass(), FIXED_LEN_FEATURE_SIGNATURE),
          Map.entry(ONES.getDeclaringClass(), ONES_SIGNATURE),
          Map.entry(LEARNING_RATE_STEP.getDeclaringClass(), LEARNING_RATE_STEP_SIGNATURE),
          Map.entry(OPTIMIZER_ITERATIONS.getDeclaringClass(), OPTIMIZER_ITERATIONS_SIGNATURE),
          Map.entry(ZEROS.getDeclaringClass(), ZEROS_SIGNATURE),
          Map.entry(ONE_HOT.getDeclaringClass(), ONE_HOT_SIGNATURE),
          Map.entry(UNIFORM.getDeclaringClass(), UNIFORM_SIGNATURE),
          Map.entry(GAMMA.getDeclaringClass(), GAMMA_SIGNATURE),
          Map.entry(POISSON.getDeclaringClass(), POISSON_SIGNATURE),
          Map.entry(VARIABLE.getDeclaringClass(), VARIABLE_SIGNATURE),
          Map.entry(FIT_DATA_TYPE, FIT_DATA_SIGNATURE),
          Map.entry(FIT_BATCH_TYPE, FIT_DATA_SIGNATURE),
          Map.entry(UNPACKED_DATA_TYPE, UNPACKED_DATA_SIGNATURE),
          Map.entry(INPUT.getDeclaringClass(), INPUT_SIGNATURE),
          Map.entry(RAGGED_CONSTANT.getDeclaringClass(), RAGGED_CONSTANT_SIGNATURE),
          Map.entry(RAGGED_RANGE.getDeclaringClass(), RAGGED_RANGE_SIGNATURE),
          Map.entry(FROM_VALUE_ROWIDS.getDeclaringClass(), FROM_VALUE_ROWIDS_SIGNATURE),
          Map.entry(FROM_ROW_STARTS.getDeclaringClass(), FROM_ROW_STARTS_SIGNATURE),
          Map.entry(FROM_ROW_SPLITS.getDeclaringClass(), FROM_ROW_SPLITS_SIGNATURE),
          Map.entry(FROM_ROW_LENGTHS.getDeclaringClass(), FROM_ROW_LENGTHS_SIGNATURE),
          Map.entry(FROM_ROW_LIMITS.getDeclaringClass(), FROM_ROW_LIMITS_SIGNATURE),
          Map.entry(FROM_NESTED_ROW_LENGTHS.getDeclaringClass(), FROM_NESTED_ROW_LENGTHS_SIGNATURE),
          Map.entry(FROM_NESTED_ROW_SPLITS.getDeclaringClass(), FROM_NESTED_ROW_SPLITS_SIGNATURE),
          Map.entry(
              FROM_NESTED_VALUE_ROWIDS.getDeclaringClass(), FROM_NESTED_VALUE_ROWIDS_SIGNATURE),
          Map.entry(MULTIPLY.getDeclaringClass(), MULTIPLY_SIGNATURE),
          Map.entry(ADD.getDeclaringClass(), ADD_SIGNATURE),
          Map.entry(SUBTRACT.getDeclaringClass(), SUBTRACT_SIGNATURE),
          Map.entry(DIVIDE.getDeclaringClass(), DIVIDE_SIGNATURE),
          Map.entry(REDUCE_MEAN.getDeclaringClass(), REDUCE_MEAN_SIGNATURE),
          Map.entry(REDUCE_MAX.getDeclaringClass(), REDUCE_MAX_SIGNATURE),
          Map.entry(REDUCE_PROD.getDeclaringClass(), REDUCE_PROD_SIGNATURE),
          Map.entry(REDUCE_LOGSUMEXP.getDeclaringClass(), REDUCE_LOGSUMEXP_SIGNATURE),
          Map.entry(UNSORTED_SEGMENT_SUM.getDeclaringClass(), UNSORTED_SEGMENT_SUM_SIGNATURE),
          Map.entry(UNSORTED_SEGMENT_MAX.getDeclaringClass(), UNSORTED_SEGMENT_MAX_SIGNATURE),
          Map.entry(UNSORTED_SEGMENT_MEAN.getDeclaringClass(), UNSORTED_SEGMENT_MEAN_SIGNATURE),
          Map.entry(SEGMENT_SUM.getDeclaringClass(), SEGMENT_SUM_SIGNATURE),
          Map.entry(SEGMENT_MAX.getDeclaringClass(), SEGMENT_MAX_SIGNATURE),
          Map.entry(SEGMENT_MEAN.getDeclaringClass(), SEGMENT_MEAN_SIGNATURE),
          Map.entry(SEGMENT_MIN.getDeclaringClass(), SEGMENT_MIN_SIGNATURE),
          Map.entry(SEGMENT_PROD.getDeclaringClass(), SEGMENT_PROD_SIGNATURE),
          Map.entry(CUMSUM.getDeclaringClass(), CUMSUM_SIGNATURE),
          Map.entry(ARGSORT.getDeclaringClass(), ARGSORT_SIGNATURE),
          Map.entry(REDUCE_ALL.getDeclaringClass(), REDUCE_ALL_SIGNATURE),
          Map.entry(REDUCE_ANY.getDeclaringClass(), REDUCE_ANY_SIGNATURE),
          Map.entry(IS_NAN.getDeclaringClass(), IS_NAN_SIGNATURE),
          Map.entry(STRATEGY_REDUCE.getDeclaringClass(), STRATEGY_REDUCE_SIGNATURE),
          Map.entry(LOGICAL_NOT.getDeclaringClass(), LOGICAL_NOT_SIGNATURE),
          Map.entry(MODEL.getDeclaringClass(), MODEL_SIGNATURE),
          Map.entry(MODEL_CALL.getDeclaringClass(), MODEL_CALL_SIGNATURE),
          Map.entry(MODEL_KERAS_CALL.getDeclaringClass(), MODEL_KERAS_CALL_SIGNATURE),
          Map.entry(SEQUENTIAL.getDeclaringClass(), SEQUENTIAL_SIGNATURE),
          Map.entry(SEQUENTIAL_CALL.getDeclaringClass(), SEQUENTIAL_CALL_SIGNATURE),
          Map.entry(TENSOR.getDeclaringClass(), TENSOR_SIGNATURE),
          Map.entry(NDARRAY.getDeclaringClass(), NDARRAY_SIGNATURE),
          Map.entry(READ_DATA_SETS.getDeclaringClass(), READ_DATA_SETS_SIGNATURE),
          Map.entry(MNIST_X_TRAIN, MNIST_X_TRAIN_SIGNATURE),
          Map.entry(MNIST_Y_TRAIN, MNIST_Y_TRAIN_SIGNATURE),
          Map.entry(MNIST_X_TEST, MNIST_X_TEST_SIGNATURE),
          Map.entry(MNIST_Y_TEST, MNIST_Y_TEST_SIGNATURE),
          Map.entry(CIFAR10_X_TRAIN, CIFAR10_X_TRAIN_SIGNATURE),
          Map.entry(CIFAR10_Y_TRAIN, CIFAR10_Y_TRAIN_SIGNATURE),
          Map.entry(CIFAR10_X_TEST, CIFAR10_X_TEST_SIGNATURE),
          Map.entry(CIFAR10_Y_TEST, CIFAR10_Y_TEST_SIGNATURE),
          Map.entry(IMDB_X_TRAIN, IMDB_X_TRAIN_SIGNATURE),
          Map.entry(IMDB_Y_TRAIN, IMDB_Y_TRAIN_SIGNATURE),
          Map.entry(IMDB_X_TEST, IMDB_X_TEST_SIGNATURE),
          Map.entry(IMDB_Y_TEST, IMDB_Y_TEST_SIGNATURE),
          Map.entry(FASHION_MNIST_X_TRAIN, FASHION_MNIST_X_TRAIN_SIGNATURE),
          Map.entry(FASHION_MNIST_Y_TRAIN, FASHION_MNIST_Y_TRAIN_SIGNATURE),
          Map.entry(FASHION_MNIST_X_TEST, FASHION_MNIST_X_TEST_SIGNATURE),
          Map.entry(FASHION_MNIST_Y_TEST, FASHION_MNIST_Y_TEST_SIGNATURE),
          Map.entry(CIFAR100_X_TRAIN, CIFAR100_X_TRAIN_SIGNATURE),
          Map.entry(CIFAR100_Y_TRAIN, CIFAR100_Y_TRAIN_SIGNATURE),
          Map.entry(CIFAR100_X_TEST, CIFAR100_X_TEST_SIGNATURE),
          Map.entry(CIFAR100_Y_TEST, CIFAR100_Y_TEST_SIGNATURE),
          Map.entry(REUTERS_X_TRAIN, REUTERS_X_TRAIN_SIGNATURE),
          Map.entry(REUTERS_Y_TRAIN, REUTERS_Y_TRAIN_SIGNATURE),
          Map.entry(REUTERS_X_TEST, REUTERS_X_TEST_SIGNATURE),
          Map.entry(REUTERS_Y_TEST, REUTERS_Y_TEST_SIGNATURE),
          Map.entry(BOSTON_HOUSING_X_TRAIN, BOSTON_HOUSING_X_TRAIN_SIGNATURE),
          Map.entry(BOSTON_HOUSING_Y_TRAIN, BOSTON_HOUSING_Y_TRAIN_SIGNATURE),
          Map.entry(BOSTON_HOUSING_X_TEST, BOSTON_HOUSING_X_TEST_SIGNATURE),
          Map.entry(BOSTON_HOUSING_Y_TEST, BOSTON_HOUSING_Y_TEST_SIGNATURE),
          Map.entry(PLACEHOLDER.getDeclaringClass(), PLACEHOLDER_SIGNATURE),
          Map.entry(ARGMAX.getDeclaringClass(), ARGMAX_SIGNATURE),
          Map.entry(ARGMIN.getDeclaringClass(), ARGMIN_SIGNATURE),
          Map.entry(TENSORDOT.getDeclaringClass(), TENSORDOT_SIGNATURE),
          Map.entry(TRACE.getDeclaringClass(), TRACE_SIGNATURE),
          Map.entry(TRANSPOSE.getDeclaringClass(), TRANSPOSE_SIGNATURE),
          Map.entry(DIAG.getDeclaringClass(), DIAG_SIGNATURE),
          Map.entry(DIAG_PART.getDeclaringClass(), DIAG_PART_SIGNATURE),
          Map.entry(MATRIX_TRANSPOSE.getDeclaringClass(), MATRIX_TRANSPOSE_SIGNATURE),
          Map.entry(ADJOINT.getDeclaringClass(), ADJOINT_SIGNATURE),
          Map.entry(TILE.getDeclaringClass(), TILE_SIGNATURE),
          Map.entry(
              TENSOR_SCATTER_ND_UPDATE.getDeclaringClass(), TENSOR_SCATTER_ND_UPDATE_SIGNATURE),
          Map.entry(SEQUENCE_MASK.getDeclaringClass(), SEQUENCE_MASK_SIGNATURE),
          Map.entry(EMBEDDING_LOOKUP.getDeclaringClass(), EMBEDDING_LOOKUP_SIGNATURE),
          Map.entry(GATHER.getDeclaringClass(), GATHER_SIGNATURE),
          Map.entry(GATHER_ND.getDeclaringClass(), GATHER_ND_SIGNATURE),
          Map.entry(BOOLEAN_MASK.getDeclaringClass(), BOOLEAN_MASK_SIGNATURE),
          Map.entry(SLICE.getDeclaringClass(), SLICE_SIGNATURE),
          Map.entry(SQUEEZE.getDeclaringClass(), SQUEEZE_SIGNATURE),
          Map.entry(RNN_STEP.getDeclaringClass(), RNN_STEP_SIGNATURE),
          Map.entry(RNN_SEQUENCE.getDeclaringClass(), RNN_SEQUENCE_SIGNATURE),
          Map.entry(RNN_CELL_STEP.getDeclaringClass(), RNN_CELL_STEP_SIGNATURE),
          Map.entry(REVERSE_SEQUENCE.getDeclaringClass(), REVERSE_SEQUENCE_SIGNATURE),
          Map.entry(SPLIT.getDeclaringClass(), SPLIT_SIGNATURE),
          Map.entry(UNSTACK.getDeclaringClass(), UNSTACK_SIGNATURE),
          Map.entry(MAP_FN_ELEMENT.getDeclaringClass(), MAP_FN_ELEMENT_SIGNATURE),
          Map.entry(EXTRACT_PATCHES.getDeclaringClass(), EXTRACT_PATCHES_SIGNATURE),
          Map.entry(RANDOM_CROP.getDeclaringClass(), RANDOM_CROP_SIGNATURE),
          Map.entry(RANDOM_FLIP_LEFT_RIGHT.getDeclaringClass(), RANDOM_FLIP_LEFT_RIGHT_SIGNATURE),
          Map.entry(FLIP_LEFT_RIGHT.getDeclaringClass(), FLIP_LEFT_RIGHT_SIGNATURE),
          Map.entry(FLIP_UP_DOWN.getDeclaringClass(), FLIP_UP_DOWN_SIGNATURE),
          Map.entry(ADJUST_CONTRAST.getDeclaringClass(), ADJUST_CONTRAST_SIGNATURE),
          Map.entry(ADJUST_BRIGHTNESS.getDeclaringClass(), ADJUST_BRIGHTNESS_SIGNATURE),
          Map.entry(ADJUST_SATURATION.getDeclaringClass(), ADJUST_SATURATION_SIGNATURE),
          Map.entry(ADJUST_HUE.getDeclaringClass(), ADJUST_HUE_SIGNATURE),
          Map.entry(TAN.getDeclaringClass(), TAN_SIGNATURE),
          Map.entry(ASIN.getDeclaringClass(), ASIN_SIGNATURE),
          Map.entry(ATAN.getDeclaringClass(), ATAN_SIGNATURE),
          Map.entry(SINH.getDeclaringClass(), SINH_SIGNATURE),
          Map.entry(COSH.getDeclaringClass(), COSH_SIGNATURE),
          Map.entry(ASINH.getDeclaringClass(), ASINH_SIGNATURE),
          Map.entry(ACOSH.getDeclaringClass(), ACOSH_SIGNATURE),
          Map.entry(ATANH.getDeclaringClass(), ATANH_SIGNATURE),
          Map.entry(LOG1P.getDeclaringClass(), LOG1P_SIGNATURE),
          Map.entry(EXPM1.getDeclaringClass(), EXPM1_SIGNATURE),
          Map.entry(ROUND.getDeclaringClass(), ROUND_SIGNATURE),
          Map.entry(RECIPROCAL.getDeclaringClass(), RECIPROCAL_SIGNATURE),
          Map.entry(SOFTPLUS.getDeclaringClass(), SOFTPLUS_SIGNATURE),
          Map.entry(SOFTSIGN.getDeclaringClass(), SOFTSIGN_SIGNATURE),
          Map.entry(SQUARE.getDeclaringClass(), SQUARE_SIGNATURE),
          Map.entry(ERF.getDeclaringClass(), ERF_SIGNATURE),
          Map.entry(ERFC.getDeclaringClass(), ERFC_SIGNATURE),
          Map.entry(ATAN2.getDeclaringClass(), ATAN2_SIGNATURE),
          Map.entry(MAXIMUM.getDeclaringClass(), MAXIMUM_SIGNATURE),
          Map.entry(MINIMUM.getDeclaringClass(), MINIMUM_SIGNATURE),
          Map.entry(EINSUM.getDeclaringClass(), EINSUM_SIGNATURE),
          Map.entry(RELU.getDeclaringClass(), RELU_SIGNATURE),
          Map.entry(EXPAND_DIMS.getDeclaringClass(), EXPAND_DIMS_SIGNATURE),
          Map.entry(REPEAT.getDeclaringClass(), REPEAT_SIGNATURE),
          Map.entry(CLIP_BY_VALUE.getDeclaringClass(), CLIP_BY_VALUE_SIGNATURE),
          Map.entry(AS_STRING.getDeclaringClass(), AS_STRING_SIGNATURE),
          Map.entry(DECODE_RAW.getDeclaringClass(), DECODE_RAW_SIGNATURE),
          Map.entry(STRINGS_SPLIT.getDeclaringClass(), STRINGS_SPLIT_SIGNATURE),
          Map.entry(RAGGED_TO_TENSOR, "tf.RaggedTensor.to_tensor()"),
          Map.entry(
              STRINGS_TO_HASH_BUCKET_FAST.getDeclaringClass(), "tf.strings.to_hash_bucket_fast()"),
          Map.entry(STRINGS_TO_HASH_BUCKET.getDeclaringClass(), "tf.strings.to_hash_bucket()"),
          Map.entry(
              STRINGS_TO_HASH_BUCKET_STRONG.getDeclaringClass(),
              "tf.strings.to_hash_bucket_strong()"),
          Map.entry(TOP_K.getDeclaringClass(), TOP_K_SIGNATURE),
          Map.entry(CTC_DECODE.getDeclaringClass(), CTC_DECODE_SIGNATURE),
          Map.entry(RANDOM_CATEGORICAL.getDeclaringClass(), RANDOM_CATEGORICAL_SIGNATURE),
          Map.entry(MESHGRID.getDeclaringClass(), MESHGRID_SIGNATURE),
          Map.entry(WHERE.getDeclaringClass(), WHERE_SIGNATURE),
          Map.entry(LEAKY_RELU.getDeclaringClass(), LEAKY_RELU_SIGNATURE),
          Map.entry(REDUCE_MIN.getDeclaringClass(), REDUCE_MIN_SIGNATURE),
          Map.entry(POW.getDeclaringClass(), POW_SIGNATURE),
          Map.entry(CONCAT.getDeclaringClass(), CONCAT_SIGNATURE),
          Map.entry(STACK.getDeclaringClass(), STACK_SIGNATURE),
          Map.entry(ABS.getDeclaringClass(), ABS_SIGNATURE),
          Map.entry(SQRT.getDeclaringClass(), SQRT_SIGNATURE),
          Map.entry(NEGATIVE.getDeclaringClass(), NEGATIVE_SIGNATURE),
          Map.entry(SIN.getDeclaringClass(), SIN_SIGNATURE),
          Map.entry(COS.getDeclaringClass(), COS_SIGNATURE),
          Map.entry(FLOOR.getDeclaringClass(), FLOOR_SIGNATURE),
          Map.entry(CEIL.getDeclaringClass(), CEIL_SIGNATURE),
          Map.entry(SIGN.getDeclaringClass(), SIGN_SIGNATURE),
          Map.entry(EQUAL.getDeclaringClass(), EQUAL_SIGNATURE),
          Map.entry(NOT_EQUAL.getDeclaringClass(), NOT_EQUAL_SIGNATURE),
          Map.entry(LESS.getDeclaringClass(), LESS_SIGNATURE),
          Map.entry(LESS_EQUAL.getDeclaringClass(), LESS_EQUAL_SIGNATURE),
          Map.entry(GREATER.getDeclaringClass(), GREATER_SIGNATURE),
          Map.entry(GREATER_EQUAL.getDeclaringClass(), GREATER_EQUAL_SIGNATURE),
          Map.entry(CAST.getDeclaringClass(), CAST_SIGNATURE),
          Map.entry(NUMPY_FUNCTION.getDeclaringClass(), NUMPY_FUNCTION_SIGNATURE),
          Map.entry(PY_FUNCTION.getDeclaringClass(), PY_FUNCTION_SIGNATURE),
          Map.entry(READ_FILE.getDeclaringClass(), READ_FILE_SIGNATURE),
          Map.entry(DECODE_JPEG.getDeclaringClass(), DECODE_JPEG_SIGNATURE),
          Map.entry(
              SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass(),
              SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_SIGNATURE),
          Map.entry(
              SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass(),
              SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_SIGNATURE),
          Map.entry(
              CATEGORICAL_CROSSENTROPY.getDeclaringClass(), CATEGORICAL_CROSSENTROPY_SIGNATURE),
          Map.entry(
              SPARSE_CATEGORICAL_CROSSENTROPY.getDeclaringClass(),
              SPARSE_CATEGORICAL_CROSSENTROPY_SIGNATURE),
          Map.entry(BINARY_CROSSENTROPY.getDeclaringClass(), BINARY_CROSSENTROPY_SIGNATURE),
          Map.entry(LOG.getDeclaringClass(), LOG_SIGNATURE),
          Map.entry(REDUCE_SUM.getDeclaringClass(), REDUCE_SUM_SIGNATURE),
          Map.entry(KERAS_BACKEND_MEAN.getDeclaringClass(), KERAS_BACKEND_MEAN_SIGNATURE),
          Map.entry(KERAS_BACKEND_VAR.getDeclaringClass(), KERAS_BACKEND_VAR_SIGNATURE),
          Map.entry(KERAS_BACKEND_STD.getDeclaringClass(), KERAS_BACKEND_STD_SIGNATURE),
          Map.entry(KERAS_BACKEND_SUM.getDeclaringClass(), KERAS_BACKEND_SUM_SIGNATURE),
          Map.entry(KERAS_BACKEND_MAX.getDeclaringClass(), KERAS_BACKEND_MAX_SIGNATURE),
          Map.entry(KERAS_BACKEND_MIN.getDeclaringClass(), KERAS_BACKEND_MIN_SIGNATURE),
          Map.entry(KERAS_BACKEND_PROD.getDeclaringClass(), KERAS_BACKEND_PROD_SIGNATURE),
          Map.entry(KERAS_BACKEND_RESHAPE.getDeclaringClass(), KERAS_BACKEND_RESHAPE_SIGNATURE),
          Map.entry(KERAS_BACKEND_FLATTEN.getDeclaringClass(), KERAS_BACKEND_FLATTEN_SIGNATURE),
          Map.entry(KERAS_BACKEND_SOFTMAX.getDeclaringClass(), KERAS_BACKEND_SOFTMAX_SIGNATURE),
          Map.entry(MATMUL.getDeclaringClass(), MATMUL_SIGNATURE),
          Map.entry(SIGMOID.getDeclaringClass(), SIGMOID_SIGNATURE),
          Map.entry(EXP.getDeclaringClass(), EXP_SIGNATURE),
          Map.entry(RSQRT.getDeclaringClass(), RSQRT_SIGNATURE),
          Map.entry(LOG_SOFTMAX.getDeclaringClass(), LOG_SOFTMAX_SIGNATURE),
          Map.entry(DATASET_CARDINALITY.getDeclaringClass(), DATASET_CARDINALITY_SIGNATURE),
          Map.entry(RANK.getDeclaringClass(), RANK_SIGNATURE),
          Map.entry(SIZE.getDeclaringClass(), SIZE_SIGNATURE),
          Map.entry(IDENTITY.getDeclaringClass(), IDENTITY_SIGNATURE),
          Map.entry(STOP_GRADIENT.getDeclaringClass(), STOP_GRADIENT_SIGNATURE),
          Map.entry(GRADIENT.getDeclaringClass(), GRADIENT_SIGNATURE),
          Map.entry(GRADIENTS.getDeclaringClass(), GRADIENTS_SIGNATURE),
          Map.entry(SOFTMAX.getDeclaringClass(), SOFTMAX_SIGNATURE),
          Map.entry(CONV2D_CALL.getDeclaringClass(), CONV2D_CALL_SIGNATURE),
          Map.entry(CONV1D_CALL.getDeclaringClass(), CONV1D_CALL_SIGNATURE),
          Map.entry(DENSE_CALL.getDeclaringClass(), DENSE_CALL_SIGNATURE),
          Map.entry(
              GLOBAL_AVERAGE_POOLING_1D_CALL.getDeclaringClass(),
              GLOBAL_AVERAGE_POOLING_1D_CALL_SIGNATURE),
          Map.entry(EMBEDDING_LAYER_CALL.getDeclaringClass(), EMBEDDING_LAYER_CALL_SIGNATURE),
          Map.entry(EMBEDDING_WEIGHT.getDeclaringClass(), EMBEDDING_WEIGHT_SIGNATURE),
          Map.entry(ADD_WEIGHT.getDeclaringClass(), ADD_WEIGHT_SIGNATURE),
          Map.entry(MODEL_ADD_WEIGHT.getDeclaringClass(), MODEL_ADD_WEIGHT_SIGNATURE),
          Map.entry(FLATTEN.getDeclaringClass(), FLATTEN_SIGNATURE),
          Map.entry(MAX_POOL.getDeclaringClass(), MAX_POOL_SIGNATURE),
          Map.entry(ADAM_OPTIMIZER.getDeclaringClass(), ADAM_OPTIMIZER_SIGNATURE),
          Map.entry(
              GRADIENT_DESCENT_OPTIMIZER.getDeclaringClass(),
              GRADIENT_DESCENT_OPTIMIZER_SIGNATURE));

  /**
   * Represents the TensorFlow float32 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#float32">TensorFlow
   *     float32 DType</a>.
   */
  public static final FieldReference FLOAT_32 =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(FLOAT32.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * Represents the TensorFlow float64 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#float64">TensorFlow
   *     float64 DType</a>.
   */
  public static final FieldReference FLOAT_64 =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(FLOAT64.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * Represents the TensorFlow int32 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#int32">TensorFlow
   *     int32 DType</a>.
   */
  public static final FieldReference INT_32 =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(INT32.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * Represents the TensorFlow int64 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#int64">TensorFlow
   *     int64 DType</a>.
   */
  public static final FieldReference INT_64 =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(INT64.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * Represents the TensorFlow uint8 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#uint8">TensorFlow
   *     uint8 DType</a>.
   */
  public static final FieldReference UINT_8 =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(UINT8.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * Represents the TensorFlow string data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#string">TensorFlow
   *     string DType</a>.
   */
  public static final FieldReference STRING =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.STRING.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  /**
   * Represents the TensorFlow complex64 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#complex64">TensorFlow
   *     complex64 DType</a>.
   */
  public static final FieldReference COMPLEX_64 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(COMPLEX64.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  /**
   * Represents the TensorFlow complex128 data type.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#complex128">TensorFlow
   *     complex128 DType</a>.
   */
  public static final FieldReference COMPLEX_128 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(COMPLEX128.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  /**
   * Represents the TensorFlow bool data type.
   *
   * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/dtypes#bool">
   *     TensorFlow bool DType</a>.
   */
  public static final FieldReference BOOL_FIELD =
      FieldReference.findOrCreate(
          PythonTypes.Root, findOrCreateAsciiAtom(BOOL.name().toLowerCase(Locale.ROOT)), D_TYPE);

  /**
   * The {@code bool_} dtype token: numpy's modern spelling ({@code np.bool_}). Lives in this map
   * because the dtype-argument resolver iterates these entries against both the TensorFlow and
   * numpy owner objects; no TensorFlow field carries the name, so it can only match on the numpy
   * side.
   */
  public static final FieldReference BOOL_ALIAS_FIELD =
      FieldReference.findOrCreate(PythonTypes.Root, findOrCreateAsciiAtom("bool_"), D_TYPE);

  /**
   * The {@code str_} string scalar type's field: numpy's modern string spelling ({@code np.str_}).
   * The removed-alias spellings ({@code np.str}, {@code np.unicode}) share its allocation in {@code
   * numpy.xml}, so this one entry resolves them all by identity (wala/ML#865).
   */
  public static final FieldReference STR_ALIAS_FIELD =
      FieldReference.findOrCreate(PythonTypes.Root, findOrCreateAsciiAtom("str_"), D_TYPE);

  /**
   * A {@code Root}-declared, {@code D_TYPE}-typed field of the given name: the shape every
   * dtype-token module field takes. Factored out because the wala/ML#865 alias spellings each need
   * one, keyed by their own name so the dtype-argument resolver matches every token in its own
   * field deterministically (wala/ML#753) rather than by a cross-field identity match.
   *
   * @param name The field's name.
   * @return The field reference.
   */
  private static FieldReference dtypeField(String name) {
    return FieldReference.findOrCreate(PythonTypes.Root, findOrCreateAsciiAtom(name), D_TYPE);
  }

  /** A mapping from a field reference to its associated {@link DType}, if any. */
  public static final Map<FieldReference, DType> FIELD_REFERENCE_TO_DTYPE =
      Map.ofEntries(
          Map.entry(FLOAT_32, FLOAT32),
          Map.entry(FLOAT_64, FLOAT64),
          Map.entry(INT_32, INT32),
          Map.entry(INT_64, INT64),
          Map.entry(UINT_8, UINT8),
          Map.entry(BOOL_FIELD, BOOL),
          Map.entry(BOOL_ALIAS_FIELD, BOOL),
          Map.entry(COMPLEX_64, COMPLEX64),
          Map.entry(COMPLEX_128, COMPLEX128),
          Map.entry(STRING, DType.STRING),
          Map.entry(STR_ALIAS_FIELD, DType.STRING),
          // wala/ML#865 alias spellings, each in its own name-keyed field.
          Map.entry(dtypeField("float"), FLOAT64),
          Map.entry(dtypeField("float_"), FLOAT64),
          Map.entry(dtypeField("double"), FLOAT64),
          Map.entry(dtypeField("single"), FLOAT32),
          Map.entry(dtypeField("int"), INT64),
          Map.entry(dtypeField("long"), INT64),
          Map.entry(dtypeField("int_"), INT64),
          Map.entry(dtypeField("longlong"), INT64),
          Map.entry(dtypeField("intp"), INT64),
          Map.entry(dtypeField("intc"), INT32),
          Map.entry(dtypeField("str"), DType.STRING),
          Map.entry(dtypeField("unicode"), DType.STRING),
          Map.entry(dtypeField("unicode_"), DType.STRING));

  private TensorFlowTypes() {}
}
