package com.ibm.wala.cast.python.ml.types;

import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import java.util.Locale;
import java.util.Map;

/**
 * Types found in the NumPy library.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class NumpyTypes extends PythonTypes {

  /** Defined data types used in NumPy. */
  public enum DType {
    FLOAT32(true, true, 32),
    FLOAT64(true, true, 64),
    INT32(true, false, 32),
    INT64(true, false, 64),
    UINT8(true, false, 8),
    STRING(false, false, 0),
    UNKNOWN(false, false, 0);

    private final boolean numeric;
    private final boolean floatingPoint;
    private final int precision;

    DType(boolean numeric, boolean floatingPoint, int precision) {
      this.numeric = numeric;
      this.floatingPoint = floatingPoint;
      this.precision = precision;
    }

    public boolean canConvertTo(DType other) {
      if (other == null) return false;
      if (!this.numeric || !other.numeric) return this == other;
      if (this.floatingPoint && !other.floatingPoint) return false;
      return this.precision <= other.precision;
    }
  }

  public static final String NUMPY = "numpy";

  public static final TypeReference NUMPY_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lnumpy"));

  public static final TypeReference NDARRAY_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lnumpy/ndarray"));

  /**
   * The shape an ndarray's {@code shape} attribute reads, a tuple whose elements are Python {@code
   * int}s (<a href="https://github.com/wala/ML/issues/1159">wala/ML#1159</a>), as {@link
   * TensorFlowTypes#STATIC_TENSOR_SHAPE} is a tensor's.
   */
  public static final TypeReference STATIC_ARRAY_SHAPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lnumpy/StaticArrayShape"));

  static {
    // The array shape is for points-to clients only, as a tensor's static shape is (wala/ML#1104):
    // the generators read an array's shape structurally, through `Util.excludeClientOnlyKeys`.
    Util.registerClientOnlyType(STATIC_ARRAY_SHAPE);
  }

  public static final TypeReference D_TYPE =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lnumpy/dtype"));

  /** https://numpy.org/doc/stable/reference/generated/numpy.array.html */
  public static final MethodReference ARRAY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/array")),
          AstMethodReference.fnSelector);

  private static final String ARRAY_SIGNATURE = "numpy.array()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.copy.html */
  public static final MethodReference COPY =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/copy")),
          AstMethodReference.fnSelector);

  private static final String COPY_SIGNATURE = "numpy.copy()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html. */
  public static final MethodReference CONCATENATE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/concatenate")),
          AstMethodReference.fnSelector);

  private static final String CONCATENATE_SIGNATURE = "np.concatenate()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.vstack.html (wala/ML#1159). */
  public static final MethodReference VSTACK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/vstack")),
          AstMethodReference.fnSelector);

  private static final String VSTACK_SIGNATURE = "np.vstack()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.hstack.html (wala/ML#1008). */
  public static final MethodReference HSTACK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/hstack")),
          AstMethodReference.fnSelector);

  private static final String HSTACK_SIGNATURE = "np.hstack()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.outer.html (wala/ML#1008). */
  public static final MethodReference OUTER =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/outer")),
          AstMethodReference.fnSelector);

  private static final String OUTER_SIGNATURE = "np.outer()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.append.html (wala/ML#1008). */
  public static final MethodReference APPEND =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/append")),
          AstMethodReference.fnSelector);

  private static final String APPEND_SIGNATURE = "np.append()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.stack.html (wala/ML#1008). */
  public static final MethodReference STACK =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/stack")),
          AstMethodReference.fnSelector);

  private static final String STACK_SIGNATURE = "np.stack()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.mean.html (wala/ML#1008). */
  public static final MethodReference MEAN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/mean")),
          AstMethodReference.fnSelector);

  private static final String MEAN_SIGNATURE = "np.mean()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.std.html (wala/ML#1008). */
  public static final MethodReference STD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/std")),
          AstMethodReference.fnSelector);

  private static final String STD_SIGNATURE = "np.std()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.repeat.html (wala/ML#1008). */
  public static final MethodReference REPEAT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/repeat")),
          AstMethodReference.fnSelector);

  private static final String REPEAT_SIGNATURE = "np.repeat()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.diag.html (wala/ML#1008). */
  public static final MethodReference DIAG =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/diag")),
          AstMethodReference.fnSelector);

  private static final String DIAG_SIGNATURE = "np.diag()";

  /**
   * https://numpy.org/doc/stable/reference/random/generated/numpy.random.choice.html
   * (wala/ML#1008).
   */
  public static final MethodReference RANDOM_CHOICE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/choice")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_CHOICE_SIGNATURE = "numpy.random.choice()";

  /**
   * https://numpy.org/doc/stable/reference/random/generated/numpy.random.multivariate_normal.html
   * (wala/ML#1008).
   */
  public static final MethodReference RANDOM_MULTIVARIATE_NORMAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Lnumpy/random/multivariate_normal")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_MULTIVARIATE_NORMAL_SIGNATURE =
      "numpy.random.multivariate_normal()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.zeros.html */
  public static final MethodReference ZEROS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/zeros")),
          AstMethodReference.fnSelector);

  private static final String ZEROS_SIGNATURE = "numpy.zeros()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.full.html */
  public static final MethodReference FULL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/full")),
          AstMethodReference.fnSelector);

  private static final String FULL_SIGNATURE = "numpy.full()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.full_like.html */
  public static final MethodReference FULL_LIKE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/full_like")),
          AstMethodReference.fnSelector);

  private static final String FULL_LIKE_SIGNATURE = "numpy.full_like()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.ones.html */
  public static final MethodReference ONES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ones")),
          AstMethodReference.fnSelector);

  private static final String ONES_SIGNATURE = "numpy.ones()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html */
  public static final MethodReference NDARRAY_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray_constructor")),
          AstMethodReference.fnSelector);

  private static final String NDARRAY_CONSTRUCTOR_SIGNATURE = "numpy.ndarray()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.eye.html */
  public static final MethodReference EYE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/eye")),
          AstMethodReference.fnSelector);

  private static final String EYE_SIGNATURE = "numpy.eye()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.unique.html */
  public static final MethodReference UNIQUE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/unique")),
          AstMethodReference.fnSelector);

  private static final String UNIQUE_SIGNATURE = "numpy.unique()";

  /** Slot 0 of {@link #UNIQUE}: the unique values, dtype preserved from the input. wala/ML#799. */
  public static final MethodReference UNIQUE_VALUES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/unique_values")),
          AstMethodReference.fnSelector);

  private static final String UNIQUE_VALUES_SIGNATURE = "numpy.unique() values";

  /** Slots 1-3 of {@link #UNIQUE}: index, inverse, and counts, always int64. wala/ML#799. */
  public static final MethodReference UNIQUE_INDICES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/unique_indices")),
          AstMethodReference.fnSelector);

  private static final String UNIQUE_INDICES_SIGNATURE = "numpy.unique() indices";

  /** https://numpy.org/doc/stable/reference/generated/numpy.where.html (wala/ML#1550). */
  public static final MethodReference WHERE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/where")),
          AstMethodReference.fnSelector);

  private static final String WHERE_SIGNATURE = "numpy.where()";

  /**
   * A slot of {@link #WHERE}'s condition-only form: indices along one axis, int64 (wala/ML#1550).
   */
  public static final MethodReference WHERE_INDICES =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/where_indices")),
          AstMethodReference.fnSelector);

  private static final String WHERE_INDICES_SIGNATURE = "numpy.where() indices";

  /** https://numpy.org/doc/stable/reference/generated/numpy.arange.html (wala/ML#909). */
  public static final MethodReference ARANGE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/arange")),
          AstMethodReference.fnSelector);

  private static final String ARANGE_SIGNATURE = "numpy.arange()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html (wala/ML#954). */
  public static final MethodReference CUMSUM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/cumsum")),
          AstMethodReference.fnSelector);

  private static final String CUMSUM_SIGNATURE = "numpy.cumsum()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.pad.html (wala/ML#909). */
  public static final MethodReference PAD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/pad")),
          AstMethodReference.fnSelector);

  private static final String PAD_SIGNATURE = "numpy.pad()";

  /**
   * {@code np.random.randint(low, high, size, dtype)}. See {@link #RANDOM_NORMAL} (wala/ML#909).
   */
  public static final MethodReference RANDOM_RANDINT =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/randint")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_RANDINT_SIGNATURE = "numpy.random.randint()";

  /**
   * The float-valued attribute of {@code np.finfo(dtype)}, a rank-0 array of the queried type
   * (wala/ML#907). See https://numpy.org/doc/stable/reference/generated/numpy.finfo.html.
   */
  public static final MethodReference FINFO_VALUE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/finfo_value")),
          AstMethodReference.fnSelector);

  private static final String FINFO_VALUE_SIGNATURE = "numpy.finfo() attribute";

  /** https://numpy.org/doc/stable/reference/generated/numpy.reshape.html */
  public static final MethodReference RESHAPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/reshape")),
          AstMethodReference.fnSelector);

  private static final String RESHAPE_SIGNATURE = "numpy.reshape()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.reshape.html */
  public static final MethodReference RESHAPE_METHOD =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray/reshape")),
          AstMethodReference.fnSelector);

  private static final String RESHAPE_METHOD_SIGNATURE = "numpy.ndarray.reshape()";

  /** Method name used in {@code numpy.xml} for {@link #ASTYPE}. */
  public static final String ASTYPE_METHOD_NAME = "astype";

  /** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html */
  public static final MethodReference ASTYPE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray/astype")),
          AstMethodReference.fnSelector);

  private static final String ASTYPE_SIGNATURE = "numpy.ndarray.astype()";

  /** The `np.transpose` function form (wala/ML#835). */
  public static final MethodReference NP_TRANSPOSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/transpose")),
          AstMethodReference.fnSelector);

  private static final String NP_TRANSPOSE_SIGNATURE = "np.transpose()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html (wala/ML#1308). */
  public static final MethodReference NP_EXPAND_DIMS =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/expand_dims")),
          AstMethodReference.fnSelector);

  private static final String NP_EXPAND_DIMS_SIGNATURE = "np.expand_dims()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.squeeze.html (wala/ML#1308). */
  public static final MethodReference NP_SQUEEZE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/squeeze")),
          AstMethodReference.fnSelector);

  private static final String NP_SQUEEZE_SIGNATURE = "np.squeeze()";

  /** https://numpy.org/doc/stable/reference/generated/numpy.clip.html (wala/ML#1308). */
  public static final MethodReference NP_CLIP =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/clip")),
          AstMethodReference.fnSelector);

  private static final String NP_CLIP_SIGNATURE = "np.clip()";

  /** The `ndarray.transpose` method form (wala/ML#835). */
  public static final MethodReference NDARRAY_TRANSPOSE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray/transpose")),
          AstMethodReference.fnSelector);

  private static final String NDARRAY_TRANSPOSE_SIGNATURE = "numpy.ndarray.transpose()";

  /** Method name used in {@code numpy.xml} for {@link #TOLIST}. */
  public static final String TOLIST_METHOD_NAME = "tolist";

  /** https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html */
  public static final MethodReference TOLIST =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray/tolist")),
          AstMethodReference.fnSelector);

  /**
   * The methods the NumPy summaries attach to every array they allocate, by attribute name, as each
   * allocator's {@code <putfield>} block does (wala/ML#1009). An array the call-graph builder
   * allocates itself, a slice's or an arithmetic result's, receives the same ones; a test checks
   * this table against every allocator of {@link #NDARRAY_TYPE} in the summaries. Per-instance
   * attachment goes away with wala/ML#551.
   */
  public static final Map<String, TypeReference> NDARRAY_ATTRIBUTES =
      Map.of(
          ASTYPE_METHOD_NAME,
          ASTYPE.getDeclaringClass(),
          TOLIST_METHOD_NAME,
          TOLIST.getDeclaringClass(),
          "reshape",
          RESHAPE_METHOD.getDeclaringClass(),
          "transpose",
          NDARRAY_TRANSPOSE.getDeclaringClass());

  private static final String TOLIST_SIGNATURE = "numpy.ndarray.tolist()";

  /**
   * The allocation-only marker class for {@link #TOLIST} results: a distinct class rather than
   * {@code Lnumpy/ndarray} so producer delegation dispatches {@code TolistOperation} without
   * conflating the value with a real ndarray. wala/ML#796.
   */
  public static final TypeReference TOLIST_RESULT =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/ndarray/tolist_result"));

  /**
   * The {@code np.float32} scalar type. Calling it coerces its argument to a rank-0 array of that
   * dtype; the same object doubles as the {@code dtype=} token of the same name. See <a
   * href="https://github.com/wala/ML/issues/827">wala/ML#827</a>.
   */
  public static final MethodReference FLOAT32_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/float32")),
          AstMethodReference.fnSelector);

  private static final String FLOAT32_CONSTRUCTOR_SIGNATURE = "numpy.float32()";

  /** The {@code np.float64} scalar type. See {@link #FLOAT32_CONSTRUCTOR}. */
  public static final MethodReference FLOAT64_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/float64")),
          AstMethodReference.fnSelector);

  private static final String FLOAT64_CONSTRUCTOR_SIGNATURE = "numpy.float64()";

  /** The {@code np.int32} scalar type. See {@link #FLOAT32_CONSTRUCTOR}. */
  public static final MethodReference INT32_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/int32")),
          AstMethodReference.fnSelector);

  private static final String INT32_CONSTRUCTOR_SIGNATURE = "numpy.int32()";

  /** The {@code np.int64} scalar type. See {@link #FLOAT32_CONSTRUCTOR}. */
  public static final MethodReference INT64_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/int64")),
          AstMethodReference.fnSelector);

  private static final String INT64_CONSTRUCTOR_SIGNATURE = "numpy.int64()";

  /** The {@code np.uint8} scalar type. See {@link #FLOAT32_CONSTRUCTOR}. */
  public static final MethodReference UINT8_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/uint8")),
          AstMethodReference.fnSelector);

  private static final String UINT8_CONSTRUCTOR_SIGNATURE = "numpy.uint8()";

  /**
   * The {@code np.bool_} scalar type. Its {@code np.bool} sibling is not a scalar type &mdash; it
   * was an alias of the Python builtin, removed in NumPy 1.24 &mdash; so only this name is
   * callable. See {@link #FLOAT32_CONSTRUCTOR}.
   */
  public static final MethodReference BOOL_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/bool_")),
          AstMethodReference.fnSelector);

  private static final String BOOL_CONSTRUCTOR_SIGNATURE = "numpy.bool_()";

  /** The {@code np.str_} scalar type (wala/ML#865). See {@link #FLOAT32_CONSTRUCTOR}. */
  public static final MethodReference STR_CONSTRUCTOR =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/str_")),
          AstMethodReference.fnSelector);

  /**
   * A mapping from a scalar type's allocated class to the dtype that type names. Backs the
   * class-keyed arms of dtype-token recognition, which the identity-keyed match in {@code
   * TensorGenerator.getDTypesFromDTypeArgument} would otherwise leave to the unmodeled-dtype
   * fallback, and drives the called-role {@code NpScalarType} dispatch. See <a
   * href="https://github.com/wala/ML/issues/827">wala/ML#827</a>. The alias spellings in {@code
   * numpy.xml} (e.g. {@code np.float}, {@code np.long}, {@code np.str}) share their canonical
   * type's allocation, so they need no entries here (wala/ML#865).
   */
  public static final Map<TypeReference, TensorFlowTypes.DType> SCALAR_TYPE_TO_DTYPE =
      Map.ofEntries(
          Map.entry(FLOAT32_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.FLOAT32),
          Map.entry(FLOAT64_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.FLOAT64),
          Map.entry(INT32_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.INT32),
          Map.entry(INT64_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.INT64),
          Map.entry(UINT8_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.UINT8),
          Map.entry(BOOL_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.BOOL),
          Map.entry(STR_CONSTRUCTOR.getDeclaringClass(), TensorFlowTypes.DType.STRING));

  /**
   * {@code np.random.randn(d0, d1, ...)}: standard-normal draws whose shape is given variadically.
   * See <a href="https://github.com/wala/ML/issues/827">wala/ML#827</a>.
   */
  public static final MethodReference RANDOM_RANDN =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/randn")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_RANDN_SIGNATURE = "numpy.random.randn()";

  /** {@code np.random.rand(d0, d1, ...)}: uniform draws over [0, 1). See {@link #RANDOM_RANDN}. */
  public static final MethodReference RANDOM_RAND =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/rand")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_RAND_SIGNATURE = "numpy.random.rand()";

  /** {@code np.random.normal(loc, scale, size)}. See {@link #RANDOM_RANDN}. */
  public static final MethodReference RANDOM_NORMAL =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/normal")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_NORMAL_SIGNATURE = "numpy.random.normal()";

  /** {@code np.random.uniform(low, high, size)}. See {@link #RANDOM_RANDN}. */
  public static final MethodReference RANDOM_UNIFORM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/uniform")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_UNIFORM_SIGNATURE = "numpy.random.uniform()";

  /**
   * {@code np.random.random(size)}: uniform draws over [0, 1) whose only parameter is {@code size}
   * (<a href="https://github.com/wala/ML/issues/1561">wala/ML#1561</a>). See {@link #RANDOM_RANDN}.
   */
  public static final MethodReference RANDOM_RANDOM =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/random")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_RANDOM_SIGNATURE = "numpy.random.random()";

  /** {@code np.random.random_sample(size)}, the older name of {@link #RANDOM_RANDOM}. */
  public static final MethodReference RANDOM_RANDOM_SAMPLE =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/random_sample")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_RANDOM_SAMPLE_SIGNATURE = "numpy.random.random_sample()";

  /** {@code np.random.permutation(x)} and the {@code RandomState} method of the same name. */
  public static final MethodReference RANDOM_PERMUTATION =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Lnumpy/random/permutation")),
          AstMethodReference.fnSelector);

  private static final String RANDOM_PERMUTATION_SIGNATURE = "numpy.random.permutation()";

  /** A mapping from a {@link TypeReference} to its associated NumPy signature. */
  public static final Map<TypeReference, String> TYPE_REFERENCE_TO_SIGNATURE =
      Map.ofEntries(
          Map.entry(FLOAT32_CONSTRUCTOR.getDeclaringClass(), FLOAT32_CONSTRUCTOR_SIGNATURE),
          Map.entry(FLOAT64_CONSTRUCTOR.getDeclaringClass(), FLOAT64_CONSTRUCTOR_SIGNATURE),
          Map.entry(INT32_CONSTRUCTOR.getDeclaringClass(), INT32_CONSTRUCTOR_SIGNATURE),
          Map.entry(INT64_CONSTRUCTOR.getDeclaringClass(), INT64_CONSTRUCTOR_SIGNATURE),
          Map.entry(UINT8_CONSTRUCTOR.getDeclaringClass(), UINT8_CONSTRUCTOR_SIGNATURE),
          Map.entry(BOOL_CONSTRUCTOR.getDeclaringClass(), BOOL_CONSTRUCTOR_SIGNATURE),
          Map.entry(RANDOM_RANDN.getDeclaringClass(), RANDOM_RANDN_SIGNATURE),
          Map.entry(RANDOM_RAND.getDeclaringClass(), RANDOM_RAND_SIGNATURE),
          Map.entry(RANDOM_NORMAL.getDeclaringClass(), RANDOM_NORMAL_SIGNATURE),
          Map.entry(RANDOM_UNIFORM.getDeclaringClass(), RANDOM_UNIFORM_SIGNATURE),
          Map.entry(RANDOM_RANDOM.getDeclaringClass(), RANDOM_RANDOM_SIGNATURE),
          Map.entry(RANDOM_RANDOM_SAMPLE.getDeclaringClass(), RANDOM_RANDOM_SAMPLE_SIGNATURE),
          Map.entry(RANDOM_PERMUTATION.getDeclaringClass(), RANDOM_PERMUTATION_SIGNATURE),
          Map.entry(ARRAY.getDeclaringClass(), ARRAY_SIGNATURE),
          Map.entry(COPY.getDeclaringClass(), COPY_SIGNATURE),
          Map.entry(ZEROS.getDeclaringClass(), ZEROS_SIGNATURE),
          Map.entry(FULL.getDeclaringClass(), FULL_SIGNATURE),
          Map.entry(FULL_LIKE.getDeclaringClass(), FULL_LIKE_SIGNATURE),
          Map.entry(CONCATENATE.getDeclaringClass(), CONCATENATE_SIGNATURE),
          Map.entry(VSTACK.getDeclaringClass(), VSTACK_SIGNATURE),
          Map.entry(HSTACK.getDeclaringClass(), HSTACK_SIGNATURE),
          Map.entry(ONES.getDeclaringClass(), ONES_SIGNATURE),
          Map.entry(NDARRAY_CONSTRUCTOR.getDeclaringClass(), NDARRAY_CONSTRUCTOR_SIGNATURE),
          Map.entry(EYE.getDeclaringClass(), EYE_SIGNATURE),
          Map.entry(UNIQUE.getDeclaringClass(), UNIQUE_SIGNATURE),
          Map.entry(UNIQUE_VALUES.getDeclaringClass(), UNIQUE_VALUES_SIGNATURE),
          Map.entry(UNIQUE_INDICES.getDeclaringClass(), UNIQUE_INDICES_SIGNATURE),
          Map.entry(WHERE.getDeclaringClass(), WHERE_SIGNATURE),
          Map.entry(WHERE_INDICES.getDeclaringClass(), WHERE_INDICES_SIGNATURE),
          Map.entry(RESHAPE.getDeclaringClass(), RESHAPE_SIGNATURE),
          Map.entry(ARANGE.getDeclaringClass(), ARANGE_SIGNATURE),
          Map.entry(CUMSUM.getDeclaringClass(), CUMSUM_SIGNATURE),
          Map.entry(PAD.getDeclaringClass(), PAD_SIGNATURE),
          Map.entry(RANDOM_RANDINT.getDeclaringClass(), RANDOM_RANDINT_SIGNATURE),
          Map.entry(FINFO_VALUE.getDeclaringClass(), FINFO_VALUE_SIGNATURE),
          Map.entry(RESHAPE_METHOD.getDeclaringClass(), RESHAPE_METHOD_SIGNATURE),
          Map.entry(ASTYPE.getDeclaringClass(), ASTYPE_SIGNATURE),
          Map.entry(NP_TRANSPOSE.getDeclaringClass(), NP_TRANSPOSE_SIGNATURE),
          Map.entry(NP_EXPAND_DIMS.getDeclaringClass(), NP_EXPAND_DIMS_SIGNATURE),
          Map.entry(NP_SQUEEZE.getDeclaringClass(), NP_SQUEEZE_SIGNATURE),
          Map.entry(NP_CLIP.getDeclaringClass(), NP_CLIP_SIGNATURE),
          Map.entry(NDARRAY_TRANSPOSE.getDeclaringClass(), NDARRAY_TRANSPOSE_SIGNATURE),
          Map.entry(OUTER.getDeclaringClass(), OUTER_SIGNATURE),
          Map.entry(APPEND.getDeclaringClass(), APPEND_SIGNATURE),
          Map.entry(STACK.getDeclaringClass(), STACK_SIGNATURE),
          Map.entry(MEAN.getDeclaringClass(), MEAN_SIGNATURE),
          Map.entry(STD.getDeclaringClass(), STD_SIGNATURE),
          Map.entry(REPEAT.getDeclaringClass(), REPEAT_SIGNATURE),
          Map.entry(DIAG.getDeclaringClass(), DIAG_SIGNATURE),
          Map.entry(RANDOM_CHOICE.getDeclaringClass(), RANDOM_CHOICE_SIGNATURE),
          Map.entry(
              RANDOM_MULTIVARIATE_NORMAL.getDeclaringClass(), RANDOM_MULTIVARIATE_NORMAL_SIGNATURE),
          Map.entry(TOLIST.getDeclaringClass(), TOLIST_SIGNATURE));

  public static final FieldReference FLOAT_32 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.FLOAT32.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  public static final FieldReference FLOAT_64 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.FLOAT64.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  public static final FieldReference INT_32 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.INT32.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  public static final FieldReference INT_64 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.INT64.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  public static final FieldReference UINT_8 =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.UINT8.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  public static final FieldReference STRING =
      FieldReference.findOrCreate(
          PythonTypes.Root,
          findOrCreateAsciiAtom(DType.STRING.name().toLowerCase(Locale.ROOT)),
          D_TYPE);

  /** A mapping from a field reference to its associated {@link DType}, if any. */
  public static final Map<FieldReference, DType> FIELD_REFERENCE_TO_DTYPE =
      Map.ofEntries(
          Map.entry(FLOAT_32, DType.FLOAT32),
          Map.entry(FLOAT_64, DType.FLOAT64),
          Map.entry(INT_32, DType.INT32),
          Map.entry(INT_64, DType.INT64),
          Map.entry(UINT_8, DType.UINT8),
          Map.entry(STRING, DType.STRING));

  private NumpyTypes() {}
}
