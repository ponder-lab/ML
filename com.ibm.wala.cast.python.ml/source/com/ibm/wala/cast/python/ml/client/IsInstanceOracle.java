package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.SetReader;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.Truth;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.Collection;
import java.util.Map;
import java.util.Set;

/**
 * Answers whether an object is an instance of a class an {@code isinstance} test names, for the
 * pointer analysis's guard reading (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). Two classes are decided: {@code
 * tf.sparse.SparseTensor} and {@code tf_sparse.SparseMatrix}. A summary may allocate a sparse value
 * as a dense {@code Tensor} (<a href="https://github.com/wala/ML/issues/1353">wala/ML#1353</a>),
 * and an op such as {@code tf.cast} returns a sparse value for a sparse input, so a {@code Tensor}
 * is read as an instance of neither only when the op that allocates it never returns a sparse
 * value, or, for {@code tf.cast}, when its input is an instance of neither. Likewise, an object of
 * a decided type is read as an instance only when the op that allocates it makes one ({@link
 * #INSTANCE_OPS}).
 */
final class IsInstanceOracle {

  /** Each class object's type, mapped to the type of its instances. */
  private static final Map<String, TypeReference> INSTANCE_TYPE_OF_CLASS =
      Map.of(
          "Ltensorflow/functions/SparseTensor",
          TensorFlowTypes.SPARSE_TENSOR_TYPE,
          "Ltf_sparse/SparseMatrix",
          TfSparseTypes.SPARSE_MATRIX_TYPE,
          // `np.ndarray`, whose class object the summary allocates as its constructor
          // (wala/ML#1443).
          "Lnumpy/ndarray_constructor",
          NumpyTypes.NDARRAY_TYPE);

  /**
   * The class objects of Python's built-in containers, by the names they carry, mapped to the types
   * of the containers a program makes.
   */
  private static final Map<String, TypeReference> BUILTIN_CONTAINER_CLASSES =
      Map.of(
          "Lwala/builtin/list", PythonTypes.list,
          "Lwala/builtin/tuple", PythonTypes.tuple,
          "Lwala/builtin/dict", PythonTypes.dict);

  /**
   * The summaries whose result is never a built-in container, each mapped to the type it allocates
   * for its result. A summary may allocate a tensor for a value that is a list at run time ({@code
   * tf.py_function}'s results), so only these decide a container test, and only for an allocation
   * of that type:
   *
   * <ul>
   *   <li><a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/cast">{@code
   *       tf.cast}</a> returns a {@code Tensor}, a {@code SparseTensor} or {@code IndexedSlices};
   *   <li><a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/boolean_mask">{@code
   *       tf.boolean_mask}</a> returns a {@code Tensor};
   *   <li><a href="https://numpy.org/doc/stable/reference/generated/numpy.zeros.html">{@code
   *       np.zeros}</a>, <a
   *       href="https://numpy.org/doc/stable/reference/generated/numpy.ones.html">{@code
   *       np.ones}</a>, <a
   *       href="https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html">{@code
   *       np.concatenate}</a>, <a
   *       href="https://numpy.org/doc/stable/reference/generated/numpy.array.html">{@code
   *       np.array}</a>, <a
   *       href="https://numpy.org/doc/stable/reference/generated/numpy.arange.html">{@code
   *       np.arange}</a> and <a
   *       href="https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html">{@code
   *       ndarray.astype}</a> return an {@code ndarray}, an object array for ragged input.
   * </ul>
   */
  private static final Map<String, TypeReference> NEVER_CONTAINER_OPS =
      Map.of(
          "Ltensorflow/functions/cast", TensorFlowTypes.TENSOR_TYPE,
          "Ltensorflow/functions/boolean_mask", TensorFlowTypes.TENSOR_TYPE,
          "Lnumpy/zeros", NumpyTypes.NDARRAY_TYPE,
          "Lnumpy/ones", NumpyTypes.NDARRAY_TYPE,
          "Lnumpy/concatenate", NumpyTypes.NDARRAY_TYPE,
          "Lnumpy/array", NumpyTypes.NDARRAY_TYPE,
          "Lnumpy/arange", NumpyTypes.NDARRAY_TYPE,
          "Lnumpy/ndarray/astype", NumpyTypes.NDARRAY_TYPE);

  /**
   * The ops of {@link #NEVER_CONTAINER_OPS} that are also methods of a NumPy scalar, whose result
   * is then a scalar, no {@code ndarray} (wala/ML#1443): their result is never a container, but is
   * an array only when the receiver is one, which the op does not tell.
   */
  private static final Set<String> SCALAR_METHOD_OPS = Set.of("Lnumpy/ndarray/astype");

  /**
   * Whether an op always returns an {@code ndarray}, so that an array it allocates is an instance
   * of {@code np.ndarray} (wala/ML#1443, wala/ML#1445). The NumPy summaries allocate a scalar, and
   * a scalar's {@code astype}, as an array too, so an array of any other op may be a scalar.
   *
   * @param opName The name of the summary class that allocated the array.
   * @return {@code true} iff the op always returns an {@code ndarray}.
   */
  static boolean isAlwaysArrayOp(String opName) {
    return NumpyTypes.NDARRAY_TYPE.equals(NEVER_CONTAINER_OPS.get(opName))
        && !SCALAR_METHOD_OPS.contains(opName);
  }

  /**
   * The summaries whose object of a decided instance type is an instance of it. Another summary may
   * allocate that type for a value that becomes one only later: {@code tf.io.VarLenFeature}
   * allocates a {@code SparseTensor} for a specification, which {@code tf.io.parse_single_example}
   * returns unchanged as the parsed value (<a
   * href="https://github.com/wala/ML/issues/1422">wala/ML#1422</a>), so its object is read as
   * either.
   */
  static final Set<String> INSTANCE_OPS =
      Set.of(
          "Ltensorflow/functions/SparseTensor",
          "Ltensorflow/functions/sparse_eye",
          "Ltensorflow/functions/sparse_reorder",
          "Ltf_sparse/SparseMatrix",
          "Ltf_sparse/eye",
          "Ltf_sparse/diags",
          "Ltf_sparse/concat");

  /**
   * The summaries whose {@code Tensor} is never sparse: each returns a dense tensor, or fails on a
   * sparse input.
   */
  static final Set<String> DENSE_OPS =
      Set.of(
          "Ltensorflow/functions/gather",
          "Ltensorflow/functions/concat",
          "Ltensorflow/functions/fill",
          "Ltensorflow/functions/constant",
          "Ltensorflow/functions/zeros",
          "Ltensorflow/functions/ones",
          "Ltensorflow/functions/range");

  /** The summary of {@code tf.cast}, whose result is a {@code SparseTensor} iff its input is. */
  private static final String CAST_OP = "Ltensorflow/functions/cast";

  /** The value of {@code tf.cast}'s input in its summary: the parameter after the receiver. */
  private static final int CAST_INPUT = 2;

  /** How many casts deep an answer reads. */
  private static final int MAX_DEPTH = 4;

  /**
   * The types whose objects are instances of no class this decides but their own: the decided
   * instance types, and types no object of which is either.
   */
  private static final Set<TypeReference> KNOWN_TYPES =
      Set.of(
          TensorFlowTypes.SPARSE_TENSOR_TYPE,
          TfSparseTypes.SPARSE_MATRIX_TYPE,
          TensorFlowTypes.VARIABLES_VARIABLE,
          TensorFlowTypes.NDARRAY_TYPE,
          NumpyTypes.NDARRAY_TYPE,
          PythonTypes.list,
          PythonTypes.tuple,
          PythonTypes.dict);

  private IsInstanceOracle() {}

  /**
   * Whether a class object is {@code np.ndarray}'s.
   *
   * @param classObject The class object.
   * @return {@code true} iff its instances are NumPy arrays.
   */
  static boolean isArrayClass(InstanceKey classObject) {
    return NumpyTypes.NDARRAY_TYPE.equals(
        INSTANCE_TYPE_OF_CLASS.get(classObject.concreteType().getReference().getName().toString()));
  }

  /**
   * Whether a dense tensor is an instance of a class (<a
   * href="https://github.com/wala/ML/issues/1526">wala/ML#1526</a>): of no class this decides, as
   * none is a dense tensor's.
   *
   * @param classObject The class object.
   * @return {@link Truth#FALSE} for a class this decides, {@link Truth#BOTH} otherwise.
   */
  static Truth isInstanceOfDenseTensor(InstanceKey classObject) {
    String className = classObject.concreteType().getReference().getName().toString();
    return BUILTIN_CONTAINER_CLASSES.containsKey(className)
            || INSTANCE_TYPE_OF_CLASS.containsKey(className)
        ? Truth.FALSE
        : Truth.BOTH;
  }

  /**
   * Whether an object is an instance of a class.
   *
   * @param object The object.
   * @param classObject The class object.
   * @param reader Reads another value's set.
   * @return The answer, {@link Truth#BOTH} for a class this does not decide.
   */
  static Truth isInstance(InstanceKey object, InstanceKey classObject, SetReader reader) {
    String className = classObject.concreteType().getReference().getName().toString();
    TypeReference container = BUILTIN_CONTAINER_CLASSES.get(className);
    if (container != null) return isContainer(object, container);
    TypeReference instanceType = INSTANCE_TYPE_OF_CLASS.get(className);
    if (instanceType == null) return Truth.BOTH;
    boolean[] pending = {false};
    Truth answer = isA(object, instanceType, reader, HashSetFactory.make(), 0, pending);
    // An object whose every input is a cast already on the walk is made from nothing else.
    return answer == Truth.NEITHER && !pending[0] ? Truth.FALSE : answer;
  }

  /**
   * Whether an object is of an instance type.
   *
   * @param object The object.
   * @param instanceType The instance type.
   * @param reader Reads a cast's input.
   * @param casts The casts on the walk.
   * @param depth How many casts deep the walk is.
   * @param pending Set when a cast's input holds nothing yet.
   * @return The answer: {@link Truth#NEITHER} for a cast on the walk, which adds nothing to what
   *     its other inputs say, and for a cast whose input holds nothing yet.
   */
  private static Truth isA(
      InstanceKey object,
      TypeReference instanceType,
      SetReader reader,
      Set<CGNode> casts,
      int depth,
      boolean[] pending) {
    if (object instanceof ConstantKey || isPythonScalarKey(object)) return Truth.FALSE;
    TypeReference type = allocatedType(object);
    if (type == null) return Truth.BOTH;
    // What `Layer.__call__` converts its input to is a tensor of the conversion's type, which no
    // operation allocates (wala/ML#1428). A conversion is only ever made of an array or a Python
    // scalar, so it is a dense tensor; a sparse source passes as itself and is no conversion.
    if (object instanceof CallInputKey input && input.isLeaf())
      return type.equals(instanceType) ? Truth.TRUE : Truth.FALSE;
    String opName =
        object instanceof AllocationSiteInNode site
            ? site.getNode().getMethod().getDeclaringClass().getName().toString()
            : null;
    // An op that makes an instance of its type, or one of the NumPy ops that always return an array
    // (wala/ML#1443): a NumPy scalar constructor's rank-0 array is no `ndarray` at run time, so an
    // array allocation of another op stays undecided. `astype` is a scalar's method too, and a
    // scalar's `astype` is a scalar, so its result stays undecided as well.
    if (type.equals(instanceType))
      return opName != null
              && (INSTANCE_OPS.contains(opName)
                  || (instanceType.equals(NumpyTypes.NDARRAY_TYPE) && isAlwaysArrayOp(opName)))
          ? Truth.TRUE
          : Truth.BOTH;
    if (KNOWN_TYPES.contains(type)) return Truth.FALSE;
    if (!type.equals(TensorFlowTypes.TENSOR_TYPE) || opName == null) return Truth.BOTH;
    CGNode op = ((AllocationSiteInNode) object).getNode();
    if (DENSE_OPS.contains(opName)) return Truth.FALSE;
    if (!CAST_OP.equals(opName)) return Truth.BOTH;

    // A cast converts its input to a tensor, which a `SparseMatrix` refuses, so a cast never makes
    // one, whatever its input (wala/ML#1418).
    if (instanceType.equals(TfSparseTypes.SPARSE_MATRIX_TYPE)) return Truth.FALSE;

    if (depth >= MAX_DEPTH) return Truth.BOTH;
    if (!casts.add(op)) return Truth.NEITHER;
    Collection<InstanceKey> inputs = reader.read(op, CAST_INPUT);
    if (inputs == null) return Truth.BOTH;
    if (inputs.isEmpty()) {
      pending[0] = true;
      return Truth.NEITHER;
    }
    Truth truth = Truth.NEITHER;
    for (InstanceKey input : inputs) {
      Truth answer = isA(input, instanceType, reader, casts, depth + 1, pending);
      // A cast keeps a SparseTensor sparse; what it makes of another instance is not read.
      if (answer == Truth.TRUE && !instanceType.equals(TensorFlowTypes.SPARSE_TENSOR_TYPE))
        answer = Truth.BOTH;
      truth = truth.or(answer);
      if (truth == Truth.BOTH) break;
    }
    return truth;
  }

  /**
   * Whether an object is an instance of a built-in container class: no constant, Python scalar or
   * tensor is, nor the result of an op on {@link #NEVER_CONTAINER_OPS}; a container the program
   * makes is an instance of its own class alone. A container a summary makes is read as either, as
   * a summary may stand for an API by a container of another type.
   *
   * @param object The object.
   * @param container The type of the class's instances a program makes.
   * @return The answer.
   */
  private static Truth isContainer(InstanceKey object, TypeReference container) {
    if (object instanceof ConstantKey || isPythonScalarKey(object)) return Truth.FALSE;
    if (IsTensorOracle.isTensor(object) == Truth.TRUE) return Truth.FALSE;
    if (!(object instanceof AllocationSiteInNode site)) return Truth.BOTH;
    TypeReference type = site.concreteType().getReference();
    String op = site.getNode().getMethod().getDeclaringClass().getName().toString();
    if (type.equals(NEVER_CONTAINER_OPS.get(op))) return Truth.FALSE;
    if (op.startsWith(PROGRAM_CLASS_PREFIX) && BUILTIN_CONTAINER_CLASSES.containsValue(type))
      return Truth.of(type.equals(container));
    return Truth.BOTH;
  }

  /** The prefix of the name of a class the program's own code defines. */
  private static final String PROGRAM_CLASS_PREFIX = "Lscript ";

  /**
   * The type an instance key allocates.
   *
   * @param key The key.
   * @return The type, or {@code null} for a key that names none.
   */
  private static TypeReference allocatedType(InstanceKey key) {
    if (key instanceof ConcreteTypeKey concrete) return concrete.type().getReference();
    if (key instanceof AllocationSiteInNode site) return site.concreteType().getReference();
    return null;
  }
}
