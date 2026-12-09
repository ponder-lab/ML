package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.Truth;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.types.TypeReference;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Answers whether an object is a tensor, for the pointer analysis's reading of a {@code
 * tf.is_tensor(x)} guard (<a href="https://github.com/wala/ML/issues/1415">wala/ML#1415</a>).
 *
 * <p>An object is a tensor when the op that allocates it is one whose result always is: a summary
 * may allocate a tensor type for a value that is no tensor at run time (an LSTM's state list, a
 * {@code py_function}'s list of results, a parsing spec), so the type alone does not decide it. An
 * object is no tensor when it is a constant, a Python scalar, a list, tuple, dict or set, a NumPy
 * array, or a static shape. Any other object decides nothing.
 */
final class IsTensorOracle {

  /** The summary of {@code tf.is_tensor}, whose calls are tensor tests. */
  static final String IS_TENSOR_FUNCTION = "Ltensorflow/functions/is_tensor";

  /**
   * The summaries whose allocations are always tensors at run time: the dense ops {@link
   * IsInstanceOracle} reads as dense ({@link IsInstanceOracle#DENSE_OPS}), the ops that make a
   * {@code SparseTensor} or a {@code tf_sparse} {@code SparseMatrix}, which is a {@code
   * CompositeTensor} ({@link IsInstanceOracle#INSTANCE_OPS}), the {@code Variable} constructor, and
   * a Keras {@code Input}.
   */
  private static final Set<String> TENSOR_OPS =
      Stream.of(
              IsInstanceOracle.DENSE_OPS.stream(),
              IsInstanceOracle.INSTANCE_OPS.stream(),
              Stream.of(
                  "Ltensorflow/functions/Variable",
                  "Ltensorflow/functions/Input",
                  "Ltensorflow/keras/layers/Input"))
          .flatMap(s -> s)
          .collect(Collectors.toUnmodifiableSet());

  /**
   * The types an allocation of an op on {@link #TENSOR_OPS} has when it is the op's result: a
   * summary may allocate other objects beside its result, such as the function object {@code
   * tf.Variable}'s body makes for {@code convert_to_tensor}.
   */
  private static final Set<TypeReference> TENSOR_TYPES =
      Set.of(
          TensorFlowTypes.TENSOR_TYPE,
          TensorFlowTypes.SPARSE_TENSOR_TYPE,
          TfSparseTypes.SPARSE_MATRIX_TYPE,
          TensorFlowTypes.VARIABLES_VARIABLE);

  /** The types no object of which is a tensor. */
  private static final Set<TypeReference> NON_TENSOR_TYPES =
      Set.of(
          NumpyTypes.NDARRAY_TYPE,
          TensorFlowTypes.STATIC_TENSOR_SHAPE,
          PythonTypes.list,
          PythonTypes.tuple,
          PythonTypes.dict,
          PythonTypes.set);

  private IsTensorOracle() {}

  /**
   * Whether a function object is {@code tf.is_tensor}.
   *
   * @param callee The function object.
   * @return {@code true} iff it is.
   */
  static boolean isTensorPredicate(InstanceKey callee) {
    return IS_TENSOR_FUNCTION.equals(callee.concreteType().getReference().getName().toString());
  }

  /**
   * Whether an object is a tensor.
   *
   * @param object The object.
   * @return {@link Truth#TRUE} for an allocation of a type on {@link #TENSOR_TYPES} by an op on
   *     {@link #TENSOR_OPS}, {@link Truth#FALSE} for a constant, a Python scalar, or an object of a
   *     type on {@link #NON_TENSOR_TYPES}, and {@link Truth#BOTH} otherwise.
   */
  static Truth isTensor(InstanceKey object) {
    if (object instanceof ConstantKey || isPythonScalarKey(object)) return Truth.FALSE;
    // What `Layer.__call__` converts its input to is a tensor (wala/ML#1428): a conversion is only
    // ever made of an array or a Python scalar.
    if (object instanceof CallInputKey input && input.isLeaf()) return Truth.TRUE;
    TypeReference type = allocatedType(object);
    if (type == null) return Truth.BOTH;
    if (NON_TENSOR_TYPES.contains(type)) return Truth.FALSE;
    if (TENSOR_TYPES.contains(type)
        && object instanceof AllocationSiteInNode site
        && TENSOR_OPS.contains(site.getNode().getMethod().getDeclaringClass().getName().toString()))
      return Truth.TRUE;
    return Truth.BOTH;
  }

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
