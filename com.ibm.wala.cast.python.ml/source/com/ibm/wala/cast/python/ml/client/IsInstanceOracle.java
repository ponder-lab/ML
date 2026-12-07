package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.SetReader;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.Truth;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.Collection;
import java.util.Set;

/**
 * Answers whether an object is an instance of a class an {@code isinstance} test names, for the
 * pointer analysis's guard reading (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). Only {@code
 * tf.sparse.SparseTensor} is decided. A summary may allocate a sparse value as a dense {@code
 * Tensor} (<a href="https://github.com/wala/ML/issues/1353">wala/ML#1353</a>), and an op such as
 * {@code tf.cast} returns a sparse value for a sparse input, so a {@code Tensor} is read as dense
 * only when the op that allocates it never returns a sparse value, or, for {@code tf.cast}, when
 * its input is dense.
 */
final class IsInstanceOracle {

  /** The type of {@code tf.sparse.SparseTensor}'s class object. */
  private static final String SPARSE_TENSOR_CLASS_NAME = "Ltensorflow/functions/SparseTensor";

  /**
   * The summaries whose {@code Tensor} is never sparse: each returns a dense tensor, or fails on a
   * sparse input.
   */
  private static final Set<String> DENSE_OPS =
      Set.of(
          "Ltensorflow/functions/gather",
          "Ltensorflow/functions/concat",
          "Ltensorflow/functions/fill",
          "Ltensorflow/functions/constant",
          "Ltensorflow/functions/zeros",
          "Ltensorflow/functions/ones",
          "Ltensorflow/functions/range");

  /** The summary of {@code tf.cast}, whose result is sparse iff its input is. */
  private static final String CAST_OP = "Ltensorflow/functions/cast";

  /** The value of {@code tf.cast}'s input in its summary: the parameter after the receiver. */
  private static final int CAST_INPUT = 2;

  /** How many casts deep an answer reads. */
  private static final int MAX_DEPTH = 4;

  /** The types no object of which is a {@code SparseTensor}. */
  private static final Set<TypeReference> NEVER_SPARSE_TYPES =
      Set.of(
          TensorFlowTypes.VARIABLES_VARIABLE,
          TensorFlowTypes.NDARRAY_TYPE,
          NumpyTypes.NDARRAY_TYPE,
          PythonTypes.list,
          PythonTypes.tuple,
          PythonTypes.dict);

  private IsInstanceOracle() {}

  /**
   * Whether an object is an instance of a class.
   *
   * @param object The object.
   * @param classObject The class object.
   * @param reader Reads another value's set.
   * @return The answer, {@link Truth#BOTH} for a class this does not decide.
   */
  static Truth isInstance(InstanceKey object, InstanceKey classObject, SetReader reader) {
    if (!SPARSE_TENSOR_CLASS_NAME.equals(
        classObject.concreteType().getReference().getName().toString())) return Truth.BOTH;
    boolean[] pending = {false};
    Truth sparse = isSparseTensor(object, reader, HashSetFactory.make(), 0, pending);
    // An object whose every input is a cast already on the walk is made from nothing else.
    return sparse == Truth.NEITHER && !pending[0] ? Truth.FALSE : sparse;
  }

  /**
   * Whether an object is a {@code SparseTensor}.
   *
   * @param object The object.
   * @param reader Reads a cast's input.
   * @param casts The casts on the walk.
   * @param depth How many casts deep the walk is.
   * @param pending Set when a cast's input holds nothing yet.
   * @return The answer: {@link Truth#NEITHER} for a cast on the walk, which adds nothing to what
   *     its other inputs say, and for a cast whose input holds nothing yet.
   */
  private static Truth isSparseTensor(
      InstanceKey object, SetReader reader, Set<CGNode> casts, int depth, boolean[] pending) {
    if (object instanceof ConstantKey || isPythonScalarKey(object)) return Truth.FALSE;
    TypeReference type = allocatedType(object);
    if (type == null) return Truth.BOTH;
    if (type.equals(TensorFlowTypes.SPARSE_TENSOR_TYPE)) return Truth.TRUE;
    if (NEVER_SPARSE_TYPES.contains(type)) return Truth.FALSE;
    if (!type.equals(TensorFlowTypes.TENSOR_TYPE) || !(object instanceof AllocationSiteInNode site))
      return Truth.BOTH;
    CGNode op = site.getNode();
    String opName = op.getMethod().getDeclaringClass().getName().toString();
    if (DENSE_OPS.contains(opName)) return Truth.FALSE;
    if (!CAST_OP.equals(opName) || depth >= MAX_DEPTH) return Truth.BOTH;
    if (!casts.add(op)) return Truth.NEITHER;
    Collection<InstanceKey> inputs = reader.read(op, CAST_INPUT);
    if (inputs == null) return Truth.BOTH;
    if (inputs.isEmpty()) {
      pending[0] = true;
      return Truth.NEITHER;
    }
    Truth truth = Truth.NEITHER;
    for (InstanceKey input : inputs) {
      truth = truth.or(isSparseTensor(input, reader, casts, depth + 1, pending));
      if (truth == Truth.BOTH) break;
    }
    return truth;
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
