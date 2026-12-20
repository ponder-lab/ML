package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.Set;

/**
 * The layout of an operator's result over {@code tf_sparse} {@code SparseMatrix} operands (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). The library's operators return
 * another {@code SparseMatrix} for an elementwise operation or a negation with a matrix operand and
 * for the product of two matrices, so such a result is sparse, while the product of a matrix and a
 * dense tensor is dense.
 */
final class SparseMatrixOperands {

  /** How many of the allocations a value may be are sparse matrices. */
  enum Share {
    /** None of them, or the value may be nothing. */
    NONE,
    /** Some of them, beside allocations of other types. */
    SOME,
    /** All of them. */
    ALL
  }

  private SparseMatrixOperands() {}

  /**
   * How many of the allocations an operand may be are sparse matrices.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the operand.
   * @param vn The operand's value number.
   * @return The share.
   */
  static Share share(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return Share.NONE;
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key));
    if (pts == null || pts.isEmpty()) return Share.NONE;
    boolean matrix = false;
    boolean other = false;
    for (InstanceKey ik : pts)
      if (TfSparseTypes.SPARSE_MATRIX_TYPE.equals(ik.concreteType().getReference())) matrix = true;
      else other = true;
    if (!matrix) return Share.NONE;
    return other ? Share.SOME : Share.ALL;
  }

  /**
   * The types an operator's result has, given whether it is a {@code tf_sparse} matrix.
   *
   * @param types The result's types, as a dense operation computes them, or {@code null} for ⊤.
   * @param sparse Whether the result is a matrix: {@link Share#ALL} when it always is, {@link
   *     Share#SOME} when it may be either, and {@link Share#NONE} when it never is.
   * @return The types with the layout the result has.
   */
  static Set<TensorType> withLayout(Set<TensorType> types, Share sparse) {
    if (types == null || sparse == Share.NONE) return types;
    Set<TensorType> ret = HashSetFactory.make();
    if (sparse == Share.SOME) ret.addAll(types);
    for (TensorType type : types) ret.add(type.asSparseMatrix());
    return ret;
  }
}
