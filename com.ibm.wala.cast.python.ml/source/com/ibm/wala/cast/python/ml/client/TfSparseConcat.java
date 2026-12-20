package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * {@code tf_sparse.concat(items, axis)} (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): the sparse {@code float32}
 * matrix of its items joined along an axis. Its extents are sums over the items the analysis does
 * not compute, so it reads as a matrix of unresolved extents.
 */
public class TfSparseConcat extends TfSparseMatrix {

  protected TfSparseConcat(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the matrix the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseConcat(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseConcat clone() throws CloneNotSupportedException {
    return (TfSparseConcat) super.clone();
  }

  /** It has no shape parameter. */
  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }
}
