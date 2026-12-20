package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.types.TypeReference;

/**
 * {@code SparseMatrix.to_dense()}: the dense tensor of its receiver's shape (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
 */
public class TfSparseToDense extends TfSparseMatrixMethod {

  protected TfSparseToDense(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the value the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseToDense(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseToDense clone() throws CloneNotSupportedException {
    return (TfSparseToDense) super.clone();
  }

  @Override
  protected TypeReference getMethodType() {
    return TfSparseTypes.TO_DENSE;
  }
}
