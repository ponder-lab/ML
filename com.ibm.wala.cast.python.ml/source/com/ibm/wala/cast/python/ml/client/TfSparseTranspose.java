package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.types.TypeReference;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * {@code SparseMatrix.transpose()}: the sparse matrix of its receiver's values with its axes
 * swapped (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
 */
public class TfSparseTranspose extends TfSparseMatrixMethod {

  protected TfSparseTranspose(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the value the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseTranspose(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseTranspose clone() throws CloneNotSupportedException {
    return (TfSparseTranspose) super.clone();
  }

  @Override
  protected TypeReference getMethodType() {
    return TfSparseTypes.TRANSPOSE;
  }

  @Override
  protected List<Dimension<?>> getResultShape(List<Dimension<?>> receiver) {
    List<Dimension<?>> ret = new ArrayList<>(receiver);
    Collections.reverse(ret);
    return ret;
  }

  @Override
  protected Layout producedLayout() {
    return Layout.SPARSE_MATRIX;
  }
}
