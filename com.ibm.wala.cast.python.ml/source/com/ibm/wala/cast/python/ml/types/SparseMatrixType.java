package com.ibm.wala.cast.python.ml.types;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import java.util.List;

/**
 * A {@link SparseTensorType} for a {@code tf_sparse} {@code SparseMatrix}. It is sparse, as a
 * {@code tf.SparseTensor} is, so {@link #isSparse()} holds, but it is not a tensor: TensorFlow
 * operations that convert their input to a tensor refuse it where they accept a {@code
 * tf.SparseTensor}. {@link #layout()} reports {@link Layout#SPARSE_MATRIX} so the two can be told
 * apart (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
 */
public class SparseMatrixType extends SparseTensorType {

  /**
   * Constructs a {@code tf_sparse} matrix type.
   *
   * @param dtype The matrix's element type. Must not be null.
   * @param dims The matrix's dense dimensions; may be null to indicate unknown rank (⊤ shape).
   */
  public SparseMatrixType(DType dtype, List<Dimension<?>> dims) {
    super(dtype, dims);
  }

  @Override
  public Layout layout() {
    return Layout.SPARSE_MATRIX;
  }
}
