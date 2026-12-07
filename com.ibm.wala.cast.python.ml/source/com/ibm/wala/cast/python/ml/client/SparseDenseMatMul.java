package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * A generator for {@code tf.sparse.sparse_dense_matmul} (<a
 * href="https://github.com/wala/ML/issues/1354">wala/ML#1354</a>): the dense product of a sparse
 * matrix {@code sp_a} and a dense matrix {@code b}, after {@code adjoint_a} and {@code adjoint_b},
 * composed as {@link MatMul} composes {@code tf.matmul}'s. The operation has no {@code transpose_a}
 * or {@code transpose_b}.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/sparse/sparse_dense_matmul">tf.sparse.sparse_dense_matmul</a>
 */
public class SparseDenseMatMul extends MatMul {

  protected SparseDenseMatMul(PointsToSetVariable source) {
    super(source);
  }

  protected SparseDenseMatMul(CGNode node) {
    super(node);
  }

  @Override
  protected int getParameterPosition(Parameters parameter) {
    switch (parameter) {
      case A:
        return 0;
      case B:
        return 1;
      case ADJOINT_A:
        return 2;
      case ADJOINT_B:
        return 3;
      default:
        return UNDEFINED_PARAMETER_POSITION;
    }
  }

  @Override
  protected String getParameterName(Parameters parameter) {
    switch (parameter) {
      case A:
        return "sp_a";
      case B:
        return "b";
      case ADJOINT_A:
        return "adjoint_a";
      case ADJOINT_B:
        return "adjoint_b";
      default:
        return null;
    }
  }
}
