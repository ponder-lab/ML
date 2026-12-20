package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * {@code tf_sparse.eye(num_nodes)} (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): the sparse {@code float32}
 * identity matrix with {@code num_nodes} rows and columns. Unlike {@code tf.sparse.eye}, it takes
 * neither a column count nor a dtype.
 */
public class TfSparseEye extends SparseEye {

  /** The name of the side's parameter. */
  private static final String NUM_NODES_NAME = "num_nodes";

  protected TfSparseEye(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the matrix the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseEye(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * <p>A {@code tf_sparse} matrix, unlike the {@code tf.SparseTensor} {@code tf.sparse.eye} makes.
   */
  @Override
  protected Layout producedLayout() {
    return Layout.SPARSE_MATRIX;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseEye clone() throws CloneNotSupportedException {
    return (TfSparseEye) super.clone();
  }

  /** The matrix's values are {@code float32}, as every {@code SparseMatrix}'s are. */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(FLOAT32);
  }

  @Override
  protected String getNumRowsParameterName() {
    return NUM_NODES_NAME;
  }

  /** It has no column count, so the matrix is square. */
  @Override
  protected int getNumColumnsParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getNumColumnsParameterName() {
    return null;
  }

  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
