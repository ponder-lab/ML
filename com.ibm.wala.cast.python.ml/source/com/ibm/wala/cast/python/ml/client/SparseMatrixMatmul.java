package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * {@code SparseMatrix.matmul(other, num_or_size_splits=None)} of the {@code tf_sparse} library (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): the dense product of a sparse
 * matrix and a rank-2 dense tensor, of {@code other}'s dtype and of shape {@code (rows, columns)},
 * where the rows are the matrix's and the columns are {@code other}'s. The matrix's shape is not
 * modeled, so its rows read as a fixed size the analysis does not compute.
 */
public class SparseMatrixMatmul extends TensorGenerator {

  /** The position of {@code other} after the receiver. */
  private static final int OTHER_POSITION = 0;

  /** The name of the dense operand. */
  private static final String OTHER_NAME = "other";

  public SparseMatrixMatmul(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the tensor the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  public SparseMatrixMatmul(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected SparseMatrixMatmul clone() throws CloneNotSupportedException {
    return (SparseMatrixMatmul) super.clone();
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> other =
        this.getArgumentPointsToSet(builder, OTHER_POSITION, OTHER_NAME);
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, other);
    if (shapes == null || shapes.isEmpty()) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    // The product of a rank-2 operand; an operand of another rank fails at run time.
    for (List<Dimension<?>> shape : shapes)
      if (shape != null && shape.size() == 2)
        ret.add(List.of(UnresolvedDim.INSTANCE, shape.get(1)));
    return ret.isEmpty() ? null : ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> other =
        this.getArgumentPointsToSet(builder, OTHER_POSITION, OTHER_NAME);
    Set<DType> dtypes = this.getDTypesOfValue(builder, other);
    return dtypes == null || dtypes.isEmpty() ? EnumSet.of(UNKNOWN) : dtypes;
  }

  /** The shape comes from {@code other}, which {@link #getDefaultShapes} reads. */
  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  /** The dtype comes from {@code other}, which {@link #getDefaultDTypes} reads. */
  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
