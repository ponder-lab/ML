package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * {@code tf_sparse.SparseMatrix(index, value=None, shape=None, merge=False, is_diag=False)} (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): a sparse {@code float32} matrix
 * of the given {@code shape}. The constructor casts its values to {@code float32} whatever their
 * dtype, so the dtype is never read from {@code value}. A matrix is rank 2; one whose {@code shape}
 * is omitted takes its extents from its index, which are sizes the analysis does not compute.
 *
 * @see <a href="https://github.com/CrawlScript/tf_sparse">tf_sparse</a>
 */
public class TfSparseMatrix extends TensorTypeAllocator {

  /** The position of {@code shape} after the receiver. */
  private static final int SHAPE_POSITION = 2;

  /** The name of the shape parameter. */
  private static final String SHAPE_NAME = "shape";

  /** The extents of a rank-2 matrix whose sizes the analysis does not compute. */
  protected static final List<Dimension<?>> UNRESOLVED_MATRIX =
      List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE);

  protected TfSparseMatrix(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the matrix the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseMatrix(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseMatrix clone() throws CloneNotSupportedException {
    return (TfSparseMatrix) super.clone();
  }

  /**
   * Reads an explicit {@code None} shape as an omitted one, which is what the constructor does with
   * it.
   */
  @Override
  protected Set<List<Dimension<?>>> getShapes(PropagationCallGraphBuilder builder) {
    if (this.getShapeParameterPosition() != UNDEFINED_PARAMETER_POSITION) {
      OrdinalSet<InstanceKey> shape =
          this.getArgumentPointsToSet(
              builder, this.getShapeParameterPosition(), this.getShapeParameterName());
      if (shape != null && !shape.isEmpty() && allNullConstants(shape))
        return this.getDefaultShapes(builder);
    }
    Set<List<Dimension<?>>> shapes = super.getShapes(builder);
    // A shape that does not resolve is still that of a matrix.
    return shapes == null ? this.getDefaultShapes(builder) : shapes;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return Set.of(UNRESOLVED_MATRIX);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(FLOAT32);
  }

  @Override
  protected Layout producedLayout() {
    return Layout.SPARSE_MATRIX;
  }

  @Override
  protected int getShapeParameterPosition() {
    return SHAPE_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return SHAPE_NAME;
  }

  /** The values are cast to {@code float32}, so no argument gives the dtype. */
  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
