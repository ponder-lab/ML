package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.List;
import java.util.Set;

/**
 * {@code tf_sparse.diags(diagonals)} (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): the sparse {@code float32}
 * square matrix whose diagonal is the vector {@code diagonals}, so each side is the vector's
 * length.
 */
public class TfSparseDiags extends TfSparseMatrix {

  /** The position of {@code diagonals} after the receiver. */
  private static final int DIAGONALS_POSITION = 0;

  /** The name of the diagonal parameter. */
  private static final String DIAGONALS_NAME = "diagonals";

  protected TfSparseDiags(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the matrix the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseDiags(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected TfSparseDiags clone() throws CloneNotSupportedException {
    return (TfSparseDiags) super.clone();
  }

  /**
   * Each side is the length of {@code diagonals}; a diagonal whose shape does not resolve, or that
   * is not a vector, leaves the sides unresolved.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> diagonals =
        this.getArgumentPointsToSet(builder, DIAGONALS_POSITION, DIAGONALS_NAME);
    Set<List<Dimension<?>>> shapes =
        diagonals == null || diagonals.isEmpty() ? null : this.getShapesOfValue(builder, diagonals);
    if (shapes == null || shapes.isEmpty()) return super.getDefaultShapes(builder);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : shapes)
      ret.add(
          shape != null && shape.size() == 1
              ? List.of(shape.get(0), shape.get(0))
              : UNRESOLVED_MATRIX);
    return ret;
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
