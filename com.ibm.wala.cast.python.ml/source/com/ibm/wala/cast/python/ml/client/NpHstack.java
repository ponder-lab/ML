package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.List;
import java.util.Set;

/**
 * Generator for {@code np.hstack(tup)} (wala/ML#1008): the arrays joined along their second axis,
 * or along their first when they are of rank 1, after each scalar is raised to rank 1, a scalar to
 * shape {@code (1,)}. The dtype is NumPy's promotion over the arrays, as for {@link NpConcatenate}.
 *
 * @see <a
 *     href="https://numpy.org/doc/stable/reference/generated/numpy.hstack.html">numpy.hstack</a>
 */
public class NpHstack extends NpConcatenate {

  protected NpHstack(PointsToSetVariable source) {
    super(source);
  }

  protected NpHstack(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected NpHstack clone() throws CloneNotSupportedException {
    return (NpHstack) super.clone();
  }

  @Override
  protected String getValuesParameterName() {
    return "tup";
  }

  /**
   * Always {@code 1}, the axis arrays of rank 2 or more are joined along; {@link
   * #concatenationAxis} takes the first for arrays of rank 1. {@code np.hstack} has no {@code axis}
   * parameter.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code 1}.
   */
  @Override
  protected Integer resolveConstantAxis(PropagationCallGraphBuilder builder) {
    return 1;
  }

  /**
   * The first axis for arrays of rank 1, else the second: {@code np.hstack} joins 1-D arrays end to
   * end.
   *
   * @param axis The resolved axis, {@code 1}.
   * @param rank The rank of the elements, after a scalar is raised to rank 1.
   * @return {@code 0} for rank 1, else {@code axis}.
   */
  @Override
  protected int concatenationAxis(int axis, int rank) {
    return rank == 1 ? 0 : axis;
  }

  /**
   * Never: the axis depends on the elements' rank, and a scalar is raised to rank 1 before it is
   * joined, so the elements need not agree with the result as they are on the axes the feed would
   * fill.
   *
   * @return {@code false}.
   */
  @Override
  protected boolean joinsElementsAsTheyAre() {
    return false;
  }

  @Override
  protected Set<List<Dimension<?>>> promoteElementShapes(Set<List<Dimension<?>>> shapes) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : shapes)
      ret.add(shape.isEmpty() ? List.of(new NumericDim(1)) : shape);
    return ret;
  }
}
