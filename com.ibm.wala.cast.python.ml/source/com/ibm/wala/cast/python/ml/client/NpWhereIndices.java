package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

/**
 * Generator for a slot of {@code np.where(condition)}'s result: the indices along one axis of the
 * condition where it holds, {@code int64} and rank 1 with a statically unresolvable length, as
 * {@code np.unique}'s index outputs are (<a
 * href="https://github.com/wala/ML/issues/1550">wala/ML#1550</a>). An array indexed by it keeps a
 * leading axis rather than losing one, as an integer index would make it.
 *
 * <p>The slot exists only when the call supplies neither {@code x} nor {@code y}. A call that does
 * returns an array, not a tuple, so a slot of the summary's tuple is then no value the program
 * reads.
 */
public class NpWhereIndices extends NpUniqueIndices {

  protected NpWhereIndices(PointsToSetVariable source) {
    super(source);
  }

  protected NpWhereIndices(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (this.selectsValues(builder)) return Collections.emptySet();
    return super.getDefaultShapes(builder);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.selectsValues(builder)) return Collections.emptySet();
    return super.getDefaultDTypes(builder);
  }

  /**
   * Whether every call to the {@code np.where} that made this slot selects values, so that the slot
   * is no value the program reads. The slot is made in the summary's node by a source-based anchor,
   * and in its own helper node, called from the summary's, by a manual one.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} only when every call that made the slot supplies {@code x} or {@code y}.
   */
  private boolean selectsValues(PropagationCallGraphBuilder builder) {
    CGNode node = this.getNode();

    if (!node.getMethod()
        .getDeclaringClass()
        .getReference()
        .equals(NumpyTypes.WHERE_INDICES.getDeclaringClass()))
      return NpWhere.everyCallSelectsValues(builder, node);
    boolean sawCaller = false;
    for (Iterator<CGNode> it = builder.getCallGraph().getPredNodes(node); it.hasNext(); ) {
      sawCaller = true;

      if (!NpWhere.everyCallSelectsValues(builder, it.next())) return false;
    }
    return sawCaller;
  }
}
