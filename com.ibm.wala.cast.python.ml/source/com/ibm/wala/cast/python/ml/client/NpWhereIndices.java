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

  /**
   * Whether this generator types a program's read of a slot, from a call already known to return
   * indices, rather than the slot the summary makes.
   */
  private final boolean slotRead;

  protected NpWhereIndices(PointsToSetVariable source) {
    this(source, false);
  }

  /**
   * Creates a generator for a program's read of a slot when {@code slotRead} holds, as the factory
   * does for a subscript of a call that supplies neither {@code x} nor {@code y}. The read's own
   * points-to set also holds what a subscript of the summary's array makes, so it is typed from the
   * call rather than from that set.
   *
   * @param source The read's {@link PointsToSetVariable}, or the slot's in the summary.
   * @param slotRead Whether {@code source} is a program's read of a slot.
   */
  protected NpWhereIndices(PointsToSetVariable source, boolean slotRead) {
    super(source);
    this.slotRead = slotRead;
  }

  protected NpWhereIndices(CGNode node) {
    super(node);
    this.slotRead = false;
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

  @Override
  protected NpWhereIndices clone() throws CloneNotSupportedException {
    return (NpWhereIndices) super.clone();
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
    if (this.slotRead) return false;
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
