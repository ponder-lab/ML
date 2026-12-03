package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Generator for {@code strategy.reduce(reduce_op, value, axis)} on a {@code tf.distribute}
 * strategy: {@code value} reduced across replicas and, unless {@code axis} is {@code None}, along
 * {@code axis} within each replica's value. Its shape is {@code value}'s without {@code axis}, and
 * its dtype is {@code value}'s (<a href="https://github.com/wala/ML/issues/111">wala/ML#111</a>).
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/distribute/Strategy#reduce">
 *     tf.distribute.Strategy.reduce</a>
 */
public class StrategyReduce extends TensorGenerator {

  /**
   * Parameter positions and keyword names for {@code reduce(reduce_op, value, axis)}, after the
   * implicit {@code self} receiver.
   */
  protected enum Parameters {
    /** The reduction, {@code SUM} or {@code MEAN}; neither changes the shape or the dtype. */
    REDUCE_OP,

    /** The value to reduce. */
    VALUE,

    /** The axis to reduce within each replica's value, or {@code None} for none. */
    AXIS;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected StrategyReduce(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected StrategyReduce(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> values = this.valueShapes(builder);
    if (values == null || values.isEmpty()) return values;

    OrdinalSet<InstanceKey> axisPts =
        this.getArgumentPointsToSet(builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName());
    // `axis` has no default, so an empty points-to set is an axis the analysis cannot read, which
    // may be any axis.
    if (axisPts == null || axisPts.isEmpty()) return null;

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (InstanceKey ik : axisPts) {
      if (!(ik instanceof ConstantKey<?> constant)) return null;
      Object axis = constant.getValue();
      if (axis == null) ret.addAll(values);
      else if (axis instanceof Number number)
        for (List<Dimension<?>> value : values) {
          int rank = value.size();
          int normalized = number.intValue() < 0 ? number.intValue() + rank : number.intValue();
          // An axis outside the value's rank raises, so that value contributes nothing.
          if (normalized < 0 || normalized >= rank) continue;
          List<Dimension<?>> reduced = new ArrayList<>(value);
          reduced.remove(normalized);
          ret.add(reduced);
        }
      else return null;
    }
    return ret.isEmpty() ? null : ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(
            builder, Parameters.VALUE.getIndex(), Parameters.VALUE.getName());
    if (pts != null && !pts.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, pts);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }
    Set<DType> viaCallers =
        this.getArgumentDTypesViaCallers(
            builder, Parameters.VALUE.getIndex(), Parameters.VALUE.getName());
    return viaCallers == null || viaCallers.isEmpty() ? EnumSet.of(DType.UNKNOWN) : viaCallers;
  }

  /**
   * The {@code value} argument's shapes: its points-to union first, then the per-context caller
   * walk, as {@link Where} reads its operands.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The value's shapes, or {@code null} when unknown.
   */
  private Set<List<Dimension<?>>> valueShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(
            builder, Parameters.VALUE.getIndex(), Parameters.VALUE.getName());
    if (pts != null && !pts.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, pts);
      if (shapes != null && !shapes.isEmpty()) return shapes;
    }
    return this.getArgumentShapesViaCallers(
        builder, Parameters.VALUE.getIndex(), Parameters.VALUE.getName());
  }

  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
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
