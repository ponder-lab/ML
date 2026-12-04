package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.util.TensorShapeUtil;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Generator for the Keras loss functions {@code tf.keras.losses.categorical_crossentropy}, {@code
 * sparse_categorical_crossentropy} and {@code binary_crossentropy} (<a
 * href="https://github.com/wala/ML/issues/1373">wala/ML#1373</a>). Each reduces the prediction
 * along {@code axis}, the last by default, so the loss has {@code y_pred}'s shape without that axis
 * and {@code y_pred}'s dtype, which Keras casts {@code y_true} to. The binary loss also broadcasts
 * the labels against the prediction first ({@link BinaryKerasLossFunction}), and the sparse one
 * takes its {@code axis} at another position ({@link SparseKerasLossFunction}). Unlike a loss
 * instance's call ({@link SparseCategoricalCrossentropyCall}), the function applies no reduction
 * over the batch. A call whose {@code y_pred} the substrate cannot type declares a {@link
 * TypeFeedKind#TRANSFORM} feed carrying the same rule, so a prediction typed only by the dataflow,
 * such as a model's output, still types its loss.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/categorical_crossentropy">tf.keras.losses.categorical_crossentropy</a>
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/sparse_categorical_crossentropy">tf.keras.losses.sparse_categorical_crossentropy</a>
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/binary_crossentropy">tf.keras.losses.binary_crossentropy</a>
 */
public class KerasLossFunction extends TensorGenerator {

  /** The position of {@code y_pred}, after the callable and {@code y_true}. */
  private static final int Y_PRED_POSITION = 1;

  /** The keyword name of {@code y_pred}. */
  private static final String Y_PRED_NAME = "y_pred";

  /**
   * The position of {@code axis} in {@code categorical_crossentropy} and {@code
   * binary_crossentropy}, after {@code from_logits} and {@code label_smoothing}.
   */
  private static final int AXIS_POSITION = 4;

  /** The keyword name of {@code axis}. */
  private static final String AXIS_NAME = "axis";

  /**
   * The axis an {@code axis} argument stands for when it is supplied but not read as a constant:
   * any of the prediction's axes. No real axis is this far out of range.
   */
  private static final int ANY_AXIS = Integer.MIN_VALUE;

  protected KerasLossFunction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the loss function's synthetic {@code do} method.
   */
  protected KerasLossFunction(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> predictions =
        this.argumentShapes(builder, Y_PRED_POSITION, Y_PRED_NAME);
    if (predictions == null || predictions.isEmpty()) return predictions;
    Set<List<Dimension<?>>> labels = this.labelShapes(builder);
    Set<Integer> axes = this.axes(builder);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> prediction : predictions) {
      Set<List<Dimension<?>>> losses = lossShapes(prediction, labels, axes);
      if (losses == null) return null;
      ret.addAll(losses);
    }
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, Y_PRED_POSITION, Y_PRED_NAME);
    Set<DType> dtypes =
        preferResolvedDTypes(
            pts == null || pts.isEmpty() ? null : this.getDTypesOfValue(builder, pts),
            () -> this.getArgumentDTypesViaCallers(builder, Y_PRED_POSITION, Y_PRED_NAME));
    return dtypes == null || dtypes.isEmpty() ? EnumSet.of(DType.UNKNOWN) : dtypes;
  }

  /**
   * An argument's shapes: its points-to union first, then the per-context caller walk, as {@link
   * SparseCategoricalCrossentropyCall} reads {@code y_pred}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param position The argument's position, after the callable.
   * @param name The argument's keyword name.
   * @return The argument's shapes, {@code null} when unknown.
   */
  protected Set<List<Dimension<?>>> argumentShapes(
      PropagationCallGraphBuilder builder, int position, String name) {
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, position, name);
    if (pts != null && !pts.isEmpty()) {
      Set<List<Dimension<?>>> fromValue = this.getShapesOfValue(builder, pts);
      if (fromValue != null && !fromValue.isEmpty()) return fromValue;
    }
    ShapeResult viaCallers = this.getArgumentShapeResultViaCallers(builder, position, name);
    if (!viaCallers.members().isEmpty()) return viaCallers.members();
    return null;
  }

  /**
   * The shapes of the labels the loss broadcasts the prediction against before reducing it, or
   * {@code null} when the labels do not widen the loss. The categorical losses require labels of
   * the prediction's shape, and the sparse one flattens its labels, so neither widens it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The label shapes, or {@code null}.
   */
  protected Set<List<Dimension<?>>> labelShapes(PropagationCallGraphBuilder builder) {
    return null;
  }

  /**
   * Resolves the {@code axis} argument. An omitted argument and a supplied one whose value the
   * analysis cannot read leave the same empty points-to set behind (wala/ML#896), so only an
   * argument no call site supplies is the default, the last axis. A supplied axis that is not read
   * as an integer constant may be any of the prediction's axes, so it reads as {@link #ANY_AXIS}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The possible axes.
   */
  private Set<Integer> axes(PropagationCallGraphBuilder builder) {
    int position = this.getAxisPosition();
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, position, AXIS_NAME);
    if (pts == null || pts.isEmpty())
      return Boolean.FALSE.equals(
              this.isArgumentSyntacticallySupplied(builder, position, AXIS_NAME))
          ? Set.of(-1)
          : Set.of(ANY_AXIS);
    Set<Integer> ret = HashSetFactory.make();
    for (InstanceKey ik : pts)
      ret.add(
          ik instanceof ConstantKey<?> constant && constant.getValue() instanceof Number number
              ? number.intValue()
              : ANY_AXIS);
    return ret;
  }

  /**
   * The position of the loss function's {@code axis} argument, after the callable. It is fixed by
   * the generator's class, so it does not depend on which node anchors the generator.
   *
   * @return The position.
   */
  protected int getAxisPosition() {
    return AXIS_POSITION;
  }

  /**
   * The loss shapes for one prediction shape: the prediction, broadcast against each label shape it
   * is compatible with when the labels widen the loss, without each possible reduced axis. Labels
   * compatible with no prediction leave the prediction as is, since that call raises.
   *
   * @param prediction The prediction's dimensions.
   * @param labels The label shapes the prediction is broadcast against, or {@code null}.
   * @param axes The possible axes, {@link #ANY_AXIS} standing for each axis.
   * @return The loss shapes, or {@code null} for a rank-0 operand, which has no axis to reduce, and
   *     for an axis out of its range.
   */
  private static Set<List<Dimension<?>>> lossShapes(
      List<Dimension<?>> prediction, Set<List<Dimension<?>>> labels, Set<Integer> axes) {
    Set<List<Dimension<?>>> operands = HashSetFactory.make();
    if (labels != null)
      for (List<Dimension<?>> label : labels)
        if (TensorShapeUtil.areBroadcastable(label, prediction))
          operands.add(TensorShapeUtil.getBroadcastedShapes(label, prediction));
    if (operands.isEmpty()) operands.add(prediction);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> operand : operands) {
      Set<List<Dimension<?>>> losses = reducedShapes(operand, axes);
      if (losses == null) return null;
      ret.addAll(losses);
    }
    return ret;
  }

  /**
   * A shape without each possible reduced axis.
   *
   * @param operand The reduced operand's dimensions.
   * @param axes The possible axes, {@link #ANY_AXIS} standing for each axis.
   * @return The shapes, or {@code null} for a rank-0 operand and for an axis out of its range.
   */
  private static Set<List<Dimension<?>>> reducedShapes(
      List<Dimension<?>> operand, Set<Integer> axes) {
    int rank = operand.size();
    if (rank == 0) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (int axis : axes) {
      if (axis == ANY_AXIS) {
        for (int i = 0; i < rank; i++) ret.add(without(operand, i));
        continue;
      }
      int normalized = axis < 0 ? axis + rank : axis;
      if (normalized < 0 || normalized >= rank) return null;
      ret.add(without(operand, normalized));
    }
    return ret;
  }

  /**
   * A shape without one of its axes.
   *
   * @param shape The shape.
   * @param axis The axis to remove, in range.
   * @return The shape without it.
   */
  private static List<Dimension<?>> without(List<Dimension<?>> shape, int axis) {
    List<Dimension<?>> ret = new ArrayList<>(shape);
    ret.remove(axis);
    return ret;
  }

  /**
   * Declares a {@link TypeFeedKind#TRANSFORM} feed over {@code y_pred} carrying the loss-shape
   * rule, so a prediction typed only by the dataflow types its loss the way a substrate-typed one
   * does.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The rule-carrying feed over {@code y_pred}'s key, or {@code null} when the argument
   *     cannot be located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    CGNode node = this.getNode();
    if (node == null || node.getIR() == null) return null;
    int predVn = this.getArgumentValueNumber(builder, Y_PRED_POSITION, Y_PRED_NAME, true);
    if (predVn <= 0 || predVn == Integer.MAX_VALUE) return null;
    PointerKey prediction =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, predVn);
    Set<List<Dimension<?>>> labels = this.labelShapes(builder);
    Set<Integer> axes = this.axes(builder);
    return new TypeFeed(
        TypeFeedKind.TRANSFORM, List.of(prediction), input -> lossShapes(input, labels, axes));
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
