package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_CATEGORICAL_CROSSENTROPY;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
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
 * and {@code y_pred}'s dtype, which Keras casts {@code y_true} to. Unlike a loss instance's call
 * ({@link SparseCategoricalCrossentropyCall}), the function applies no reduction over the batch. A
 * call whose {@code y_pred} the substrate cannot type declares a {@link TypeFeedKind#TRANSFORM}
 * feed carrying the same rule, so a prediction typed only by the dataflow, such as a model's
 * output, still types its loss.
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

  /**
   * The position of {@code axis} in {@code sparse_categorical_crossentropy}, which takes no {@code
   * label_smoothing}.
   */
  private static final int SPARSE_AXIS_POSITION = 3;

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
    Set<List<Dimension<?>>> predictions = this.predictionShapes(builder);
    if (predictions == null || predictions.isEmpty()) return predictions;
    Set<Integer> axes = this.axes(builder);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> prediction : predictions) {
      Set<List<Dimension<?>>> losses = lossShapes(prediction, axes);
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
   * The {@code y_pred} argument's shapes: its points-to union first, then the per-context caller
   * walk, as {@link SparseCategoricalCrossentropyCall} reads it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The prediction shapes, {@code null} when unknown.
   */
  private Set<List<Dimension<?>>> predictionShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, Y_PRED_POSITION, Y_PRED_NAME);
    if (pts != null && !pts.isEmpty()) {
      Set<List<Dimension<?>>> fromValue = this.getShapesOfValue(builder, pts);
      if (fromValue != null && !fromValue.isEmpty()) return fromValue;
    }
    ShapeResult viaCallers =
        this.getArgumentShapeResultViaCallers(builder, Y_PRED_POSITION, Y_PRED_NAME);
    if (!viaCallers.members().isEmpty()) return viaCallers.members();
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
    int position = this.isSparse() ? SPARSE_AXIS_POSITION : AXIS_POSITION;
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
   * Whether this generator models {@code sparse_categorical_crossentropy}, whose {@code axis}
   * follows {@code from_logits} directly.
   *
   * @return {@code true} iff the loss function is the sparse one.
   */
  private boolean isSparse() {
    CGNode node = this.getNode();
    return node != null
        && node.getMethod()
            .getDeclaringClass()
            .getReference()
            .equals(SPARSE_CATEGORICAL_CROSSENTROPY.getDeclaringClass());
  }

  /**
   * The loss shapes for one prediction shape: the prediction without each possible reduced axis.
   *
   * @param prediction The prediction's dimensions.
   * @param axes The possible axes, {@link #ANY_AXIS} standing for each of the prediction's axes.
   * @return The loss shapes, or {@code null} for a rank-0 prediction, which has no axis to reduce,
   *     and for an axis out of the prediction's range.
   */
  private static Set<List<Dimension<?>>> lossShapes(
      List<Dimension<?>> prediction, Set<Integer> axes) {
    int rank = prediction.size();
    if (rank == 0) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (int axis : axes) {
      if (axis == ANY_AXIS) {
        for (int i = 0; i < rank; i++) ret.add(without(prediction, i));
        continue;
      }
      int normalized = axis < 0 ? axis + rank : axis;
      if (normalized < 0 || normalized >= rank) return null;
      ret.add(without(prediction, normalized));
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
    Set<Integer> axes = this.axes(builder);
    return new TypeFeed(
        TypeFeedKind.TRANSFORM, List.of(prediction), input -> lossShapes(input, axes));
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
