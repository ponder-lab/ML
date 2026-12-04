package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.List;
import java.util.Set;

/**
 * Generator for {@code tf.keras.losses.binary_crossentropy} (<a
 * href="https://github.com/wala/ML/issues/1373">wala/ML#1373</a>): as {@link KerasLossFunction},
 * except that the elementwise loss broadcasts {@code y_true} against {@code y_pred} before the mean
 * over {@code axis}, so labels of a larger rank widen the loss. Labels whose shape does not resolve
 * are taken to broadcast no wider than the prediction.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/binary_crossentropy">tf.keras.losses.binary_crossentropy</a>
 */
public class BinaryKerasLossFunction extends KerasLossFunction {

  /** The position of {@code y_true}, after the callable. */
  private static final int Y_TRUE_POSITION = 0;

  /** The keyword name of {@code y_true}. */
  private static final String Y_TRUE_NAME = "y_true";

  protected BinaryKerasLossFunction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the loss function's synthetic {@code do} method.
   */
  protected BinaryKerasLossFunction(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> labelShapes(PropagationCallGraphBuilder builder) {
    return this.argumentShapes(builder, Y_TRUE_POSITION, Y_TRUE_NAME);
  }
}
