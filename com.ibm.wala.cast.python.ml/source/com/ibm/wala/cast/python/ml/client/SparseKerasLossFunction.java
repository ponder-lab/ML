package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * Generator for {@code tf.keras.losses.sparse_categorical_crossentropy} (<a
 * href="https://github.com/wala/ML/issues/1373">wala/ML#1373</a>): as {@link KerasLossFunction},
 * except that the function takes no {@code label_smoothing}, so its {@code axis} follows {@code
 * from_logits} directly.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/losses/sparse_categorical_crossentropy">tf.keras.losses.sparse_categorical_crossentropy</a>
 */
public class SparseKerasLossFunction extends KerasLossFunction {

  /** The position of {@code axis}, after {@code y_true}, {@code y_pred} and {@code from_logits}. */
  private static final int AXIS_POSITION = 3;

  protected SparseKerasLossFunction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the loss function's synthetic {@code do} method.
   */
  protected SparseKerasLossFunction(CGNode node) {
    super(node);
  }

  @Override
  protected int getAxisPosition() {
    return AXIS_POSITION;
  }
}
