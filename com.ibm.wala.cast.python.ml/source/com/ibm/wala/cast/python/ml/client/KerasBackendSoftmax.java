package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * A generator for {@code tf.keras.backend.softmax}. It is {@link Softmax} with the input named
 * {@code x} rather than {@code logits} (<a
 * href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/softmax">tf.keras.backend.softmax</a>
 */
public class KerasBackendSoftmax extends Softmax {

  /** The name of the input parameter. */
  private static final String INPUT_PARAMETER_NAME = "x";

  protected KerasBackendSoftmax(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendSoftmax(CGNode node) {
    super(node);
  }

  @Override
  protected String getInputParameterName() {
    return INPUT_PARAMETER_NAME;
  }
}
