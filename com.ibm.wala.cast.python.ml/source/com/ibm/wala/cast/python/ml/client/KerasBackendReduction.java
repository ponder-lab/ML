package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * A generator for the Keras backend's reductions, such as {@code tf.keras.backend.sum}, {@code
 * max}, {@code min} and {@code prod}. Each is its {@code tf.reduce_*} counterpart with the input
 * named {@code x} rather than {@code input_tensor}, so its shape follows {@code axis} and {@code
 * keepdims} and its dtype is the input's (<a
 * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/sum">tf.keras.backend.sum</a>
 */
public class KerasBackendReduction extends Reduction {

  /** The name of the input parameter. */
  private static final String INPUT_PARAMETER_NAME = "x";

  protected KerasBackendReduction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendReduction(CGNode node) {
    super(node);
  }

  @Override
  protected String getInputTensorParameterName() {
    return INPUT_PARAMETER_NAME;
  }
}
