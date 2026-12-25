package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * A generator for {@code tf.keras.backend.reshape}, and through {@link KerasBackendFlatten} for
 * {@code flatten}. It is {@link Reshape} with the input named {@code x} rather than {@code tensor}
 * (<a href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/reshape">tf.keras.backend.reshape</a>
 */
public class KerasBackendReshape extends Reshape {

  /** The name of the input parameter. */
  private static final String INPUT_PARAMETER_NAME = "x";

  protected KerasBackendReshape(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendReshape(CGNode node) {
    super(node);
  }

  @Override
  protected String getValueParameterName() {
    return INPUT_PARAMETER_NAME;
  }
}
