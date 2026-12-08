package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * Generator for {@code tf.math.cumsum(x, axis=0, exclusive=False, reverse=False, name=None)}: the
 * running sum along an axis keeps {@code x}'s shape and dtype (<a
 * href="https://github.com/wala/ML/issues/1420">wala/ML#1420</a>).
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/math/cumsum">tf.math.cumsum</a>
 */
public class Cumsum extends PassThroughUnaryTensorGenerator {

  protected Cumsum(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected Cumsum(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "x";
  }
}
