package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;

/**
 * A generator for {@code tf.reduce_mean}. The mean keeps the input's dtype, as the other reductions
 * do: an integer mean truncates rather than promoting to a float (<a
 * href="https://github.com/wala/ML/issues/1556">wala/ML#1556</a>). The dtype and the {@code
 * axis}/{@code keepdims} shape collapse are inherited from {@link Reduction}.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/math/reduce_mean">tf.math.reduce_mean</a>
 */
public class ReduceMean extends Reduction {

  protected ReduceMean(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected ReduceMean(CGNode node) {
    super(node);
  }
}
