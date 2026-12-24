package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * A generator for {@code tf.keras.backend.var} and {@code std}. These convert a {@code bool} input
 * to {@code floatx()}, as {@link KerasBackendMean} does, and then compute {@code
 * tf.math.reduce_variance} or {@code reduce_std}, which raise a {@code TypeError} on an integer
 * input and give a complex input's real counterpart: {@code float32} for {@code complex64} and
 * {@code float64} for {@code complex128}. An integer input member therefore contributes nothing,
 * and an input whose every member is an integer gives no tensor (<a
 * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/var">tf.keras.backend.var</a>
 */
public class KerasBackendVariance extends KerasBackendMean {

  protected KerasBackendVariance(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendVariance(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Then drops integer dtypes, on which the operation raises, and replaces a complex dtype with
   * its real counterpart.
   */
  @Override
  protected Set<DType> convert(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    Set<DType> converted = super.convert(builder, dtypes);
    if (converted == null) return null;

    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType dtype : converted)
      if (dtype == DType.COMPLEX64) ret.add(DType.FLOAT32);
      else if (dtype == DType.COMPLEX128) ret.add(DType.FLOAT64);
      else if (!dtype.isIntegral()) ret.add(dtype);
    return ret;
  }
}
