package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * Generator for {@code tf.math.reduce_logsumexp}. The axis-collapse / keepdims shape inference
 * comes from {@link Reduction}. The operation computes only over floating-point input, keeping its
 * dtype, and raises on any other, so an input member of another dtype contributes nothing, and an
 * input with no floating-point member gives no tensor (<a
 * href="https://github.com/wala/ML/issues/1559">wala/ML#1559</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/math/reduce_logsumexp">tf.math.reduce_logsumexp</a>
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class ReduceLogSumExp extends Reduction {

  protected ReduceLogSumExp(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected ReduceLogSumExp(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Keeps only the floating-point dtypes and the unknown dtype, since the operation raises on an
   * integer, complex, {@code bool} or string input.
   */
  @Override
  protected Set<DType> convert(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    if (dtypes == null) return null;

    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType dtype : dtypes)
      if (dtype.isFloatingPoint() || dtype == DType.UNKNOWN) ret.add(dtype);
    return ret;
  }
}
