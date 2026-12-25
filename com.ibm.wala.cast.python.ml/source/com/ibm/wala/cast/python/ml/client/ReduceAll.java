package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * Generator for {@code tf.math.reduce_all}. Reuses {@link Reduction}'s axis-collapse / keepdims
 * shape inference. The operation requires a {@code bool} input, returns {@code bool}, and raises on
 * any other input, so only an input's {@code bool} members, or members whose dtype is unknown, give
 * a result, and an input with neither gives no tensor (<a
 * href="https://github.com/wala/ML/issues/1560">wala/ML#1560</a>). See wala/ML#449 (Tier 3).
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/math/reduce_all">tf.math.reduce_all</a>
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class ReduceAll extends Reduction {

  protected ReduceAll(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected ReduceAll(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The result is {@code bool} for a {@code bool} input and for an input whose dtype is unknown,
   * since any input the operation accepts is {@code bool}, and for an input the analysis can't
   * read, whose dtypes are empty: they say the input was not read, not that it is no {@code bool},
   * and a Python list of {@code bool}s is accepted too. Every other dtype is dropped, since the
   * operation raises on it.
   */
  @Override
  protected Set<DType> convert(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    if (dtypes == null
        || dtypes.isEmpty()
        || dtypes.contains(DType.BOOL)
        || dtypes.contains(DType.UNKNOWN)) return EnumSet.of(DType.BOOL);

    return EnumSet.noneOf(DType.class);
  }
}
