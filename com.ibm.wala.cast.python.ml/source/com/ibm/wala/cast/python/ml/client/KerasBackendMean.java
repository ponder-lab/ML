package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * A generator for {@code tf.keras.backend.mean}, {@code var} and {@code std}. These first convert a
 * {@code bool} input to {@code tf.keras.backend.floatx()}, then reduce as {@link
 * KerasBackendReduction} does, so every other input keeps its dtype (<a
 * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/mean">tf.keras.backend.mean</a>
 */
public class KerasBackendMean extends KerasBackendReduction {

  protected KerasBackendMean(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendMean(CGNode node) {
    super(node);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return convertBool(builder, super.getDefaultDTypes(builder));
  }

  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    return convertBool(builder, super.getDTypes(builder));
  }

  /**
   * Replaces {@code bool} with {@code floatx()}'s dtype in the given input dtypes.
   *
   * @param builder The propagation call graph builder.
   * @param dtypes The input's dtypes.
   * @return The result's dtypes.
   */
  private static Set<DType> convertBool(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    if (dtypes == null || !dtypes.contains(DType.BOOL)) return dtypes;

    Set<DType> ret = EnumSet.noneOf(DType.class);
    ret.addAll(dtypes);
    ret.remove(DType.BOOL);
    ret.add(getFloatxDType(builder));
    return ret;
  }
}
