package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * Generator for {@code tf.argsort(values, axis=-1, direction='ASCENDING', stable=False,
 * name=None)}: an {@code int32} tensor of {@code values}'s shape, the indices that sort {@code
 * values} along an axis (<a href="https://github.com/wala/ML/issues/1420">wala/ML#1420</a>).
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/argsort">tf.argsort</a>
 */
public class Argsort extends PassThroughUnaryTensorGenerator {

  protected Argsort(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected Argsort(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "values";
  }

  /**
   * The indices keep their input's shape and have their own dtype, so this generator declares a
   * {@link TypeFeedKind#SHAPE_ONLY} feed, as {@link IsNan} does, rather than the superclass's
   * pass-through, which would give the result its input's dtype.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The shape-only feed over the input operand, or {@code null} when none is located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return this.getTypeFeed(builder, TypeFeedKind.SHAPE_ONLY);
  }

  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.INT32);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.INT32);
  }
}
