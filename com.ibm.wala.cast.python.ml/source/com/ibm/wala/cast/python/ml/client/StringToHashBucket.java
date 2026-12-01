package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.Set;

/**
 * Generator for the {@code tf.strings} hashing ops, {@code to_hash_bucket_fast}, {@code
 * to_hash_bucket} and {@code to_hash_bucket_strong} (wala/ML#1001): {@code int64} bucket ids of
 * {@code input}'s shape, ragged axes included.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/to_hash_bucket_fast">tf.strings.to_hash_bucket_fast</a>
 */
public class StringToHashBucket extends PassThroughUnaryTensorGenerator {

  protected StringToHashBucket(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected StringToHashBucket(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "input";
  }

  /**
   * The ids keep their input's shape and have their own dtype, so the feed is {@link
   * TypeFeedKind#SHAPE_ONLY}, as {@link IsNan}'s is.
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
    return EnumSet.of(DType.INT64);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.INT64);
  }
}
