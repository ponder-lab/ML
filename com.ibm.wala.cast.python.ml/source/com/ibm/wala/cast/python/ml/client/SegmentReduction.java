package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Generator for the sorted segment reductions {@code tf.math.segment_sum}, {@code segment_max},
 * {@code segment_mean}, {@code segment_min} and {@code segment_prod} (<a
 * href="https://github.com/wala/ML/issues/1420">wala/ML#1420</a>). Each reduces a {@code data}
 * tensor of shape {@code [N, ...]} by the rank-1 {@code segment_ids} into {@code [n, ...]}, where
 * {@code n} is the largest segment id plus one.
 *
 * <p>The output dtype is {@code data}'s. The output shape is {@code [n] ++ data.shape[1:]}, and its
 * leading axis is a {@link DynamicDim}: unlike {@link UnsortedSegmentReduction}'s, which takes
 * {@code num_segments}, the number of segments is computed from the ids at run time, and
 * TensorFlow's static shape reports {@code None} there.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/math/segment_sum">tf.math.segment_sum</a>
 */
public class SegmentReduction extends PassThroughUnaryTensorGenerator {

  protected SegmentReduction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected SegmentReduction(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "data";
  }

  /**
   * Computes the output shape {@code [n] ++ data.shape[1:]}, with {@code n} a {@link DynamicDim}.
   * Dtype inherits from {@code data} via the inherited {@link #getDefaultDTypes}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The set of output shapes, or {@code null} (⊤) when {@code data}'s shapes cannot be
   *     resolved or one is a scalar, which TensorFlow rejects.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> dataShapes =
        this.shapesOfArg(builder, this.getInputParameterPosition(), this.getInputParameterName());
    if (dataShapes == null || dataShapes.isEmpty()) return null;

    Set<List<Dimension<?>>> result = HashSetFactory.make();
    for (List<Dimension<?>> dataShape : dataShapes) {
      if (dataShape == null || dataShape.isEmpty()) return null;
      List<Dimension<?>> outputShape = new ArrayList<>(dataShape.size());
      outputShape.add(DynamicDim.INSTANCE);
      outputShape.addAll(dataShape.subList(1, dataShape.size()));
      result.add(outputShape);
    }
    return result;
  }

  /**
   * Collapse-safe record view (wala/ML#718): this generator transforms its input shapes in {@link
   * #getDefaultShapes}, which the pass-through identity record path would bypass, so the record
   * view routes through the legacy transform, as {@link UnsortedSegmentReduction}'s does.
   *
   * @param builder The propagation call graph builder.
   * @return The transformed result, with any partial input collapsed by the legacy view.
   */
  @Override
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    return ShapeResult.fromLegacy(this.getDefaultShapes(builder));
  }

  /**
   * This generator transforms its input's shape, so forwarding operand shapes would overclaim; the
   * feed carries dtype only (wala/ML#682).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dtype-only feed over the caller-side input keys, or {@code null} when none is
   *     located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return this.getTypeFeed(builder, TypeFeedKind.DTYPE_ONLY);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The {@code segment_ids} too, which TensorFlow converts to a tensor as it does {@code data}.
   */
  @Override
  protected List<TensorArgument> argumentsRaisingOnNone() {
    return plus(super.argumentsRaisingOnNone(), new TensorArgument(1, "segment_ids"));
  }
}
