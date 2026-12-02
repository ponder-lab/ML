package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Generator for {@code tf.strings.split(input, sep=None, maxsplit=-1, name=None)} (wala/ML#1001).
 * The tokens are strings. A scalar input gives a dense vector of its tokens, whose length depends
 * on the string, so TensorFlow's static shape reports it as {@code None}. An input of rank {@code
 * r} gives a ragged tensor of rank {@code r + 1}, its input's axes followed by a ragged one.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/strings/split">
 *     tf.strings.split</a>
 */
public class StringsSplit extends PassThroughUnaryTensorGenerator {

  protected StringsSplit(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected StringsSplit(CGNode node) {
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
   * The tokens' shapes for one input shape: a dynamic vector for a scalar, and otherwise the
   * input's axes followed by a ragged one.
   *
   * @param input The input's dimensions.
   * @return The tokens' shapes, singleton.
   */
  private static Set<List<Dimension<?>>> split(List<Dimension<?>> input) {
    List<Dimension<?>> ret = new ArrayList<>(input);
    ret.add(input.isEmpty() ? DynamicDim.INSTANCE : RaggedDim.INSTANCE);
    return Set.of(ret);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> input = super.getDefaultShapes(builder);
    if (input == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : input) ret.addAll(split(shape));
    return ret;
  }

  /**
   * The collapse-safe record of {@link #getDefaultShapes}, which transforms its input's shapes.
   *
   * @param builder The propagation call graph builder.
   * @return The resolution result.
   */
  @Override
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    return ShapeResult.fromLegacy(this.getDefaultShapes(builder));
  }

  /**
   * The same rule applies to the input's dataflow state, and the dtype forwards, since a split of
   * strings is strings.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The transform feed over the input operand, or {@code null} when none is located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return this.getTypeFeed(builder, StringsSplit::split);
  }

  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.STRING);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.STRING);
  }
}
