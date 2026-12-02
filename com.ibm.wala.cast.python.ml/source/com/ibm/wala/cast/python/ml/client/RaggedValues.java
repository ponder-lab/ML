package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;

/**
 * Generator for a ragged tensor's {@code values} attribute (wala/ML#1368): the flat values of its
 * outermost ragged axis, of the receiver's dtype. A ragged tensor's axis 0 is uniform and its axis
 * 1 is ragged, so its values merge the two into one axis, whose length is the total of the rows'
 * and is not known, and keep the axes after them: shape {@code (d0, ragged, d2, ...)} gives {@code
 * (?, d2, ...)}.
 *
 * <p>An attribute read calls nothing, so each summary that gives a ragged tensor calls the {@code
 * values} body on its result and stores what the body allocates in the result's {@code values}
 * field. The body's argument is the ragged tensor. Anchored at the body, for a reader that
 * delegates to the allocation, this generator applies the rule to the receiver. Anchored at the
 * summary's own call, whose result no program reads but through the attribute, it reads as no
 * tensor: the receiver there is the summary's own allocation, which may not resolve, and each read
 * of the attribute is typed in its own frame by {@link RaggedValuesRead}.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/RaggedTensor#values">
 *     tf.RaggedTensor.values</a>
 */
public class RaggedValues extends PassThroughUnaryTensorGenerator {

  protected RaggedValues(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected RaggedValues(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "ragged";
  }

  /**
   * The flat values' shape for one receiver shape, or {@code null} for a receiver of rank below 2,
   * which no ragged tensor has.
   *
   * @param input The receiver's dimensions.
   * @return The values' shape, singleton, or {@code null}.
   */
  static Set<List<Dimension<?>>> flatten(List<Dimension<?>> input) {
    if (input.size() < 2) return null;
    List<Dimension<?>> ret = new ArrayList<>(input.size() - 1);
    ret.add(DynamicDim.INSTANCE);
    ret.addAll(input.subList(2, input.size()));
    return Set.of(ret);
  }

  /**
   * Whether this generator is anchored at the call a summary makes for the attribute, rather than
   * at the body that allocates it.
   */
  private boolean atSummaryCall() {
    return this.getSource() != null;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (this.atSummaryCall()) return Collections.emptySet();
    Set<List<Dimension<?>>> input = super.getDefaultShapes(builder);
    if (input == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : input) {
      Set<List<Dimension<?>>> values = flatten(shape);
      if (values == null) return null;
      ret.addAll(values);
    }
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
   * The same rule applies to the receiver's dataflow state, and the dtype forwards. Anchored at the
   * summary's call, there is no feed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The transform feed over the receiver, or {@code null} when none is located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    if (this.atSummaryCall()) return null;
    return this.getTypeFeed(builder, RaggedValues::flatten);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.atSummaryCall()) return Collections.emptySet();
    return super.getDefaultDTypes(builder);
  }
}
