package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Generator for a ragged tensor's {@code to_tensor(default_value=None, name=None, shape=None)}
 * method (wala/ML#1001): a dense tensor of the receiver's rank and dtype, each ragged axis padded
 * to its longest row, so TensorFlow's static shape reports that axis as {@code None}.
 *
 * <p>The summaries that give a ragged tensor attach the method, which {@link RaggedToTensorMethod}
 * types. A ragged tensor another operation gives carries no summary of it, so the call has no
 * call-graph target; the factory recognizes it by its function value, a {@code to_tensor} attribute
 * read off a tensor, as it does {@link TensorNumpyMethod}'s.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/RaggedTensor#to_tensor">tf.RaggedTensor.to_tensor</a>
 */
public class RaggedToTensor extends PassThroughUnaryTensorGenerator {

  /** The position of the {@code shape} argument, after the receiver. */
  private static final int SHAPE_POSITION = 2;

  private static final String SHAPE = "shape";

  protected RaggedToTensor(PointsToSetVariable source) {
    super(source);
  }

  protected RaggedToTensor(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return RECEIVER_PARAMETER_POSITION;
  }

  @Override
  protected String getInputParameterName() {
    return null;
  }

  /**
   * The dense shape for one receiver shape: each ragged axis becomes dynamic.
   *
   * @param input The receiver's dimensions.
   * @return The dense shape, singleton.
   */
  static Set<List<Dimension<?>>> densify(List<Dimension<?>> input) {
    List<Dimension<?>> ret = new ArrayList<>(input.size());
    for (Dimension<?> dim : input) ret.add(dim instanceof RaggedDim ? DynamicDim.INSTANCE : dim);
    return Set.of(ret);
  }

  /**
   * The receiver's shapes with their ragged axes made dynamic. A {@code shape} argument that may be
   * supplied reshapes the result to what it gives, which is not read, so the shape is unknown then.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dense shapes, or {@code null} when they are not known.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (!Boolean.FALSE.equals(this.isArgumentSyntacticallySupplied(builder, SHAPE_POSITION, SHAPE)))
      return null;
    Set<List<Dimension<?>>> input = super.getDefaultShapes(builder);
    if (input == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : input) ret.addAll(densify(shape));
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
   * The same rule applies to the receiver's dataflow state, and the dtype forwards. A {@code shape}
   * argument that may be supplied leaves only the dtype to forward.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The feed over the receiver, or {@code null} when none is located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    if (!Boolean.FALSE.equals(this.isArgumentSyntacticallySupplied(builder, SHAPE_POSITION, SHAPE)))
      return this.getTypeFeed(builder, TypeFeedKind.DTYPE_ONLY);
    return this.getTypeFeed(builder, RaggedToTensor::densify);
  }
}
