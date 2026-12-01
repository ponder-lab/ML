package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Generator for {@code tf.io.decode_raw(input_bytes, out_type, little_endian=True,
 * fixed_length=None, name=None)} (wala/ML#1365). The values have the dtype {@code out_type}. The
 * shape is the input's axes followed by one of the values each string decodes to. Its length
 * depends on the strings, so TensorFlow's static shape reports it as {@code None}, unless {@code
 * fixed_length} is given, which fixes it at a size the analysis does not compute.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/io/decode_raw">
 *     tf.io.decode_raw</a>
 */
public class DecodeRaw extends PassThroughUnaryTensorGenerator {

  /** The position of the {@code fixed_length} argument. */
  private static final int FIXED_LENGTH_POSITION = 3;

  private static final String FIXED_LENGTH = "fixed_length";

  protected DecodeRaw(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected DecodeRaw(CGNode node) {
    super(node);
  }

  @Override
  protected int getInputParameterPosition() {
    return 0;
  }

  @Override
  protected String getInputParameterName() {
    return "input_bytes";
  }

  /**
   * The input's shapes followed by the axis of decoded values: dynamic, or unresolved when a {@code
   * fixed_length} other than {@code None} may be given.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The decoded shapes, or {@code null} when the input's are not known.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> input = super.getDefaultShapes(builder);
    if (input == null) return null;
    Dimension<?> values = this.fixesLength(builder) ? UnresolvedDim.INSTANCE : DynamicDim.INSTANCE;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : input) {
      List<Dimension<?>> decoded = new ArrayList<>(shape);
      decoded.add(values);
      ret.add(decoded);
    }
    return ret;
  }

  /**
   * Whether the call may give a {@code fixed_length} other than {@code None}, which TensorFlow
   * reads as none.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code false} iff every value is {@code None}, or the argument is surely absent.
   */
  private boolean fixesLength(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> length =
        this.getArgumentPointsToSet(builder, FIXED_LENGTH_POSITION, FIXED_LENGTH);
    if (length != null && !length.isEmpty()) return !allNullConstants(length);
    return !Boolean.FALSE.equals(
        this.isArgumentSyntacticallySupplied(builder, FIXED_LENGTH_POSITION, FIXED_LENGTH));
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
   * No feed: a {@link TypeFeedKind#TRANSFORM} feed would forward the input's {@code string} dtype,
   * and the result has {@code out_type}'s.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code null}.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return null;
  }

  /**
   * {@code out_type} is required, so a dtype it does not resolve to is unknown, not a default.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@link DType#UNKNOWN}, singleton.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.UNKNOWN);
  }

  @Override
  protected int getDTypeParameterPosition() {
    return 1;
  }

  @Override
  protected String getDTypeParameterName() {
    return "out_type";
  }
}
