package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * An ndarray a {@code tf.lite.Interpreter} gives a program (<a
 * href="https://github.com/wala/ML/issues/1489">wala/ML#1489</a>): one of the tensors it keeps,
 * through {@code tensor} or {@code get_tensor}, or the {@code shape} of a tensor's details. The
 * model file the interpreter loads fixes a tensor's shape and dtype, and the analysis does not read
 * it, so a tensor's shape and dtype are unknown. A details {@code shape} is an {@code int32} array
 * of one axis, holding the tensor's extents, whose number is the tensor's rank.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lite/Interpreter">
 *     tf.lite.Interpreter</a>
 */
public class InterpreterArray extends TensorGenerator {

  /** A details {@code shape}: one axis, as long as the tensor's rank. */
  private static final List<Dimension<?>> DETAILS_SHAPE = List.of(UnresolvedDim.INSTANCE);

  /** Whether this array is a details {@code shape} rather than a tensor. */
  private final boolean detailsShape;

  InterpreterArray(PointsToSetVariable source, boolean detailsShape) {
    super(source);
    this.detailsShape = detailsShape;
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the ndarray the summary allocates.
   *
   * @param node The {@code do()} node allocating the array.
   * @param detailsShape Whether the array is a details {@code shape} rather than a tensor.
   */
  InterpreterArray(CGNode node, boolean detailsShape) {
    super(node);
    this.detailsShape = detailsShape;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: the one field it adds is immutable.
   */
  @Override
  protected InterpreterArray clone() throws CloneNotSupportedException {
    return (InterpreterArray) super.clone();
  }

  /** One axis for a details {@code shape}, and an unknown shape for a tensor. */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return this.detailsShape ? Set.of(DETAILS_SHAPE) : null;
  }

  /** {@code int32} for a details {@code shape}, and unknown for a tensor. */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(this.detailsShape ? INT32 : UNKNOWN);
  }

  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    return EnumSet.of(TensorOrigin.NUMPY);
  }

  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
