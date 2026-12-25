package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.List;
import java.util.Set;

/**
 * A generator for {@code tf.keras.backend.flatten}, which is {@code tf.reshape(x, [-1])}: the
 * result has one axis, whose size is the input's number of elements when every input axis is known
 * (<a href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/flatten">tf.keras.backend.flatten</a>
 */
public class KerasBackendFlatten extends KerasBackendReshape {

  /** The target shape {@code [-1]}, whose placeholder is inferred from the input. */
  private static final Set<List<Dimension<?>>> TARGET_SHAPES = Set.of(List.of(new NumericDim(-1)));

  protected KerasBackendFlatten(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected KerasBackendFlatten(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The target is always {@code [-1]}, as {@code flatten} has no {@code shape} argument.
   */
  @Override
  protected ShapeResult resolveTargetShapes(PropagationCallGraphBuilder builder) {
    return new ShapeResult(TARGET_SHAPES, false);
  }

  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }
}
