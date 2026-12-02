package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.List;
import java.util.Set;

/**
 * A read of a ragged tensor's {@code values} attribute in the frame that reads it (wala/ML#1368),
 * typed from the receiver's own reading there by the rule {@link RaggedValues} applies. The object
 * the attribute holds is allocated in the body of the summary that gave the ragged tensor, where
 * the receiver may not resolve; the reading frame's receiver does.
 */
public class RaggedValuesRead extends TensorGenerator {

  /** The generator of the ragged tensor the attribute is read off. */
  private final TensorGenerator receiver;

  protected RaggedValuesRead(PointsToSetVariable source, TensorGenerator receiver) {
    super(source);
    this.receiver = receiver;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#clone()} makes: the copy shares the receiver's
   * generator.
   *
   * @return The copy.
   * @throws CloneNotSupportedException Never, since generators implement {@link Cloneable}.
   */
  @Override
  protected RaggedValuesRead clone() throws CloneNotSupportedException {
    return (RaggedValuesRead) super.clone();
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> input = memoizedShapeResult(builder, receiver).toLegacy();
    if (input == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : input) {
      Set<List<Dimension<?>>> values = RaggedValues.flatten(shape);
      if (values == null) return null;
      ret.addAll(values);
    }
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return memoizedDTypes(builder, receiver);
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
