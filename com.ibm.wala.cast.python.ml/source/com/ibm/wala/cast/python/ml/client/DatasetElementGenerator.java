package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * A proxy generator for an element of a dataset (e.g., a tuple element) that delegates type
 * inference to the dataset's underlying generator, but is not itself a DatasetGenerator. This
 * ensures that subsequent property reads on this element correctly peel dimensions instead of being
 * treated as dataset iterations.
 */
public class DatasetElementGenerator extends TensorGenerator implements DelegatingTensorGenerator {

  /** The generator representing the underlying dataset this element belongs to. */
  private final TensorGenerator underlying;

  /**
   * Constructs a new {@code DatasetElementGenerator}.
   *
   * @param source the points-to set variable representing the source of the element
   * @param underlying the generator representing the underlying dataset
   */
  protected DatasetElementGenerator(PointsToSetVariable source, TensorGenerator underlying) {
    super(source);
    this.underlying = underlying;
  }

  /**
   * Retrieves the underlying generator.
   *
   * @return the generator representing the underlying dataset
   */
  public TensorGenerator getUnderlying() {
    return underlying;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: the generators it holds are set at construction and never bound or
   * changed through it.
   */
  @Override
  protected DatasetElementGenerator clone() throws CloneNotSupportedException {
    return (DatasetElementGenerator) super.clone();
  }

  @Override
  public String toString() {
    return "DatasetElementGenerator(" + underlying + ")";
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation delegates to the underlying dataset generator.
   */
  @Override
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    if (underlying != null) {
      return underlying.getTensorTypes(builder);
    }
    return super.getTensorTypes(builder);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation delegates to the underlying dataset generator.
   */
  @Override
  protected Set<List<Dimension<?>>> getShapes(PropagationCallGraphBuilder builder) {
    if (underlying != null) {
      // Diverted through the engine's memo layer (wala/ML#365): a direct 1-arg call recurses
      // outside the engine and breaks order-dependently on cyclic chains (wala/ML#753).
      return memoizedShapeResult(builder, underlying).toLegacy();
    }
    return super.getShapes(builder);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation delegates to the underlying dataset generator.
   */
  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    if (underlying != null) {
      // Diverted like the shape counterpart (wala/ML#365).
      return memoizedDTypes(builder, underlying);
    }
    return super.getDTypes(builder);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation returns {@code null} since properties are fully delegated and the
   *     shape cannot be determined here.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return null;
  }

  @Override
  protected int getShapeParameterPosition() {
    return -1;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation returns {@link DType#UNKNOWN} since properties are fully
   *     delegated and dtype cannot be determined here.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.UNKNOWN);
  }

  @Override
  protected int getDTypeParameterPosition() {
    return -1;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
