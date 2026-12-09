package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * A tensor {@code Layer.__call__} makes of an array or a Python number in its first argument before
 * it runs {@code call} (<a href="https://github.com/wala/ML/issues/1428">wala/ML#1428</a>). It has
 * the shape of what it converts, and its dtype, with a floating-point dtype cast to the layer's
 * compute dtype as a floating tensor in the argument is (wala/ML#821).
 *
 * <p>The compute dtype is taken to be {@code float32}, the default policy, as the analysis takes it
 * for a tensor in the argument. A layer constructed with an explicit {@code dtype} or with {@code
 * autocast=False} keeps a {@code float64} array's dtype, and is read as if it carried the default.
 */
public class KerasCallInput extends TensorGenerator {

  /** The conversion. */
  private final CallInputKey key;

  /**
   * Manual (allocation-based) anchor, for producer delegation from the conversion.
   *
   * @param key The conversion.
   */
  KerasCallInput(CallInputKey key) {
    super(key.getNode());
    this.key = key;
  }

  /**
   * What the conversion converts.
   *
   * @param builder The builder that made the conversion.
   * @return The object, as a points-to set.
   */
  private OrdinalSet<InstanceKey> sources(PropagationCallGraphBuilder builder) {
    return OrdinalSet.toOrdinalSet(
        Set.of(key.getSource()), builder.getPointerAnalysis().getInstanceKeyMapping());
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: {@link #key} is immutable.
   */
  @Override
  protected KerasCallInput clone() throws CloneNotSupportedException {
    return (KerasCallInput) super.clone();
  }

  /**
   * The conversion, since every conversion one layer application makes is anchored on the same
   * node: without it, the first conversion's memoized reading replays for the others (<a
   * href="https://github.com/wala/ML/issues/830">wala/ML#830</a>).
   */
  @Override
  protected Object operationDiscriminator() {
    return this.key;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, this.sources(builder));
    // A tensor whatever it converts, so ⊤ rather than ⊥ when nothing resolves.
    return shapes == null || shapes.isEmpty() ? null : shapes;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> dtypes = this.getDTypesOfValue(builder, this.sources(builder));
    if (dtypes == null || dtypes.isEmpty()) return EnumSet.of(UNKNOWN);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType dtype : dtypes) ret.add(dtype.isFloatingPoint() ? FLOAT32 : dtype);
    return ret;
  }

  /** No argument gives the shape, which is what the conversion converts. */
  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  /** No argument gives the dtype, which is what the conversion converts, cast. */
  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }

  @Override
  public boolean equals(Object o) {
    return o instanceof KerasCallInput other && key.equals(other.key);
  }

  @Override
  public int hashCode() {
    return key.hashCode();
  }

  @Override
  public String toString() {
    return "KerasCallInput[" + key + "]";
  }
}
