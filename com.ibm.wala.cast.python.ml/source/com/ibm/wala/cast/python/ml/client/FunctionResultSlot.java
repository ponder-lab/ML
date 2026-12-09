package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.FunctionResultKey;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * The tensor at one position of the list {@code tf.py_function} or {@code tf.numpy_function}
 * returns for a list or tuple {@code Tout} (wala/ML#1436): its dtype is the result type at its
 * position, and its shape is whatever the function returns at run time, which the call does not
 * state, so it is unknown.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/py_function">
 *     tf.py_function</a>
 */
public class FunctionResultSlot extends TensorGenerator {

  /** The position this tensor holds in the returned list. */
  private final FunctionResultKey slot;

  /**
   * Anchors at the summary's node, whose context is the call's.
   *
   * @param slot The position's value.
   */
  FunctionResultSlot(FunctionResultKey slot) {
    super(slot.getNode());
    this.slot = slot;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: its one field is immutable.
   */
  @Override
  protected FunctionResultSlot clone() throws CloneNotSupportedException {
    return (FunctionResultSlot) super.clone();
  }

  @Override
  protected Object operationDiscriminator() {
    return this.slot;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Unknown: the call does not state the shape the function returns.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The dtypes the result types hold at this tensor's position, unknown when none
   *     resolves.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // The one tensor for result types with no positions reads their contents (position -2).
    List<String> fields =
        this.slot.getPosition() >= 0
            ? List.of(String.valueOf(this.slot.getPosition()))
            : List.of(
                PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD,
                PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (String name : fields) {
      IField field =
          builder
              .getClassHierarchy()
              .resolveField(
                  FieldReference.findOrCreate(
                      PythonTypes.Root, Atom.findOrCreateAsciiAtom(name), PythonTypes.Root));
      if (field == null) continue;
      OrdinalSet<InstanceKey> types =
          builder
              .getPointerAnalysis()
              .getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForInstanceField(this.slot.getResultTypes(), field));
      if (types == null || types.isEmpty()) continue;
      Set<DType> dtypes = this.getDTypesFromDTypeArgument(builder, types);
      if (dtypes == null || dtypes.isEmpty()) return EnumSet.of(UNKNOWN);
      ret.addAll(dtypes);
    }
    return ret.isEmpty() ? EnumSet.of(UNKNOWN) : ret;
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

  @Override
  public boolean equals(Object o) {
    return o instanceof FunctionResultSlot other && slot.equals(other.slot);
  }

  @Override
  public int hashCode() {
    return slot.hashCode();
  }

  @Override
  public String toString() {
    return "FunctionResultSlot[" + slot + "]";
  }
}
