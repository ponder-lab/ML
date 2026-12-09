package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Generator for {@code tf.numpy_function(func, inp, Tout, stateful=True, name=None)}. The result's
 * dtype is the one the {@code Tout} argument states; its shape is whatever {@code func} returns at
 * runtime, which the call does not state, so it is unknown.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/numpy_function">
 *     tf.numpy_function</a>
 */
public class NumpyFunction extends TensorTypeAllocator {

  /**
   * Parameter positions and keyword names for {@code tf.numpy_function}. Ordinals match the
   * position in the XML's {@code paramNames} after the implicit {@code self} receiver.
   */
  protected enum Parameters {
    /** The Python function the op runs. */
    FUNC,

    /** The function's inputs. */
    INP,

    /** The result's dtype. */
    TOUT,

    /** Whether the function is stateful. */
    STATEFUL,

    /** Optional debug name for the op. */
    NAME;

    /**
     * The keyword name used when the call site passes the argument by keyword.
     *
     * @return The keyword name.
     */
    public String getName() {
      return this == TOUT ? "Tout" : name().toLowerCase(Locale.ROOT);
    }

    /**
     * The positional index of this parameter, excluding the implicit {@code self} receiver.
     *
     * @return The zero-based positional index.
     */
    public int getIndex() {
      return ordinal();
    }
  }

  protected NumpyFunction(PointsToSetVariable source) {
    super(source);
  }

  protected NumpyFunction(CGNode node) {
    super(node);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Unknown: the call does not state the shape {@code func} returns.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Unknown, when {@code Tout} does not resolve to a dtype.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Nothing for result types that are only lists or tuples, for which the call returns a
   *     list of tensors, each typed at its position ({@link FunctionResultSlot}), and no tensor of
   *     its own (wala/ML#1436).
   */
  @Override
  protected Set<List<Dimension<?>>> getShapes(PropagationCallGraphBuilder builder) {
    return this.returnsOnlyLists(builder) ? Collections.emptySet() : super.getShapes(builder);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Nothing for result types that are only lists or tuples, as for the shapes; otherwise
   *     the dtypes of the result types that are no list or tuple, since a list or tuple's dtypes
   *     are its positions' (wala/ML#1436).
   */
  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> types = this.resultTypes(builder);
    if (types == null || types.isEmpty()) return super.getDTypes(builder);
    List<InstanceKey> single = new ArrayList<>();
    for (InstanceKey type : types) if (!isListOrTuple(type)) single.add(type);
    if (single.isEmpty()) return Collections.emptySet();
    if (single.size() == types.size()) return super.getDTypes(builder);
    Set<DType> dtypes =
        this.getDTypesFromDTypeArgument(
            builder,
            OrdinalSet.toOrdinalSet(single, builder.getPointerAnalysis().getInstanceKeyMapping()));
    return dtypes.isEmpty() ? this.getDefaultDTypes(builder) : dtypes;
  }

  /**
   * The values the result types may be.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return The result types' points-to set, possibly {@code null} or empty.
   */
  private OrdinalSet<InstanceKey> resultTypes(PropagationCallGraphBuilder builder) {
    return this.getArgumentPointsToSet(
        builder, Parameters.TOUT.getIndex(), Parameters.TOUT.getName());
  }

  /**
   * Whether the result types are only lists or tuples, so that the call returns no tensor.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return {@code true} iff the result types are known and every one is a list or a tuple.
   */
  private boolean returnsOnlyLists(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> types = this.resultTypes(builder);
    if (types == null || types.isEmpty()) return false;
    for (InstanceKey type : types) if (!isListOrTuple(type)) return false;
    return true;
  }

  /**
   * Whether a value is a list or a tuple.
   *
   * @param value The value.
   * @return {@code true} iff it is.
   */
  private static boolean isListOrTuple(InstanceKey value) {
    if (value.concreteType() == null) return false;
    TypeReference type = value.concreteType().getReference();
    return type.equals(PythonTypes.list) || type.equals(PythonTypes.tuple);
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
    return Parameters.TOUT.getIndex();
  }

  @Override
  protected String getDTypeParameterName() {
    return Parameters.TOUT.getName();
  }
}
