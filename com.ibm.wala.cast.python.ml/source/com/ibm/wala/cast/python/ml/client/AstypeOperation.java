package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.isClientOnlyKey;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Modeling of the NumPy astype() operation. This operation preserves the shape of the receiver
 * tensor.
 */
public class AstypeOperation extends TensorGenerator {
  private static final Logger LOGGER = Logger.getLogger(AstypeOperation.class.getName());

  protected AstypeOperation(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from a {@code numpy/ndarray} allocation
   * made inside this operation's synthetic body (wala/ML#849).
   *
   * @param node The synthetic {@code do()} node that allocated the value.
   */
  protected AstypeOperation(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    int receiverVn = getReceiverVn();
    LOGGER.fine(
        () ->
            "AstypeOperation.getDefaultShapes: source="
                + describe(source)
                + ", receiverVn="
                + receiverVn);
    if (receiverVn > 0) {
      // Only an object that may carry `astype` dispatches here (wala/ML#1418).
      OrdinalSet<InstanceKey> carrying =
          carryingAstype(
              builder,
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(builder.getPointerKeyForLocal(getNode(), receiverVn)));

      if (carrying != null) {
        Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, carrying);
        LOGGER.fine(
            () ->
                "AstypeOperation.getDefaultShapes: shapes of the receiver's objects that carry"
                    + " `astype` -> "
                    + shapes
                    + ".");
        return shapes == null || shapes.isEmpty() ? null : shapes;
      }

      try {
        Set<List<Dimension<?>>> shapes = getShapes(builder, getNode(), receiverVn);
        LOGGER.fine(
            () ->
                "AstypeOperation.getDefaultShapes: shapes from receiverVn="
                    + receiverVn
                    + " -> "
                    + shapes);
        if (shapes != null && !shapes.isEmpty()) {
          return shapes;
        }
      } catch (IllegalArgumentException e) {
        // `getShapes` throws when the receiver's PTS is empty AND its PointerKey is implicit —
        // e.g., a chained `x.astype(int32).astype(float32)` where the inner call's return value
        // is a synthetic-method return (implicit PK, no materialised PTS). The multi-stage
        // helper in `TensorGenerator.getShapes(builder, node, vn)` skips the factory-recursion
        // branch for implicit keys and falls through to IAE. Catch and return `null` (⊤ unknown
        // shape) so dtype inference still proceeds and the result flows downstream as a tensor
        // instead of being dropped entirely. For the non-chained mnist case, the factory
        // recursion fires successfully via `MnistInputData{@code , so the shape is recovered and
        // this
        // catch doesn't fire. See wala/ML#356, wala/WALA#1889.
        LOGGER.log(
            Level.FINE,
            "AstypeOperation.getDefaultShapes: receiver shape lookup failed for receiverVn="
                + receiverVn,
            e);
      }
    }
    // The receiver is never passed as an argument, so a manual anchor has no value number for it
    // at all: `getReceiverVn` reads the property read that def'd the invoke's function object, and
    // a manual anchor has no invoke. Ask the caller-aware walk instead, which finds the `x` of
    // `x.astype(...)` at each call site dispatching to this body. Without this a producer
    // delegation to this operation resolves nothing, and a consumer of the narrowed array — a
    // tensor conversion, say — unions in a ⊤-shaped member beside the exact one and summarizes the
    // whole value to unknown rank (wala/ML#849). It doubles as a fallback for the source anchor,
    // whose caller-frame chain above does not cover every producer.
    OrdinalSet<InstanceKey> receiverPointsToSet =
        this.getArgumentPointsToSet(builder, RECEIVER_PARAMETER_POSITION, null);
    OrdinalSet<InstanceKey> carrying = carryingAstype(builder, receiverPointsToSet);

    if (carrying != null) receiverPointsToSet = carrying;
    Set<List<Dimension<?>>> preserved = this.getShapesOfValue(builder, receiverPointsToSet);
    LOGGER.fine(
        () ->
            "AstypeOperation.getDefaultShapes: shapes via the receiver walk -> " + preserved + ".");
    // ⊤ (unknown shape) when the receiver does not resolve: the value is still a narrowed array
    // like its receiver, never ⊥.
    return preserved == null || preserved.isEmpty() ? null : preserved;
  }

  /**
   * The objects of a receiver that may carry an {@code astype} method, where it holds others too
   * (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>, <a
   * href="https://github.com/wala/ML/issues/1533">wala/ML#1533</a>). Only such an object reaches
   * this body through {@code x.astype}; at run time the read raises for the others. A merged
   * receiver, such as a helper's parameter that an array and a tensor both reach, holds them too.
   * An object of a type of {@link #WITHOUT_ASTYPE} carries no such method, and a {@code tf.Tensor}
   * carries it only where the program may run with NumPy behavior enabled ({@link NumpyBehavior}).
   *
   * <p>A key for points-to clients only is no value, with or without the method: the filter keeps
   * it as the unfiltered receiver holds it, and it decides nothing.
   *
   * @param builder The builder.
   * @param receiver The receiver's objects.
   * @return The objects that may carry the method, with the receiver's keys for points-to clients
   *     only, or {@code null} when every other object may carry it or none does, which tells
   *     nothing.
   */
  private OrdinalSet<InstanceKey> carryingAstype(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> receiver) {
    if (receiver == null || receiver.isEmpty()) return null;
    List<InstanceKey> kept = new ArrayList<>();
    boolean carries = false;
    boolean lacking = false;

    for (InstanceKey object : receiver) {
      if (isClientOnlyKey(object)) {
        kept.add(object);
        continue;
      }

      if (this.mayCarryAstype(builder, object)) {
        kept.add(object);
        carries = true;
      } else lacking = true;
    }

    if (!lacking || !carries) return null;
    return OrdinalSet.toOrdinalSet(kept, builder.getPointerAnalysis().getInstanceKeyMapping());
  }

  /**
   * Whether an object may carry an {@code astype} method: not one of a type of {@link
   * #WITHOUT_ASTYPE}, and a {@code tf.Tensor} only where the program may run with NumPy behavior
   * enabled ({@link NumpyBehavior}).
   *
   * @param builder The builder.
   * @param object The object.
   * @return {@code true} iff the object may carry the method.
   */
  private boolean mayCarryAstype(PropagationCallGraphBuilder builder, InstanceKey object) {
    if (object.concreteType() == null) return true;
    TypeReference type = object.concreteType().getReference();

    if (WITHOUT_ASTYPE.contains(type)) return false;

    // The anchor's node runs where the call does: the caller's frame for a source anchor, and the
    // operation's body, which the same processes reach, for a manual one.
    if (type.equals(TensorFlowTypes.TENSOR_TYPE))
      return NumpyBehavior.mayBeEnabled(builder, this.getNode());
    return true;
  }

  /**
   * The types whose instances have no {@code astype} method, whether or not the program enables
   * NumPy behavior: a {@code tf_sparse} {@code SparseMatrix}, which converts its values with {@code
   * cast_value} instead, and a {@code tf.Variable} and a {@code tf.SparseTensor}, which NumPy
   * behavior leaves without NumPy's methods.
   */
  private static final Set<TypeReference> WITHOUT_ASTYPE =
      Set.of(
          TfSparseTypes.SPARSE_MATRIX_TYPE,
          TensorFlowTypes.VARIABLES_VARIABLE,
          TensorFlowTypes.SPARSE_TENSOR_TYPE);

  private int getReceiverVn() {
    com.ibm.wala.cast.python.ssa.PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      int funcVn = call.getUse(0);
      SSAInstruction funcDef = getNode().getDU().getDef(funcVn);
      if (funcDef instanceof PythonPropertyRead) {
        return ((PythonPropertyRead) funcDef).getObjectRef();
      }
    }
    return getArgumentValueNumber(RECEIVER_PARAMETER_POSITION);
  }

  /**
   * The dtype comes from the {@code dtype} argument, read through the declarative hooks below so
   * that the caller-aware machinery resolves it; this method is only the fallback for when that
   * argument does not resolve.
   *
   * <p>It used to read {@code getArgumentValueNumber(0)}, which resolves a value number against
   * <em>this generator's own node</em> rather than against the call's arguments. For the
   * source-anchored path that node is the caller's body, so the read landed on the caller's formal
   * parameters, found nothing, and fell through to a hard-coded {@code FLOAT32}. Since a narrowing
   * to float32 is also the commonest one, the fallback agreed with the truth exactly often enough
   * to look like inference; every other target ({@code astype(np.int32)} and friends) was reported
   * as a confident float32 (wala/ML#849).
   *
   * <p>The argument that most often does not resolve is another array's {@code .dtype}, {@code
   * w.astype(x.dtype)}, whose points-to set is empty because the attribute read allocates nothing.
   * It is recovered from the array the attribute is read off, as {@link Cast} recovers {@code
   * tf.cast(x, y.dtype)} (wala/ML#686).
   *
   * <p>{@code astype} requires a dtype at runtime, so a dtype that still does not resolve means the
   * analysis could not read it, not that there is a default to supply. It degrades to ⊤
   * accordingly.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dtypes of the array whose {@code .dtype} is the argument, or {@link DType#UNKNOWN},
   *     singleton.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // A source anchor holds the call in its own frame, which is where the attribute read is; the
    // callers of that frame pass nothing of this call. A manual anchor, the operation's synthetic
    // body, has no call of its own and finds it among its callers.
    Set<DType> viaAttribute =
        this.getInvokeInstruction() != null
            ? this.getDTypeFromDTypeAttributeArgument(
                builder,
                this.getNode(),
                this.getInvokeInstruction(),
                this.getDTypeParameterPosition(),
                this.getDTypeParameterName())
            : this.getDTypeFromDTypeAttributeArgument(
                builder, this.getDTypeParameterPosition(), this.getDTypeParameterName());
    if (viaAttribute != null && !viaAttribute.isEmpty()) return viaAttribute;
    return EnumSet.of(DType.UNKNOWN);
  }

  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  /**
   * The dtype is the only bindable argument of the method form: the array is the receiver, so the
   * dtype sits at position 0 after {@code self}, matching {@code numpy/ndarray/astype}'s {@code
   * self dtype} layout. Declaring both the position and the name lets the base class resolve either
   * spelling, {@code astype(np.int32)} and {@code astype(dtype=np.int32)}.
   */
  @Override
  protected int getDTypeParameterPosition() {
    return 0;
  }

  @Override
  protected String getDTypeParameterName() {
    return "dtype";
  }

  /**
   * Returns the producing library of the modeled value, which follows the receiver (wala/ML#724,
   * wala/ML#983): an ndarray's {@code astype} returns an ndarray, and a {@code tf.Tensor}'s, which
   * exists only under NumPy behavior, returns a {@code Tensor}. Only the receiver's objects that
   * may carry the method count, and an object of the tensor type counts as a tensor only where the
   * program may run with NumPy behavior enabled. A receiver that does not resolve reads as an
   * ndarray, the method's owner in every case but that opt-in.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@link TensorOrigin#TENSORFLOW} for a tensor among the receiver's objects where NumPy
   *     behavior may be enabled and {@link TensorOrigin#NUMPY} for any other, or {@link
   *     TensorOrigin#NUMPY}, singleton, when none resolves.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    // A source anchor holds the call, and with it the receiver, in its own frame; a manual anchor
    // finds the receiver at the calls dispatching to its body.
    int receiverVn = this.getInvokeInstruction() != null ? this.getReceiverVn() : -1;
    OrdinalSet<InstanceKey> receiver =
        receiverVn > 0
            ? builder
                .getPointerAnalysis()
                .getPointsToSet(builder.getPointerKeyForLocal(this.getNode(), receiverVn))
            : this.getArgumentPointsToSet(builder, RECEIVER_PARAMETER_POSITION, null);
    OrdinalSet<InstanceKey> carrying = this.carryingAstype(builder, receiver);
    if (carrying != null) receiver = carrying;

    Set<TensorOrigin> ret = EnumSet.noneOf(TensorOrigin.class);
    if (receiver != null)
      for (InstanceKey object : excludeClientOnlyKeys(receiver))
        // A tensor carries the method only under NumPy behavior. An object of the tensor type that
        // reaches the call elsewhere is no tensor at run time, as a Keras `predict` output was
        // before wala/ML#1535, and the method's owner is an ndarray.
        ret.add(
            object.concreteType() != null
                    && object.concreteType().getReference().equals(TensorFlowTypes.TENSOR_TYPE)
                    && this.mayCarryAstype(builder, object)
                ? TensorOrigin.TENSORFLOW
                : TensorOrigin.NUMPY);
    LOGGER.fine(() -> "AstypeOperation.getOrigins: " + describe(source) + " -> " + ret + ".");
    return ret.isEmpty() ? EnumSet.of(TensorOrigin.NUMPY) : ret;
  }
}
