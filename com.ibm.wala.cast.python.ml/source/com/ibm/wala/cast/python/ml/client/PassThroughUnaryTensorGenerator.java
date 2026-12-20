package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.getReceiverValueNumber;

import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Common base for tensor generators that produce a fresh tensor with the same shape as a single
 * input argument, and (for the ops currently using this base) the same dtype. Currently extended by
 * {@link Exp}, {@link Rsqrt}, and {@link LogSoftmax}. {@link Identity} and {@link StopGradient}
 * (added in PR #202) follow the same pattern by hand and should be refactored onto this base once
 * #202 lands. The base is intended for shape-preserving unary ops more broadly — including
 * additional real-input element-wise unary math ({@code tf.math.tanh}) and shape-preserving
 * normalizers ({@code tf.math.l2_normalize}) — but those generators don't yet extend this base. See
 * wala/ML#449 (Tier 1 + Tier 2).
 *
 * <p>Note on dtype: TensorFlow has unary ops that are shape-preserving but <em>not</em>
 * dtype-preserving for some input dtypes — e.g., {@code tf.math.abs} returns a real dtype when
 * given a complex input. Such ops should not extend this base directly; they need their own dtype
 * logic or a more specialized base. The current subclasses are all dtype-preserving for the inputs
 * they accept.
 *
 * <p>Subclasses identify the input argument via {@link #getInputParameterPosition()} and {@link
 * #getInputParameterName()}; everything else is shared. The arg-resolution itself uses the same
 * PTS-first-with-caller-walk-fallback pattern as {@link Sigmoid} (which predates this base and
 * still has its own copy — left untouched here to keep this change reviewable; refactoring {@code
 * Sigmoid}/{@code Identity}/{@code StopGradient} onto this base is a clean follow-up once {@code
 * #202} lands).
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public abstract class PassThroughUnaryTensorGenerator extends TensorGenerator {

  private static final Logger LOGGER =
      Logger.getLogger(PassThroughUnaryTensorGenerator.class.getName());

  /**
   * Constructs from a caller-side {@link PointsToSetVariable}.
   *
   * @param source The {@link PointsToSetVariable} whose defining instruction is the invoke.
   */
  protected PassThroughUnaryTensorGenerator(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected PassThroughUnaryTensorGenerator(CGNode node) {
    super(node);
  }

  /**
   * Positional index of the input argument, <em>excluding</em> the modeled {@code self} receiver.
   * Almost always {@code 0} (the first user-facing positional after {@code self}).
   *
   * <p>Default is {@link #UNDEFINED_PARAMETER_POSITION}, signalling "no input arg" — appropriate
   * <em>only</em> for subclasses that override both {@link #getDefaultShapes} and {@link
   * #getDefaultDTypes} entirely and never reach {@link #shapesOfArg} / {@link #dtypesOfArg}. If the
   * parent's default methods <em>are</em> reached with an undefined position, that's a
   * misconfiguration: throw {@link IllegalStateException} rather than silently producing ⊤.
   *
   * @return The input arg's positional index, or {@link #UNDEFINED_PARAMETER_POSITION} if the
   *     subclass doesn't read from an input argument.
   */
  protected int getInputParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  /**
   * Keyword name of the input argument as declared in the XML (e.g. {@code "x"}, {@code "input"},
   * {@code "logits"}). Used for keyword-argument resolution when the call site uses kwargs.
   *
   * <p>Default is {@code null}, signalling "no input arg" — see {@link
   * #getInputParameterPosition()} for when this default is appropriate.
   *
   * @return The input arg's keyword name, or {@code null} if the subclass doesn't read from an
   *     input argument.
   */
  protected String getInputParameterName() {
    return null;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return shapesOfArg(builder, getInputParameterPosition(), getInputParameterName());
  }

  /**
   * Identity record path for the pass-through family (wala/ML#718): the input argument's {@link
   * ShapeResult} passes through unchanged, so a partially resolvable input keeps its members with
   * the remainder marked. A subclass that transforms shapes (an override of {@link
   * #getDefaultShapes}) MUST also override this method — either with the member-wise transform over
   * {@code members()} or with the collapse-safe {@code
   * ShapeResult.fromLegacy(this.getDefaultShapes(builder))} — since this identity default would
   * otherwise bypass the transform for record consumers.
   *
   * @param builder The propagation call graph builder.
   * @return The input argument's resolution result.
   */
  @Override
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    return shapeResultOfArg(builder, getInputParameterPosition(), getInputParameterName());
  }

  /**
   * Routes the generator's output-shape resolution through {@link #getDefaultShapeResult} (this
   * family has no {@code shape} parameter), so partial results cross the generator boundary
   * (wala/ML#718).
   *
   * @param builder The propagation call graph builder.
   * @return The resolution result.
   */
  @Override
  protected ShapeResult getShapeResult(PropagationCallGraphBuilder builder) {
    return this.getDefaultShapeResult(builder);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> dtypes = dtypesOfArg(builder, getInputParameterPosition(), getInputParameterName());
    return dtypes == null || dtypes.isEmpty() ? EnumSet.of(DType.UNKNOWN) : dtypes;
  }

  /**
   * The type-determining operand is the input argument, located caller-side: the source is the
   * synthetic summary's return value, so each caller's invoke supplies its own operand value number
   * in that caller's frame (wala/ML#736). This family's base shape composition forwards the input's
   * shapes unchanged, so the feed is {@link TypeFeedKind#PASS_THROUGH}; a subclass that overrides
   * the shape composition (its result shape differs from its input's) must override this to {@link
   * #getTypeFeed(PropagationCallGraphBuilder, TypeFeedKind)} with {@link TypeFeedKind#DTYPE_ONLY}
   * (wala/ML#682).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The pass-through feed over the caller-side input keys, or {@code null} when none is
   *     located or the input position is undefined.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return this.getTypeFeed(builder, TypeFeedKind.PASS_THROUGH);
  }

  /**
   * Kind-parameterized core of {@link #getTypeFeed(PropagationCallGraphBuilder)}, for the
   * shape-transforming subclasses that keep the operand walk but demote the feed to {@link
   * TypeFeedKind#DTYPE_ONLY} (wala/ML#682).
   *
   * <p>An input taken from the receiver resolves through {@link
   * com.ibm.wala.cast.python.util.Util#getReceiverValueNumber} rather than by positional index
   * (wala/ML#898). The {@code position} channel carries sentinels alongside real indices, and the
   * arity guard below cannot screen a negative one: both of its sides shift together, so {@code
   * position + 2} is non-positive exactly when {@code position + 1} is an invalid use index. A
   * receiver-positioned generator therefore reached {@code getUse(-1)} and threw, rather than
   * degrading. Mirrors the guarded structure {@link TensorGenerator} already uses when resolving an
   * argument by position.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param kind The composition kind to declare.
   * @return The feed over the caller-side input keys, or {@code null} when none is located or the
   *     input position is undefined.
   */
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder, TypeFeedKind kind) {
    return this.feedOverInput(builder, kind, null);
  }

  /**
   * Rule-carrying counterpart of {@link #getTypeFeed(PropagationCallGraphBuilder, TypeFeedKind)}
   * (wala/ML#905): a {@link TypeFeedKind#TRANSFORM} feed over the same caller-side input keys,
   * applying the generator's own per-input-shape rule to the input's dataflow state.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param transform The generator's rule, never {@code null}.
   * @return The feed, or {@code null} when no input key is located or the input position is
   *     undefined.
   */
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder, ShapeTransform transform) {
    return this.feedOverInput(builder, TypeFeedKind.TRANSFORM, transform);
  }

  /**
   * The one construction path behind both {@code getTypeFeed} overloads: a feed of the given kind
   * over the caller-side pointer keys of this generator's input argument, one per anchoring
   * invocation, in caller order.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param kind The composition kind.
   * @param transform The rule for {@link TypeFeedKind#TRANSFORM}, {@code null} for every other
   *     kind.
   * @return The feed, or {@code null} when no input key is located or the input position is
   *     undefined.
   */
  private TypeFeed feedOverInput(
      PropagationCallGraphBuilder builder, TypeFeedKind kind, ShapeTransform transform) {
    int position = getInputParameterPosition();
    if (position == UNDEFINED_PARAMETER_POSITION) return null;
    int ownInput = this.inputInOwnFrame(builder, position);
    if (ownInput > 0)
      return new TypeFeed(
          kind,
          List.of(
              builder
                  .getPointerAnalysis()
                  .getHeapModel()
                  .getPointerKeyForLocal(this.getNode(), ownInput)),
          transform);
    Set<PointerKey> ret = new LinkedHashSet<>();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction invoke = (PythonInvokeInstruction) callerInvoke.snd;
      int argValueNumber;
      if (position == RECEIVER_PARAMETER_POSITION) {
        argValueNumber = getReceiverValueNumber(callerInvoke.fst, invoke);
        if (argValueNumber < 0) continue; // The callee is not a method or attribute read.
      } else {
        // Any other negative position names no argument; a non-negative one starts at use 1,
        // since use 0 is the function object.
        if (position < 0) continue;
        if (invoke.getNumberOfPositionalParameters() >= position + 2)
          argValueNumber = invoke.getUse(position + 1);
        else {
          // The input passed by keyword (`data=...`), which the points-to reads already resolve,
          // so the feed resolves it too rather than leaving a dataflow-typed input unfed.
          String name = getInputParameterName();
          if (name == null || !invoke.getKeywords().contains(name)) continue;
          argValueNumber = invoke.getUse(name);
        }
      }
      ret.add(
          builder
              .getPointerAnalysis()
              .getHeapModel()
              .getPointerKeyForLocal(callerInvoke.fst, argValueNumber));
    }
    return ret.isEmpty() ? null : new TypeFeed(kind, new ArrayList<>(ret), transform);
  }

  /**
   * The input's value number in the generator's own frame, for an operation that has no call-graph
   * target: a call such as {@code t.numpy()}, or a property read such as {@code x.T}, in program
   * code. Such a generator's node is the frame holding the operation, so the invocations of that
   * node, which {@link #feedOverInput} otherwise reads the input from, are calls of the enclosing
   * function and pass no operand of this operation. The input is read off the operation itself. A
   * call that may reach a program function is left to the invocation walk, since its result is that
   * function's, and the call's own operands need not be this generator's input.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param position The input's position, {@link #RECEIVER_PARAMETER_POSITION} for the receiver.
   * @return The input's value number in {@link #getNode()}, or -1 when the source is not defined
   *     there by such an operation, as for a summarized operation's synthetic body.
   */
  private int inputInOwnFrame(PropagationCallGraphBuilder builder, int position) {
    CGNode node = this.getNode();
    if (this.getSource() == null
        || !(node.getMethod() instanceof AstMethod)
        || !(this.getSource().getPointerKey() instanceof LocalPointerKey local)
        || !local.getNode().equals(node)
        || node.getDU() == null) return -1;
    SSAInstruction def = node.getDU().getDef(local.getValueNumber());
    if (def instanceof PythonInvokeInstruction call) {
      for (CGNode target : builder.getCallGraph().getPossibleTargets(node, call.getCallSite()))
        if (target.getMethod() instanceof AstMethod) return -1;
      if (position == RECEIVER_PARAMETER_POSITION) return getReceiverValueNumber(node, call);
      if (position < 0) return -1;
      if (call.getNumberOfPositionalParameters() >= position + 2) return call.getUse(position + 1);
      String name = getInputParameterName();
      return name != null && call.getKeywords().contains(name) ? call.getUse(name) : -1;
    }
    if (def instanceof PythonPropertyRead read && position == RECEIVER_PARAMETER_POSITION)
      return read.getObjectRef();
    return -1;
  }

  /**
   * PTS-first arg-shape resolver with caller-walk fallback. Mirrors {@link Sigmoid#shapesOfArg}.
   *
   * <p>Visible to subclasses that compute their output shape from more than one input argument
   * (e.g. {@link UnsortedSegmentReduction}, which reads both its {@code data} and {@code
   * segment_ids} arguments) and so cannot rely on the single-input {@link #getDefaultShapes}.
   *
   * @param builder The propagation call graph builder.
   * @param paramPos The positional index of the arg.
   * @param paramName The keyword parameter name.
   * @return The resolved shapes, or {@code null} if neither path recovers.
   */
  protected Set<List<Dimension<?>>> shapesOfArg(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    return this.shapeResultOfArg(builder, paramPos, paramName).toLegacy();
  }

  /**
   * Record-carrying core of {@link #shapesOfArg} (wala/ML#718): a partially resolvable input keeps
   * its members with the remainder marked, first over the argument's points-to union and, when that
   * has no members, over the per-context caller walk.
   *
   * @param builder The propagation call graph builder.
   * @param paramPos The positional index of the arg.
   * @param paramName The keyword parameter name.
   * @return The resolution result.
   */
  protected ShapeResult shapeResultOfArg(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    if (paramPos == UNDEFINED_PARAMETER_POSITION)
      throw new IllegalStateException(
          getClass().getSimpleName()
              + " uses "
              + PassThroughUnaryTensorGenerator.class.getSimpleName()
              + "'s default getDefaultShapes (which reads from the input arg) but did not"
              + " override getInputParameterPosition. Either override the input-arg getters or"
              + " override getDefaultShapes entirely.");
    ShapeResult fromValue = ShapeResult.unknown();
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, paramPos, paramName);
    if (pts != null && !pts.isEmpty()) {
      // An input that is exactly the None constant is positive evidence that this call cannot
      // execute (an arm guarded by `if x is not None:` with x None), so the result is no tensor
      // (wala/ML#961): infeasible-arm pruning in the wala/ML#746 sense, decided per context. An
      // EMPTY set is no evidence and stays on the ordinary route.
      if (inputRaisesOnNone() && allNullConstants(pts)) return ShapeResult.bottom();
      OrdinalSet<InstanceKey> accepted = this.acceptedInputs(builder, pts);
      if (accepted != pts) {
        // An input the operation refuses yields no result, so the result is made of the others
        // alone, and of none when every input is refused; the caller walk, which reads every
        // input, would add the refused ones back.
        if (accepted.isEmpty()) return ShapeResult.bottom();
        fromValue = this.getShapeResultOfValue(builder, accepted, true);
        if (!fromValue.members().isEmpty()) return fromValue;
      } else {
        // Exact mode (wala/ML#716): the generator asserts an output shape computed from "the"
        // input shape, so a partial union here would overclaim.
        fromValue = this.getShapeResultOfValue(builder, pts, true);
        if (!fromValue.members().isEmpty() && !fromValue.hasUnknown()) return fromValue;
      }
    }
    // An incomplete points-to union commonly reflects context collapse, so the per-context
    // caller walk is preferred; the union's resolvable members are the floor when the walk
    // fails (wala/ML#716, wala/ML#718).
    ShapeResult viaCallers = this.getArgumentShapeResultViaCallers(builder, paramPos, paramName);
    if (!viaCallers.members().isEmpty()) return viaCallers;
    return fromValue.members().isEmpty() ? viaCallers : fromValue;
  }

  /**
   * The input's objects this operation accepts: those it does not refuse by raising (<a
   * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). A refused object yields no
   * result, so the result's type is read off the others alone.
   *
   * @param builder The propagation call graph builder.
   * @param inputs The input's objects, not empty.
   * @return The accepted objects: {@code inputs} itself when the operation refuses none of them.
   */
  protected OrdinalSet<InstanceKey> acceptedInputs(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> inputs) {
    return inputs;
  }

  /**
   * Whether this operation raises when its input (the argument at {@link
   * #getInputParameterPosition}) is {@code None}, so that an input whose points-to set is exactly
   * the None constant reads as no tensor (wala/ML#961). {@code true} for a required tensor input,
   * the common case; an operation whose input may legitimately be {@code None} overrides with
   * {@code false}, and its None-only input keeps the ordinary route.
   *
   * @return {@code true} iff a {@code None} input cannot execute this operation.
   */
  protected boolean inputRaisesOnNone() {
    return true;
  }

  /**
   * Whether the input may be a Python number, list or tuple, which the two libraries convert to
   * arrays of different dtypes (wala/ML#1309): TensorFlow makes {@code int32} of a Python integer
   * and {@code float32} of a Python float, and NumPy makes {@code int64} and {@code float64}. This
   * family's dtype read is TensorFlow's, so a generator for a NumPy function does not use it for
   * such an input. The generator has an input position.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the argument read.
   * @return {@code true} iff a member of the input's points-to set is a number, a list or a tuple,
   *     or the input is a Python number of unknown value, such as the result of the {@code float}
   *     or {@code int} builtin, which a value reader reads as having no members.
   */
  protected boolean inputMayBePythonNumberOrSequence(PropagationCallGraphBuilder builder) {
    DType builtin =
        this.getArgumentScalarDType(builder, getInputParameterPosition(), getInputParameterName());
    // A Python `bool` is a boolean in both libraries.
    if (builtin != null && builtin != DType.BOOL) return true;
    for (InstanceKey ik :
        this.getArgumentPointsToSet(
            builder, getInputParameterPosition(), getInputParameterName())) {
      if (ik instanceof ConstantKey) {
        if (((ConstantKey<?>) ik).getValue() instanceof Number) return true;
        continue;
      }
      TypeReference reference = ik.concreteType().getReference();
      if (reference.equals(list) || reference.equals(tuple)) return true;
    }
    return false;
  }

  /**
   * Whether this operation cannot execute because its input is exactly the None constant
   * (wala/ML#962): the wala/ML#961 predicate, read from this generator's own frame (a manual anchor
   * resolves the argument through its callers, so a producer node shared by a None-passing caller
   * and a tensor-passing caller sees both and answers {@code false}, the conservative verdict).
   * {@code false} for an operation whose input may legitimately be None.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the argument read.
   * @return {@code true} iff the input's points-to set is non-empty and holds only the None
   *     constant and this operation raises on None.
   */
  public boolean inputIsNoneOnly(PropagationCallGraphBuilder builder) {
    if (!inputRaisesOnNone() || getInputParameterPosition() == UNDEFINED_PARAMETER_POSITION)
      return false;
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, getInputParameterPosition(), getInputParameterName());
    LOGGER.fine(() -> "wala/ML#962 inputIsNoneOnly node=" + this.getNode() + " pts=" + pts);
    return pts != null && !pts.isEmpty() && allNullConstants(pts);
  }

  /**
   * Dtype counterpart of {@link #shapesOfArg}. Protected so multi-input subclasses can consult
   * inputs beyond the primary one (wala/ML#737).
   *
   * @param builder The propagation call graph builder.
   * @param paramPos The positional index of the arg.
   * @param paramName The keyword parameter name.
   * @return The resolved dtypes, or {@code null} if neither path recovers.
   */
  protected Set<DType> dtypesOfArg(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    if (paramPos == UNDEFINED_PARAMETER_POSITION)
      throw new IllegalStateException(
          getClass().getSimpleName()
              + " uses "
              + PassThroughUnaryTensorGenerator.class.getSimpleName()
              + "'s default getDefaultDTypes (which reads from the input arg) but did not"
              + " override getInputParameterPosition. Either override the input-arg getters or"
              + " override getDefaultDTypes entirely.");
    // A key read of a comprehension-built dict, read per key ahead of its points-to set, which
    // joins every key's value (wala/ML#1071, wala/ML#1190).
    Set<DType> keyRead =
        this.comprehensionReadDTypes(
            builder, this.argumentValueNumberIfAny(builder, paramPos, paramName));
    if (keyRead != null && !keyRead.isEmpty()) return keyRead;
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, paramPos, paramName);
    if (pts != null && !pts.isEmpty()) {
      // The shape read's twin (wala/ML#961): a None-only input yields no tensor on this axis too,
      // so the two axes agree on ⊥.
      if (inputRaisesOnNone() && allNullConstants(pts)) return Collections.emptySet();
      OrdinalSet<InstanceKey> accepted = this.acceptedInputs(builder, pts);
      // The shape read's twin: every input refused, no tensor.
      if (accepted.isEmpty()) return Collections.emptySet();
      Set<DType> dtypes = this.getDTypesOfValue(builder, accepted);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
      if (accepted != pts) return dtypes;
    }
    return this.getArgumentDTypesViaCallers(builder, paramPos, paramName);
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
