package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.ml.util.TensorShapeUtil.areBroadcastable;
import static com.ibm.wala.cast.python.ml.util.TensorShapeUtil.getBroadcastedShapes;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;
import static java.util.Collections.emptyList;
import static java.util.Collections.singleton;
import static java.util.logging.Logger.getLogger;

import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.python.ml.client.SparseMatrixOperands.Share;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * A representation of an element-wise operation in TensorFlow.
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/multiply">tf.multiply</a>.
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class ElementWiseOperation extends TensorGenerator implements OperandDTypeCoercing {

  private static final Logger LOGGER = getLogger(ElementWiseOperation.class.getName());

  protected enum Parameters {
    X,
    Y,
    NAME;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected ElementWiseOperation(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs an {@code ElementWiseOperation} anchored to a manual node (e.g. the {@code
   * tf.multiply.do()} synthetic method), for producer delegation when the result's points-to chain
   * is implicit (wala/ML#718).
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected ElementWiseOperation(CGNode node) {
    super(node);
  }

  /**
   * An operator with a {@code tf_sparse} {@code SparseMatrix} operand gives another {@code
   * SparseMatrix}, so its result is sparse (wala/ML#1418).
   */
  @Override
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    Set<TensorType> types = super.getTensorTypes(builder);
    SSABinaryOpInstruction binop = this.getBinaryOpInstruction();
    if (binop == null) return types;
    Share x = SparseMatrixOperands.share(builder, this.getNode(), binop.getUse(0));
    Share y = SparseMatrixOperands.share(builder, this.getNode(), binop.getUse(1));
    Share sparse =
        x == Share.ALL || y == Share.ALL
            ? Share.ALL
            : x == Share.SOME || y == Share.SOME ? Share.SOME : Share.NONE;
    return SparseMatrixOperands.withLayout(types, sparse);
  }

  protected int getXParameterPosition() {
    return Parameters.X.getIndex();
  }

  protected String getXParameterName() {
    return Parameters.X.getName();
  }

  protected int getXArgumentValueNumber(PropagationCallGraphBuilder builder) {
    if (this.source != null && this.source.getPointerKey() instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) this.source.getPointerKey();
      SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
      if (def instanceof SSABinaryOpInstruction) {
        return def.getUse(0);
      }
    }
    return this.getArgumentValueNumber(
        builder, this.getXParameterPosition(), this.getXParameterName(), false);
  }

  protected int getYParameterPosition() {
    return Parameters.Y.getIndex();
  }

  protected String getYParameterName() {
    return Parameters.Y.getName();
  }

  protected int getYArgumentValueNumber(PropagationCallGraphBuilder builder) {
    if (this.source != null && this.source.getPointerKey() instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) this.source.getPointerKey();
      SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
      if (def instanceof SSABinaryOpInstruction) {
        return def.getUse(1);
      }
    }
    return this.getArgumentValueNumber(
        builder, this.getYParameterPosition(), this.getYParameterName(), false);
  }

  /**
   * Returns the origin of a binary operator's result by classifying its operands (wala/ML#724).
   * Runtime binary-operator dispatch decides the result's origin: {@code ndarray + ndarray} stays
   * numpy, any TensorFlow operand makes the operation a TensorFlow one and the result a {@code
   * tf.Tensor}, and otherwise a parameter operand makes the traced operator a TensorFlow op whose
   * result is the frame's symbolic value (wala/ML#726). Each non-parameter operand classifies
   * through its producing generator (via {@link TensorGeneratorFactory#getGenerator}), recursing
   * structurally through nested binary operators (whose results have no points-to set to dispatch
   * on); a statically opaque scalar operand is skipped, since it keeps the tensor operand's
   * library. An operand without origin evidence contributes {@link TensorOrigin#TENSORFLOW},
   * preserving the pre-wala/ML#724 reading where the analysis cannot prove numpy provenance.
   *
   * <p>A manual anchor models a TensorFlow API call ({@code tf.multiply.do()} etc.), so the default
   * applies there.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The producing libraries of the operation's result.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    if (this.source == null || !(this.source.getPointerKey() instanceof LocalPointerKey))
      return super.getOrigins(builder);
    LocalPointerKey lpk = (LocalPointerKey) this.source.getPointerKey();
    SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
    if (!(def instanceof SSABinaryOpInstruction)) return super.getOrigins(builder);
    return this.getBinaryOperationOrigins(builder, lpk.getNode(), (SSABinaryOpInstruction) def);
  }

  /**
   * Classifies a binary operator's result by the per-execution dispatch product of its operands'
   * origins: an execution pairing a TensorFlow operand with anything yields a TensorFlow result, a
   * parameter operand paired with anything but TensorFlow yields the hybridization frame's symbolic
   * value, and only a numpy-with-numpy pairing yields an ndarray. The product is more precise than
   * a plain union: {@code {NUMPY} + {TENSORFLOW}} is {@code {TENSORFLOW}}, while {@code {NUMPY} +
   * {NUMPY, TENSORFLOW}} keeps both.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the operator.
   * @param binop The binary operator instruction.
   * @return The origins of the operator's result.
   */
  private Set<TensorOrigin> getBinaryOperationOrigins(
      PropagationCallGraphBuilder builder, CGNode node, SSABinaryOpInstruction binop) {
    Set<TensorOrigin> x = this.getOperandOrigins(builder, node, binop.getUse(0));
    Set<TensorOrigin> y = this.getOperandOrigins(builder, node, binop.getUse(1));

    // A scalar (or otherwise skipped) operand keeps the other operand's origins.
    if (x == null && y == null) return EnumSet.of(TensorOrigin.TENSORFLOW);
    if (x == null) return y;
    if (y == null) return x;

    Set<TensorOrigin> ret = EnumSet.noneOf(TensorOrigin.class);
    for (TensorOrigin ox : x) for (TensorOrigin oy : y) ret.add(getDispatchedOrigin(ox, oy));
    return ret;
  }

  /**
   * Returns the origin a binary operator's runtime dispatch assigns to one pairing of operand
   * origins, under the dominance order {@link TensorOrigin#TENSORFLOW} &gt; {@link
   * TensorOrigin#PARAMETER} &gt; {@link TensorOrigin#NUMPY}: any TensorFlow operand makes the
   * operation a TensorFlow one and the result a {@code tf.Tensor}; otherwise a parameter operand
   * makes the traced operator a TensorFlow op whose result is the frame's symbolic value
   * (wala/ML#726); only numpy with numpy stays an ndarray.
   *
   * @param x One operand's origin.
   * @param y The other operand's origin.
   * @return The origin of the operator's result for this pairing.
   */
  private static TensorOrigin getDispatchedOrigin(TensorOrigin x, TensorOrigin y) {
    if (x == TensorOrigin.TENSORFLOW || y == TensorOrigin.TENSORFLOW)
      return TensorOrigin.TENSORFLOW;
    if (x == TensorOrigin.PARAMETER || y == TensorOrigin.PARAMETER) return TensorOrigin.PARAMETER;
    return TensorOrigin.NUMPY;
  }

  /**
   * Per-thread set of the operands whose origins are currently being classified.
   *
   * <p>Breaks unbounded recursion on a loop-carried elementwise chain ({@code x = x * a} in a
   * loop): the operand's creator walk stops at the loop body's own binary operator (see {@code
   * findCreator}'s binary-op stop, wala/ML#396), whose origin classification revisits the operand.
   * On re-entry the operand contributes no evidence, and the chain's other operand decides,
   * mirroring the wala/ML#599 cycle break.
   */
  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> OPERAND_ORIGINS_IN_PROGRESS =
      ThreadLocal.withInitial(HashSetFactory::make);

  /**
   * Returns whether this thread has a {@link #OPERAND_ORIGINS_IN_PROGRESS} frame open.
   *
   * @return {@code true} iff the guard is in progress.
   */
  static boolean guardInProgress() {
    return !OPERAND_ORIGINS_IN_PROGRESS.get().isEmpty();
  }

  /**
   * Classifies one binary-operator operand's origins. A parameter of the defining frame carries the
   * hybridization-frame origin (wala/ML#726): under tracing it is a symbolic tensor whatever its
   * eager feeds, so it classifies as {@link TensorOrigin#PARAMETER} rather than through the
   * creators its call sites feed it. A nested binary operator recurses structurally (its result has
   * no points-to set to dispatch on); any other operand classifies through the generator its
   * points-to chain dispatches to.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the operand.
   * @param vn The operand's value number.
   * @return The operand's origins, or {@code null} when the operand contributes no origin evidence
   *     (a scalar expression, an unresolvable points-to chain, or a cyclic revisit).
   */
  private Set<TensorOrigin> getOperandOrigins(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (this.isScalarExpression(builder, node, vn)) return null;

    if (node.getIR().getSymbolTable().isParameter(vn)) return EnumSet.of(TensorOrigin.PARAMETER);

    Set<Pair<CGNode, Integer>> inProgress = OPERAND_ORIGINS_IN_PROGRESS.get();
    Pair<CGNode, Integer> key = Pair.make(node, vn);
    if (!inProgress.add(key)) {
      noteGuardDecision();
      return null; // cycle: the other operand decides.
    }
    try {
      SSAInstruction def = node.getDU().getDef(vn);
      if (def instanceof SSABinaryOpInstruction)
        return this.getBinaryOperationOrigins(builder, node, (SSABinaryOpInstruction) def);

      PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
      if (builder.getPropagationSystem().isImplicit(pk)) return null;
      PointsToSetVariable operand = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
      if (operand == null) return null;

      TensorGenerator generator;
      try {
        generator = TensorGeneratorFactory.getGenerator(operand, builder);
      } catch (IllegalArgumentException e) {
        return null;
      }
      return generator == null ? null : generator.getOrigins(builder);
    } finally {
      inProgress.remove(key);
    }
  }

  /**
   * Record view of the broadcast (wala/ML#718): when one operand resolves to shape members and the
   * other is a statically opaque <em>scalar expression</em> (e.g. {@code 1.0 /
   * math.sqrt(float(...))}, whose value never resolves), the scalar broadcast preserves the
   * resolved side's shapes exactly, so they stand; the legacy path returned ⊥ and erased the tensor
   * entirely. An opaque co-operand that is not provably scalar keeps the legacy result, since
   * broadcast can change the shape when the opaque side's rank dominates.
   *
   * @param builder The propagation call graph builder.
   * @return The broadcast result.
   */
  @Override
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    if (this.source == null) return this.getManualShapeResult(builder);
    if (this.concatenatesPythonStrings(builder)) return ShapeResult.bottom();
    int xVn = this.getXArgumentValueNumber(builder);
    if (xVn <= 0) return ShapeResult.unknown();
    int yVn = this.getYArgumentValueNumber(builder);
    if (yVn <= 0) return ShapeResult.unknown();
    Set<List<Dimension<?>>> xShapes = this.getOperandShapesBeside(builder, xVn, yVn);
    Set<List<Dimension<?>>> yShapes = this.getOperandShapesBeside(builder, yVn, xVn);

    boolean xHas = xShapes != null && !xShapes.isEmpty();
    boolean yHas = yShapes != null && !yShapes.isEmpty();
    LOGGER.fine(
        () ->
            "EWO record broadcast for source "
                + describe(this.getSource())
                + ": xVn "
                + xVn
                + " shapes "
                + xShapes
                + ", yVn "
                + yVn
                + " shapes "
                + yShapes
                + ".");
    if (xHas != yHas) {
      Set<List<Dimension<?>>> resolved = xHas ? xShapes : yShapes;
      int opaqueVn = xHas ? yVn : xVn;
      if (resolved.stream().anyMatch(dims -> !dims.isEmpty())
          && isScalarExpression(builder, opaqueVn)) return ShapeResult.of(resolved);
    }
    return ShapeResult.fromLegacy(this.getDefaultShapes(builder));
  }

  /**
   * Broadcast resolution for a manually anchored generator (producer delegation to a synthetic op
   * node, e.g. {@code tf.multiply.do()}): the operands resolve through the caller-aware argument
   * machinery, since the value-number-based operand path pairs caller-frame value numbers with the
   * synthetic node's IR (wala/ML#718). The one-sided scalar rule tests the opaque argument per
   * caller frame.
   *
   * @param builder The propagation call graph builder.
   * @return The broadcast result.
   */
  private ShapeResult getManualShapeResult(PropagationCallGraphBuilder builder) {
    ShapeResult x =
        this.manualArgShapeResult(builder, getXParameterPosition(), getXParameterName());
    ShapeResult y =
        this.manualArgShapeResult(builder, getYParameterPosition(), getYParameterName());

    boolean xHas = !x.members().isEmpty();
    boolean yHas = !y.members().isEmpty();
    if (xHas && yHas) {
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      for (List<Dimension<?>> xShape : x.members())
        for (List<Dimension<?>> yShape : y.members())
          if (areBroadcastable(xShape, yShape)) ret.add(getBroadcastedShapes(xShape, yShape));
      return ret.isEmpty()
          ? ShapeResult.unknown()
          : new ShapeResult(ret, x.hasUnknown() || y.hasUnknown());
    }
    if (xHas != yHas) {
      Set<List<Dimension<?>>> resolved = xHas ? x.members() : y.members();
      int opaquePos = xHas ? getYParameterPosition() : getXParameterPosition();
      if (resolved.stream().anyMatch(dims -> !dims.isEmpty())
          && this.isScalarArgumentInAllCallers(builder, opaquePos))
        return new ShapeResult(resolved, x.hasUnknown() || y.hasUnknown());
    }
    return ShapeResult.unknown();
  }

  /**
   * Caller-aware argument-shape resolution for the manual anchoring: the argument's points-to union
   * first (exact), then the per-context caller walk, with the union's members as the floor
   * (wala/ML#716, wala/ML#718).
   *
   * @param builder The propagation call graph builder.
   * @param paramPos The positional index of the arg.
   * @param paramName The keyword parameter name.
   * @return The resolution result.
   */
  private ShapeResult manualArgShapeResult(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    ShapeResult fromValue = ShapeResult.unknown();
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, paramPos, paramName);
    if (pts != null && !pts.isEmpty()) {
      fromValue = this.getShapeResultOfValue(builder, pts, true);
      if (!fromValue.members().isEmpty() && !fromValue.hasUnknown()) return fromValue;
    }
    ShapeResult viaCallers = this.getArgumentShapeResultViaCallers(builder, paramPos, paramName);
    if (!viaCallers.members().isEmpty()) return viaCallers;
    return fromValue.members().isEmpty() ? viaCallers : fromValue;
  }

  /**
   * Whether the argument at the given position is structurally a scalar expression in every caller
   * frame (wala/ML#718).
   *
   * @param builder The propagation call graph builder.
   * @param paramPos The positional index of the arg.
   * @return {@code true} iff every resolvable caller passes a scalar expression.
   */
  private boolean isScalarArgumentInAllCallers(PropagationCallGraphBuilder builder, int paramPos) {
    boolean saw = false;
    for (com.ibm.wala.util.collections.Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
      if (paramPos >= numPosParams) continue;
      int argVn = pyCall.getUse(paramPos + 1);
      if (argVn <= 0) continue;
      saw = true;
      if (!isScalarExpression(builder, callerInvoke.fst, argVn)) return false;
    }
    return saw;
  }

  /**
   * Whether an operand's points-to set, read without the client-only mask, has no member: the
   * analysis knows nothing of the operand (wala/ML#1163).
   *
   * @param builder The propagation call graph builder.
   * @param vn The operand's value number.
   * @return {@code true} iff the operand's points-to set is empty.
   */
  private boolean hasEmptyPointsToSet(PropagationCallGraphBuilder builder, int vn) {
    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(this.getNode(), vn);
    OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(pk);
    return pts == null || pts.isEmpty();
  }

  /**
   * Recognizes a statically opaque scalar expression: a scalar literal, a {@code float(...)} or
   * {@code int(...)} builtin call, a {@code math.<fn>(...)} call, a unary minus, or a binary op
   * whose operands are both scalar expressions (wala/ML#718). The value never resolves (the PA does
   * not fold arithmetic), but its scalarness is structural, so a broadcast against it preserves the
   * tensor operand's shape.
   *
   * @param builder The propagation call graph builder.
   * @param vn The operand's value number.
   * @return {@code true} iff the operand is structurally a Python scalar expression.
   */
  private boolean isScalarExpression(PropagationCallGraphBuilder builder, int vn) {
    return isScalarExpression(builder, this.getNode(), vn);
  }

  /**
   * Node-explicit core of {@link #isScalarExpression(PropagationCallGraphBuilder, int)}, so a
   * manually anchored generator can test an argument in its caller's frame (wala/ML#718).
   *
   * @param builder The propagation call graph builder.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The operand's value number.
   * @return {@code true} iff the operand is structurally a Python scalar expression.
   */
  private boolean isScalarExpression(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return false;
    if (node.getDU() == null || node.getIR() == null) return false;
    if (node.getIR().getSymbolTable().isConstant(vn)) return true;

    // A value whose every points-to member is a numeric constant is a runtime scalar whatever its
    // syntactic form — e.g. a scalar-defaulted parameter like the vendored LayerNormalization's
    // `epsilon=1e-6`, bound to the default's constant by the call trampoline (wala/ML#739).
    PointerKey scalarPk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    // Read without the client-only mask: the type-level key of a numeric Python scalar of unknown
    // value, such as an `int(...)` result, is evidence of a scalar too (wala/ML#1148,
    // wala/ML#1163). A string's key is not, as a string constant is not (wala/ML#1232).
    OrdinalSet<InstanceKey> scalarPts = builder.getPointerAnalysis().getPointsToSet(scalarPk);
    if (scalarPts != null && !scalarPts.isEmpty()) {
      boolean allScalars = true;
      for (InstanceKey ik : scalarPts)
        if (!(Util.isPythonScalarKey(ik) && PythonTypes.isNumeric(ik.concreteType().getReference()))
            && (!(ik instanceof ConstantKey)
                || !(((ConstantKey<?>) ik).getValue() instanceof Number))) {
          allScalars = false;
          break;
        }
      if (allScalars) return true;
    }

    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSABinaryOpInstruction)
      return isScalarExpression(builder, node, def.getUse(0))
          && isScalarExpression(builder, node, def.getUse(1));
    if (def instanceof SSAUnaryOpInstruction)
      return isScalarExpression(builder, node, def.getUse(0));
    // A shape-vector element (e.g. `tf.shape(x)[k]`) is a rank-0 int32 tensor: structurally
    // scalar for broadcast purposes even though it is a runtime tensor, so a broadcast against it
    // preserves the tensor operand's shape. Only the singular element qualifies; a shape-vector
    // slice is rank-1 and must not classify as scalar. See wala/ML#723.
    if (def instanceof PythonPropertyRead) {
      Dimension<?> element =
          this.resolveShapeVectorElementDim(builder, node, node.getIR().getSymbolTable(), vn);
      LOGGER.fine(
          () -> "Shape-vector element check for operand vn " + vn + " resolved: " + element + ".");
      if (element != null) return true;
    }
    if (def instanceof PythonInvokeInstruction) {
      SSAInstruction funcDef = node.getDU().getDef(def.getUse(0));
      if (funcDef instanceof PythonPropertyRead) {
        int objVn = ((PythonPropertyRead) funcDef).getObjectRef();
        SSAInstruction objDef = node.getDU().getDef(objVn);
        // `math.<fn>(...)`: the receiver is the `math` module read.
        if (objDef == null && node.getIR().getSymbolTable().isConstant(objVn)) return false;
        int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
        SymbolTable st = node.getIR().getSymbolTable();
        return st.isStringConstant(memberVn) && isMathScalarFunction(st.getStringValue(memberVn));
      }
      // `float(...)` / `int(...)` builtins resolve to builtin classes.
      Set<CGNode> targets =
          builder
              .getCallGraph()
              .getPossibleTargets(node, ((SSAAbstractInvokeInstruction) def).getCallSite());
      if (targets == null || targets.isEmpty()) return false;
      for (CGNode target : targets) {
        String cls = target.getMethod().getDeclaringClass().getReference().getName().toString();
        if (!cls.equals("Lwala/builtin/float") && !cls.equals("Lwala/builtin/int")) return false;
      }
      return true;
    }
    return false;
  }

  /**
   * Whether the given name is a scalar-returning {@code math}-module function.
   *
   * @param name The attribute name read off the receiver.
   * @return {@code true} for the recognized scalar functions.
   */
  private static boolean isMathScalarFunction(String name) {
    switch (name) {
      case "sqrt":
      case "exp":
      case "log":
      case "log2":
      case "log10":
      case "pow":
      case "floor":
      case "ceil":
      case "fabs":
      case "sin":
      case "cos":
      case "tan":
        return true;
      default:
        return false;
    }
  }

  /**
   * Routes the output-shape resolution through {@link #getDefaultShapeResult} (this generator has
   * no {@code shape} parameter), so partial results cross the generator boundary (wala/ML#718).
   *
   * @param builder The propagation call graph builder.
   * @return The resolution result.
   */
  @Override
  protected ShapeResult getShapeResult(PropagationCallGraphBuilder builder) {
    return this.getDefaultShapeResult(builder);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (this.concatenatesPythonStrings(builder)) return Collections.emptySet();
    // The resulting shape is the broadcasted shape of the shapes of x and y.
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    LOGGER.fine(
        () ->
            "EWO.getDefaultShapes entered with source="
                + describe(this.source)
                + ", node="
                + describe(this.getNode()));

    int xVn = this.getXArgumentValueNumber(builder);
    LOGGER.fine(() -> "EWO.getDefaultShapes xVn: " + xVn);
    if (xVn <= 0) return null;
    int yVn = this.getYArgumentValueNumber(builder);
    LOGGER.fine(() -> "EWO.getDefaultShapes yVn: " + yVn);
    if (yVn <= 0) return null;
    Set<List<Dimension<?>>> xShapes = this.getOperandShapesBeside(builder, xVn, yVn);
    LOGGER.fine(() -> "EWO.getDefaultShapes xShapes: " + xShapes);
    if (xShapes == null) return null;

    Set<List<Dimension<?>>> yShapes = this.getOperandShapesBeside(builder, yVn, xVn);
    LOGGER.fine(() -> "EWO.getDefaultShapes yShapes: " + yShapes);
    if (yShapes == null) return null;

    // One-sided broadcast, mirroring the wala/ML#718 record rule at this layer, which the
    // nested-operand resolution routes through: a statically opaque scalar co-operand preserves
    // the resolved side's shapes. Covers a tf.shape-element co-operand, a rank-0 tensor at
    // runtime (wala/ML#723). Manual anchors resolve arguments caller-side and keep their own
    // scalar rule, so this applies to source-anchored instances only.
    if (this.getSource() != null && xShapes.isEmpty() != yShapes.isEmpty()) {
      Set<List<Dimension<?>>> resolved = xShapes.isEmpty() ? yShapes : xShapes;
      int opaqueVn = xShapes.isEmpty() ? xVn : yVn;
      int resolvedVn = xShapes.isEmpty() ? yVn : xVn;
      // A resolved side that is only scalars is a tensor too where it holds no Python scalar: an
      // element of an array, such as the `numpy.int64` that iterating an `int64` vector gives, is
      // rank 0, and reading its result beside an opaque operand as the empty cross product typed
      // the result as no tensor at all, where an element of unknown shape had read as a tensor. A
      // Python number or string reads as rank 0 too, as does an accumulator such as `txt += ch`
      // that starts from one, so a side holding only those is no tensor on this account
      // (wala/ML#1564). A side that also holds an element, such as an accumulator that starts from
      // `0` and adds elements, or an element or `None`, is a tensor where it is the element
      // (wala/ML#1567).
      if (resolved.stream().anyMatch(dims -> !dims.isEmpty())
          || !this.isPythonNumber(builder, resolvedVn)
              && !this.isScalarLiteral(builder, resolvedVn)
              && !this.holdsOnlyPythonScalars(builder, resolvedVn)) {
        if (this.isScalarExpression(builder, opaqueVn)) return resolved;
        // An operand the analysis knows nothing of, beside a tensor, such as a value read off an
        // unmodeled configuration object: the result is a tensor of unknown shape, since the
        // operand may be a scalar or an array. Reading the empty cross product instead would type
        // it as no tensor at all (wala/ML#1163). An operand whose points-to set holds anything,
        // such as a list in a sequence operation, keeps the cross product.
        // Not in a summary's own body, whose operands are parameters with routinely empty points-to
        // sets while the caller passes a value: there the empty result lets the operation's feed
        // replace it with the operands' types as the dataflow converges.
        if (!this.getNode().getMethod().isWalaSynthetic()
            && this.hasEmptyPointsToSet(builder, opaqueVn)) return null;
      }
    }

    // wala/ML#462: when the operands carry per-context shape unions (e.g., `y_true ∈ {[256],
    // [10000]}` for train vs. test), the cartesian product surfaces cross-context pairs (e.g.,
    // `(256, 10000)`) that would never co-occur at runtime under matched contexts. Discard those
    // silently as analysis-level imprecision; only when *every* pair is non-broadcastable does the
    // result shape degrade to ⊤ below (wala/ML#583).
    List<Dimension<?>> sampleNonBroadcastableX = null;
    List<Dimension<?>> sampleNonBroadcastableY = null;
    for (List<Dimension<?>> xShape : xShapes)
      for (List<Dimension<?>> yShape : yShapes)
        if (areBroadcastable(xShape, yShape)) {
          ret.add(getBroadcastedShapes(xShape, yShape));
        } else {
          if (sampleNonBroadcastableX == null) {
            sampleNonBroadcastableX = xShape;
            sampleNonBroadcastableY = yShape;
          }
          LOGGER.fine(
              () ->
                  "EWO.getDefaultShapes: discarding non-broadcastable cross-pair: "
                      + xShape
                      + " vs. "
                      + yShape);
        }

    if (ret.isEmpty() && sampleNonBroadcastableX != null) {
      /*
       * https://github.com/wala/ML/issues/583: every operand-shape pair is non-broadcastable.
       * This is usually a context-collapse artifact (e.g. `accuracy(y_pred, y_true)` analyzed with
       * `[256]` from training and `[10000]` from test, whose per-context shapes get crossed), not a
       * real program error. Degrade the result shape to ⊤ (unknown) so the analysis continues,
       * rather than throwing an exception that aborts the whole run; the dtype is still recovered by
       * getDefaultDTypes. Per-context separation is the precise fix, tracked at
       * https://github.com/wala/ML/issues/530. Log at FINE, not WARNING: element-wise ops are common
       * and the other degrade-to-⊤ paths (Slice, Squeeze) are quiet, so a per-occurrence WARNING
       * would flood normal runs.
       */
      final List<Dimension<?>> x = sampleNonBroadcastableX;
      final List<Dimension<?>> y = sampleNonBroadcastableY;
      LOGGER.fine(
          () ->
              "EWO.getDefaultShapes: all operand-shape pairs are non-broadcastable ("
                  + x
                  + " vs. "
                  + y
                  + "); degrading the result shape to unknown (wala/ML#583).");
      return null;
    }

    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    int xVn = this.getXArgumentValueNumber(builder);
    int yVn = this.getYArgumentValueNumber(builder);
    LOGGER.fine("ElementWiseOperation getDefaultDTypes xVn: " + xVn + ", yVn: " + yVn);
    if (xVn <= 0) return EnumSet.of(DType.UNKNOWN);
    if (this.concatenatesPythonStrings(builder)) return Collections.emptySet();

    // Type promotion for scalar-literal operands. Check for literals BEFORE calling
    // getOperandDTypes on the literal's own value number, to avoid short-circuiting via
    // exception on an implicit-PK operand (see wala/WALA#1889).
    CGNode node = this.getNode();
    if (yVn > 0 && isFloatLiteralVn(node, yVn)) {
      return promoteWithFloatLiteral(builder, xVn);
    }
    if (isFloatLiteralVn(node, xVn)) {
      return promoteWithFloatLiteral(builder, yVn);
    }
    // An integer literal on the LEFT decides nothing (wala/ML#922): the rule below reads x's dtype,
    // and an integer constant reads as int32 (TensorFlow's default integer), which imposed int32 on
    // `2 * e` whatever `e` was: a known int64 array, a known float32 tensor, or an array of unknown
    // dtype. NumPy keeps the array's dtype against an integer scalar and TensorFlow converts the
    // constant to the tensor's dtype, so the result is the non-literal operand's dtype, unknown
    // when
    // that is unknown. This is the rule the RIGHT side already had (there the tensor is x),
    // mirrored.
    if (yVn > 0 && isIntegerLiteralVn(node, xVn) && !isIntegerLiteralVn(node, yVn)) {
      Set<DType> yDTypes = this.getOperandDTypes(builder, yVn);
      LOGGER.fine(
          () ->
              "ElementWiseOperation getDefaultDTypes: integer literal left of operand vn="
                  + yVn
                  + " dtypes="
                  + yDTypes);
      return resultDTypes(builder, yDTypes);
    }

    // A Python number the analysis does not fold on the LEFT decides no more than a literal does
    // (wala/ML#1472): TensorFlow converts it to the other operand's dtype, and NumPy keeps an
    // array's dtype against it, except that a float beside an integral array promotes to
    // `float64`. Its own reading, as `0.5 / self._rho` reads `float64` by the float-literal rule
    // beside an integer, imposed that dtype on a `float32` tensor. Where the other operand's dtype
    // is unknown, the number's own reading stands in for it, as the rule below gives. A number
    // whose reading is neither all floating-point nor all integral keeps the rule below.
    if (yVn > 0 && this.isPythonNumber(builder, xVn) && !this.isPythonNumber(builder, yVn)) {
      Set<DType> xDTypes = this.getOperandDTypes(builder, xVn);
      Set<DType> converted = null;
      if (xDTypes != null && !xDTypes.isEmpty())
        if (xDTypes.stream().allMatch(DType::isFloatingPoint))
          converted = promoteWithFloatLiteral(builder, yVn);
        else if (xDTypes.stream().allMatch(DType::isIntegral))
          converted = resultDTypes(builder, this.getOperandDTypes(builder, yVn));
      if (converted != null && !converted.isEmpty()) {
        Set<DType> ret = EnumSet.copyOf(converted);
        if (ret.remove(DType.UNKNOWN)) ret.addAll(xDTypes);
        LOGGER.fine(
            () ->
                "ElementWiseOperation getDefaultDTypes: Python number "
                    + xDTypes
                    + " left of operand vn="
                    + yVn
                    + " converted to "
                    + ret);
        return ret;
      }
    }

    // A list or tuple display of Python numbers or bools on the LEFT of a tensor or an array
    // follows
    // that partner's library, member by member. `[1] + t` runs a TensorFlow `t.__radd__`, which
    // converts the sequence with `t`'s dtype as its hint, so the result has `t`'s dtype; read as
    // its
    // own dtype, the display's integers imposed int32 on a float32 `t`. NumPy makes the sequence an
    // array of its default dtype and promotes, so an array partner gives that promotion. A partner
    // with a member of neither kind keeps the rule below.
    if (yVn > 0) {
      DType displayDType = numberSequenceDisplayDType(node, xVn);
      if (displayDType != null && numberSequenceDisplayDType(node, yVn) == null) {
        Set<DType> converted = this.displayPartnerDTypes(builder, node, yVn, displayDType);
        if (converted != null) return resultDTypes(builder, converted);
      }
    }

    Set<DType> xDTypes = this.getOperandDTypes(builder, xVn);
    if (yVn > 0) xDTypes = this.broadcastingMemberDTypes(builder, xVn, yVn, xDTypes);
    if (yVn > 0) xDTypes = this.withNumberMembersConverted(builder, xVn, yVn, xDTypes);
    if (yVn > 0 && this.tensorOperands(builder, xVn, yVn)) {
      Set<DType> yDTypes = this.getOperandDTypes(builder, yVn);
      yDTypes = this.broadcastingMemberDTypes(builder, yVn, xVn, yDTypes);
      if (xDTypes != null && yDTypes != null && !xDTypes.isEmpty() && !yDTypes.isEmpty()) {
        Set<DType> narrowed = narrowUnknown(xDTypes, yDTypes);
        LOGGER.fine(
            () ->
                "ElementWiseOperation getDefaultDTypes: tensor operands "
                    + xVn
                    + " and "
                    + yVn
                    + " narrowed to "
                    + narrowed);
        return narrowed;
      }
    }
    LOGGER.fine("ElementWiseOperation getDefaultDTypes dtypes: " + xDTypes);
    return resultDTypes(builder, xDTypes);
  }

  /**
   * Whether both operands may only be TensorFlow tensors, each allocation of either a {@code
   * Tensor} (<a href="https://github.com/wala/ML/issues/1424">wala/ML#1424</a>). TensorFlow raises
   * on operands of different dtypes, so only such a pair narrows its result's dtype by both
   * operands. A NumPy array, a list or tuple, a constant, a Python scalar or a {@code tf.Variable}
   * makes the operation one whose promotion the other operand does not decide, and an operand with
   * no allocation decides nothing. A manually anchored instance reads its operands caller-side and
   * is not narrowed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param xVn The value number of the left operand.
   * @param yVn The value number of the right operand.
   * @return {@code true} iff every allocation of both operands is a {@code Tensor}.
   */
  private boolean tensorOperands(PropagationCallGraphBuilder builder, int xVn, int yVn) {
    if (this.source == null) return false;
    for (int vn : new int[] {xVn, yVn}) {
      if (vn <= 0 || this.getNode().getIR().getSymbolTable().isConstant(vn)) return false;
      PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
      OrdinalSet<InstanceKey> pts =
          excludeClientOnlyKeys(
              pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), vn)));
      if (pts == null || pts.isEmpty()) return false;
      for (InstanceKey key : pts)
        if (key instanceof ConstantKey
            || !(key instanceof AllocationSiteInNode)
            || !key.concreteType().getReference().equals(TensorFlowTypes.TENSOR_TYPE)) return false;
    }
    return true;
  }

  /**
   * The dtypes a result of two tensor operands may have (<a
   * href="https://github.com/wala/ML/issues/1424">wala/ML#1424</a>): the left operand's known
   * dtypes, and, when the left operand may have an unknown dtype, the right operand's reading in
   * its place. TensorFlow rejects tensor operands of different dtypes, so a dtype under the left
   * operand's unknown is one the right operand has, and the right operand's reading holds it or an
   * unknown dtype; the result holds the true dtype whenever each operand's reading holds its own or
   * an unknown dtype. The result grows with either operand, and it never holds more than the left
   * operand's reading alone, which an unknown dtype covers.
   *
   * @param x The left operand's dtypes.
   * @param y The right operand's dtypes.
   * @return The result's dtypes.
   */
  static Set<DType> narrowUnknown(Set<DType> x, Set<DType> y) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType d : x) if (d != DType.UNKNOWN) ret.add(d);
    if (x.contains(DType.UNKNOWN)) ret.addAll(y);
    return ret;
  }

  /**
   * The dtype NumPy gives an array built from a value, when the value is a list or tuple display,
   * allocated in its own node, whose every element is a Python number or bool: {@code bool} when
   * all are bools, {@code float64} when any is a float, and {@code int64} otherwise.
   *
   * @param node The node whose IR defines the value.
   * @param vn The value's value number.
   * @return The dtype, or {@code null} when the value is not such a display with an element.
   */
  private static DType numberSequenceDisplayDType(CGNode node, int vn) {
    if (vn <= 0 || node.getDU() == null) return null;
    if (!(node.getDU().getDef(vn) instanceof SSANewInstruction alloc)) return null;
    TypeReference allocated = alloc.getNewSite().getDeclaredType();
    if (!allocated.equals(PythonTypes.list) && !allocated.equals(PythonTypes.tuple)) return null;
    SymbolTable symtab = node.getIR().getSymbolTable();
    boolean any = false;
    boolean allBools = true;
    boolean anyFloat = false;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(vn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof AstPropertyWrite write) || write.getObjectRef() != vn) continue;
      int value = write.getValue();
      if (!symtab.isConstant(value)) return null;
      Object constant = symtab.getConstantValue(value);
      if (constant instanceof Boolean) {
        any = true;
        continue;
      }
      if (!(constant instanceof Number)) return null;
      any = true;
      allBools = false;
      if (constant instanceof Double || constant instanceof Float) anyFloat = true;
    }
    if (!any) return null;
    return allBools ? DType.BOOL : anyFloat ? DType.FLOAT64 : DType.INT64;
  }

  /**
   * The dtypes of a display of Python numbers or bools combined on the left of a partner, member by
   * member of the partner's points-to set: a TensorFlow tensor converts the display with its own
   * dtype, and a NumPy array promotes with the array NumPy makes of the display.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the partner.
   * @param vn The partner's value number.
   * @param displayDType The dtype NumPy gives the display ({@link #numberSequenceDisplayDType}).
   * @return The result's dtypes; {@link DType#UNKNOWN} when the partner has no member; or {@code
   *     null} when it has a member that is neither a TensorFlow tensor nor a NumPy array.
   */
  private Set<DType> displayPartnerDTypes(
      PropagationCallGraphBuilder builder, CGNode node, int vn, DType displayDType) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    // A partner with no member, typed only by the dataflow, shows neither library, so the display's
    // own dtype is no evidence for the result: it is unknown, and the dataflow decides.
    if (excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key)).isEmpty())
      return EnumSet.of(DType.UNKNOWN);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (InstanceKey member :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key))) {
      AllocationSiteInNode asin = getAllocationSiteInNode(member);
      if (asin == null) return null;
      TypeReference type = asin.concreteType().getReference();
      boolean tensor = type.equals(TensorFlowTypes.TENSOR_TYPE);
      boolean array = type.equals(NumpyTypes.NDARRAY_TYPE);
      if (!tensor && !array) return null;
      Set<DType> dtypes = this.getDTypesFromTensor(builder, asin);
      if (dtypes == null || dtypes.isEmpty()) {
        ret.add(DType.UNKNOWN);
        continue;
      }
      for (DType dtype : dtypes)
        ret.add(tensor ? dtype : NpConcatenate.promote(displayDType, dtype));
    }
    return ret;
  }

  /**
   * The dtypes of a result whose dtype follows an operand's: the operand's dtypes when they
   * resolve, and otherwise unknown. An element-wise op always produces a tensor, so an operand read
   * of ⊥ (empty) or {@code null} means "unable to resolve the operand's dtype," not "not a tensor,"
   * and the result is ⊤ ({@link DType#UNKNOWN}) so {@link
   * com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis} still tracks it; otherwise chained ops
   * like {@code tf.nn.sigmoid(tf.add(tf.matmul(x, w), b))} lose tensor identification across the
   * chain although every step is a tensor producer.
   *
   * <p>An empty read that is not final is the exception (wala/ML#1094): a loop-carried operand,
   * such as {@code xs} in {@code xs += block(x)}, is read while its own cycle is still converging,
   * so its first read is empty although a later one is not. Unknown there would be a member the
   * later dtypes cannot displace, since the dtype join absorbs into unknown, so the result is ⊥
   * instead and {@link #isObservationFinal} schedules the query to be recomputed against the
   * settled state, where an operand that is still empty gives unknown.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dtypes The dtypes of the operand the result's dtype follows.
   * @return The dtypes of the result.
   */
  private static Set<DType> resultDTypes(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    if (dtypes != null && !isObservationFinal(builder)) return EnumSet.noneOf(DType.class);
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * Reads the left operand's Python number members as converted to the right operand's dtype, when
   * the left operand may also be a tensor or an array (wala/ML#1570). The rule above for a Python
   * number on the left (wala/ML#1472) applies only when every member is a number, so an accumulator
   * that starts at {@code 0} and then holds the array {@code acc + e} allocates read its {@code 0}
   * as {@code int32}, which the result then followed, whatever dtype {@code e} had. Each member
   * pairs with the right operand on its own path, so the number members convert as the rule above
   * converts a whole operand, and the other members keep their own dtypes. Beside a right operand
   * that is itself a Python number, a number member makes a Python number, not a tensor, so it
   * contributes no dtype. An operand of a manually anchored instance, and a reading that is already
   * unknown, are left as read.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param xVn The value number of the left operand.
   * @param yVn The value number of the right operand.
   * @param xDTypes The left operand's dtypes as read.
   * @return The left operand's dtypes with its number members converted.
   */
  private Set<DType> withNumberMembersConverted(
      PropagationCallGraphBuilder builder, int xVn, int yVn, Set<DType> xDTypes) {
    if (this.source == null
        || xDTypes == null
        || xDTypes.isEmpty()
        || xDTypes.contains(DType.UNKNOWN)
        || getNestedForBinop(builder, xVn) != null) return xDTypes;

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), xVn)));
    if (pts == null || pts.size() < 2) return xDTypes;

    List<InstanceKey> numbers = new ArrayList<>();
    List<InstanceKey> others = new ArrayList<>();
    for (InstanceKey key : pts)
      if (key instanceof ConstantKey<?> constant && constant.getValue() instanceof Number)
        numbers.add(key);
      else others.add(key);
    if (numbers.isEmpty() || others.isEmpty()) return xDTypes;

    Set<DType> numberDTypes =
        this.getDTypesOfValue(
            builder, OrdinalSet.toOrdinalSet(numbers, pa.getInstanceKeyMapping()));
    if (numberDTypes == null || numberDTypes.isEmpty()) return xDTypes;

    Set<DType> ret = EnumSet.noneOf(DType.class);
    if (!this.isPythonNumber(builder, yVn)) {
      Set<DType> converted = null;
      if (numberDTypes.stream().allMatch(DType::isFloatingPoint))
        converted = promoteWithFloatLiteral(builder, yVn);
      else if (numberDTypes.stream().allMatch(DType::isIntegral))
        converted = resultDTypes(builder, this.getOperandDTypes(builder, yVn));
      if (converted == null) return xDTypes;

      // An unsettled right operand is the iteration's bottom, which the engine revises; the
      // number's own reading in its place would stay in the join.
      if (converted.isEmpty()) return converted;

      ret.addAll(converted);
      if (ret.remove(DType.UNKNOWN)) ret.addAll(numberDTypes);
    }

    Set<DType> otherDTypes =
        this.getDTypesOfValue(builder, OrdinalSet.toOrdinalSet(others, pa.getInstanceKeyMapping()));
    if (otherDTypes == null) ret.add(DType.UNKNOWN);
    else ret.addAll(otherDTypes);

    if (ret.isEmpty()) return resultDTypes(builder, ret);

    LOGGER.fine(
        () ->
            "ElementWiseOperation operand vn="
                + xVn
                + ": number members "
                + numberDTypes
                + " converted beside vn="
                + yVn
                + "; dtypes "
                + ret
                + ".");
    return ret;
  }

  /**
   * Restricts an operand's dtypes to those of its allocations whose shapes can execute against the
   * other operand. The shape reading already discards an operand member that does not broadcast
   * with the other operand's shapes, since that pairing cannot run; the dtype reading has to drop
   * the same member, or a dtype reaches the result from an allocation whose shape never did. Each
   * allocation pairs its own shapes with its own dtypes, so the two readings agree member by
   * member. An allocation whose shape is unknown may broadcast and keeps its dtypes. When no
   * allocation is left, or the operand or the other operand's shapes do not resolve, the dtypes are
   * returned unchanged.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param vn The value number of the operand whose dtype decides the result's.
   * @param otherVn The value number of the other operand.
   * @param dtypes The operand's dtypes as read over its whole points-to set.
   * @return The dtypes of the operand's allocations that broadcast with the other operand.
   */
  private Set<DType> broadcastingMemberDTypes(
      PropagationCallGraphBuilder builder, int vn, int otherVn, Set<DType> dtypes) {
    if (dtypes == null || dtypes.size() < 2 || getNestedForBinop(builder, vn) != null)
      return dtypes;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), vn)));
    if (pts == null || pts.size() < 2) return dtypes;
    Set<List<Dimension<?>>> otherShapes = this.getOperandShapes(builder, otherVn);
    if (otherShapes == null || otherShapes.isEmpty()) return dtypes;
    Set<DType> kept = EnumSet.noneOf(DType.class);
    for (InstanceKey key : pts) {
      OrdinalSet<InstanceKey> member =
          OrdinalSet.toOrdinalSet(List.of(key), pa.getInstanceKeyMapping());
      Set<List<Dimension<?>>> memberShapes = this.getShapesOfValue(builder, member);
      boolean executes = memberShapes == null;
      if (!executes)
        for (List<Dimension<?>> memberShape : memberShapes)
          for (List<Dimension<?>> otherShape : otherShapes)
            if (memberShape == null
                || otherShape == null
                || areBroadcastable(memberShape, otherShape)) executes = true;
      if (!executes) continue;
      Set<DType> memberDTypes = this.getDTypesOfValue(builder, member);
      if (memberDTypes != null) kept.addAll(memberDTypes);
    }
    LOGGER.fine(
        () ->
            "ElementWiseOperation operand vn="
                + vn
                + " dtypes of allocations broadcasting with vn="
                + otherVn
                + ": "
                + kept);
    return kept.isEmpty() ? dtypes : kept;
  }

  /**
   * An operand's dtypes, read without its list and tuple allocations when it has others. A Python
   * float literal combined with a list or a tuple raises a {@code TypeError}, so such a member
   * contributes nothing to the result, and reading it as a tensor would convert it as TensorFlow
   * does, as {@code float32} for a float list that NumPy makes {@code float64} (<a
   * href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>). An operand all of whose
   * allocations are sequences, or that is itself a nested operation, is read whole.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param vn The value number of the operand.
   * @return The operand's dtypes.
   */
  private Set<DType> withoutSequenceMembers(PropagationCallGraphBuilder builder, int vn) {
    OrdinalSet<InstanceKey> others = this.nonSequenceMembers(builder, vn);
    if (others == null) return this.getOperandDTypes(builder, vn);
    LOGGER.fine(
        () -> "ElementWiseOperation operand vn=" + vn + ": reading it without its sequences.");
    return this.getDTypesOfValue(builder, others);
  }

  /**
   * Computes the dtype of an element-wise result whose other operand is a Python float literal.
   *
   * <p>The previous rule promoted every such result to {@code float32}, citing {@code
   * x_train.astype(uint8) / 255.0}. That is the wrong answer for exactly that expression. NumPy
   * promotes an integral array combined with a Python float to {@code float64}, because a Python
   * float is a double; a {@code float32} array keeps {@code float32}. TensorFlow does not promote
   * at all, and raises when an integral tensor meets a float literal. So the only combination of an
   * integral operand with a float literal that can execute is NumPy's, and its result is {@code
   * float64} (wala/ML#814).
   *
   * <p>A floating-point or complex operand keeps its own dtype, which is correct for both
   * libraries. An operand whose dtype does not resolve, or that is neither numeric nor
   * floating-point, gives an unknown dtype: the result's dtype follows the operand's, so it is as
   * unknown as the operand's, and a guessed {@code float32} would be wrong for the integral NumPy
   * operand that is the common case.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param operandVn The value number of the operand that is not the float literal.
   * @return The dtypes of the result.
   */
  private Set<DType> promoteWithFloatLiteral(PropagationCallGraphBuilder builder, int operandVn) {
    Set<DType> operandDTypes =
        operandVn > 0 ? this.withoutSequenceMembers(builder, operandVn) : null;
    LOGGER.fine(
        () ->
            "ElementWiseOperation getDefaultDTypes: float literal beside operand vn="
                + operandVn
                + " dtypes="
                + operandDTypes);
    if (operandDTypes == null || operandDTypes.isEmpty())
      return resultDTypes(builder, operandDTypes);

    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType operandDType : operandDTypes)
      if (operandDType.isIntegral()) ret.add(DType.FLOAT64);
      // Numeric but not integral means floating-point or complex, and both keep their own
      // dtype: `complex64 / 255.0` is `complex64`, verified alongside the cases above. Testing
      // `isFloatingPoint` here instead would send complex operands to the unknown answer below,
      // which contradicts this method's own contract and loses their known dtype.
      else if (operandDType.isNumeric()) ret.add(operandDType);
      else ret.add(DType.UNKNOWN);
    return ret;
  }

  /**
   * The type-determining operands are both sides of the element-wise operation, resolved in this
   * generator's own frame (wala/ML#736): the result's member types compose as the pairwise
   * broadcast of the operands' converged dataflow members (wala/ML#682). A scalar-constant operand
   * broadcasts as the identity, so the other operand's members pass through unchanged; two scalar
   * constants declare no feed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The broadcast feed over both operands, the pass-through feed over the tensor operand
   *     when the other is a scalar constant, or {@code null} when neither operand resolves.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    CGNode node = this.getNode();
    int xVn = this.getXArgumentValueNumber(builder);
    int yVn = this.getYArgumentValueNumber(builder);
    if (node.getIR() == null) return null;
    SymbolTable st = node.getIR().getSymbolTable();
    boolean xScalar = xVn <= 0 || st.isConstant(xVn);
    boolean yScalar = yVn <= 0 || st.isConstant(yVn);
    if (xScalar && yScalar) return null;
    if (xScalar || yScalar) {
      int tensorVn = xScalar ? yVn : xVn;
      return new TypeFeed(
          TypeFeedKind.PASS_THROUGH,
          List.of(
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, tensorVn)));
    }
    return new TypeFeed(
        TypeFeedKind.BROADCAST,
        List.of(
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, xVn),
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, yVn)));
  }

  /**
   * Resolves the shapes of an operand value number, with a targeted bypass for nested binary ops.
   *
   * <p>The base {@link #getShapes(PropagationCallGraphBuilder, CGNode, int)} path dispatches back
   * through {@link TensorGeneratorFactory#getGenerator} and then refuses to recurse when the
   * resulting generator is of the same class as {@code this} (to avoid infinite recursion with
   * other generator kinds). For nested binop chains like {@code (x - k1) / k2}, that class-skip
   * short-circuits the recursion and we lose the shape.
   *
   * <p>If the operand's def is itself a {@link SSABinaryOpInstruction}, this method constructs a
   * child {@link ElementWiseOperation} for the operand and invokes its {@link
   * #getDefaultShapes(PropagationCallGraphBuilder)} directly, bypassing the class-skip.
   *
   * <p>If the operand is a Python scalar literal (e.g., {@code 127.5} in {@code x - 127.5}), it has
   * an empty points-to set and no defining instruction &mdash; {@link #getShapes} would fall
   * through to a factory lookup that throws. Return {@code {emptyList}} (scalar rank-0) so the
   * tensor-scalar broadcast proceeds correctly. See wala/ML#395.
   *
   * <p>Otherwise falls through to the standard {@link #getShapes(PropagationCallGraphBuilder, int)}
   * path so non-binop, non-scalar-literal operands (invokes, slices, etc.) follow the normal
   * generator dispatch.
   */
  private Set<List<Dimension<?>>> getOperandShapes(PropagationCallGraphBuilder builder, int vn) {
    // A Python number broadcasts as a scalar, also one computed from a loop index or a parameter
    // fed one, whose nested read has no shape to give (wala/ML#1083).
    if (this.isPythonNumber(builder, vn)) return singleton(emptyList());
    ElementWiseOperation nested = getNestedForBinop(builder, vn);
    // The nested evaluation diverts through the engine's memoized generator eval (wala/ML#790): a
    // direct getDefaultShapes call is an engine-invisible transfer whose result depends on the
    // evaluation schedule (the wala/ML#753 class), invisible to re-evaluation when the operand's
    // value later grows.
    if (nested != null) return memoizedShapeResult(builder, nested).toLegacy();
    if (isScalarLiteral(builder, vn)) {
      return singleton(emptyList());
    }
    // PTS-first with SSA-DU fallback — handles operands whose def is a synthetic-method
    // return (implicit PK) by walking the DU chain. See wala/WALA#1889.
    return this.getShapes(builder, this.getNode(), vn);
  }

  /**
   * An operand's shapes beside the other operand: without its list and tuple allocations when the
   * other operand is a Python float literal, as {@link #withoutSequenceMembers} reads its dtypes,
   * since a float literal combined with a list or a tuple raises a {@code TypeError} (<a
   * href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>). An operand all of whose
   * allocations are sequences, or that is itself a nested operation, is read whole.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param vn The value number of the operand.
   * @param otherVn The value number of the other operand.
   * @return The operand's shapes.
   */
  private Set<List<Dimension<?>>> getOperandShapesBeside(
      PropagationCallGraphBuilder builder, int vn, int otherVn) {
    if (otherVn <= 0 || !isFloatLiteralVn(this.getNode(), otherVn))
      return this.getOperandShapes(builder, vn);
    OrdinalSet<InstanceKey> others = this.nonSequenceMembers(builder, vn);
    if (others == null) return this.getOperandShapes(builder, vn);
    return this.getShapesOfValue(builder, others);
  }

  /**
   * An operand's allocations that are no list or tuple, when it has both kinds.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param vn The value number of the operand.
   * @return The allocations, or {@code null} when the operand is a nested operation, has no
   *     sequence allocation, or has nothing else.
   */
  private OrdinalSet<InstanceKey> nonSequenceMembers(PropagationCallGraphBuilder builder, int vn) {
    if (getNestedForBinop(builder, vn) != null) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), vn)));
    if (pts == null || pts.isEmpty()) return null;
    List<InstanceKey> others = new java.util.ArrayList<>();
    boolean sequence = false;
    for (InstanceKey key : pts) {
      TypeReference type = key.concreteType().getReference();
      if (type.equals(PythonTypes.list) || type.equals(PythonTypes.tuple)) sequence = true;
      else others.add(key);
    }
    if (!sequence || others.isEmpty()) return null;
    return OrdinalSet.toOrdinalSet(others, pa.getInstanceKeyMapping());
  }

  /** Dtype counterpart of {@link #getOperandShapes(PropagationCallGraphBuilder, int)}. */
  private Set<DType> getOperandDTypes(PropagationCallGraphBuilder builder, int vn) {
    ElementWiseOperation nested = getNestedForBinop(builder, vn);
    // Diverted like the shape counterpart (wala/ML#790).
    if (nested != null) return memoizedDTypes(builder, nested);
    Set<DType> dtypes = this.getDTypes(builder, vn);
    if (dtypes == null || dtypes.isEmpty() || dtypes.equals(EnumSet.of(DType.UNKNOWN)))
      return dtypes;
    // The dtype reader is points-to first while the shape reader also merges the callee's return
    // arms (wala/ML#958): an arm whose value allocates nothing, an elementwise result, is invisible
    // to the points-to set, so the dtype above can be one arm's while the shape below is another's.
    // Widening to ⊤ here is always sound; the engine's dtype fill then refills it from the
    // operands'
    // dataflow state, whose incoming-else-other rule is exact when the operands agree.
    if (this.dtypeEvidenceMissesReturnArm(builder, this.getNode(), vn))
      return EnumSet.of(DType.UNKNOWN);
    // The points-to set does not see a dtype test either: a helper's value converted under
    // `x.dtype == np.float64` holds the unconverted float64 array beside the conversion, which the
    // test rules out of the path that returns it. Widening to ⊤ lets the dtype fill read the
    // operand's dataflow state, from which the test's arm drops it (wala/ML#1446).
    if (dtypes.size() > 1 && DTypeGuards.excludesAnyOf(builder, this.getNode(), vn, dtypes)) {
      LOGGER.fine(
          () ->
              "wala/ML#1446: operand vn="
                  + vn
                  + " of "
                  + describe(this.getNode())
                  + " holds dtypes a dtype test rules out; reading it from the dataflow.");
      return EnumSet.of(DType.UNKNOWN);
    }
    return dtypes;
  }

  /**
   * Whether an operand's points-to-derived dtype evidence misses a return arm of the call that
   * defines it (wala/ML#958). The evidence is the operand's own points-to set; each callee's return
   * value is <em>covered</em> when its points-to set is non-empty and lies within that evidence,
   * and is followed through an invoke or a φ definition otherwise, so an arm returning an
   * elementwise result (which allocates nothing) or an allocation the operand never received reads
   * as absent. This is the provenance fact itself, not a comparison of set sizes; a value not
   * defined by an invoke, or whose dtype evidence is not the points-to set, never qualifies.
   *
   * <p>The widening this decides is sound by itself: an unknown dtype only loses precision. The
   * precision then rests on the engine's dtype fill, which composes each incoming operand member's
   * dtype with the seed's dims; on operands whose dataflow dtypes agree (the two-arm layer
   * fixtures: both float32) the fill is exact, and where they disagree the result is their union
   * rather than a promotion.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The operand's value number.
   * @return {@code true} iff the operand is an invoke result with a non-empty points-to set and
   *     some return arm of a target is not covered by it.
   */
  private boolean dtypeEvidenceMissesReturnArm(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof SSAAbstractInvokeInstruction invoke)) return false;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> evidence =
        excludeClientOnlyKeys(pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
    if (evidence == null || evidence.isEmpty()) return false;
    int[] counts = new int[2]; // arms seen, arms absent
    this.countUncoveredReturnArms(builder, node, invoke, evidence, HashSetFactory.make(), counts);
    LOGGER.fine(
        () ->
            "wala/ML#958 return-arm provenance of operand vn="
                + vn
                + " in "
                + describe(node)
                + ": arms="
                + counts[0]
                + " absent="
                + counts[1]);
    return counts[1] > 0;
  }

  /**
   * Counts the return arms of {@code invoke}'s targets and those not covered by {@code evidence},
   * following an arm defined by an invoke into its targets' returns and a φ into its uses.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke whose targets' returns are the arms.
   * @param evidence The operand's points-to set.
   * @param visited The {@code (node, vn)} pairs already followed, bounding recursion.
   * @param counts Output: {@code counts[0]} arms seen, {@code counts[1]} arms absent.
   */
  private void countUncoveredReturnArms(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction invoke,
      OrdinalSet<InstanceKey> evidence,
      Set<Pair<CGNode, Integer>> visited,
      int[] counts) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null) return;
    for (CGNode callee : targets) {
      if (callee.getIR() == null || callee.getDU() == null) continue;
      for (SSAInstruction instruction : callee.getIR().getInstructions()) {
        if (!(instruction instanceof SSAReturnInstruction ret) || ret.getResult() < 0) continue;
        this.countUncoveredArm(builder, callee, ret.getResult(), evidence, visited, counts);
      }
    }
  }

  private void countUncoveredArm(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      OrdinalSet<InstanceKey> evidence,
      Set<Pair<CGNode, Integer>> visited,
      int[] counts) {
    if (!visited.add(Pair.make(node, vn))) return;
    // A value defined by a call or a φ is followed before its points-to set is consulted: a
    // trampoline's return carries the operand's whole points-to set and would read as covered
    // while the arms it forwards, one call deeper, are what the evidence can miss. The visited set
    // bounds the walk.
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSAAbstractInvokeInstruction armInvoke) {
      this.countUncoveredReturnArms(builder, node, armInvoke, evidence, visited, counts);
      return;
    }
    if (def instanceof SSAPhiInstruction phi) {
      for (int i = 0; i < phi.getNumberOfUses(); i++)
        if (phi.getUse(i) > 0)
          this.countUncoveredArm(builder, node, phi.getUse(i), evidence, visited, counts);
      return;
    }
    counts[0]++;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
    boolean covered = pts != null && !pts.isEmpty();
    if (covered)
      for (InstanceKey ik : pts)
        if (!evidence.contains(ik)) {
          covered = false;
          break;
        }
    // No allocation, no call, no φ: a value the points-to set cannot carry (an elementwise result,
    // a constant) is an arm the dtype evidence never saw.
    if (!covered) counts[1]++;
    final boolean verdict = covered;
    LOGGER.finer(
        () ->
            "wala/ML#958 return arm vn="
                + vn
                + " of "
                + describe(node)
                + (verdict ? " covered" : " absent")
                + " (def "
                + def
                + ")");
  }

  /**
   * Whether a value's points-to set holds Python scalars alone: literals, such as the {@code ""} an
   * accumulator starts from, {@code None}, or the type-level key of a scalar of unknown value
   * (wala/ML#1564). A set that also holds a member that is itself a tensor, such as an element of
   * an array that an accumulator adds to a literal, is not one of Python scalars alone
   * (wala/ML#1567). A member that is not shown to be a tensor, such as an object read off an
   * unmodeled configuration beside a Python number, does not count: it is evidence of nothing, and
   * counting it read a Python number as a tensor.
   *
   * @param builder The propagation call graph builder.
   * @param vn The value number, in this generator's node.
   * @return {@code true} iff the value's points-to set has a Python scalar member and no member
   *     that is shown to be a tensor.
   */
  private boolean holdsOnlyPythonScalars(PropagationCallGraphBuilder builder, int vn) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), vn));
    if (pts == null) return false;
    boolean scalar = false;
    for (InstanceKey ik : pts)
      if (ik instanceof ConstantKey || isPythonScalarKey(ik)) scalar = true;
      else if (this.isTensorMember(builder, ik)) return false;
    return scalar;
  }

  /**
   * Whether a points-to member is shown to be a tensor on its own: its shapes read as a set of
   * known shapes, or its dtypes as a known dtype (wala/ML#1567).
   *
   * @param builder The propagation call graph builder.
   * @param member The member.
   * @return {@code true} iff the member alone reads as a tensor with a known shape or dtype.
   */
  private boolean isTensorMember(PropagationCallGraphBuilder builder, InstanceKey member) {
    OrdinalSet<InstanceKey> value =
        OrdinalSet.toOrdinalSet(
            List.of(member), builder.getPointerAnalysis().getInstanceKeyMapping());
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, value);
    if (shapes != null && !shapes.isEmpty()) return true;
    Set<DType> dtypes = this.getDTypesOfValue(builder, value);
    return dtypes != null && dtypes.stream().anyMatch(dtype -> dtype != DType.UNKNOWN);
  }

  /**
   * Identifies Python scalar literals at binop operand slots &mdash; values that have empty
   * points-to sets, no defining instruction, and appear in the IR's symbol table as constants
   * (e.g., {@code 127.5}, {@code 1}, {@code 2}). Used to short-circuit {@link #getOperandShapes}
   * and {@link #getOperandDTypes} so scalar-tensor broadcasts preserve shape/dtype info. See
   * wala/ML#395.
   */
  private boolean isScalarLiteral(PropagationCallGraphBuilder builder, int vn) {
    return isScalarLiteral(builder, this.getNode(), vn);
  }

  /**
   * Frame-explicit {@link #isScalarLiteral(PropagationCallGraphBuilder, int)}, for an operand
   * followed into a caller's frame (wala/ML#1083).
   *
   * @param builder The propagation call graph builder.
   * @param node The frame whose IR holds the value.
   * @param vn The value number.
   * @return {@code true} iff the value is a scalar literal of that frame.
   */
  private static boolean isScalarLiteral(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (node.getDU().getDef(vn) != null) return false;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (!excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk)).isEmpty())
      return false;
    return node.getIR().getSymbolTable().isConstant(vn);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Each operand is coerced through the dtype of the operand beside it, so the two slots
   * constrain each other. A slot is left unconstrained when the slot beside it is a scalar literal
   * (a Python number is weak and imposes nothing on either library), when that slot does not
   * resolve to a single definite dtype, or when it is itself a parameter, since deciding one
   * undecided dtype from another would be circular rather than evidence.
   *
   * @param builder The propagation call graph builder.
   * @return The coercions this operation imposes on its two operand slots.
   */
  @Override
  public Map<PointerKey, DType> getOperandDTypeCoercions(PropagationCallGraphBuilder builder) {
    int xVn;
    int yVn;
    try {
      xVn = this.getXArgumentValueNumber(builder);
      yVn = this.getYArgumentValueNumber(builder);
    } catch (IllegalStateException e) {
      LOGGER.log(Level.FINE, "Operand value numbers unavailable for " + describe(source) + ".", e);
      return Map.of();
    }
    if (xVn <= 0 || yVn <= 0) return Map.of();
    LOGGER.finer(
        () ->
            "Collecting eager coercions for "
                + describe(source)
                + ": xVn="
                + xVn
                + ", yVn="
                + yVn
                + ".");

    Map<PointerKey, DType> ret = new LinkedHashMap<>();
    this.coerce(builder, yVn, xVn, ret);
    this.coerce(builder, xVn, yVn, ret);
    return ret;
  }

  /**
   * {@inheritDoc}
   *
   * <p>A slot is unresolved when the slot beside it is a parameter (deciding one undecided dtype
   * from another would be circular) or does not resolve to a single definite dtype. A
   * scalar-literal partner is not reported: a Python number is weak and imposes nothing at run
   * time, so the account there is complete by design rather than incomplete.
   *
   * @param builder The propagation call graph builder.
   * @return The pointer keys of operands whose partner's imposed dtype could not be established.
   */
  @Override
  public Set<PointerKey> getUnresolvedCoercionOperands(PropagationCallGraphBuilder builder) {
    int xVn;
    int yVn;
    try {
      xVn = this.getXArgumentValueNumber(builder);
      yVn = this.getYArgumentValueNumber(builder);
    } catch (IllegalStateException e) {
      LOGGER.log(
          Level.FINE, e, () -> "Operand value numbers unavailable for " + describe(source) + ".");
      return Collections.emptySet();
    }
    if (xVn <= 0 || yVn <= 0) return Collections.emptySet();

    Set<PointerKey> ret = new LinkedHashSet<>();
    this.addUnresolvedTarget(builder, yVn, xVn, ret);
    this.addUnresolvedTarget(builder, xVn, yVn, ret);
    return ret;
  }

  /**
   * Records the target slot as unresolved when the source slot cannot establish an imposed dtype
   * for it.
   *
   * @param builder The propagation call graph builder.
   * @param sourceVn The slot that would supply the dtype.
   * @param targetVn The slot the dtype would be imposed on.
   * @param ret The accumulating set of unresolved targets' {@link PointerKey}s.
   */
  private void addUnresolvedTarget(
      PropagationCallGraphBuilder builder, int sourceVn, int targetVn, Set<PointerKey> ret) {
    CGNode node = this.getNode();
    if (node.getIR() == null || node.getDU() == null) return;
    // Mirrors `coerce`: a Python-number slot on either side means the op imposes nothing at run
    // time — complete by design, not unresolved.
    if (this.isPythonNumber(builder, sourceVn) || this.isScalarLiteral(builder, targetVn)) return;

    if (isParameterVn(node, sourceVn)
        || singleDefiniteDType(this.getOperandDTypes(builder, sourceVn)) == null)
      ret.add(builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, targetVn));
  }

  /**
   * Records the coercion one operand slot imposes on the other, when it imposes one.
   *
   * @param builder The propagation call graph builder.
   * @param sourceVn The slot supplying the dtype.
   * @param targetVn The slot the dtype is imposed on.
   * @param ret The accumulating map, keyed by the target's {@link PointerKey}.
   */
  private void coerce(
      PropagationCallGraphBuilder builder, int sourceVn, int targetVn, Map<PointerKey, DType> ret) {
    CGNode node = this.getNode();
    if (node.getIR() == null || node.getDU() == null) return;
    // A Python number is weak in both libraries: it takes the other operand's dtype rather than
    // imposing its own, which is what `promoteWithFloatLiteral` already models for the result.
    // That holds for a computed number as much as for a literal: `n ** 0.5` over an int promotes
    // to `float64` as a value, and still imposes nothing on the tensor beside it (wala/ML#992).
    if (this.isPythonNumber(builder, sourceVn) || this.isScalarLiteral(builder, targetVn)) return;
    if (isParameterVn(node, sourceVn)) return;

    DType imposed = singleDefiniteDType(this.getOperandDTypes(builder, sourceVn));
    if (imposed == null) return;

    // A coercion that matches the target's own dtype is recorded rather than skipped. It changes
    // nothing on its own, but it is what makes a second, disagreeing consumer visible as a
    // conflict: `V64 * x` beside `W32 * x` over a `float64` argument imposes nothing new and would
    // silently leave the `float32` unopposed if this returned early.
    PointerKey targetKey =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, targetVn);
    ret.put(targetKey, imposed);
    LOGGER.fine(
        () ->
            "Eager coercion of operand vn="
                + targetVn
                + " to "
                + imposed
                + " in "
                + describe(node)
                + ".");
  }

  /**
   * Whether this operation's operands are both Python strings, so the operation is a string
   * concatenation rather than a tensor operation and its result is no tensor (wala/ML#1103). A
   * Python {@code str} contributes a {@code string} dtype and a scalar shape when an operand is
   * read as a tensor, so without this a {@code +} over a directory literal and a file name read
   * from a file reads as a scalar string tensor. A string tensor beside a Python string keeps the
   * tensor reading, since the tensor operand is no Python string.
   *
   * @param builder The propagation call graph builder.
   * @return {@code true} iff both operands are shown to be Python strings.
   */
  private boolean concatenatesPythonStrings(PropagationCallGraphBuilder builder) {
    if (this.source == null) return false;
    int xVn = this.getXArgumentValueNumber(builder);
    int yVn = this.getYArgumentValueNumber(builder);
    boolean ret =
        xVn > 0
            && yVn > 0
            && this.isPythonString(builder, xVn, 0)
            && this.isPythonString(builder, yVn, 0);
    if (ret)
      LOGGER.fine(() -> "A concatenation of Python strings is no tensor: " + describe(this.source));
    return ret;
  }

  /**
   * Whether a value is shown to be a Python string (wala/ML#1103): a string literal, a value whose
   * points-to set holds only Python {@code str} constants and the type-level key of a {@code str}
   * of unknown value (wala/ML#1232, wala/ML#1242), or a binary operation over Python strings. A
   * value that allocates anything, or whose points-to set is empty and that no literal or operation
   * defines, is not a string by this test.
   *
   * @param builder The propagation call graph builder.
   * @param vn The value number.
   * @param depth The binary-operation nesting already descended.
   * @return {@code true} iff the value is shown to be a Python string.
   */
  private boolean isPythonString(PropagationCallGraphBuilder builder, int vn, int depth) {
    if (vn <= 0 || depth > 8) return false;
    CGNode node = this.getNode();
    if (node.getIR().getSymbolTable().isStringConstant(vn)) return true;
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSABinaryOpInstruction binop) {
      for (int i = 0; i < binop.getNumberOfUses(); i++)
        if (!this.isPythonString(builder, binop.getUse(i), depth + 1)) return false;
      return true;
    }
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(pk);
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts)
      if (!(ik instanceof ConstantKey<?> constant && constant.getValue() instanceof String)
          && !(isPythonScalarKey(ik)
              && ik.concreteType().getReference().equals(PythonTypes.string))) return false;
    return true;
  }

  /**
   * Whether an operand slot holds a Python number rather than a tensor or an array (wala/ML#992): a
   * scalar literal; a value whose points-to set is non-empty and consists of numeric constants only
   * (a parameter every caller feeds a number, a stored attribute written a number); or a binary
   * operation over such operands ({@code n ** 0.5}, {@code self.num_units ** 0.5}). A Python number
   * is converted to the dtype of the tensor beside it and imposes nothing on it, whatever dtype its
   * own evaluation promotes to. A value drawn by iterating a {@code range(...)} is an integer, and
   * a parameter with an empty points-to set is a number when every caller passes one (wala/ML#1083:
   * {@code j + 1.0} for a loop index {@code j}, or a parameter fed one). A value that allocates
   * anything, or whose points-to set is otherwise empty, is not a number by this test, so an
   * unresolved operand keeps the coercion rule it had.
   *
   * @param builder The propagation call graph builder.
   * @param vn The operand's value number.
   * @return {@code true} iff the slot is shown to hold a Python number.
   */
  private boolean isPythonNumber(PropagationCallGraphBuilder builder, int vn) {
    CGNode node = this.getNode();
    // Memoized per builder (wala/ML#1083): the test is a walk into callers, asked once per operand
    // per elementwise query, and reads only the finished pointer analysis. Only this fresh-walk
    // entry is memoized; an inner answer can be the decline of a parameter met again on that walk.
    return PYTHON_NUMBERS
        .computeIfAbsent(builder, b -> new ConcurrentHashMap<>())
        .computeIfAbsent(
            Pair.make(node, vn), k -> isPythonNumber(builder, node, vn, 0, HashSetFactory.make()));
  }

  /** Per builder, the answers of {@link #isPythonNumber(PropagationCallGraphBuilder, int)}. */
  private static final Map<PropagationCallGraphBuilder, Map<Pair<CGNode, Integer>, Boolean>>
      PYTHON_NUMBERS = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Clears the memoized Python-number answers of a builder; its keys hold the builder's call-graph
   * nodes, which keep the weak key reachable.
   *
   * @param builder The builder.
   */
  static void clearPythonNumbers(PropagationCallGraphBuilder builder) {
    PYTHON_NUMBERS.remove(builder);
  }

  /**
   * Frame-explicit {@link #isPythonNumber(PropagationCallGraphBuilder, int)}, which follows a
   * parameter into its callers' frames.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame whose IR holds the value.
   * @param vn The value number.
   * @param depth The recursion depth, bounded.
   * @param parameters The parameters already followed into their callers.
   * @return {@code true} iff the value is shown to be a Python number.
   */
  private static boolean isPythonNumber(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      int depth,
      Set<Pair<CGNode, Integer>> parameters) {
    if (vn <= 0 || depth > 8 || node.getIR() == null) return false;
    if (isScalarLiteral(builder, node, vn)) return true;
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSABinaryOpInstruction binop) {
      for (int i = 0; i < binop.getNumberOfUses(); i++)
        if (!isPythonNumber(builder, node, binop.getUse(i), depth + 1, parameters)) return false;
      return true;
    }
    if (isRangeElement(builder, node, def)) return true;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    if (pts == null || pts.isEmpty())
      // A Python number of unknown value, which a value reader reads as having no points-to set
      // (wala/ML#780), is one as much as a literal is.
      return pythonScalarDType(builder, node, vn) != null
          || isParameterVn(node, vn)
              && isPythonNumberParameter(builder, node, vn, depth, parameters);
    for (InstanceKey ik : pts)
      if (!(ik instanceof ConstantKey<?> constant) || !(constant.getValue() instanceof Number))
        return false;
    return true;
  }

  /**
   * Whether every caller passes a Python number for a parameter (wala/ML#1083). Declines when the
   * parameter has no caller, a caller cannot be inspected, an argument cannot be mapped, or the
   * parameter is met again on the walk.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame the parameter belongs to.
   * @param vn The parameter's value number.
   * @param depth The recursion depth, bounded.
   * @param parameters The parameters already followed into their callers.
   * @return {@code true} iff every caller's argument is shown to be a Python number.
   */
  private static boolean isPythonNumberParameter(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      int depth,
      Set<Pair<CGNode, Integer>> parameters) {
    if (!parameters.add(Pair.make(node, vn))) return false;
    int position = parameterPosition(node, vn);
    if (position < 0) return false;
    for (Iterator<CGNode> it = builder.getCallGraph().getPredNodes(node); it.hasNext(); )
      if (it.next().getIR() == null) return false;
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> callers = getCallerInvokes(builder, node);
    if (callers.isEmpty()) return false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller : callers) {
      int argument = callerArgumentValueNumber(caller.snd, position);
      if (argument <= 0 || !isPythonNumber(builder, caller.fst, argument, depth + 1, parameters))
        return false;
    }
    return true;
  }

  /** The declaring type of the {@code range} builtin's summary (wala/ML#1083). */
  private static final String RANGE_BUILTIN_TYPE_NAME = "Lwala/builtin/range";

  /** The declaring type of the {@code iter} builtin's summary (wala/ML#1083). */
  private static final String ITER_BUILTIN_TYPE_NAME = "Lwala/builtin/iter";

  /** The declaring type of the {@code next} builtin's summary (wala/ML#1083). */
  private static final String NEXT_BUILTIN_TYPE_NAME = "Lwala/builtin/next";

  /**
   * Whether a value is drawn by iterating a {@code range(...)} call (wala/ML#1083), and so is an
   * integer. A {@code for} loop draws it as {@code next(iter(range(...)))}; a comprehension's body
   * reads it as a property of the iterated object whose member is a key an {@link
   * EachElementGetInstruction} draws from that same object, where the object is the call's result
   * in every caller. Every call must target its builtin alone.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame whose IR holds the value.
   * @param def The value's definition.
   * @return {@code true} iff the value is an element of a {@code range}.
   */
  private static boolean isRangeElement(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction def) {
    int range;
    if (def instanceof AstPropertyRead read
        && node.getDU().getDef(read.getMemberRef()) instanceof EachElementGetInstruction each
        && each.getUse(0) == read.getObjectRef()) range = read.getObjectRef();
    else if (def instanceof SSAAbstractInvokeInstruction next
        && callsOnlyBuiltin(builder, node, next, NEXT_BUILTIN_TYPE_NAME)
        && node.getDU().getDef(next.getUse(1)) instanceof SSAAbstractInvokeInstruction iter
        && callsOnlyBuiltin(builder, node, iter, ITER_BUILTIN_TYPE_NAME)) range = iter.getUse(1);
    else return false;
    return isRangeCall(builder, node, range, 0, HashSetFactory.make());
  }

  /**
   * Whether a value is the result of a call to the {@code range} builtin alone (wala/ML#1083). A
   * comprehension's body iterates its synthesized function's parameter, so a parameter is followed
   * into every caller, and each caller's argument must be such a call.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame whose IR holds the value.
   * @param vn The value number.
   * @param depth The recursion depth, bounded.
   * @param parameters The parameters already followed into their callers.
   * @return {@code true} iff the value is a {@code range(...)} result in every caller.
   */
  private static boolean isRangeCall(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      int depth,
      Set<Pair<CGNode, Integer>> parameters) {
    if (vn <= 0 || depth > 8 || node.getIR() == null) return false;
    if (node.getDU().getDef(vn) instanceof SSAAbstractInvokeInstruction call)
      return callsOnlyBuiltin(builder, node, call, RANGE_BUILTIN_TYPE_NAME);
    if (!isParameterVn(node, vn) || !parameters.add(Pair.make(node, vn))) return false;
    int position = parameterPosition(node, vn);
    if (position < 0) return false;
    for (Iterator<CGNode> it = builder.getCallGraph().getPredNodes(node); it.hasNext(); )
      if (it.next().getIR() == null) return false;
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> callers = getCallerInvokes(builder, node);
    if (callers.isEmpty()) return false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller : callers) {
      int argument = callerArgumentValueNumber(caller.snd, position);
      if (argument <= 0 || !isRangeCall(builder, caller.fst, argument, depth + 1, parameters))
        return false;
    }
    return true;
  }

  /**
   * Whether every target of a call is the given builtin (wala/ML#1083), and, except for {@code
   * range}, which takes up to three, the call passes it a single argument.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame whose IR holds the call.
   * @param call The call.
   * @param builtin The builtin summary's declaring type name.
   * @return {@code true} iff the call targets that builtin alone, with one argument unless it is
   *     {@code range}.
   */
  private static boolean callsOnlyBuiltin(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      String builtin) {
    if (call.getNumberOfReturnValues() == 0
        || (!RANGE_BUILTIN_TYPE_NAME.equals(builtin) && call.getNumberOfUses() != 2)) return false;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (targets == null || targets.isEmpty()) return false;
    for (CGNode target : targets)
      if (!builtin.equals(
          target.getMethod().getDeclaringClass().getReference().getName().toString())) return false;
    return true;
  }

  /**
   * Reduces a resolved dtype set to the single definite dtype it names, if it names one.
   *
   * @param dtypes The resolved dtypes, possibly {@code null}.
   * @return The single dtype, or {@code null} when the set is absent, plural, or ⊤.
   */
  private static DType singleDefiniteDType(Set<DType> dtypes) {
    if (dtypes == null || dtypes.size() != 1) return null;
    DType only = dtypes.iterator().next();
    return only == DType.UNKNOWN ? null : only;
  }

  /**
   * Whether a value number is one of its frame's parameters.
   *
   * @param node The frame.
   * @param vn The value number.
   * @return {@code true} iff {@code vn} is a parameter of {@code node}.
   */
  private static boolean isParameterVn(CGNode node, int vn) {
    for (int i = 0; i < node.getIR().getNumberOfParameters(); i++)
      if (node.getIR().getParameter(i) == vn) return true;
    return false;
  }

  /**
   * If the given value number is defined by a binary op in {@code this}'s CGNode, returns a new
   * {@code ElementWiseOperation} whose source is the points-to set variable for that value number;
   * otherwise {@code null}.
   */
  private ElementWiseOperation getNestedForBinop(PropagationCallGraphBuilder builder, int vn) {
    CGNode node = this.getNode();
    SSAInstruction def = node.getDU().getDef(vn);
    // A matrix product is no elementwise operation, and its generator is another class
    // (wala/ML#1418).
    if (!(def instanceof SSABinaryOpInstruction) || MatMulOperator.isMatMulOperator(def))
      return null;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (builder.getPropagationSystem().isImplicit(pk)) return null;
    PointsToSetVariable nestedSource = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
    return new ElementWiseOperation(nestedSource);
  }

  /** No explicit dtype argument. Dtype is inferred from 'x'. */
  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }

  /** No explicit shape argument; the result shape is the broadcast of the operands' shapes. */
  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }
}
