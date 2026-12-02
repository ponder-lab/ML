package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.types.PythonTypes.ELLIPSIS;
import static com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.withoutClientOnlyKeys;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.ReturnValueKey;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Modeling of the Python {@code slice} builtin when called against an ndarray, as emitted by the
 * WALA Python front-end for subscript expressions of the form {@code x[:k]}. The front-end lowers
 * such a subscript into a call {@code slice(x, start, stop, step)} where {@code start} and {@code
 * step} are {@code None} and {@code stop} is the constant bound.
 *
 * <p>Scope: computes the {@code [:k]} case &mdash; resolvable {@code stop}, {@code start} that is
 * {@code None} or {@code 0}, {@code step} that is {@code None} or {@code 1}. The bound is an upper
 * limit rather than the resulting extent, so it is clamped to the receiver's leading axis and a
 * negative bound counts from the end; against an axis whose size is unknown the extent is unknown
 * too, which is what the runtime reports. The receiver's trailing dimensions are preserved
 * unchanged.
 *
 * <p>A bound need not be a literal. It resolves through the flow-sensitive chase, which folds
 * arithmetic over configuration constants and sees through {@code int()} coercion, so a bound
 * written as {@code i * int(total / parts)} computes rather than degrading (wala/ML#841).
 *
 * <p>For any other pattern ({@code [a:b]}, {@code [::s]}, non-constant bounds) the leading axis is
 * DEGRADED rather than passed through, because a slice that shortens its source does not have the
 * source's extent and reporting one asserts a length the slice cannot produce (wala/ML#841). Only a
 * subscript that leaves the leading axis whole ({@code [:]}, {@code [0:]}, {@code [::1]}) still
 * carries the receiver's extent forward. The multi-dimensional path reaches the same answer through
 * {@code sliceExtent}, and the degradation target follows its convention: {@code Unresolved} for an
 * uncomputable extent over a fixed axis, {@code Dynamic} only where the receiver's axis already
 * carries {@code None}-evidence (wala/ML#721).
 *
 * <p>Broader slice vocabulary is out of scope per wala/ML#405.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class SliceBuiltinOperation extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(SliceBuiltinOperation.class.getName());

  /**
   * {@inheritDoc}
   *
   * @implNote The anchoring source's pointer key: two different subscripts of the same kind in one
   *     function are different operations, and the class-plus-method comparison alone would cut the
   *     inner subscript of a chain (e.g., {@code a = x[:, 0]; b = a[:2]}) as false self-recursion,
   *     dropping its resolution to the receiver-aliased points-to union — the wala/ML#825 symptom
   *     one hop in. A genuine self-read still matches on its own key.
   */
  @Override
  protected Object operationDiscriminator() {
    return this.getSource() != null ? this.getSource().getPointerKey() : null;
  }

  protected SliceBuiltinOperation(PointsToSetVariable source) {
    super(source);
  }

  protected SliceBuiltinOperation(CGNode node) {
    super(node);
  }

  /**
   * Returns the origin of the slice result by classifying its receiver (wala/ML#731): slicing
   * preserves the producing library under the runtime-type rule (wala/ML#724), since an ndarray
   * slice is an ndarray and a {@code Tensor} slice a {@code Tensor}. A receiver that does not
   * resolve keeps the TensorFlow default, preserving the pre-wala/ML#724 reading.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The origin of the slice result.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    CallSiteView view = findCallSite(builder);
    if (view == null) return super.getOrigins(builder);
    PointerKey pk =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(view.callerNode(), view.receiverVn);
    if (builder.getPropagationSystem().isImplicit(pk)) return super.getOrigins(builder);
    PointsToSetVariable receiver = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
    if (receiver == null) return super.getOrigins(builder);

    Set<Pair<CGNode, Integer>> inProgress = RECEIVER_ORIGINS_IN_PROGRESS.get();
    Pair<CGNode, Integer> key = Pair.make(view.callerNode(), view.receiverVn);
    if (!inProgress.add(key)) {
      noteGuardDecision();
      // A cyclic revisit: the receiver's only producer is this slice, so no origin evidence, not
      // the TensorFlow default (wala/ML#730, wala/ML#979).
      return EnumSet.noneOf(TensorOrigin.class);
    }
    try {
      TensorGenerator generator;
      try {
        generator = TensorGeneratorFactory.getGenerator(receiver, builder);
      } catch (IllegalArgumentException e) {
        return super.getOrigins(builder);
      }
      return generator == null ? super.getOrigins(builder) : generator.getOrigins(builder);
    } finally {
      inProgress.remove(key);
    }
  }

  /**
   * Per-thread set of the slice receivers whose origins are currently being classified.
   *
   * <p>Breaks unbounded recursion on a loop-carried slice ({@code context = context[1:]} in a
   * loop): the receiver is a φ of the slice's own result, so its generator is this slice again,
   * whose origin classification revisits the receiver. A revisit contributes no origin evidence, as
   * for a delegating generator whose value never resolved, so the loop's other arms decide. The
   * TensorFlow default would instead assert a library for a value whose only producer is itself,
   * which is wrong for an ndarray carried around the loop. The guard mirrors {@link
   * ElementWiseOperation}'s operand guard; its {@code null} lets the other operand decide, and a
   * slice has one receiver (wala/ML#979).
   */
  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> RECEIVER_ORIGINS_IN_PROGRESS =
      ThreadLocal.withInitial(HashSetFactory::make);

  /**
   * Returns whether this thread has a {@link #RECEIVER_ORIGINS_IN_PROGRESS} frame open.
   *
   * @return {@code true} iff the guard is in progress.
   */
  static boolean guardInProgress() {
    return !RECEIVER_ORIGINS_IN_PROGRESS.get().isEmpty();
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    LOGGER.fine(() -> "Entered getDefaultShapes for source=" + describe(source));
    CallSiteView view = findCallSite(builder);
    if (view == null) {
      LOGGER.fine(() -> "No call site resolved for " + describe(source));
      return null;
    }
    if (receiverIsPythonSequence(builder, view)) return Set.of();

    Set<List<Dimension<?>>> receiverShapes;
    try {
      // `getShapesOrSSAChain` falls back to an SSA DU walk when the PTS walk hits an implicit
      // PK (e.g., the chained `x_test.reshape(...).astype(...)` path in `neural_network.py`).
      // The SSA chain walker recognises mnist sources, astype, reshape, etc. See wala/ML#405.
      receiverShapes = getShapes(builder, view.callerNode(), view.receiverVn);
    } catch (IllegalArgumentException e) {
      // Both paths failed — treat as ⊤ (null) so dtype inference still proceeds.
      LOGGER.log(
          Level.FINE, "Receiver shape lookup threw IAE for receiverVn=" + view.receiverVn(), e);
      receiverShapes = null;
    }
    final Set<List<Dimension<?>>> capturedReceiverShapes = receiverShapes;
    LOGGER.fine(
        () ->
            "Resolved callerNode="
                + view.callerNode
                + " receiverVn="
                + view.receiverVn
                + " receiverShapes="
                + capturedReceiverShapes);
    // A `null` receiver shape means the receiver is a tensor of unknown shape (⊤), so the slice is
    // ⊤. An empty set means the receiver is not a tensor (⊥): a subscript-slice of a non-tensor
    // (e.g. `x[1::2]` of an opaque `argparse` attribute) is not a tensor either, so propagate ⊥
    // rather than over-typing it to ⊤. wala/ML#656.
    if (receiverShapes == null) return null;
    if (receiverShapes.isEmpty()) return Set.of();

    SubscriptPlan plan = this.planSubscript(builder, view);

    // Multi-dim subscript: `slice(receiver, dim0, dim1, ...)` where each dimension is a
    // `slice(lower, upper, step)` object or an integer index (wala/ML#406). Distinguished from the
    // single `[:k]` form below by the presence of at least one slice-object argument.
    if (plan.dims() != null) {
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      for (List<Dimension<?>> shape : receiverShapes) {
        List<Dimension<?>> out = applySubscriptDims(shape, plan.dims());
        if (out != null) ret.add(out);
      }
      if (!ret.isEmpty()) {
        LOGGER.fine(() -> "Matched multi-dim subscript " + plan.dims() + " → " + ret);
        return ret;
      }
    }

    // The leading-axis forms: a scalar member stands for the whole receiver, as it always has.
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : receiverShapes) {
      if (shape == null || shape.isEmpty()) return receiverShapes;
      ret.add(applyLeadingAxis(shape, plan));
    }
    LOGGER.fine(() -> "Leading-axis subscript " + plan + " → " + ret);
    return ret;
  }

  /**
   * Classifies this subscript once from its call site: the multi-dimensional dimensions, when any
   * argument is a slice object, and otherwise the leading-axis form's bounds and the number of
   * {@code tf.newaxis} tokens. Both the substrate arm ({@link #getDefaultShapes}) and the feed's
   * rule ({@link #subscriptRule}) apply what this returns, so the two read the subscript the same
   * way.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param view The resolved slice call site.
   * @return The subscript's classification.
   */
  private SubscriptPlan planSubscript(PropagationCallGraphBuilder builder, CallSiteView view) {
    List<SubscriptDim> dims = parseSubscriptDims(builder, view);
    boolean startOK =
        isNone(builder, view.callerNode(), view.startVn())
            || constIntEquals(builder, view.callerNode(), view.startVn(), 0);
    boolean stepOK =
        isNone(builder, view.callerNode(), view.stepVn())
            || constIntEquals(builder, view.callerNode(), view.stepVn(), 1);
    Integer stop = constInt(builder, view.callerNode(), view.stopVn());
    // Whether the receiver's extent may be carried forward depends on whether the subscript
    // constrains the leading axis at all: a full slice (`[:]`, `[0:]`, `[::1]`) preserves it,
    // while any supplied bound or non-unit step shortens it by an amount we could not compute.
    // Passing the receiver's extent through in the latter case asserts a length the slice does not
    // produce, which is worse than admitting ignorance: a single concrete extent, asserted
    // confidently and wrong, gives a consumer nothing to defend against (wala/ML#841).
    boolean constrainsLeadingAxis =
        !startOK || !stepOK || !isNone(builder, view.callerNode(), view.stopVn());
    // If the compound subscript includes `tf.newaxis` tokens (e.g., `x[:n, ..., newaxis]`), each
    // one inserts a size-1 dim. Append them to the receiver shape — better than dropping the
    // size-1 dim entirely, which otherwise leaks the pre-subscript shape downstream.
    int newaxisCount = countNewaxisArgs(builder, view.callerNode(), view.call());
    return new SubscriptPlan(
        dims, startOK && stepOK ? stop : null, constrainsLeadingAxis, newaxisCount);
  }

  /**
   * Applies the leading-axis forms to one non-scalar receiver shape.
   *
   * @param shape The receiver's dimensions, non-empty.
   * @param plan The subscript's classification.
   * @return The subscript's dimensions for that receiver shape.
   */
  private static List<Dimension<?>> applyLeadingAxis(List<Dimension<?>> shape, SubscriptPlan plan) {
    if (plan.boundedStop() != null) {
      List<Dimension<?>> out = new ArrayList<>(shape.size());
      // The bound is an upper limit, not the resulting extent: `x[:k]` yields `k` elements only
      // when the axis has at least `k` of them, and against an axis whose size is unknown the
      // result is unknown too, which is what the runtime reports. Claiming `k` there would assert
      // a length the slice need not produce (wala/ML#841).
      out.add(sliceExtentFromZero(shape.get(0), plan.boundedStop()));
      for (int i = 1; i < shape.size(); i++) out.add(shape.get(i));
      return out;
    }
    if (!plan.constrainsLeadingAxis() && plan.newaxisCount() == 0) return shape;
    List<Dimension<?>> out = new ArrayList<>(shape);
    if (plan.constrainsLeadingAxis()) {
      // Slice bounds are Python scalars, so an uncomputable extent over a fixed axis is a fixed
      // runtime size the analysis could not compute; only slicing a `None` axis yields a `None`
      // extent (wala/ML#721). Matches `sliceExtent`'s convention for the multi-dim path.
      Dimension<?> recv = out.get(0);
      out.set(0, recv instanceof DynamicDim ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE);
    }
    for (int i = 0; i < plan.newaxisCount(); i++) out.add(new NumericDim(1));
    return out;
  }

  /**
   * The subscript's shape rule as a function of one receiver shape, its classification resolved
   * once from the call site (the wala/ML#905 form). It is {@link #getDefaultShapes}'s computation
   * over a single member: the multi-dimensional dimensions when they apply to that shape, and the
   * leading-axis forms otherwise. A multi-dimensional subscript that fits no member at all falls
   * back to the leading-axis forms in both arms; where it fits some members but not others, the
   * substrate arm drops the misfits while this rule, which sees one member at a time, gives each
   * misfit the leading-axis answer.
   *
   * @param plan The subscript's classification.
   * @return The rule.
   */
  private static ShapeTransform subscriptRule(SubscriptPlan plan) {
    return input -> {
      if (plan.dims() != null) {
        List<Dimension<?>> out = applySubscriptDims(input, plan.dims());
        if (out != null) return Set.of(out);
      }
      if (input.isEmpty()) return Set.of(input);
      return Set.of(applyLeadingAxis(input, plan));
    };
  }

  /**
   * Declares a {@link TypeFeedKind#TRANSFORM} feed over the subscript's receiver, carrying {@link
   * #subscriptRule} (<a href="https://github.com/wala/ML/issues/953">wala/ML#953</a>). A receiver
   * typed only by dataflow, such as a Keras layer's call result reached as a list element, has an
   * empty points-to set, so this generator's own receiver read resolves nothing and its seed is the
   * pure ⊤. That seed is never pinned (the wala/ML#405 pin requires ranked members), so the
   * receiver's own type reaches the result unchanged through the assignment graph: a column of a
   * rank-2 matrix then carries the matrix's rank-2 shape, and in a union beside the ⊤ seed the
   * result is a wholly unknown member beside a wrongly ranked one. With the feed the ⊤ seed is
   * replaced by the rule applied to the receiver's dataflow state, so the result takes the
   * subscript's shape and the receiver's dtype.
   *
   * <p>The feed is withheld when any points-to member of the receiver is a Python container. A
   * subscript of a {@code tuple}, {@code list} or {@code dict} selects elements rather than slicing
   * a tensor, so its elements keep their own shapes, and the dataflow state the receiver carries is
   * its elements' types, not a tensor's to which the rule applies: {@code tf.math.top_k(x,
   * k=2)[0:1]} holds the {@code (2,)} values unchanged, where the rule would read {@code (1,)}. The
   * guard reads the points-to set, so a container typed only by dataflow is not caught by it, but
   * such a receiver's own variable carries no dataflow state (a container's element state lives on
   * its field keys), so the feed composes nothing there rather than mis-slicing.
   *
   * <p>The feed does not reopen the receiver leak the wala/ML#405 pin blocks. A seed proven on both
   * axes registers no feed, so the pin alone decides it as before. A ranked seed with an unknown
   * dtype takes the dtype fill, which keeps the seed's dimensions and borrows only the receiver's
   * dtype; on that destination the engine keeps the pin's blocking but empties its contribution,
   * since a pin left writing the seed's members beside the fill's would produce a same-shape twin
   * with one unknown dtype (wala/ML#957). Only the pure ⊤ seed, which the pin never covered, is
   * replaced by the rule.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    CallSiteView view = findCallSite(builder);
    if (view == null || view.receiverVn() <= 0) return null;
    PointerKey receiver =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(view.callerNode(), view.receiverVn());
    for (InstanceKey member :
        withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(receiver))) {
      // A member with no allocation site is no container, and a type feed is declared outside the
      // resolver, which would catch a throw (wala/ML#1357).
      AllocationSiteInNode site = findAllocationSiteInNode(member);
      if (site == null) continue;
      TypeReference type = site.concreteType().getReference();
      if (type.equals(PythonTypes.tuple)
          || type.equals(PythonTypes.list)
          || type.equals(PythonTypes.dict)) return null;
    }
    return new TypeFeed(
        TypeFeedKind.TRANSFORM,
        List.of(receiver),
        subscriptRule(this.planSubscript(builder, view)));
  }

  /**
   * Counts how many args beyond the canonical {@code (x, start, stop, step)} resolve to a {@code
   * tf.newaxis} allocation (declared as {@code Ltensorflow/newaxis} in {@code tensorflow.xml}).
   * Used to extend the passthrough shape when the front-end lowers a compound subscript like {@code
   * x[:n, ..., tf.newaxis]} into a {@code slice(...)} invoke with extra tokens.
   *
   * @param builder The propagation call graph builder whose PA we query.
   * @param caller The caller {@link CGNode}.
   * @param call The slice invoke whose args we scan.
   * @return The number of newaxis-typed args across all use positions.
   */
  private static int countNewaxisArgs(
      PropagationCallGraphBuilder builder, CGNode caller, SSAAbstractInvokeInstruction call) {
    int count = 0;
    for (int i = 1; i < call.getNumberOfUses(); i++) {
      int useVn = call.getUse(i);
      if (useVn <= 0) continue;
      PointerKey pk =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, useVn);
      OrdinalSet<InstanceKey> pts =
          withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
      if (pts == null || pts.isEmpty()) continue;
      for (InstanceKey ik : pts) {
        // A member with no allocation site is no `tf.newaxis`. The type feed reads this too,
        // outside the resolver (wala/ML#1357).
        AllocationSiteInNode asin = findAllocationSiteInNode(ik);
        if (asin != null && asin.concreteType().getReference().equals(TensorFlowTypes.NEWAXIS)) {
          count++;
          break;
        }
      }
    }
    return count;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    CallSiteView view = findCallSite(builder);
    if (view == null) return Set.of(DType.UNKNOWN);
    if (receiverIsPythonSequence(builder, view)) return Set.of();
    Set<DType> dtypes;
    try {
      // Parallel to the shape path: use the SSA-DU fallback so chained sources (mnist → astype
      // → reshape → divide → slice) still recover a concrete dtype. See wala/ML#405.
      dtypes = getDTypes(builder, view.callerNode(), view.receiverVn);
    } catch (IllegalArgumentException e) {
      LOGGER.log(
          Level.FINE, "Receiver dtype lookup threw IAE for receiverVn=" + view.receiverVn(), e);
      dtypes = Set.of();
    }
    // getDTypesOrSSAChain can return null (no dtype recovered via the SSA-DU fallback); treat it
    // like an empty set rather than NPEing on isEmpty(). See https://github.com/wala/ML/issues/602.
    return (dtypes == null || dtypes.isEmpty()) ? Set.of(DType.UNKNOWN) : dtypes;
  }

  /**
   * Whether the slice's receiver is a Python list or tuple and nothing else: every member of its
   * points-to set is a list or tuple allocation (wala/ML#1121). Python slices such a receiver into
   * a new list or tuple of its elements, which is no tensor, though the value read of a list of
   * tensors reads it as their stack. A receiver that may also be anything else keeps the reading it
   * had.
   *
   * @param builder The propagation call graph builder.
   * @param view The slice's call site.
   * @return {@code true} iff the receiver is shown to be a Python list or tuple only.
   */
  private static boolean receiverIsPythonSequence(
      PropagationCallGraphBuilder builder, CallSiteView view) {
    if (view.receiverVn() <= 0) return false;
    PointerKey receiver =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(view.callerNode(), view.receiverVn());
    OrdinalSet<InstanceKey> pts =
        withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(receiver));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey member : pts) {
      AllocationSiteInNode site = getAllocationSiteInNode(member);
      if (site == null) return false;
      TypeReference type = site.concreteType().getReference();
      if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return false;
    }
    return true;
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

  /**
   * Resolves the actual {@code slice(x, start, stop, step)} call site behind this generator's
   * source. Works for two source shapes:
   *
   * <ul>
   *   <li>{@link LocalPointerKey} &mdash; the caller's value number for the invoke's result. The
   *       defining instruction is the invoke; its uses carry the four args directly.
   *   <li>{@link ReturnValueKey} &mdash; the slice summary's synthetic return. We walk the call
   *       graph's predecessors of the summary CGNode and find the unique invoke targeting it. If
   *       there is more than one caller with divergent args, we bail (return {@code null}) rather
   *       than risk a wrong union.
   * </ul>
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph and IR are consulted to
   *     locate the call site.
   * @return A {@link CallSiteView} with the caller's node and the four arg value numbers, or {@code
   *     null} if the call site cannot be uniquely resolved.
   */
  private CallSiteView findCallSite(PropagationCallGraphBuilder builder) {
    if (source != null) {
      PointerKey pk = source.getPointerKey();
      if (pk instanceof LocalPointerKey) {
        LocalPointerKey lpk = (LocalPointerKey) pk;
        CGNode caller = lpk.getNode();
        SSAInstruction def = caller.getDU().getDef(lpk.getValueNumber());
        if (def instanceof SSAAbstractInvokeInstruction) {
          return viewOf(caller, (SSAAbstractInvokeInstruction) def);
        }
        return null;
      }
      if (pk instanceof ReturnValueKey) {
        return findViaCalleeNode(builder, ((ReturnValueKey) pk).getNode());
      }
      return null;
    }
    // Manual-node construction (from `createManualGenerator`): `getNode()` is the slice's do()
    // CGNode.
    return findViaCalleeNode(builder, getNode());
  }

  /**
   * Walks the call graph's predecessors of the given callee CGNode to find the unique caller-side
   * invoke that produced it. Shared by the {@link ReturnValueKey} source case (the summary's
   * synthetic return) and the manual-node case (dispatch from {@code createManualGenerator}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph to search.
   * @param callee The {@code Lwala/builtin/slice.do()} callee {@link CGNode}.
   * @return A {@link CallSiteView} pinned to the unique caller and its four argument value numbers,
   *     or {@code null} when no invoke resolves or when there are multiple call sites with
   *     divergent args (ambiguous &mdash; union would be wrong).
   */
  private static CallSiteView findViaCalleeNode(
      PropagationCallGraphBuilder builder, CGNode callee) {
    CallGraph cg = builder.getCallGraph();
    CallSiteView unique = null;
    for (Iterator<CGNode> it = cg.getPredNodes(callee); it.hasNext(); ) {
      CGNode caller = it.next();
      for (Iterator<com.ibm.wala.classLoader.CallSiteReference> sites =
              cg.getPossibleSites(caller, callee);
          sites.hasNext(); ) {
        com.ibm.wala.classLoader.CallSiteReference site = sites.next();
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site)) {
          CallSiteView view = viewOf(caller, call);
          if (view == null) continue;
          if (unique == null) unique = view;
          else return null; // multiple call sites — ambiguous.
        }
      }
    }
    return unique;
  }

  /**
   * Constructs a {@link CallSiteView} for a {@code slice(receiver, ...)} invoke. The single {@code
   * [:k]} form is {@code slice(receiver, start, stop, step)} (5 uses); multi-dim subscripts
   * (wala/ML#406) carry a variable number of dimension arguments. Requires only the receiver plus
   * at least one argument ({@code >= 3} uses); absent {@code start}/{@code stop}/{@code step} slots
   * are filled with {@code -1}. Returns {@code null} for a smaller use count, defending against
   * malformed invokes without throwing.
   *
   * @param caller The caller {@link CGNode} whose IR contains the invoke.
   * @param call The {@link SSAAbstractInvokeInstruction} for the slice call.
   * @return A {@link CallSiteView} with the caller and the receiver/start/stop/step value numbers
   *     (the latter three {@code -1} when absent), or {@code null} if the use count is below 3.
   */
  private static CallSiteView viewOf(CGNode caller, SSAAbstractInvokeInstruction call) {
    // use(0) is the slice builtin; use(1) is the receiver; the rest are arguments. The single
    // `[:k]` form has exactly `slice(receiver, start, stop, step)` (5 uses); multi-dim subscripts
    // (wala/ML#406) can have fewer (e.g. `x[:, 1:]` is 4 uses) or more. Require only the receiver
    // and at least one argument; absent start/stop/step slots are filled with -1.
    if (call.getNumberOfUses() < 3) return null;
    int n = call.getNumberOfUses();
    return new CallSiteView(
        caller,
        call,
        call.getUse(1),
        n > 2 ? call.getUse(2) : -1,
        n > 3 ? call.getUse(3) : -1,
        n > 4 ? call.getUse(4) : -1);
  }

  /**
   * Checks whether the points-to set of {@code vn} in {@code node} consists solely of the Python
   * {@code None} constant. Used to recognize the canonical {@code [:k]} shape where {@code start}
   * and {@code step} are absent.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR contains {@code vn}.
   * @param vn The SSA value number to inspect.
   * @return {@code true} iff {@code vn}'s points-to set is non-empty and every element is a {@link
   *     ConstantKey} whose value is {@code null}; {@code false} otherwise.
   */
  private static boolean isNone(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return false;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts =
        withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts) {
      if (!(ik instanceof ConstantKey)) return false;
      if (((ConstantKey<?>) ik).getValue() != null) return false;
    }
    return true;
  }

  /**
   * Convenience wrapper that returns {@code true} iff {@link #constInt} resolves {@code vn} to a
   * constant integer equal to {@code target}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR contains {@code vn}.
   * @param vn The SSA value number to inspect.
   * @param target The integer value to compare against.
   * @return {@code true} iff {@code vn}'s resolved constant value exists and equals {@code target};
   *     {@code false} otherwise.
   */
  private static boolean constIntEquals(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int target) {
    Integer v = constInt(builder, node, vn);
    return v != null && v == target;
  }

  /**
   * The output extent of {@code recv[:stop]}, a slice from zero with unit step (wala/ML#841).
   *
   * <p>Against a numeric axis the extent is the bound clamped to the axis, since {@code x[:k]}
   * yields {@code k} elements only when the axis has at least {@code k}, and a negative bound
   * counts from the end. Against any other axis the result is unknown: the runtime reports {@code
   * None} there, so claiming the bound would assert a length the slice need not produce. The
   * degraded dimension follows the convention {@code sliceExtent} uses for the multi-dimensional
   * path (wala/ML#721).
   *
   * @param recv The receiver's leading dimension.
   * @param stop The resolved upper bound.
   * @return The output dimension for the leading axis.
   */
  private static Dimension<?> sliceExtentFromZero(Dimension<?> recv, int stop) {
    if (recv instanceof NumericDim) {
      int n = ((NumericDim) recv).value();
      int hi = stop < 0 ? Math.max(0, n + stop) : Math.min(stop, n);
      return new NumericDim(Math.max(0, hi));
    }
    return recv instanceof DynamicDim ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE;
  }

  /**
   * Resolves {@code vn} to a single constant integer value: first from its points-to set, accepting
   * both {@link Integer} and {@link Long} {@link ConstantKey} payloads, and failing that through
   * the flow-sensitive chase, which folds arithmetic over configuration constants (wala/ML#841).
   * Returns {@code null} when neither resolves, when the set contains a non-constant or
   * non-integer, or when it holds multiple distinct integers, since ambiguity is a {@code null}
   * rather than an arbitrary pick.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR contains {@code vn}.
   * @param vn The SSA value number to inspect.
   * @return The resolved constant integer, or {@code null} if it does not resolve to one.
   */
  private static Integer constInt(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return null;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts =
        withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    Integer result = null;
    if (pts != null && !pts.isEmpty()) {
      for (InstanceKey ik : pts) {
        if (!(ik instanceof ConstantKey)) {
          result = null;
          break;
        }
        Object v = ((ConstantKey<?>) ik).getValue();
        int n;
        if (v instanceof Integer) n = (Integer) v;
        else if (v instanceof Long) n = ((Long) v).intValue();
        else {
          result = null;
          break;
        }
        if (result == null) result = n;
        else if (result != n) {
          result = null;
          break;
        }
      }
    }
    if (result != null) return result;
    // A bound written as an expression over configuration constants (`i * per_device`, or an
    // `int(total / parts)` quotient) has no folded constant in its points-to set, so the
    // points-to read above declines on exactly the bounds a program most often computes. Fall
    // back to the flow-sensitive chase, which folds the arithmetic (wala/ML#841).
    return resolveIntFlowSensitively(
        builder, node, vn, HashSetFactory.make(), FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
  }

  /**
   * Parses the arguments of a {@code slice(receiver, dim0, dim1, ...)} invoke as multi-dim
   * subscript dimensions. Each argument is a {@code slice(lower, upper, step)} object (a {@code
   * :}-style dimension), an ellipsis, a newaxis, or an integer index (which drops an axis).
   *
   * <p>Engages multi-dim handling only when at least one argument is a slice object, which is the
   * marker that distinguishes a multi-dim subscript carrying a {@code :} from the single {@code
   * [:k]} form (whose arguments are bare {@code None}/integer bounds, not slice objects).
   * Subscripts with no slice &mdash; a pure-integer index like {@code x[0, 1]} or a pure
   * ellipsis/newaxis like {@code x[..., None]} &mdash; are lowered to a different IR form (a {@code
   * PythonPropertyRead} / {@code OBJECT_REF}) handled by {@link TensorElementGenerator} or {@link
   * NdarraySubscriptOperation}, so they do not reach this method.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param view The resolved slice call site.
   * @return The parsed dimensions, or {@code null} if there is no slice object (the single {@code
   *     [:k]} form) or any argument is unrecognized.
   */
  private List<SubscriptDim> parseSubscriptDims(
      PropagationCallGraphBuilder builder, CallSiteView view) {
    SSAAbstractInvokeInstruction call = view.call();
    CGNode caller = view.callerNode();
    int n = call.getNumberOfUses();
    List<SubscriptDim> dims = new ArrayList<>();
    boolean sawSlice = false;
    for (int u = 2; u < n; u++) {
      SubscriptDim d = classifyDim(builder, caller, call.getUse(u));
      if (d == null) return null; // bare bound (single `[:k]` form) or unrecognized.
      if (d.isSlice()) sawSlice = true;
      dims.add(d);
    }
    return sawSlice ? dims : null;
  }

  /**
   * Classifies a single subscript-argument value number as a slice dimension or an integer index.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param caller The caller {@link CGNode}.
   * @param argVn The argument value number.
   * @return a slice or index {@link SubscriptDim}, or {@code null} when the argument is neither (a
   *     bare {@code None} or a value not known to be an integer, as in the single {@code [:k]}
   *     bound form).
   */
  private SubscriptDim classifyDim(PropagationCallGraphBuilder builder, CGNode caller, int argVn) {
    if (argVn <= 0) return null;
    if (isSliceObject(builder, caller, argVn)) {
      SSAAbstractInvokeInstruction inv =
          (SSAAbstractInvokeInstruction) caller.getDU().getDef(argVn);
      // slice(lower, upper, step): uses 1, 2, 3.
      return SubscriptDim.slice(
          bound(builder, caller, inv.getUse(1)),
          bound(builder, caller, inv.getUse(2)),
          bound(builder, caller, inv.getUse(3)));
    }
    // Ellipsis (`...`) expands to fill the unconsumed axes; newaxis (`None` or `tf.newaxis`)
    // inserts a size-1 axis. (In a single `[:k]` slice the bare `None` bounds are not reached
    // here — that form has no slice object, so `parseSubscriptDims` discards it.)
    DimKind special = classifyEllipsisNewaxis(ptsOf(builder, caller, argVn));
    if (special == DimKind.ELLIPSIS) return SubscriptDim.ellipsis();
    if (special == DimKind.NEWAXIS) return SubscriptDim.newaxis();
    // An integer index drops its axis whatever its value, so the value itself is not needed, and an
    // index with no constant value, such as a loop counter, drops it too (wala/ML#1247).
    if (constInt(builder, caller, argVn) != null || isIntegerIndex(builder, caller, argVn))
      return SubscriptDim.index();
    return null;
  }

  /**
   * Whether every value a subscript argument may take is an integer: a constant one, or one of
   * unknown value, whose type-level key the pointer analysis gives it (wala/ML#1148). The points-to
   * set is read without the client-only mask, which hides that key.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param caller The caller {@link CGNode}.
   * @param argVn The argument value number.
   * @return {@code true} iff the argument's points-to set is nonempty and holds only integers.
   */
  private static boolean isIntegerIndex(
      PropagationCallGraphBuilder builder, CGNode caller, int argVn) {
    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, argVn);
    OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(pk);
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts)
      if (ik instanceof ConstantKey<?> constant) {
        if (!(constant.getValue() instanceof Integer) && !(constant.getValue() instanceof Long))
          return false;
      } else if (!(ik instanceof ConcreteTypeKey)
          || !PythonTypes.PYTHON_INT.equals(ik.concreteType().getReference())) return false;
    return true;
  }

  /**
   * Classifies a subscript argument's points-to set as ellipsis ({@code ...}) or newaxis ({@code
   * None} / {@code tf.newaxis}), mirroring {@link NdarraySubscriptOperation}'s classifier.
   *
   * @param pts The argument's points-to set.
   * @return {@link DimKind#ELLIPSIS} or {@link DimKind#NEWAXIS}, or {@code null} when the argument
   *     is neither (an integer, a non-constant, an empty set, or an ambiguous mix).
   */
  private static DimKind classifyEllipsisNewaxis(OrdinalSet<InstanceKey> pts) {
    if (pts == null || pts.isEmpty()) return null;
    boolean ellipsis = false;
    boolean newaxis = false;
    for (InstanceKey ik : pts) {
      if (ik instanceof ConstantKey) {
        Object v = ((ConstantKey<?>) ik).getValue();
        if (ELLIPSIS.equals(v)) ellipsis = true;
        else if (v == null) newaxis = true; // `None` is `np.newaxis`.
        else return null; // integer/other — not special.
      } else {
        // A member with no allocation site is no `tf.newaxis`. The type feed reads this too,
        // outside the resolver (wala/ML#1357).
        AllocationSiteInNode asin = findAllocationSiteInNode(ik);
        if (asin != null && asin.concreteType().getReference().equals(TensorFlowTypes.NEWAXIS))
          newaxis = true;
        else return null;
      }
    }
    if (ellipsis && newaxis) return null; // ambiguous.
    return ellipsis ? DimKind.ELLIPSIS : newaxis ? DimKind.NEWAXIS : null;
  }

  /**
   * Returns the points-to set of {@code vn} in {@code caller}, or {@code null} if {@code vn} is
   * invalid.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param caller The caller {@link CGNode}.
   * @param vn The value number.
   * @return The points-to set, or {@code null}.
   */
  private static OrdinalSet<InstanceKey> ptsOf(
      PropagationCallGraphBuilder builder, CGNode caller, int vn) {
    if (vn <= 0) return null;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, vn);
    return withoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
  }

  /**
   * Returns whether {@code argVn}'s defining instruction is a {@code slice(...)} object
   * construction, i.e. the object a {@code :} compiles to inside a multi-dimensional subscript.
   *
   * <p>Resolution goes through the call graph rather than the callable's defining instruction (<a
   * href="https://github.com/wala/ML/issues/824">wala/ML#824</a>). A subscript written at module
   * scope reaches the builtin through a {@link SSANewInstruction}, but one written inside a
   * function body reaches it through an {@code AstLexicalRead} of the enclosing scope's binding,
   * and requiring the {@code new} recognized only the first. Every subscript in a method body was
   * therefore unparsed, which fell through to the single-bound path and passed the receiver's own
   * shape through, so {@code adjacency[:, 0]} reported the receiver's rank instead of dropping the
   * indexed axis.
   *
   * <p>Arity alone does not separate a construction from a two-dimensional application, which has
   * the same four uses. The discriminator is the per-dimension marker {@code
   * PythonTensorAnalysisEngine#isNonTensorSliceConstructor} also uses: an application's arguments
   * carry the results of other slice invokes, one per subscripted dimension, and a construction's
   * bounds never do.
   *
   * <p>That sibling additionally requires the first bound to be a constant. Requiring it here would
   * reject {@code adjacency[lo:hi, 0]}, whose bounds are variables, sending it back to the
   * receiver-passthrough fallback this exists to remove and reintroducing the rank error in another
   * form.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the callee.
   * @param caller The caller {@link CGNode}.
   * @param argVn The argument value number.
   * @return {@code true} iff {@code argVn} is defined by a slice-object construction.
   */
  private static boolean isSliceObject(
      PropagationCallGraphBuilder builder, CGNode caller, int argVn) {
    SSAInstruction def = caller.getDU().getDef(argVn);
    if (!(def instanceof SSAAbstractInvokeInstruction)) return false;
    SSAAbstractInvokeInstruction inv = (SSAAbstractInvokeInstruction) def;
    // `slice(lower, upper, step)` is the callable plus exactly its three bounds; anything wider is
    // an application, which pads the bounds behind the subscripted object.
    if (inv.getNumberOfUses() != 4) return false;
    if (!resolvesToSliceBuiltin(builder, caller, inv)) return false;
    // A two-dimensional application has the same arity. Its arguments carry the per-dimension
    // slice objects, which a construction's bounds never do.
    for (int u = 1; u < inv.getNumberOfUses(); u++) {
      SSAInstruction boundDef = caller.getDU().getDef(inv.getUse(u));
      if (boundDef instanceof SSAAbstractInvokeInstruction
          && resolvesToSliceBuiltin(builder, caller, (SSAAbstractInvokeInstruction) boundDef))
        return false;
    }
    return true;
  }

  /**
   * Returns whether an invoke reaches the {@code slice} builtin. Resolution goes through the call
   * graph rather than the callable's defining instruction, which keeps the answer independent of
   * how the name was reached and correct when an enclosing scope rebinds it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param caller The caller {@link CGNode}.
   * @param invoke The invoke to test.
   * @return {@code true} iff a resolved callee is the {@code slice} builtin.
   */
  private static boolean resolvesToSliceBuiltin(
      PropagationCallGraphBuilder builder, CGNode caller, SSAAbstractInvokeInstruction invoke) {
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(caller, invoke.getCallSite()))
      if (callee.getMethod().getReference().getDeclaringClass().equals(PythonTypes.SLICE_BUILTIN))
        return true;
    return false;
  }

  /**
   * Resolves a slice bound ({@code lower}, {@code upper}, or {@code step}) value number to a {@link
   * Bound}: a constant integer, {@code None}, or unknown (non-constant).
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param caller The caller {@link CGNode}.
   * @param vn The bound's value number.
   * @return The resolved {@link Bound}.
   */
  private static Bound bound(PropagationCallGraphBuilder builder, CGNode caller, int vn) {
    if (isNone(builder, caller, vn)) return Bound.NONE;
    Integer v = constInt(builder, caller, vn);
    return v != null ? Bound.of(v) : Bound.UNKNOWN;
  }

  /**
   * Applies the parsed subscript dimensions to a single receiver shape. Walks the receiver's axes
   * in order: a slice dimension maps its axis to the sliced extent; an index dimension drops its
   * axis. Any receiver axes beyond the explicit dimensions are preserved (an implicit trailing
   * {@code :}).
   *
   * @param input The receiver's shape dims, in order.
   * @param dims The parsed subscript dimensions, in order.
   * @return The output shape, or {@code null} when there are more dimensions than receiver axes.
   */
  private static List<Dimension<?>> applySubscriptDims(
      List<Dimension<?>> input, List<SubscriptDim> dims) {
    // A slice or index consumes one receiver axis; newaxis and ellipsis do not. An ellipsis
    // expands to the axes left over after the consuming dimensions; absent an ellipsis, those
    // left-over axes form an implicit trailing `:`.
    int consuming = 0;
    int ellipsisCount = 0;
    for (SubscriptDim d : dims) {
      DimKind k = d.kind();
      if (k == DimKind.SLICE || k == DimKind.INDEX) consuming++;
      else if (k == DimKind.ELLIPSIS) ellipsisCount++;
    }
    if (ellipsisCount > 1 || consuming > input.size()) return null;
    int ellipsisFill = input.size() - consuming;

    List<Dimension<?>> out = new ArrayList<>();
    int axis = 0;
    for (SubscriptDim d : dims) {
      switch (d.kind()) {
        case NEWAXIS:
          out.add(new NumericDim(1));
          break;
        case ELLIPSIS:
          for (int k = 0; k < ellipsisFill; k++) out.add(input.get(axis++));
          break;
        case SLICE:
          out.add(sliceExtent(input.get(axis++), d));
          break;
        case INDEX:
          axis++; // drop the axis.
          break;
      }
    }
    for (; axis < input.size(); axis++) out.add(input.get(axis)); // implicit trailing `:`.
    return out;
  }

  /**
   * Computes the output extent of one axis under a slice dimension, per Python slice semantics with
   * a unit (or absent) step. A full slice ({@code :}) preserves the axis. Constant bounds against a
   * numeric axis compute the extent numerically (negative bounds index from the end). Anything else
   * degrades — to {@link DynamicDim} when the receiver's axis is itself {@code None}-evidenced,
   * else to {@link UnresolvedDim} (wala/ML#721) — never to ⊤; the axis stays present but its extent
   * is unknown. That includes a {@code :k} slice against an unknown axis, whose extent is the
   * smaller of {@code k} and the axis's length: {@code k} bounds it but does not fix it
   * (wala/ML#1366), as {@code sliceExtentFromZero} reads the single-axis form (wala/ML#841).
   *
   * @param recv The receiver's dimension for this axis.
   * @param d The slice dimension.
   * @return The output dimension for this axis.
   */
  private static Dimension<?> sliceExtent(Dimension<?> recv, SubscriptDim d) {
    Bound lower = d.lower(), upper = d.upper(), step = d.step();
    if (lower.isNone() && upper.isNone() && step.isNone()) return recv; // `:`
    // Slice bounds and steps are Python scalars, so an uncomputable extent over a fixed axis is a
    // fixed runtime size the analysis could not compute; only slicing a `None` axis yields a
    // `None` extent (wala/ML#721).
    Dimension<?> degraded =
        recv instanceof DynamicDim ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE;
    int s = step.isNone() ? 1 : (step.isInt() ? step.value() : 0);
    if (s != 1) return degraded; // non-unit/non-constant/negative step.
    Integer n = (recv instanceof NumericDim) ? ((NumericDim) recv).value() : null;
    if (n == null) return degraded; // unknown axis: `:k` gives `min(k, length)`, not `k`.
    if ((!lower.isNone() && !lower.isInt()) || (!upper.isNone() && !upper.isInt()))
      return degraded; // non-constant bound against a known axis.
    int lo = lower.isNone() ? 0 : lower.value();
    int hi = upper.isNone() ? n : upper.value();
    if (lo < 0) lo = Math.max(0, n + lo);
    if (hi < 0) hi = Math.max(0, n + hi);
    lo = Math.min(lo, n);
    hi = Math.min(hi, n);
    return new NumericDim(Math.max(0, hi - lo));
  }

  /**
   * A resolved slice bound: a constant integer ({@code value} non-null), {@code None} ({@code
   * none}), or unknown/non-constant (neither).
   */
  private record Bound(Integer value, boolean none) {
    static final Bound NONE = new Bound(null, true);
    static final Bound UNKNOWN = new Bound(null, false);

    static Bound of(int v) {
      return new Bound(v, false);
    }

    boolean isNone() {
      return none;
    }

    boolean isInt() {
      return value != null;
    }
  }

  /** The kind of a multi-dim subscript dimension. */
  private enum DimKind {
    SLICE,
    INDEX,
    NEWAXIS,
    ELLIPSIS
  }

  /**
   * One dimension of a multi-dim subscript: a slice (carrying {@code lower}/{@code upper}/{@code
   * step} bounds), an integer index, a newaxis, or an ellipsis.
   */
  private record SubscriptDim(DimKind kind, Bound lower, Bound upper, Bound step) {
    static SubscriptDim slice(Bound lower, Bound upper, Bound step) {
      return new SubscriptDim(DimKind.SLICE, lower, upper, step);
    }

    static SubscriptDim index() {
      return new SubscriptDim(DimKind.INDEX, null, null, null);
    }

    static SubscriptDim newaxis() {
      return new SubscriptDim(DimKind.NEWAXIS, null, null, null);
    }

    static SubscriptDim ellipsis() {
      return new SubscriptDim(DimKind.ELLIPSIS, null, null, null);
    }

    boolean isSlice() {
      return kind == DimKind.SLICE;
    }
  }

  /**
   * A subscript's classification, resolved once from its call site.
   *
   * @param dims The multi-dimensional subscript's dimensions, or {@code null} for the single
   *     leading-axis form.
   * @param boundedStop The {@code [:k]} form's resolved bound, or {@code null} when the subscript
   *     is not that form.
   * @param constrainsLeadingAxis Whether a bound or a non-unit step constrains the leading axis.
   * @param newaxisCount The number of {@code tf.newaxis} tokens among the arguments.
   */
  private record SubscriptPlan(
      List<SubscriptDim> dims,
      Integer boundedStop,
      boolean constrainsLeadingAxis,
      int newaxisCount) {}

  /**
   * A positional snapshot of a {@code slice(x, start, stop, step)} invoke, pinned to the caller
   * whose IR contains it. Bridges the gap between a generator source (either a {@link
   * LocalPointerKey} in the caller or a {@link ReturnValueKey} from the slice summary) and the
   * value numbers of the four actual args, so {@link #getDefaultShapes} and {@link
   * #getDefaultDTypes} can resolve them against the caller's SSA.
   *
   * @param callerNode The caller {@link CGNode} whose IR contains the invoke.
   * @param call The {@link SSAAbstractInvokeInstruction} itself, kept so callers can scan args
   *     beyond the canonical four for compound-subscript tokens (e.g., {@code tf.newaxis}).
   * @param receiverVn SSA value number of the receiver ({@code x}) in {@code callerNode}.
   * @param startVn SSA value number of the {@code start} argument.
   * @param stopVn SSA value number of the {@code stop} argument.
   * @param stepVn SSA value number of the {@code step} argument.
   */
  private record CallSiteView(
      CGNode callerNode,
      SSAAbstractInvokeInstruction call,
      int receiverVn,
      int startVn,
      int stopVn,
      int stepVn) {}
}
