package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.types.PythonTypes.INIT_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.loader.PythonLoader.PythonClass;
import com.ibm.wala.cast.python.loader.PythonLoader.PythonSummaryShellClass;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A generator for invocations of {@code tf.keras.layers.Dense}.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense">tf.keras.layers.Dense</a>
 * @author <a href="mailto:khatchad@hunter.cuny.edu>">Raffi Khatchadourian</a>
 */
public class DenseCall extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(DenseCall.class.getName());

  private static final String DENSE_UNITS_FIELD_NAME = "units";

  /**
   * Name of the constructor argument the model file stores on the layer instance, giving the size
   * of the output's last axis.
   *
   * <p>Overridable because a sibling layer names the same idea differently: a convolution calls it
   * {@code filters}. The lookup is otherwise identical, so it is shared rather than copied.
   *
   * @return The field name to read off the layer instance.
   */
  protected String getUnitsFieldName() {
    return DENSE_UNITS_FIELD_NAME;
  }

  /**
   * Per-thread set of {@code Dense.__call__} nodes whose input shape is currently being computed.
   *
   * <p>Breaks unbounded recursion when a layer call's input flows back to itself. The motivating
   * case is a loop over a list of layers ({@code for layer in self.my_layers: x = layer(x)}): under
   * 1-CFA the list elements collapse to a single {@code Dense.__call__} node, so that node's input
   * points-to set includes its own output, and {@link #getInputShapes} would otherwise recurse on
   * the same node forever. On re-entry for an in-progress node we return {@code null}, letting the
   * other phi operand (e.g., the upstream {@code Flatten} output) supply the base shape. See
   * wala/ML#599.
   */
  private static final ThreadLocal<Set<CGNode>> INPUT_SHAPE_NODES_IN_PROGRESS =
      ThreadLocal.withInitial(HashSet::new);

  /**
   * Returns whether this thread has a {@link #INPUT_SHAPE_NODES_IN_PROGRESS} frame open.
   *
   * @return {@code true} iff the guard is in progress.
   */
  static boolean guardInProgress() {
    return !INPUT_SHAPE_NODES_IN_PROGRESS.get().isEmpty();
  }

  /**
   * Parameter positions and names for calls to {@code tf.keras.layers.Dense}.
   *
   * @see <a
   *     href="https://github.com/keras-team/keras/blob/f6c4ac55692c132cd16211f4877fac6dbeead749/keras/src/layers/core/dense.py#L149">Dense.call</a>
   */
  protected enum Parameters {
    /** The layer itself. */
    SELF,

    /** The input tensors. */
    INPUTS;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected DenseCall(PointsToSetVariable source) {
    super(source);
  }

  protected DenseCall(CGNode node) {
    super(node);
  }

  /**
   * Derives possible values for the 'units' parameter of the `Dense` layer.
   *
   * <p>Derives possible values for the 'units' parameter of the `Dense` layer by analyzing the
   * points-to set of the `self` parameter (the `Dense` layer instance) and extracting the value of
   * the 'units' field from that instance.
   *
   * @param builder The call graph builder used to perform points-to analysis and resolve field
   *     references.
   * @return A set of possible values for the 'units' parameter of the `Dense` layer.
   */
  protected Set<Long> getPossibleUnits(PropagationCallGraphBuilder builder) {
    Set<Long> ret = new HashSet<>();

    // Extract the 'units' value from the Dense layer instance (Parameters.SELF).
    OrdinalSet<InstanceKey> selfPTS =
        this.getArgumentPointsToSet(builder, Parameters.SELF.getIndex(), Parameters.SELF.getName());
    LOGGER.fine(
        () ->
            "Found `self` points-to set: "
                + describe(selfPTS)
                + " for node: "
                + describe(this.getNode())
                + ".");

    if (selfPTS != null)
      for (InstanceKey selfIK : selfPTS) {
        int before = ret.size();
        LOGGER.finer(
            () ->
                "Found `self` instance key: "
                    + describe(selfIK)
                    + " for node: "
                    + describe(this.getNode())
                    + ".");

        // Extract the 'units' value from the Dense layer instance (Parameters.SELF).
        AllocationSiteInNode selfASIN = getAllocationSiteInNode(selfIK);

        // Create a field reference for the 'units' field of the Dense layer instance.
        FieldReference unitsFieldRef =
            FieldReference.findOrCreate(
                selfASIN.concreteType().getReference(),
                findOrCreateAsciiAtom(this.getUnitsFieldName()),
                Root);

        IField f = builder.getClassHierarchy().resolveField(unitsFieldRef);

        if (f != null) {
          PointerKey fieldPK = builder.getPointerKeyForInstanceField(selfASIN, f);
          LOGGER.finer(
              "Field pointer key: "
                  + describe(fieldPK)
                  + " for field reference: "
                  + unitsFieldRef
                  + ".");

          OrdinalSet<InstanceKey> unitsPTS =
              excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(fieldPK));
          LOGGER.finer(
              "Points-to set: "
                  + describe(unitsPTS)
                  + " for field pointer key: "
                  + describe(fieldPK)
                  + ".");

          Set<Long> unitValues = getPossibleLongValues(unitsPTS);
          LOGGER.finer(
              "Possible `units` values: " + unitValues + " for points-to set: " + unitsPTS + ".");

          // A multi-valued field is commonly a dead library default unioned with the live
          // override reaching the constructor argument (wala/ML#769); the flow-refined
          // constructor argument is the value that holds for this instance, and a declined
          // refinement keeps the union.
          if (unitValues != null && unitValues.size() > 1) {
            CGNode constructorNode = selfASIN.getNode();
            if (constructorNode.getIR() != null
                && constructorNode.getIR().getNumberOfParameters() > 1) {
              Integer refined =
                  TensorGenerator.resolveIntFlowSensitively(
                      builder,
                      constructorNode,
                      constructorNode.getIR().getParameter(1),
                      HashSetFactory.make(),
                      FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
              if (refined != null) unitValues = Set.of(refined.longValue());
            }
          }

          // A null result means `units` is not statically resolvable (wala/ML#669); skip it
          // rather than crashing or claiming a partial value.
          if (unitValues != null) ret.addAll(unitValues);
        }

        if (ret.size() == before) {
          Set<Long> inherited =
              unitsFromInheritedConstructor(builder, selfASIN, this.getUnitsFieldName());
          if (inherited != null) ret.addAll(inherited);
        }

        if (ret.size() == before) {
          Set<Long> passed = this.unitsFromConstructorCalls(builder, selfASIN);
          if (passed != null) ret.addAll(passed);
        }
      }

    return ret;
  }

  /**
   * The sizes an instance of a program class that subclasses this generator's built-in layer was
   * constructed with, when the class inherits the layer's constructor (wala/ML#1108). Such an
   * instance is allocated in the program class's synthesized constructor, which does not run the
   * built-in layer's summary, so the layer's field holding the size is never written. The class
   * passes its constructor arguments on to the built-in layer's, whose first parameter is the size
   * for every layer this generator types ({@code units} or {@code filters}), so the size is, at
   * each call of the synthesized constructor, the first positional argument or else the argument
   * the size's keyword names.
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the analysis.
   * @param self The layer instance.
   * @param sizeName The name of the built-in layer's size parameter.
   * @return The sizes, empty when the instance is not of a program class or when the class or a
   *     program base declares {@code __init__}, or {@code null} when a call is not the program's
   *     own, passes no readable size, or passes one that does not resolve to an integer.
   */
  private static Set<Long> unitsFromInheritedConstructor(
      PropagationCallGraphBuilder builder, AllocationSiteInNode self, String sizeName) {
    IClassHierarchy cha = builder.getClassHierarchy();
    // A program class's instance is allocated as an `object` in its synthesized constructor, so the
    // class is the constructor's.
    CGNode constructor = self.getNode();
    IClass type = constructor.getMethod().getDeclaringClass();
    if (!isProgramClass(type)) return Collections.emptySet();
    for (IClass c = type; isProgramClass(c); c = c.getSuperclass())
      if (cha.lookupClass(
              TypeReference.findOrCreateClass(
                  c.getClassLoader().getReference(),
                  "$" + c.getName().toString().substring(1),
                  INIT_METHOD_NAME))
          != null) return Collections.emptySet();
    Set<Long> ret = new HashSet<>();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller :
        getCallerInvokes(builder, constructor)) {
      // Only a program's own call passes the constructor's arguments in their written order; a
      // synthetic caller, such as a dispatch trampoline or a library summary, may put something
      // else in that slot.
      if (caller.fst.getMethod().isSynthetic()) return null;
      // The class object is the call's first positional use, and the first argument its second.
      if (!(caller.snd instanceof PythonInvokeInstruction call)) return null;
      int size;
      if (call.getNumberOfPositionalParameters() > 1 && !call.isPositionalSlotStarred(1))
        size = call.getUse(1);
      else if (call.firstStarredPosition() == -1) size = call.getUse(sizeName);
      else return null;
      if (size < 0) return null;
      Integer units =
          TensorGenerator.resolveIntFlowSensitively(
              builder, caller.fst, size, HashSetFactory.make(), FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
      LOGGER.fine(
          () ->
              "Size from the inherited constructor of "
                  + describe(self)
                  + " at "
                  + describe(caller.fst)
                  + ": "
                  + units
                  + " (wala/ML#1108).");
      if (units == null) return null;
      ret.add(units.longValue());
    }
    return ret;
  }

  /**
   * The sizes the program's calls of a layer's constructor pass, resolved in each caller's frame
   * through the dimension-fold arms of {@link #resolveValueDims} (wala/ML#1112). The field the
   * constructor stores the size in holds nothing the analysis reads when the size is computed:
   * {@code Dense(input_shape[-1])} in a layer's {@code build}, whose {@code input_shape} is the
   * layer call's input shape, or {@code Dense(self.heads * self.head_size)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the analysis.
   * @param self The layer instance.
   * @return The sizes, or {@code null} when a call is not the program's own, passes no readable
   *     size, or passes one that does not resolve to integers, since a size that one call leaves
   *     unread may be any.
   */
  private Set<Long> unitsFromConstructorCalls(
      PropagationCallGraphBuilder builder, AllocationSiteInNode self) {
    CGNode constructor = self.getNode();
    Set<Long> ret = HashSetFactory.make();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller :
        getCallerInvokes(builder, constructor)) {
      // Only a program's own call passes the constructor's arguments in their written order.
      if (caller.fst.getMethod().isSynthetic()) return null;
      if (!(caller.snd instanceof PythonInvokeInstruction call)) return null;
      int size;
      if (call.getNumberOfPositionalParameters() > 1 && !call.isPositionalSlotStarred(1))
        size = call.getUse(1);
      else if (call.firstStarredPosition() == -1) size = call.getUse(this.getUnitsFieldName());
      else return null;
      if (size < 0) return null;
      Set<Dimension<?>> dims = this.resolveValueDims(builder, caller.fst, size);
      if (dims == null || dims.isEmpty()) return null;
      for (Dimension<?> dim : dims) {
        if (!(dim instanceof NumericDim numeric)) return null;
        ret.add((long) numeric.value());
      }
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * Whether the given class is one the program defines, rather than a library summary's class
   * shell.
   *
   * @param c The class.
   * @return Whether {@code c} is a program class.
   */
  private static boolean isProgramClass(IClass c) {
    return c instanceof PythonClass && !(c instanceof PythonSummaryShellClass);
  }

  /**
   * Reads this generator's settled types for seeding, promoting a ⊥ settlement to the unknown
   * tensor: a {@code Dense.__call__} result is a tensor by construction, so a ⊥-settled shape
   * evaluation means the inputs never resolved (the engine's clause-3 ascent bottom, wala/ML#758),
   * not that the value is a non-tensor. Without the promotion the seed drops the variable, the
   * historical lattice mistake of reading ⊥ where ⊤ is meant.
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the analysis.
   * @return The settled types, with a ⊥ shape settlement read as shape-⊤.
   */
  @Override
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    ShapeResult shapes = memoizedShapeResult(builder, this);
    if (!shapes.isBottom()) return super.getTensorTypes(builder);
    Set<DType> dTypes = memoizedDTypes(builder, this);
    if (dTypes == null || dTypes.isEmpty()) return null;
    Set<TensorType> ret = HashSetFactory.make();
    for (DType dtype : dTypes) ret.add(TensorType.of(dtype, null, TensorType.Layout.DENSE));
    return ret;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    LOGGER.fine(() -> "Deriving shape for Dense call at: " + describe(this.getNode()));

    Set<List<Dimension<?>>> inputShapes = this.getInputShapes(builder);
    if (inputShapes == null) return null;
    // The engine's ⊥ (still-unresolved inputs) propagates as ⊥ so this evaluation ascends with
    // them instead of freezing a transient ⊤ into its join (wala/ML#758 clause 3); outside the
    // engine an empty set keeps the historical ⊤.
    if (inputShapes.isEmpty())
      return WorklistTypeResolver.active(builder) == null ? null : Collections.emptySet();

    // A size the analysis cannot read is a fixed runtime integer, so its axis is `Unresolved`, as
    // for a convolution's `filters` (wala/ML#1112).
    Set<Long> unitValues = this.getPossibleUnits(builder);
    Set<Dimension<?>> lastDims = HashSetFactory.make();
    for (Long units : unitValues) if (units != null) lastDims.add(new NumericDim(units.intValue()));
    if (lastDims.isEmpty()) lastDims.add(UnresolvedDim.INSTANCE);

    Set<List<Dimension<?>>> outputShapes = new HashSet<>();
    for (List<Dimension<?>> inputShape : inputShapes) {
      if (inputShape.isEmpty()) continue;

      // For each possible size, set the last dimension of the output shape to it.
      for (Dimension<?> lastDim : lastDims) {
        List<Dimension<?>> outShape = new ArrayList<>(inputShape);
        outShape.set(outShape.size() - 1, lastDim);
        outputShapes.add(outShape);
      }
    }

    return outputShapes;
  }

  /**
   * Resolves the input tensor shapes for this {@code Dense.__call__} invocation, guarding against
   * cyclic self-recursion before delegating to {@link
   * #computeInputShapes(PropagationCallGraphBuilder)}.
   *
   * <p>The guard ({@link #INPUT_SHAPE_NODES_IN_PROGRESS}) breaks the recursion that arises when a
   * layer call's input flows back to itself — e.g., a loop over a list of layers whose collapsed
   * 1-CFA node feeds its own output back in as input. See wala/ML#599.
   *
   * @param builder The propagation call graph builder used for points-to analysis and factory
   *     dispatch.
   * @return The set of possible input shapes, or {@code null} if neither path resolves a shape or
   *     the node is already being resolved on this thread (cycle).
   */
  protected Set<List<Dimension<?>>> getInputShapes(PropagationCallGraphBuilder builder) {
    // A composed layer's input is the fold's running shape (wala/ML#832). Answering before the
    // engine divert below is not an optimization: the divert keys on the anchoring NODE, and a
    // fold anchors every layer of one model at the same model-call node, so two `Dense` layers in
    // one `Sequential` would share a key and the second would read the first's answer.
    ComposedArguments composed = this.getComposedArguments();
    if (composed != null) return composed.inputShapes();

    CGNode self = this.getNode();
    // The thread-local guard breaks real recursion, which exists only on the null-engine path.
    // Under the engine, reads never recurse, and the guard's null was an engine-invisible cycle
    // break: it read no engine keys, so the evaluation it broke settled on an order-dependent ⊤
    // with no dependency edges to reschedule it when the inputs later resolved (wala/ML#753; the
    // with-predecessor pin measurement and the shuffle seeds reproduce the same flip). The
    // computation is node-determined, so the query is shared reader-neutrally by every generator
    // anchored at the node, and the loop-carried self-cycle converges from its acyclic base like
    // any other engine cycle.
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine != null) {
      Object key = this.boundKey(Pair.make("dense-input-shapes", self));
      java.util.function.Supplier<Object> transfer =
          () -> ShapeResult.fromLegacy(this.computeInputShapes(builder));
      ShapeResult diverted =
          (ShapeResult)
              (engine.isEvaluating()
                  ? engine.read(key, transfer, true)
                  : engine.demand(key, transfer, true));
      return diverted.toLegacy();
    }
    Set<CGNode> inProgress = INPUT_SHAPE_NODES_IN_PROGRESS.get();
    if (!inProgress.add(self)) {
      noteGuardDecision();
      // Cyclic chain: this `Dense.__call__` node's input flows back to itself (e.g., a layer-list
      // loop whose output feeds in as its own input under 1-CFA node collapse). Break the cycle;
      // the other phi operand supplies the base shape. See wala/ML#599.
      LOGGER.fine(
          () ->
              "getInputShapes: cycle detected at node " + describe(self) + "; breaking recursion.");
      return null;
    }
    try {
      return this.computeInputShapes(builder);
    } finally {
      inProgress.remove(self);
    }
  }

  /**
   * Computes the input tensor shapes for this {@code Dense.__call__} invocation. Always invoked
   * under the {@link #INPUT_SHAPE_NODES_IN_PROGRESS} cycle guard established by {@link
   * #getInputShapes(PropagationCallGraphBuilder)}.
   *
   * <p>Primary path: walks the {@code inputs} argument's points-to set and dispatches the
   * allocating node through {@link #createManualGenerator(CGNode, PropagationCallGraphBuilder)}.
   * This works when the input is a producer recognized by the manual-dispatch path (e.g., {@code
   * tf.keras.Input}, {@code tf.random.uniform}, {@code tf.ones}).
   *
   * <p>Fallback path: when the primary path yields nothing — typically because the input is the
   * result of another layer call (e.g., {@code Flatten.__call__}, {@code Dense.__call__}, {@code
   * Dropout.__call__}), whose allocating node type is not in {@link #createManualGenerator(CGNode,
   * PropagationCallGraphBuilder)}'s switch — walks to the {@code inputs} value number in this
   * summary method's IR and delegates to {@link #getShapes(PropagationCallGraphBuilder, CGNode,
   * int)}. That path re-enters the factory via {@link TensorGeneratorFactory#getGenerator} on the
   * upstream call's result, which knows {@code FLATTEN_LAYER_CALL}, {@code DENSE_CALL}, etc. See
   * wala/ML#358.
   *
   * @param builder The propagation call graph builder used for points-to analysis and factory
   *     dispatch.
   * @return The set of possible input shapes, or {@code null} if neither the PTS walk nor the
   *     SSA-chain fallback resolves a shape.
   */
  private Set<List<Dimension<?>>> computeInputShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> inputPts =
        this.getArgumentPointsToSet(
            builder, Parameters.INPUTS.getIndex(), Parameters.INPUTS.getName());

    // The input is read like any other value: each instance key's shape comes from the
    // generator its allocation resolves to, whether a producer summary, a slice or an arithmetic
    // result allocated at its operator, or a summarized array (wala/ML#1009).
    ShapeResult fromValue = this.getShapeResultOfValue(builder, inputPts, false);
    LOGGER.fine(() -> "Found input shapes: " + fromValue + ".");
    Set<List<Dimension<?>>> ret = new HashSet<>(fromValue.members());
    boolean primaryUnknown = fromValue.hasUnknown();

    // A rank-heterogeneous union is the signature of an allocation a dead return arm delivered
    // (wala/ML#900, wala/ML#1020): the input's points-to set holds it although the input's value
    // never does. Read the argument in the callers' frames instead, where the value read's gates
    // apply, when that read is complete and narrower. Under the engine only, as the value read's
    // gates are (wala/ML#1021).
    if (!ret.isEmpty()
        && !primaryUnknown
        && distinctRankCount(fromValue) >= 2
        && WorklistTypeResolver.active(builder) != null) {
      ShapeResult viaCallers =
          this.getArgumentShapeResultViaCallers(
              builder, Parameters.INPUTS.getIndex(), Parameters.INPUTS.getName());
      // Only a complete read that is strictly narrower than the union replaces it: a wider or
      // equal complete read is another union, not a narrowing, and no ⊥ is minted here, since a
      // generator-level ⊥ made without an on-stack read is one a later producer read takes as final
      // and marks unknown, which the join keeps (measured on a transformer stack: the round trip's
      // guards stopped deciding).
      boolean narrower =
          !viaCallers.hasUnknown()
              && !viaCallers.members().isEmpty()
              && fromValue.members().containsAll(viaCallers.members())
              && viaCallers.members().size() < fromValue.members().size();
      LOGGER.fine(
          () ->
              "Rank-heterogeneous Dense input union "
                  + fromValue.members()
                  + ", via callers "
                  + viaCallers
                  + (narrower ? "; reading the callers." : "; kept."));
      if (narrower) return new HashSet<>(viaCallers.members());
    }

    if (!ret.isEmpty()) return ret;

    // Fallback: chained layer calls. The input's allocating node is a layer `__call__` summary
    // whose class isn't recognised by `createManualGenerator` (Flatten, Dense, Dropout, ...).
    // Re-dispatch through `getShapesOrSSAChain` on the `inputs` value number so the factory's
    // caller-side parameter trace-back can pick up the upstream generator. See wala/ML#358.
    int inputsVn =
        this.getArgumentValueNumber(
            builder, Parameters.INPUTS.getIndex(), Parameters.INPUTS.getName(), true);
    if (inputsVn <= 0) return null;
    LOGGER.fine(
        () -> "PTS walk produced no shapes; attempting SSA-chain fallback on vn=" + inputsVn + ".");
    try {
      Set<List<Dimension<?>>> viaSsa = this.getShapes(builder, this.getNode(), inputsVn);
      LOGGER.fine(() -> "SSA-chain fallback shapes for vn=" + inputsVn + ": " + viaSsa + ".");
      if (viaSsa != null && !viaSsa.isEmpty()) return viaSsa;
    } catch (IllegalArgumentException e) {
      LOGGER.fine(() -> "SSA-chain fallback IAE for vn=" + inputsVn + ": " + e.getMessage() + ".");
    }
    // A marked delegation is an answered question (⊤); delegations that are still the engine's ⊥
    // must propagate ⊥ so the shared input query ascends when they resolve, instead of freezing a
    // transient ⊤ into its join (wala/ML#758 clause 3). The legacy null keeps the historical
    // meaning on the null-engine recursive path.
    if (WorklistTypeResolver.active(builder) == null) return null;
    return primaryUnknown ? null : Collections.emptySet();
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // Keras layers like Dense usually output FLOAT32 by default, regardless of input dtype.
    return EnumSet.of(DType.FLOAT32);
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
