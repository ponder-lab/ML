package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine.TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONSTANT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_CHOOSE_FROM_DATASETS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET_SAMPLE_FROM_DATASETS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.BOOL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.STRING;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FIELD_REFERENCE_TO_DTYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FLOATX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOOKUP_TABLE_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.PLACEHOLDER;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSORFLOW_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_ARRAY_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TYPE_REFERENCE_TO_SIGNATURE;
import static com.ibm.wala.cast.python.types.PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS;
import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.KERAS_BUILD_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.dict;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.findDefinition;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.getFunction;
import static com.ibm.wala.cast.python.util.Util.getReceiverValueNumber;
import static com.ibm.wala.cast.python.util.Util.isClientOnlyKey;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;
import static com.ibm.wala.cast.python.util.Util.onlyKeyWithoutClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.parseIntOrNull;
import static com.ibm.wala.cast.python.util.Util.sanitize;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.util.Collections.emptyList;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstGlobalWrite;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.ir.ssa.CAstUnaryOp;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.DescriptorKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.ElementMirrorKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.FunctionResultKey;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.ScipyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.CompoundDim;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ml.types.TfSparseTypes;
import com.ibm.wala.cast.python.ml.util.TensorShapeUtil.MatMulReading;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.ContainerMutations;
import com.ibm.wala.cast.python.util.ModuleBindings;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.ReturnValueKey;
import com.ibm.wala.ipa.callgraph.propagation.StaticFieldKey;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.shrike.shrikeBT.IConditionalBranchInstruction;
import com.ibm.wala.shrike.shrikeBT.IUnaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.graph.Graph;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.Collections;
import java.util.Deque;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.TreeMap;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BiPredicate;
import java.util.function.BooleanSupplier;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Collectors;

/**
 * An abstract generator for {@link TensorType}s.
 *
 * <h2>Lattice conventions for shapes and dtypes</h2>
 *
 * Subclasses <strong>must</strong> follow these conventions so that downstream consumers can
 * distinguish "unknown tensor" (⊤) from "not a tensor" (⊥):
 *
 * <h3>Shapes — {@link #getDefaultShapes(PropagationCallGraphBuilder)}</h3>
 *
 * <ul>
 *   <li>{@code null} — ⊤, the generator produces a tensor but its shape cannot be determined.
 *   <li>empty set ({@code Collections.emptySet()}) — ⊥, the variable is provably not a tensor.
 *   <li>non-empty set — the set of concrete shapes the tensor may take.
 * </ul>
 *
 * <p>Within a single shape, use {@link TensorType.SymbolicDim}{@code ("?")} for a
 * known-rank-but-unknown-size dimension (e.g., a dynamic batch size). A {@code null} shape list
 * means even the rank is unknown.
 *
 * <h3>Dtypes — {@link #getDefaultDTypes(PropagationCallGraphBuilder)}</h3>
 *
 * <ul>
 *   <li>{@code EnumSet.of(DType.UNKNOWN)} — ⊤, the generator produces a tensor but its dtype cannot
 *       be determined. Never return a bare empty set for the "unknown" case.
 *   <li>empty set — ⊥, the variable is provably not a tensor.
 *   <li>non-empty set of concrete {@link DType}s — the set of possible dtypes.
 * </ul>
 *
 * <h3>Tensor types — {@link #getTensorTypes(PropagationCallGraphBuilder)}</h3>
 *
 * Shapes and dtypes are orthogonal. When the shape is unknown but the dtype is known, {@link
 * #getTensorTypes(PropagationCallGraphBuilder)} emits {@code TensorType} instances with {@code
 * null} dims so dtype information is preserved. {@link TensorType} is null-dims-safe; subclasses
 * consuming {@link TensorType}s must also be.
 *
 * <p>When adding a new {@link TensorGenerator} subclass, audit every final-fallback return in
 * {@code getDefaultShapes} and {@code getDefaultDTypes} against the table above — the most common
 * mistake is returning {@code Collections.emptySet()} when the intended meaning is "unknown."
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public abstract class TensorGenerator implements Cloneable {

  protected static final int UNDEFINED_PARAMETER_POSITION = -1;

  private static final Logger LOGGER = Logger.getLogger(TensorGenerator.class.getName());

  /**
   * The keyword name a {@code **} argument reaches a call under: the parser gives it no name, and
   * the translator spells the missing one this way.
   */
  protected static final String DOUBLE_STARRED_KEYWORD = "null";

  /**
   * A shape-resolution query key (wala/ML#716): the queried value plus the resolution mode.
   * Exact-mode results poison to ⊤ whenever any points-to member fails to resolve, so they cannot
   * share engine state entries with the default partial-union results. Equality and the hash code
   * are a record's of its three components, the hash code computed once.
   */
  static final class ShapeQuery {

    private final CGNode node;

    private final int valueNumber;

    private final boolean exact;

    /**
     * The hash code a record of these components has, computed once (wala/ML#1176): the resolver
     * looks its keys up many times over, and a {@link CGNode}'s hash code is not cached.
     */
    private final int hash;

    /**
     * Constructs a query key.
     *
     * @param node The {@link CGNode} whose IR defines the value.
     * @param valueNumber The queried value number.
     * @param exact Whether an unresolvable union member poisons the result to ⊤.
     */
    ShapeQuery(CGNode node, int valueNumber, boolean exact) {
      this.node = node;
      this.valueNumber = valueNumber;
      this.exact = exact;
      this.hash =
          (Objects.hashCode(node) * 31 + Integer.hashCode(valueNumber)) * 31
              + Boolean.hashCode(exact);
    }

    CGNode node() {
      return this.node;
    }

    int valueNumber() {
      return this.valueNumber;
    }

    boolean exact() {
      return this.exact;
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof ShapeQuery other
          && this.valueNumber == other.valueNumber
          && this.exact == other.exact
          && Objects.equals(this.node, other.node);
    }

    @Override
    public int hashCode() {
      return this.hash;
    }

    @Override
    public String toString() {
      return "ShapeQuery[node="
          + this.node
          + ", valueNumber="
          + this.valueNumber
          + ", exact="
          + this.exact
          + "]";
    }
  }

  /**
   * Returns the memo key identifying a generator evaluation (wala/ML#365).
   *
   * @param generator The generator whose evaluation is keyed.
   * @return The concrete class paired with the anchor identity.
   */
  static Object evaluationKey(TensorGenerator generator) {
    Object anchorId =
        generator.getSource() != null
            ? generator.getSource().getPointerKey()
            : generator.manualNode;
    // The discriminator separates same-class generators sharing an anchor (e.g., the two tuple
    // positions of one `do()` node); without it, one position's memoized result replays for the
    // other (wala/ML#830).
    return HashedPair.of(
        generator.getClass(), Pair.make(anchorId, generator.operationDiscriminator()));
  }

  /**
   * A per-instance discriminator for generators whose concrete class and anchor alone do not
   * identify the modeled operation. The memoization key (wala/ML#365) and the same-operation guard
   * include it, so two same-class generators anchored on the same node but modeling different
   * values — e.g., the two positions of the batch tuple a single {@code do()} body materializes
   * (wala/ML#830) — neither share memoized results nor cut each other as false self-recursion.
   *
   * @return The discriminator; {@code null} (the default) when class plus anchor already identify
   *     the operation.
   */
  protected Object operationDiscriminator() {
    return null;
  }

  /**
   * Returns whether the given generator models the same operation as this one: the same concrete
   * class anchored in the same method, compared context-insensitively. The shape walk's
   * factory-dispatch recursion guards block same-operation dispatch, since a value read that
   * resolves to its own operation's generator answers with the operation's <em>output</em> where
   * its input was asked (e.g., a {@code Dense} layer's {@code inputs} parameter dispatching back to
   * the same {@code Dense.__call__}'s generator turns the {@code (64, 5)} kernel into {@code (5,
   * 5)}), while a generator can recurse into a different operation of its own class &mdash; e.g.,
   * an {@link ElementWiseOperation} reading an operand produced by another method's binary operator
   * (wala/ML#739). Evaluation cycles among distinct operations converge in the worklist engine
   * (wala/ML#365).
   *
   * @param generator The generator dispatched for a value this generator is reading.
   * @return {@code true} iff the two model the same operation.
   */
  private boolean isSameOperation(TensorGenerator generator) {
    if (!generator.getClass().equals(this.getClass())) return false;
    // Same-class generators with different discriminators model different values off the same
    // anchor (wala/ML#830); cutting one during the other's resolution would be a false
    // self-recursion break.
    if (!Objects.equals(this.operationDiscriminator(), generator.operationDiscriminator()))
      return false;
    CGNode thisNode;
    CGNode otherNode;
    try {
      thisNode = this.getNode();
      otherNode = generator.getNode();
    } catch (IllegalArgumentException e) {
      // An anchor whose node cannot be resolved keeps the class-guard behavior.
      return true;
    }
    if (thisNode == null || otherNode == null) return true;
    return thisNode.getMethod().getReference().equals(otherNode.getMethod().getReference());
  }

  /**
   * The state of the reads this thread is making outside an analysis run (<a
   * href="https://github.com/wala/ML/issues/1174">wala/ML#1174</a>). Per thread, since a client may
   * read several functions' types in parallel after the analysis.
   */
  private static final class NullEngineReads {

    /**
     * The queries being evaluated, each keyed on its builder and on the key the {@link
     * WorklistTypeResolver} would give it, mapped to its depth in the evaluation.
     */
    private final Map<Pair<PropagationCallGraphBuilder, Object>, Integer> active = new HashMap<>();

    /**
     * The results of the queries evaluated so far in the outermost read that depend on no query
     * still being evaluated, kept until that read ends.
     */
    private final Map<Pair<PropagationCallGraphBuilder, Object>, Object> results = new HashMap<>();

    /**
     * The least depth of a query whose re-entry was answered with its cycle answer within the query
     * now being evaluated, or {@link Integer#MAX_VALUE} for none.
     */
    private int cycleDepth = Integer.MAX_VALUE;
  }

  /** This thread's reads outside an analysis run. */
  private static final ThreadLocal<NullEngineReads> NULL_ENGINE_READS =
      ThreadLocal.withInitial(NullEngineReads::new);

  /**
   * The most queries a read outside an analysis run evaluates one inside another. A query met
   * deeper is answered as a cycle is, with the unknown element. Each query is evaluated by
   * recursion, so the depth of a read is the length of the longest chain of queries its value
   * depends on, which a program's dataflow does not bound: a read of the last of {@code k} layers
   * that each guard on their input's rank nests {@code 4k} queries, and a deep enough chain
   * overflows the reading thread's stack. A worker of a client's parallel stream has the default
   * stack, which holds well over a thousand of these queries.
   */
  static int nullEngineReadDepthLimit = 256;

  /** The queries reads after the analysis answered at {@link #nullEngineReadDepthLimit}. */
  private static final AtomicLong NULL_ENGINE_READ_DEPTH_CUTS = new AtomicLong();

  /**
   * The number of queries that reads made after the analysis have answered with the unknown element
   * because they were nested deeper than {@link #nullEngineReadDepthLimit}, since this class was
   * loaded (<a href="https://github.com/wala/ML/issues/1186">wala/ML#1186</a>). A client reads it
   * before and after its reads to learn whether the limit decided any of their answers. The count
   * is shared by every thread in the process, so while other threads read too, only an unchanged
   * count is conclusive: it means no read cut a query, and a change may be another thread's. Each
   * cut is also logged at {@link Level#FINE} with the query it answered.
   *
   * @return The number of such queries.
   */
  public static long getNullEngineReadDepthCuts() {
    return NULL_ENGINE_READ_DEPTH_CUTS.get();
  }

  /**
   * Evaluates a query with no {@link WorklistTypeResolver} installed, the path a read made through
   * the public surface after an analysis run takes (wala/ML#753), answering {@code onCycle} when
   * the same query is already being evaluated on this thread (<a
   * href="https://github.com/wala/ML/issues/1174">wala/ML#1174</a>). The resolver converges a cycle
   * of queries by iterating from ⊥; on this path nothing iterates, so a cycle through two
   * operations, two nodes, or two φs recursed until the stack overflowed. The answer at the first
   * re-entry is the unknown element, the sound answer for a read that cannot iterate: a ⊥ would
   * vanish from a union and let the other members stand as the whole answer. The resolver reaches
   * the unknown element only for a member of a nontrivial cycle that stays ⊥.
   *
   * <p>A query's result is kept until the outermost read ends, so that a query its producers reach
   * along several paths is evaluated once rather than once per path, which is exponential in the
   * number of producers that share subgraphs. A result is kept only when no query its evaluation
   * answered with the cycle answer is still being evaluated above it. Such a result is sound only
   * while that query is being evaluated, since a read can drop a cycle answer's unknown remainder
   * that the query's own value then supplies. A kept result is sound wherever it is asked again, as
   * every query it answered with the cycle answer is one its own evaluation was making, which any
   * evaluation of it answers the same way. It answers fewer queries with the cycle answer than
   * evaluating the query anew would, where a query being evaluated above it is answered with the
   * cycle answer, so the two can differ. A read's value therefore depends on the order in which it
   * meets its queries: a query first met outside a cycle it reaches is kept, and a query of that
   * cycle reads it, while one first met inside the cycle is not kept, and the cycle reads its value
   * with the cycle answer. Either order gives a sound value.
   *
   * @param <T> The query's result type.
   * @param builder The {@link PropagationCallGraphBuilder} the query reads.
   * @param key The query's key, the one the resolver would memoize it under.
   * @param compute The query's evaluation.
   * @param onCycle The answer for a query met again while it is being evaluated.
   * @return The query's result, or {@code onCycle} for a cyclic query.
   */
  private static <T> T nullEngineRead(
      PropagationCallGraphBuilder builder,
      Object key,
      java.util.function.Supplier<T> compute,
      T onCycle) {
    NullEngineReads reads = NULL_ENGINE_READS.get();
    Pair<PropagationCallGraphBuilder, Object> query = Pair.make(builder, key);
    if (reads.results.containsKey(query)) {
      @SuppressWarnings("unchecked")
      T result = (T) reads.results.get(query);
      return result;
    }
    Integer activeDepth = reads.active.get(query);
    if (activeDepth != null) {
      reads.cycleDepth = Math.min(reads.cycleDepth, activeDepth);
      return onCycle;
    }
    int depth = reads.active.size();
    if (depth >= nullEngineReadDepthLimit) {
      NULL_ENGINE_READ_DEPTH_CUTS.incrementAndGet();
      LOGGER.fine(
          () ->
              "A read after the analysis answered a query nested "
                  + depth
                  + " deep with the unknown element: "
                  + key);
      // Answered as a query re-entered at this depth would be, so the queries above it are kept as
      // they are for a cycle closed below them.
      reads.cycleDepth = Math.min(reads.cycleDepth, depth);
      return onCycle;
    }
    reads.active.put(query, depth);
    int outerCycleDepth = reads.cycleDepth;
    reads.cycleDepth = Integer.MAX_VALUE;
    boolean completed = false;
    T result = null;
    try {
      result = compute.get();
      completed = true;
      return result;
    } finally {
      reads.active.remove(query);
      // A cycle answered at this query or below it is closed here; one answered above it is not.
      boolean closed = reads.cycleDepth >= depth;
      if (completed && closed) reads.results.put(query, result);
      reads.cycleDepth = Math.min(outerCycleDepth, closed ? Integer.MAX_VALUE : reads.cycleDepth);
      if (reads.active.isEmpty()) reads.results.clear();
    }
  }

  /**
   * The legacy shape read of a generator a {@code read_data} allocation delegates to. Under the
   * {@link WorklistTypeResolver} the read is made directly, as before; outside an analysis run it
   * is guarded against a cycle like every other query there (<a
   * href="https://github.com/wala/ML/issues/1174">wala/ML#1174</a>), answering {@code null}, the
   * legacy view's ⊤.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param generator The generator delegated to.
   * @return Its shapes, or {@code null} (⊤).
   */
  private static Set<List<Dimension<?>>> legacyDelegatedShapes(
      PropagationCallGraphBuilder builder, TensorGenerator generator) {
    if (WorklistTypeResolver.active(builder) != null)
      return generator.cannotExecute(builder)
          ? HashSetFactory.make()
          : generator.getShapes(builder);
    return nullEngineRead(
        builder,
        generator.boundKey(HashedPair.of("shape-legacy", evaluationKey(generator))),
        () ->
            generator.cannotExecute(builder) ? HashSetFactory.make() : generator.getShapes(builder),
        null);
  }

  /**
   * Evaluates the generator's shapes through the worklist engine (wala/ML#365), which memoizes,
   * records the dependency edge, and converges cycles.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param generator The generator to evaluate.
   * @return The evaluation result.
   */
  static ShapeResult memoizedShapeResult(
      PropagationCallGraphBuilder builder, TensorGenerator generator) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // The engine is installed for every analysis run's resolution (wala/ML#365, Phase 3); a null
    // engine occurs only for direct generator use outside one (e.g. unit tests, or a client's read
    // after the analysis) and computes unmemoized, with a cycle answered ⊤ (wala/ML#1174).
    Object key = generator.boundKey(HashedPair.of("shape-eval", evaluationKey(generator)));
    if (engine == null)
      return nullEngineRead(
          builder,
          key,
          () ->
              generator.cannotExecute(builder)
                  ? ShapeResult.bottom()
                  : generator.getShapeResult(builder),
          ShapeResult.unknown());
    // An operation that cannot execute reads no tensor (wala/ML#961). The check sits in the
    // transfer itself, as in the other memoized reads, rather than in a helper: a chain of reads
    // nests one transfer per link, and a helper's frame on each would overflow a default stack
    // before `nullEngineReadDepthLimit` cuts the chain.
    java.util.function.Supplier<Object> transfer =
        () ->
            generator.cannotExecute(builder)
                ? ShapeResult.bottom()
                : generator.getShapeResult(builder);
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * Dtype counterpart of {@link #memoizedShapeResult(PropagationCallGraphBuilder,
   * TensorGenerator)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param generator The generator to evaluate.
   * @return The evaluation result; may be {@code null} (⊤) per the legacy dtype convention.
   */
  static Set<DType> memoizedDTypes(PropagationCallGraphBuilder builder, TensorGenerator generator) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback.
    Object key = generator.boundKey(HashedPair.of("dtype-eval", evaluationKey(generator)));
    if (engine == null)
      return nullEngineRead(
          builder,
          key,
          () ->
              generator.cannotExecute(builder)
                  ? EnumSet.noneOf(DType.class)
                  : generator.getDTypes(builder),
          EnumSet.of(UNKNOWN));
    java.util.function.Supplier<Object> transfer =
        () ->
            generator.cannotExecute(builder)
                ? EnumSet.noneOf(DType.class)
                : generator.getDTypes(builder);
    @SuppressWarnings("unchecked")
    Set<DType> diverted =
        (Set<DType>)
            (engine.isEvaluating()
                ? engine.read(key, transfer, false)
                : engine.demand(key, transfer, false));
    return diverted;
  }

  /**
   * Memo of the {@code (class, attribute)} chase results of {@link
   * #resolveStoredAttributeDimInClass(PropagationCallGraphBuilder, IClass, String)} per builder
   * (wala/ML#712). The chase scans the whole call graph, so uncached re-runs are quadratic on large
   * analyses; the {@link Optional} payload caches the negative result too. A chase that re-enters
   * itself on the same thread reads the floor, which no other thread sees (wala/ML#1175).
   */
  private static final Map<PropagationCallGraphBuilder, ReentrantMemo<Dimension<?>>>
      STORED_ATTRIBUTE_CACHE = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Memo of the per-class contract results of {@link
   * #explicitBuildContractShapes(PropagationCallGraphBuilder, CGNode)} per builder (wala/ML#717).
   * The recognizer scans the whole call graph, so uncached re-runs are quadratic on large analyses;
   * the {@link Optional} payload caches the negative result too. A recognition that re-enters
   * itself on the same thread reads the floor, which no other thread sees (wala/ML#1175).
   */
  private static final Map<PropagationCallGraphBuilder, ReentrantMemo<Set<List<Dimension<?>>>>>
      BUILD_CONTRACT_CACHE = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Why an allocator's shape argument did not resolve, triaging the wala/ML#370 annotation worklist
   * (wala/ML#735). The "candidate for a wala/ML#370 shape annotation" suggestion is honest only for
   * {@link #CONTENT_DEPENDENT}: #370 recovers shapes that depend on runtime content (file loaders,
   * unmodeled user-function returns), which no static reasoning can derive. A shape whose value is
   * present in the program but currently missed is a {@link #RECOVERABLE_GAP} &mdash; an analyzer
   * precision fix, not an annotation request.
   */
  public enum ShapeUnresolutionCause {
    /**
     * The shape argument roots in a genuinely opaque source (a content-dependent file loader or an
     * unmodeled user-function return): a true wala/ML#370 annotation candidate.
     */
    CONTENT_DEPENDENT,
    /**
     * The shape argument roots in an internal computation whose shape is statically present but the
     * analyzer currently misses (a modeled op whose shape did not resolve, a consumer-constrained
     * tensor): a precision gap, not a wala/ML#370 candidate.
     */
    RECOVERABLE_GAP,
    /** The argument's provenance could not be classified either way. */
    UNDETERMINED
  }

  /**
   * The shape-annotation triage records accumulated during an analysis, per builder (wala/ML#735).
   * An allocator whose shape argument does not resolve appends its source's pointer key and the
   * classified {@link ShapeUnresolutionCause} here; the engine reads the list at the end of the run
   * (before {@link #clearCaches}) to expose the triaged wala/ML#370 worklist. Recorded eagerly at
   * the (memoized) shape read, so the same source may appear once; the engine dedups and intersects
   * with the final ⊤-shape set.
   */
  private static final Map<
          PropagationCallGraphBuilder, List<Pair<PointerKey, ShapeUnresolutionCause>>>
      SHAPE_ANNOTATION_CANDIDATES = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Records a shape-annotation triage entry for the given builder (wala/ML#735).
   *
   * @param builder The builder whose analysis produced the unresolved allocator shape.
   * @param source The pointer key of the allocator's result, or {@code null} for a manual anchor.
   * @param cause The classified reason the shape argument did not resolve.
   */
  static void recordShapeAnnotationCandidate(
      PropagationCallGraphBuilder builder, PointerKey source, ShapeUnresolutionCause cause) {
    if (source == null) return;
    SHAPE_ANNOTATION_CANDIDATES
        .computeIfAbsent(builder, b -> Collections.synchronizedList(new java.util.ArrayList<>()))
        .add(Pair.make(source, cause));
  }

  /**
   * Returns the shape-annotation triage records accumulated for the given builder (wala/ML#735).
   *
   * @param builder The builder whose records to read.
   * @return The recorded {@code (source, cause)} pairs; empty when none were recorded.
   */
  static List<Pair<PointerKey, ShapeUnresolutionCause>> getShapeAnnotationCandidates(
      PropagationCallGraphBuilder builder) {
    List<Pair<PointerKey, ShapeUnresolutionCause>> ret = SHAPE_ANNOTATION_CANDIDATES.get(builder);
    return ret == null ? Collections.emptyList() : ret;
  }

  /**
   * Drops the shape/dtype caches for the given builder. Intended to be called at the end of an
   * analysis to release cache memory deterministically, rather than waiting for the builder to be
   * garbage-collected. Safe to call more than once. {@link
   * PythonTensorAnalysisEngine#performAnalysis} calls it when its analysis ends. A client that
   * queries the builder afterward may call it again to release the builder; since <a
   * href="https://github.com/wala/ML/issues/1170">wala/ML#1170</a> such queries memoize no
   * generator dispatch, so they don't retain the builder through {@link TensorGeneratorFactory}.
   *
   * @param builder The builder whose cache entries should be cleared.
   * @implNote {@link #WARNED_UNREGISTERED_MANUAL_TYPES} is intentionally <em>not</em> cleared here.
   *     The dedup is at JVM scope so each unregistered type warns exactly once total &mdash;
   *     re-warning per test would still flood logs (~1500 firings on the current suite). The set is
   *     small and the goal is "make each gap audible once," not "track gaps per analysis."
   */
  public static void clearCaches(PropagationCallGraphBuilder builder) {
    // Keyed by the builder's call-graph nodes (wala/ML#1443).
    DTypeGuards.clearCache(builder);
    TypeTests.clearCache(builder);
    NumpyBehavior.clearCache(builder);
    ReturnedArguments.clearCache(builder);
    STORED_ATTRIBUTE_CACHE.remove(builder);
    BUILD_CONTRACT_CACHE.remove(builder);
    SHAPE_ANNOTATION_CANDIDATES.remove(builder);
    // Their values hold the builder's call-graph nodes, which keep the weak key reachable, so the
    // entries never expire on their own; a shard running several whole-project analyses in one JVM
    // exhausted its heap on them (wala/ML#1021).
    PROPERTY_WRITE_INDEX.remove(builder);
    UNSEEN_EXITS.remove(builder);
    UNSEEN_WRITES.remove(builder);
    UNSEEN_GLOBAL_WRITES.remove(builder);
    DictComprehensionComponent.clearComprehensions(builder);
    ModuleBindings.clearCache(builder);
    LoopBuiltLists.clearCache(builder);
    ElementWiseOperation.clearPythonNumbers(builder);
    FIELD_PUT_INDEX.remove(builder);
    ATTRIBUTE_WRITERS_CACHE.remove(builder);
    METHOD_BODIES_BY_CLASS_PREFIX.remove(builder);
    MAY_RUN_IN_GRAPH_MODE.remove(builder);
    MAY_RUN_TRACED.remove(builder);
    BLOCK_FEASIBILITIES.remove(builder);
    synchronized (CALLER_FOLDS) {
      CALLER_FOLDS.remove(builder);
    }
    synchronized (MANUAL_GENERATORS) {
      MANUAL_GENERATORS.remove(builder);
    }
    PASSED_COMPREHENSION_READS.remove(builder);
    MODULE_FIELD_DTYPES.remove(builder);
    TensorGeneratorFactory.clearDispatches(builder);
    DatasetMapGenerator.clearMappedComponents(builder);
    FlowFromDirectoryGenerator.clearClassAxes(builder);
  }

  /** The source of the tensor, represented by a points-to set variable. */
  protected PointsToSetVariable source;

  /**
   * The call graph node representing the "manual" generator. A generator is considered manual when
   * it is instantiated directly from a Call Graph Node ({@link CGNode}) rather than a points-to set
   * variable. This fallback mechanism is used when WALA's pointer analysis cannot construct a
   * trackable points-to set for the tensor's allocation site (often due to limitations dealing with
   * implicit allocations in synthetic model methods). In such cases, the generator analyzes the
   * instructions directly within this node's IR.
   */
  protected CGNode manualNode;

  /**
   * The arguments supplied directly to a layer generator that is composing a {@code Sequential}
   * model's forward chain (<a href="https://github.com/wala/ML/issues/832">wala/ML#832</a>), or
   * {@code null} for every ordinary anchoring.
   *
   * <p>A layer in a {@code Sequential}'s list is called by the model's summary, but on the join of
   * every layer's output when the list keeps no positions, and the summary allocates its result in
   * one step, so no {@code __call__} node's arguments name the layer instance and the value flowing
   * into it in order. The fold supplies both explicitly, and the layer's own generator then
   * computes its transform through its ordinary body.
   *
   * @param receiver The layer instance the transform reads its configuration off, standing in for
   *     the {@code self} argument.
   * @param inputShapes The shapes flowing into the layer, standing in for the {@code inputs}
   *     argument's resolved shapes; {@code null} is ⊤.
   * @param inputDTypes The dtypes flowing into the layer; {@code null} is ⊤.
   */
  record ComposedArguments(
      OrdinalSet<InstanceKey> receiver,
      Set<List<Dimension<?>>> inputShapes,
      Set<DType> inputDTypes) {}

  /**
   * The composition arguments in force, or {@code null} when this generator resolves its arguments
   * from its own anchoring as usual. Set only by {@link SequentialCall}'s fold, on a generator it
   * constructs and discards within one evaluation.
   */
  private ComposedArguments composedArguments;

  /**
   * Binds the arguments a {@code Sequential} fold supplies to this layer generator (wala/ML#832).
   *
   * @param arguments The arguments to resolve the layer's reads against.
   */
  void composeWith(ComposedArguments arguments) {
    this.composedArguments = arguments;
  }

  /**
   * The composition arguments in force, for a generator whose input read is its own rather than one
   * of the two shared seams (wala/ML#832).
   *
   * @return The arguments, or {@code null} when this generator resolves its own.
   */
  protected ComposedArguments getComposedArguments() {
    return this.composedArguments;
  }

  /**
   * A value read as one component of another (<a
   * href="https://github.com/wala/ML/issues/1071">wala/ML#1071</a>): within the derivations of a
   * generator carrying this binding, value {@code valueNumber} of {@code node} reads as the
   * component at {@code path} of value {@code sourceValueNumber} of {@code sourceNode}, instead of
   * as its own points-to set.
   *
   * <p>A dict comprehension over {@code items()} binds its value variable to the join of every
   * value of the iterated dict, so the value it stores under a key is derived from all of them. A
   * read of one key re-derives the stored value with the value variable bound to that key's
   * component alone.
   *
   * @param node The node whose value is bound.
   * @param valueNumber The bound value.
   * @param sourceNode The node defining the value whose component the bound value reads as.
   * @param sourceValueNumber The value whose component the bound value reads as.
   * @param path The component's path, as in {@link TupleElementProvider#resolvesPath}.
   */
  record ValueBinding(
      CGNode node, int valueNumber, CGNode sourceNode, int sourceValueNumber, List<Object> path) {

    /**
     * Whether this binding rebinds the given value.
     *
     * @param node The node defining the value.
     * @param valueNumber The value.
     * @return {@code true} iff the value is the bound one.
     */
    boolean binds(CGNode node, int valueNumber) {
      return this.valueNumber == valueNumber && this.node.equals(node);
    }
  }

  /**
   * A memo key evaluated under a {@link ValueBinding} (wala/ML#1071). A bound evaluation can differ
   * from the unbound one with the same key, and from the evaluation under another binding, so every
   * memoized query a bound generator issues is wrapped, and none is shared across bindings. Unbound
   * keys are left as they are. Equality and the hash code are a record's of its two components, the
   * hash code computed once.
   */
  static final class BoundKey {

    private final ValueBinding binding;

    private final Object key;

    /**
     * The hash code a record of these components has, computed once (wala/ML#1176), as for {@link
     * ShapeQuery}.
     */
    private final int hash;

    /**
     * Constructs a bound key.
     *
     * @param binding The binding in force.
     * @param key The unbound key.
     */
    BoundKey(ValueBinding binding, Object key) {
      this.binding = binding;
      this.key = key;
      this.hash = Objects.hashCode(binding) * 31 + Objects.hashCode(key);
    }

    ValueBinding binding() {
      return this.binding;
    }

    Object key() {
      return this.key;
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof BoundKey other
          && Objects.equals(this.binding, other.binding)
          && Objects.equals(this.key, other.key);
    }

    @Override
    public int hashCode() {
      return this.hash;
    }

    @Override
    public String toString() {
      return "BoundKey[binding=" + this.binding + ", key=" + this.key + "]";
    }
  }

  /**
   * A path selector naming a list's or a tuple's position whose numbered field the binding's maker
   * has found to hold the element there alone (wala/ML#1486), as {@link ListComprehensionElement}
   * does. A plain {@link Integer} selects a tuple's position only, since a list's positions may
   * move.
   *
   * @param index The position.
   */
  record VerifiedPosition(int index) {}

  /**
   * The value binding in force, or {@code null} when this generator reads every value as its own.
   */
  private ValueBinding valueBinding;

  /**
   * Binds a value for this generator's derivations (wala/ML#1071). Set only on a generator
   * constructed for a bound evaluation, before it is evaluated.
   *
   * @param binding The binding.
   */
  void bindValue(ValueBinding binding) {
    this.valueBinding = binding;
  }

  /**
   * The value binding in force.
   *
   * @return The binding, or {@code null} when none is.
   */
  ValueBinding getValueBinding() {
    return this.valueBinding;
  }

  /**
   * A shallow copy of this generator, for {@link TensorGeneratorFactory} to hand out a memoized
   * dispatch: callers bind arguments onto the generator they are given ({@link #composeWith},
   * {@link #inheritBinding}), so the memoized one is never handed out itself.
   *
   * @return The copy.
   */
  TensorGenerator copy() {
    try {
      return this.clone();
    } catch (CloneNotSupportedException e) {
      throw new IllegalStateException(e);
    }
  }

  /**
   * A shallow copy of this generator, field for field, as {@link #copy()} replays a memoized
   * dispatch with.
   *
   * @return The copy.
   * @throws CloneNotSupportedException Never, since this class implements {@link Cloneable}.
   */
  @Override
  protected TensorGenerator clone() throws CloneNotSupportedException {
    return (TensorGenerator) super.clone();
  }

  /**
   * Passes this generator's value binding, if any, to a generator it evaluates.
   *
   * @param <G> The generator's type.
   * @param generator The generator to evaluate.
   * @return The same generator.
   */
  <G extends TensorGenerator> G inheritBinding(G generator) {
    TensorGenerator inheriting = generator;
    if (this.valueBinding != null && inheriting != null && inheriting.valueBinding == null)
      inheriting.valueBinding = this.valueBinding;
    return generator;
  }

  /**
   * The memo key for a query this generator issues: the key itself when no binding is in force,
   * else the key wrapped with the binding.
   *
   * @param key The unbound key.
   * @return The key to memoize under.
   */
  Object boundKey(Object key) {
    return this.valueBinding == null ? key : new BoundKey(this.valueBinding, key);
  }

  /**
   * The value a value-number query reads, for a key {@link
   * #getShapeResult(PropagationCallGraphBuilder, CGNode, int, boolean)} or {@link
   * #getDTypes(PropagationCallGraphBuilder, CGNode, int)} memoizes under, unwrapped of any binding.
   *
   * @param key A memo key.
   * @return The queried node and value number, or {@code null} when the key is no value query.
   */
  static Pair<CGNode, Integer> valueQueryOf(Object key) {
    Object inner = key instanceof BoundKey bound ? bound.key() : key;
    if (inner instanceof ShapeQuery query) return Pair.make(query.node(), query.valueNumber());
    if (inner instanceof Pair<?, ?> pair
        && pair.fst instanceof CGNode node
        && pair.snd instanceof Integer valueNumber) return Pair.make(node, valueNumber);
    return null;
  }

  /**
   * The shapes of the bound value under this generator's binding: those of the source's component
   * at the binding's path (wala/ML#1071). A component stored in the source's own instance fields
   * reads from there; one a generator models without storing, such as a dataset element's, reads
   * through that generator's path API. The source is read unbound, since it lies outside the
   * derivation the binding applies to.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param exact Whether an unresolvable member marks the unknown remainder rather than dropping.
   * @return The component's shapes, or unknown when the component does not resolve.
   */
  private ShapeResult boundShapeResult(PropagationCallGraphBuilder builder, boolean exact) {
    ValueBinding binding = this.valueBinding;
    OrdinalSet<InstanceKey> component = boundComponentPointsToSet(builder, binding);
    if (component != null && !component.isEmpty())
      return this.getShapeResultOfValue(builder, component, exact);
    TupleElementProvider provider = boundComponentProvider(builder, binding);
    if (provider != null)
      return ShapeResult.fromLegacy(provider.getShapesForPath(builder, binding.path()));
    return ShapeResult.unknown();
  }

  /**
   * Dtype counterpart of {@link #boundShapeResult(PropagationCallGraphBuilder, boolean)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return The component's dtypes, or {@link DType#UNKNOWN} when the component does not resolve.
   */
  private Set<DType> boundDTypes(PropagationCallGraphBuilder builder) {
    ValueBinding binding = this.valueBinding;
    OrdinalSet<InstanceKey> component = boundComponentPointsToSet(builder, binding);
    if (component != null && !component.isEmpty()) return this.getDTypesOfValue(builder, component);
    TupleElementProvider provider = boundComponentProvider(builder, binding);
    if (provider != null) return provider.getDTypesForPath(builder, binding.path());
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * The points-to set of the binding's component, read off the source's instance fields.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param binding The binding.
   * @return The component's points-to set, or {@code null} when the source stores none at the path.
   */
  static OrdinalSet<InstanceKey> boundComponentPointsToSet(
      PropagationCallGraphBuilder builder, ValueBinding binding) {
    PointerKey sourceKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(binding.sourceNode(), binding.sourceValueNumber());
    return selectComponent(
        builder,
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(sourceKey)),
        binding.path());
  }

  /**
   * The generator modeling the binding's source, when it answers reads of the binding's path.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param binding The binding.
   * @return The source's path provider, or {@code null} when it has none resolving the path.
   */
  static TupleElementProvider boundComponentProvider(
      PropagationCallGraphBuilder builder, ValueBinding binding) {
    PointerKey sourceKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(binding.sourceNode(), binding.sourceValueNumber());
    if (builder.getPropagationSystem().isImplicit(sourceKey)) return null;
    PointsToSetVariable source = builder.getPropagationSystem().findOrCreatePointsToSet(sourceKey);
    TensorGenerator generator;
    try {
      generator = TensorGeneratorFactory.getGenerator(source, builder);
    } catch (IllegalArgumentException e) {
      return null;
    }
    return generator instanceof TupleElementProvider provider
            && provider.resolvesPath(builder, binding.path())
        ? provider
        : null;
  }

  /**
   * Constructs a new tensor generator based on a standard points-to set source.
   *
   * @param source The points-to set variable representing the source of the tensor.
   */
  protected TensorGenerator(PointsToSetVariable source) {
    this.source = source;
  }

  /**
   * Constructs a new "manual" tensor generator based directly on a call graph node.
   *
   * @param node The call graph node representing the operation that generates the tensor. Used as a
   *     fallback when standard pointer analysis fails to provide a trackable source.
   */
  protected TensorGenerator(CGNode node) {
    this.manualNode = node;
  }

  /**
   * Returns a set of possible {@link TensorType}s that this generator can produce, or {@code null}
   * if this generator is known to produce a tensor but its shape cannot be determined (unknown /
   * top). An empty set means the variable has no possible tensor type (i.e., it is not a tensor).
   *
   * @param builder The {@link PropagationCallGraphBuilder} for the analysis.
   * @return A set of possible {@link TensorType}s, or {@code null} if the shape is unknown.
   */
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    ShapeResult shapes = memoizedShapeResult(builder, this);
    Set<DType> dTypes = memoizedDTypes(builder, this);

    // If we have no dtype info at all, fall back to signaling "unknown tensor" when shapes are
    // also unknown, otherwise produce an empty set (⊥, not a tensor).
    if (dTypes == null || dTypes.isEmpty()) {
      return shapes.members().isEmpty() && shapes.hasUnknown() ? null : HashSetFactory.make();
    }

    Set<TensorType> ret = HashSetFactory.make();

    final Layout layout = this.producesSparseTensor() ? Layout.SPARSE : Layout.DENSE;

    // Create a tensor type for each resolved shape and dtype combination; an unknown remainder
    // additionally emits null-dims (⊤-shape) types so the dtype information is preserved and a
    // partially resolved set keeps its concrete members alongside the unknown one (wala/ML#718).
    if (shapes.hasUnknown()) for (DType dtype : dTypes) ret.add(TensorType.of(dtype, null, layout));
    for (List<Dimension<?>> dimensionList : shapes.members())
      for (DType dtype : dTypes) ret.add(TensorType.of(dtype, dimensionList, layout));

    LOGGER.fine("Generator " + this.getClass().getSimpleName() + " produced types: " + ret);

    return ret;
  }

  /**
   * Whether this generator produces a sparse tensor (a {@code tf.sparse.SparseTensor} / {@code
   * tf.SparseTensor}), as opposed to a dense one. Sparse generators override this to {@code true};
   * {@link #getTensorTypes} then emits a sparse {@link TensorType} for every result so a consumer
   * can distinguish a sparse result from a dense one (<a
   * href="https://github.com/wala/ML/issues/588">wala/ML#588</a>).
   *
   * @return {@code true} if the produced tensor is sparse; {@code false} (the default) for dense.
   */
  protected boolean producesSparseTensor() {
    return false;
  }

  /**
   * Returns the possible shapes of the tensor returned by this generator.
   *
   * <p>An unrecognized shape form (a runtime tensor such as the result of {@code tf.shape(y)}, an
   * opaque builder value, or anything that isn't a list/tuple, {@code tf.constant}, {@code
   * TensorSpec}, or {@code RaggedTensorSpec}) degrades to {@code null} (lattice ⊤, "tensor of
   * unknown shape") rather than throwing, so the analysis doesn't abort on otherwise-valid programs
   * (<a href="https://github.com/wala/ML/issues/471">wala/ML#471</a>). Callers that depend on the
   * {@code shape} argument (e.g. {@link BroadcastTo}, {@link Reshape}) propagate that ⊤ rather than
   * unsoundly falling back to input-shape inference; the {@code FINE}-level log records the
   * unrecognized form for diagnosing modeling gaps.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param pointsToSet The points-to set of the shape argument. FIXME: Why not take a value number?
   * @return A set of possible shapes, or {@code null} (lattice ⊤) when the shape cannot be resolved
   *     statically. This covers sub-parse failures during recursive descent (an empty {@code
   *     tf.constant} value PTS after the call-site walk, an empty {@link
   *     com.ibm.wala.cast.python.ml.types.TensorFlowTypes#TENSOR_SPEC} or {@link
   *     com.ibm.wala.cast.python.ml.types.TensorFlowTypes#RAGGED_TENSOR_SPEC} shape field, or a
   *     recursive call returning {@code null}) and unrecognized forms — a runtime tensor (e.g. the
   *     result of {@code tf.shape(y)}), an opaque builder object, or anything that isn't a
   *     list/tuple, {@code tf.constant}, {@code TensorSpec}, or {@code RaggedTensorSpec}. Returning
   *     ⊤ for unrecognized forms (rather than throwing) keeps the analysis from aborting on
   *     otherwise-valid programs (wala/ML#471). Non-allocation {@code InstanceKey}s in the PTS
   *     (e.g. a {@code ConstantKey} for a scalar Python int passed as the shape) are silently
   *     skipped; if every key in the PTS is non-allocation, the method returns the empty set rather
   *     than {@code null}.
   *     <p>Non-integer object-catalog keys (attribute-name fields like {@code "read_data"} that a
   *     virtual-dispatch read can leave on a list/tuple allocation) are skipped, and the leading
   *     dimension counts only the integer-indexed entries; see wala/ML#603.
   * @throws IllegalArgumentException when the {@code pointsToSet} parameter is itself empty or
   *     {@code null}. That's a caller-contract violation (callers should check for empty PTS before
   *     invoking this helper); distinct from "shape was a runtime tensor."
   */
  protected Set<List<Dimension<?>>> getShapesFromShapeArgument(
      PropagationCallGraphBuilder builder, Iterable<InstanceKey> pointsToSet) {
    return this.getShapesFromShapeArgument(builder, pointsToSet, HashSetFactory.make());
  }

  /**
   * What one element of a shape argument may be, read off its points-to set: the dimensions its
   * constants and nested containers denote, and whether a member may be a scalar tensor or an
   * element of an ndarray, whose dimension the caller resolves with the element's other members.
   *
   * @param dimensions The dimensions the element's constants and nested containers denote.
   * @param tensorValued Whether a member may be a scalar tensor, such as {@code tf.reduce_max(d)}:
   *     the element is a dimension whose value TensorFlow's static shape reports as {@code None}.
   * @param ndarrayValued Whether a member may be an element of an ndarray, such as {@code sizes[0]}
   *     (wala/ML#1158): a fixed runtime integer the analysis did not compute.
   */
  private record ShapeElement(
      Set<Dimension<?>> dimensions, boolean tensorValued, boolean ndarrayValued) {}

  /**
   * Reads one element of a shape argument off its points-to set.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param pointsToSet The element's points-to set.
   * @param onWalk The containers whose elements are being read (wala/ML#990).
   * @param where What the element is, for logging.
   * @return The element's reading, or {@code null} when its form is not statically resolvable.
   */
  private ShapeElement readShapeElement(
      PropagationCallGraphBuilder builder,
      Iterable<InstanceKey> pointsToSet,
      Set<InstanceKey> onWalk,
      Object where) {
    Set<Dimension<?>> tensorDimensions = HashSetFactory.make();
    boolean tensorValued = false;
    boolean ndarrayValued = false;

    for (InstanceKey instanceFieldIK : pointsToSet) {
      if (instanceFieldIK instanceof ConstantKey) {
        // We have a constant key.
        ConstantKey<?> instanceFieldConstant = (ConstantKey<?>) instanceFieldIK;
        Object instanceFieldValue = instanceFieldConstant.getValue();

        // A non-numeric constant (e.g., a boolean flag reaching a shape slot through a
        // materialized default, wala/ML#762) is not a dimension; skip it rather than abort
        // the walk.
        if (instanceFieldValue != null && !(instanceFieldValue instanceof Number)) {
          LOGGER.fine(() -> "Skipping non-numeric shape constant: " + instanceFieldValue + ".");
          continue;
        }

        // We have a shape value.
        Number shapeValue = (Number) instanceFieldValue;
        LOGGER.fine(
            "Found shape value: "
                + shapeValue
                + " for "
                + (this.getSource() != null ? this.getSource().getPointerKey() : "null")
                + ".");

        // `None` in a shape arg (e.g., `shape=[None, 4]`) is the dynamic-dim marker.
        // https://github.com/wala/ML/issues/545: emit `DynamicDim.INSTANCE` instead of raw
        // `null`.
        Dimension<?> dimension =
            (shapeValue != null) ? new NumericDim(shapeValue.intValue()) : DynamicDim.INSTANCE;

        LOGGER.fine("Adding dimension: " + dimension + ".");
        tensorDimensions.add(dimension);
      } else if (instanceFieldIK instanceof AllocationSiteInNode) {
        AllocationSiteInNode innerAsin = (AllocationSiteInNode) instanceFieldIK;
        TypeReference innerReference = innerAsin.concreteType().getReference();

        if (innerReference.equals(tuple)
            || innerReference.equals(list)
            || innerReference.equals(TensorFlowTypes.TENSOR_SPEC)
            || innerReference.equals(TensorFlowTypes.RAGGED_TENSOR_SPEC)
            || innerReference.equals(TensorFlowTypes.TENSOR_SHAPE)) {
          // Nested tuple/list or Spec. Recurse on the same walk, which reads an element
          // already being read as unresolvable (wala/ML#990).
          Set<List<Dimension<?>>> nestedShapes =
              this.readNestedShapeArgument(builder, Collections.singleton(instanceFieldIK), onWalk);

          if (nestedShapes == null) return null;
          for (List<Dimension<?>> nestedShape : nestedShapes)
            tensorDimensions.add(new CompoundDim(nestedShape));
        } else if (innerReference.equals(TensorFlowTypes.TENSOR_TYPE)) {
          // A tensor element is one dimension, not a nested shape: the list's length still
          // fixes the rank. Its value is resolved below, with the position's other members.
          LOGGER.fine(
              () ->
                  "Tensor-valued shape element at position "
                      + where
                      + ": "
                      + describe(instanceFieldIK)
                      + ".");
          tensorValued = true;
        } else if (innerReference.equals(NumpyTypes.NDARRAY_TYPE)) {
          // An element of an ndarray, such as `sizes[0]`, is one dimension too
          // (wala/ML#1158). A shape position accepts only an integer, so at run time the
          // element is a scalar of a fixed size the analysis did not compute; a non-scalar
          // raises. The list's length still fixes the rank, and the position reads as
          // unresolved (wala/ML#721), as an unfoldable integer does.
          LOGGER.fine(
              () ->
                  "Ndarray-valued shape element at position "
                      + where
                      + ": "
                      + describe(instanceFieldIK)
                      + ".");
          ndarrayValued = true;
        } else if (PythonSSAPropagationCallGraphBuilder.isUnknownValue(innerAsin)) {
          // A value the analysis does not see, read from a configuration beside its
          // default (wala/ML#1339). A shape position accepts only an integer or `None`, so
          // it is one dimension of a size the analysis did not compute: the list's length
          // still fixes the rank, and the position reads as unresolved (wala/ML#721).
          tensorDimensions.add(UnresolvedDim.INSTANCE);
        } else {
          // Nested element of an unrecognized form; the shape's structure isn't statically
          // resolvable, so return ⊤ rather than aborting (wala/ML#471).
          LOGGER.fine(
              "Unrecognized nested shape element for instance field: "
                  + where
                  + ", got: "
                  + describe(instanceFieldIK)
                  + "; treating the shape as unknown (⊤).");
          return null;
        }
      } else {
        LOGGER.fine(
            "Unrecognized shape element for instance field: "
                + where
                + ", got: "
                + describe(instanceFieldIK)
                + "; treating the shape as unknown (⊤).");
        return null;
      }
    }
    return new ShapeElement(tensorDimensions, tensorValued, ndarrayValued);
  }

  /**
   * Reads a loop-built list as a shape ({@link LoopBuiltLists}, wala/ML#1245): its segments'
   * elements in order, each appended run as many times as its loop's trip count, which must fold to
   * one value, and each extending display as the shape it denotes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param list The list.
   * @param onWalk The containers whose elements are being read (wala/ML#990).
   * @return The shapes, or {@code null} when the list is not loop-built or a segment does not
   *     resolve.
   */
  private Set<List<Dimension<?>>> readLoopBuiltShapes(
      PropagationCallGraphBuilder builder, InstanceKey list, Set<InstanceKey> onWalk) {
    LoopBuiltLists.LoopBuiltList loopBuilt = LoopBuiltLists.get(builder, list);

    if (loopBuilt == null) return null;
    CGNode node = loopBuilt.node();
    Set<List<Dimension<?>>> shapes = Set.of(List.of());
    int length = 0;
    for (LoopBuiltLists.Segment segment : loopBuilt.segments()) {
      Set<List<Dimension<?>>> part = HashSetFactory.make();

      if (segment instanceof LoopBuiltLists.Appended appended) {
        Integer bound =
            foldTripCount(builder, node, appended.bound(), FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);

        if (bound == null) {
          LOGGER.fine(() -> "The trip count of loop-built list " + list + " does not fold.");
          return null;
        }
        // `range(n)` of a negative `n` is empty.
        int count = Math.max(0, bound);

        if (count > LoopBuiltLists.MAX_LENGTH) return null;

        if (count == 0) part.add(List.of());
        else {
          Set<Dimension<?>> options =
              this.readAppendedDimensions(builder, node, appended.value(), onWalk);

          // Each iteration may append any option, so several options over several iterations are
          // a product this does not enumerate.
          if (options == null || (options.size() > 1 && count > 1)) return null;
          for (Dimension<?> option : options) part.add(Collections.nCopies(count, option));
        }
        length += count;
      } else if (segment instanceof LoopBuiltLists.Extended extended) {
        Set<List<Dimension<?>>> display =
            this.readNestedShapeArgument(
                builder, Collections.singleton(extended.display()), onWalk);

        if (display == null || display.isEmpty()) return null;
        part.addAll(display);
        length += display.iterator().next().size();
      }

      if (length > LoopBuiltLists.MAX_LENGTH) return null;
      Set<List<Dimension<?>>> next = HashSetFactory.make();
      for (List<Dimension<?>> prefix : shapes)
        for (List<Dimension<?>> run : part) {
          List<Dimension<?>> joined = new ArrayList<>(prefix);
          joined.addAll(run);
          next.add(joined);
        }
      shapes = next;
    }
    final Set<List<Dimension<?>>> read = shapes;
    LOGGER.fine(() -> "Loop-built list " + list + " reads as " + read + ".");
    return read;
  }

  /**
   * The dimensions a value appended to a shape list may denote, read as a literal element is: a
   * constant, {@code None}, a scalar tensor or a fold of the value, or an unresolved dimension when
   * nothing shows it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node of the call of {@code append}.
   * @param value The appended value's value number in that node.
   * @param onWalk The containers whose elements are being read (wala/ML#990).
   * @return The dimensions, or {@code null} when the value's form is not statically resolvable.
   */
  private Set<Dimension<?>> readAppendedDimensions(
      PropagationCallGraphBuilder builder, CGNode node, int value, Set<InstanceKey> onWalk) {
    SymbolTable symbolTable = node.getIR().getSymbolTable();

    if (symbolTable.isConstant(value)) {
      Object constant = symbolTable.getConstantValue(value);

      if (constant == null) return Set.of(DynamicDim.INSTANCE);
      return constant instanceof Number number ? Set.of(new NumericDim(number.intValue())) : null;
    }
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, value);
    ShapeElement element =
        this.readShapeElement(
            builder,
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key)),
            onWalk,
            describe(key));

    if (element == null) return null;
    Set<Dimension<?>> dimensions = HashSetFactory.make();
    dimensions.addAll(element.dimensions());

    if (!element.tensorValued() && !element.ndarrayValued() && dimensions.size() != 1) {
      // As a literal element's ambiguous or empty position is, refined by the value's fold.
      Integer folded =
          resolveIntFlowSensitively(
              builder, node, value, HashSetFactory.make(), FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);

      if (folded != null) return Set.of(new NumericDim(folded));
    }

    if (element.tensorValued() && !dimensions.isEmpty()) dimensions.add(DynamicDim.INSTANCE);

    if (element.ndarrayValued() && !dimensions.isEmpty()) dimensions.add(UnresolvedDim.INSTANCE);

    if (dimensions.isEmpty())
      dimensions.add(element.tensorValued() ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE);
    return dimensions;
  }

  /**
   * Folds the bound of a counting loop, {@code range(n)}'s {@code n}, to one integer: a constant,
   * the rank {@code len} of a shape vector gives ({@link #resolveLenOfShapeVector}), a sum,
   * difference or product of such, or what {@link #resolveIntFlowSensitively} resolves.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The bound.
   * @param depth The remaining recursion budget.
   * @return The bound, or {@code null} when it does not fold to one integer.
   */
  private static Integer foldTripCount(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int depth) {
    if (depth <= 0) return null;
    SymbolTable symbolTable = node.getIR().getSymbolTable();

    if (symbolTable.isConstant(vn))
      return symbolTable.getConstantValue(vn) instanceof Number number
          ? intProjectionOrNull(number)
          : null;
    SSAInstruction def = node.getDU().getDef(vn);

    if (def instanceof SSABinaryOpInstruction binaryOp) {
      Integer left = foldTripCount(builder, node, binaryOp.getUse(0), depth - 1);
      Integer right = foldTripCount(builder, node, binaryOp.getUse(1), depth - 1);

      if (left == null || right == null) return null;
      long result;

      if (binaryOp.getOperator() == IBinaryOpInstruction.Operator.ADD) result = (long) left + right;
      else if (binaryOp.getOperator() == IBinaryOpInstruction.Operator.SUB)
        result = (long) left - right;
      else if (binaryOp.getOperator() == IBinaryOpInstruction.Operator.MUL)
        result = (long) left * right;
      else return null;
      return result == (int) result ? (int) result : null;
    }

    if (def instanceof PythonInvokeInstruction invoke) {
      Integer rank = resolveLenOfShapeVector(builder, node, invoke);

      if (rank != null) return rank;
    }
    return resolveIntFlowSensitively(builder, node, vn, HashSetFactory.make(), depth);
  }

  /**
   * Reads a part of a shape argument the reader reaches inside it: a nested element, a dictionary
   * value, a constant's value or a spec's shape. A part with no literal shape evidence of its own,
   * such as a list the concatenation or repetition model synthesized or a starred literal, is a
   * form the reader cannot resolve, so the shape is ⊤, as for any other unrecognized form
   * (wala/ML#471, wala/ML#1062). Only the argument itself is held to the entry contract.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param pointsToSet The part's points-to set.
   * @param onWalk The containers whose elements are being read.
   * @return As {@link #getShapesFromShapeArgument(PropagationCallGraphBuilder, Iterable)}, or
   *     {@code null} (⊤) when the part holds no literal shape evidence.
   */
  private Set<List<Dimension<?>>> readNestedShapeArgument(
      PropagationCallGraphBuilder builder,
      Iterable<InstanceKey> pointsToSet,
      Set<InstanceKey> onWalk) {
    if (!hasLiteralShapeEvidence(builder, pointsToSet)) {
      LOGGER.fine(
          () ->
              "Shape argument part without literal evidence in source: "
                  + describe(this.getSource())
                  + "; returning ⊤.");
      return null;
    }
    return this.getShapesFromShapeArgument(builder, pointsToSet, onWalk);
  }

  /**
   * Reads a shape argument, carrying the containers already on the walk (wala/ML#990). A list
   * rebuilt around its previous value in a loop ({@code shape = [shape, 2]}) is one abstract object
   * that contains itself, and reading its nested elements recursed without end. A container met
   * again on its own walk is read as an unresolvable nested form, ⊤, as an unrecognized one is
   * (wala/ML#471). A container that appears twice without containing itself still resolves, since a
   * container leaves the walk when its reading is done.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param pointsToSet The shape argument's points-to set.
   * @param onWalk The containers whose elements are being read.
   * @return As {@link #getShapesFromShapeArgument(PropagationCallGraphBuilder, Iterable)}.
   */
  private Set<List<Dimension<?>>> getShapesFromShapeArgument(
      PropagationCallGraphBuilder builder,
      Iterable<InstanceKey> pointsToSet,
      Set<InstanceKey> onWalk) {
    if (pointsToSet == null || !hasLiteralShapeEvidence(builder, pointsToSet))
      throw new IllegalArgumentException(
          "Empty points-to set for shape argument in source: " + describe(this.getSource()) + ".");

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey instanceKey : pointsToSet) {
      // A bare integer shape denotes rank 1 (`np.zeros(5)` allocates shape `(5,)`); the shape
      // parameter of the numpy and TensorFlow allocators accepts an int or a sequence, and the
      // container arms below only cover the sequence forms (wala/ML#775).
      if (instanceKey instanceof ConstantKey) {
        Object constantValue = ((ConstantKey<?>) instanceKey).getValue();
        if (constantValue instanceof Number) {
          ret.add(List.of(new NumericDim(((Number) constantValue).intValue())));
          continue;
        }
      }

      AllocationSiteInNode asin = getAllocationSiteInNode(instanceKey);
      if (asin == null) continue;
      // A container met again while it is being read contains itself (wala/ML#990): its shape is
      // not statically resolvable, as for an unrecognized nested form (wala/ML#471).
      if (!onWalk.add(asin)) return null;
      try {
        // A list produced by repetition or concatenation carries its elements under one non-numeric
        // name and no length (wala/ML#960): reading it here would count zero numeric fields and
        // answer a scalar shape. It is not a literal, so it contributes nothing and the caller
        // falls
        // through to the def-use vector walk, today's route for such a value.
        if (isListOperationResult(asin)) continue;
        // A literal with a starred element keeps its elements the same way, under the
        // operation-contents name with no length (wala/ML#989), though its site is a `new`.
        if (hasUnpositionedElements(builder, asin)) continue;
        TypeReference reference = asin.concreteType().getReference();

        if (reference.equals(dict)) {
          // A dict-structured shape specification, e.g. `padded_shapes={'h_r': [None], 't':
          // [None]}`. The values (keyed by arbitrary string names) are the per-leaf shape specs;
          // recurse into each value and union the results, mirroring the dict-structured dtype
          // handling (wala/ML#615). See wala/ML#673.
          OrdinalSet<InstanceKey> dictCatalogPts =
              excludeClientOnlyCatalogKeys(
                  pointerAnalysis.getPointsToSet(
                      ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                          .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : dictCatalogPts) {
            if (!(catalogIK instanceof ConstantKey)) continue;
            Object keyValue = ((ConstantKey<?>) catalogIK).getValue();
            // Dict keys are strings; the value is stored as an instance field named by the key.
            if (!(keyValue instanceof String)) continue;

            FieldReference subscript =
                FieldReference.findOrCreate(Root, findOrCreateAsciiAtom((String) keyValue), Root);

            IField f = builder.getClassHierarchy().resolveField(subscript);
            if (f != null) {
              PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
              OrdinalSet<InstanceKey> fieldPts =
                  excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
              if (fieldPts == null || fieldPts.isEmpty()) continue;
              Set<List<Dimension<?>>> sub = this.readNestedShapeArgument(builder, fieldPts, onWalk);
              if (sub == null) return null;
              ret.addAll(sub);
            }
          }
          continue;
        }

        if (reference.equals(list) || reference.equals(tuple)) {
          // We have a list of integers that represent the shape.
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  pointerAnalysis.getPointsToSet(
                      ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                          .getPointerKeyForObjectCatalog(asin)));

          // We expect the object catalog to contain a list of integers. Each element in the array
          // correspondences to the set of possible dimensions for that index. A list whose length
          // is not known has a rank that is not known (wala/ML#1404).
          OptionalInt length = getSequenceLength(builder, asin);
          if (length.isEmpty()) {
            // Unless it is appended a number of times the analysis counts (wala/ML#1245).
            Set<List<Dimension<?>>> loopBuilt = this.readLoopBuiltShapes(builder, asin, onWalk);
            if (loopBuilt == null) return null;
            ret.addAll(loopBuilt);
            continue;
          }
          int elementCount = length.getAsInt();
          if (elementCount == 0) {
            ret.add(Collections.emptyList());
            continue;
          }
          @SuppressWarnings({"unchecked", "rawtypes"})
          Set<Dimension<?>>[] possibleDimensions = new Set[elementCount];
          // The positions an element of which may be a scalar tensor, such as `tf.reduce_max(d)`:
          // the element is a dimension whose value TensorFlow's static shape reports as `None`.
          boolean[] tensorValued = new boolean[elementCount];
          // The positions an element of which may be an element of an ndarray, such as `sizes[0]`
          // (wala/ML#1158): a fixed runtime integer the analysis did not compute.
          boolean[] ndarrayValued = new boolean[elementCount];

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
            Integer fieldIndex = getFieldIndex(constantKey);
            // Skip non-integer attribute keys (e.g. method-name fields); they aren't elements.
            // See wala/ML#603.
            if (fieldIndex == null) continue;

            FieldReference subscript =
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

            IField f = builder.getClassHierarchy().resolveField(subscript);
            LOGGER.fine("Found field: " + f);

            // We can now get the pointer key for the instance field.
            PointerKey pointerKeyForInstanceField = builder.getPointerKeyForInstanceField(asin, f);
            LOGGER.fine(
                "Found pointer key for instance field: "
                    + describe(pointerKeyForInstanceField)
                    + ".");

            // Get the points-to set for the instance field.
            OrdinalSet<InstanceKey> instanceFieldPointsToSet =
                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKeyForInstanceField));
            LOGGER.fine(
                "Points-to set for instance field: " + describe(instanceFieldPointsToSet) + ".");

            ShapeElement element =
                this.readShapeElement(
                    builder,
                    instanceFieldPointsToSet,
                    onWalk,
                    describe(pointerKeyForInstanceField));
            if (element == null) return null;
            Set<Dimension<?>> tensorDimensions = element.dimensions();
            tensorValued[fieldIndex] |= element.tensorValued();
            ndarrayValued[fieldIndex] |= element.ndarrayValued();

            // A multi-constant element is commonly a dead library default unioned with the live
            // caller override (wala/ML#769); the same-body store's flow-refined value is the one
            // that holds at the read, and a declined refinement keeps the union.
            if (tensorDimensions.size() > 1
                && !tensorValued[fieldIndex]
                && !ndarrayValued[fieldIndex]) {
              Integer refined = refineAmbiguousFieldConstant(builder, asin, fieldIndex);
              if (refined != null) {
                LOGGER.fine(
                    () ->
                        "Refined ambiguous shape element "
                            + tensorDimensions
                            + " to "
                            + refined
                            + " via the flow-sensitive store chase (wala/ML#769).");
                tensorDimensions.clear();
                tensorDimensions.add(new NumericDim(refined));
              }
            }

            // A position whose members include a tensor beside constants keeps the tensor's
            // dimension too; a position of tensors alone is resolved with the empty positions.
            if (tensorValued[fieldIndex] && !tensorDimensions.isEmpty())
              tensorDimensions.add(DynamicDim.INSTANCE);
            // Likewise an ndarray element beside constants keeps its unresolved size
            // (wala/ML#1158).
            if (ndarrayValued[fieldIndex] && !tensorDimensions.isEmpty())
              tensorDimensions.add(UnresolvedDim.INSTANCE);

            LOGGER.fine(
                "Found possible shape dimensions: "
                    + tensorDimensions
                    + " for field: "
                    + describe(pointerKeyForInstanceField)
                    + " for source: "
                    + describe(this.getSource())
                    + ".");

            // Add the shape dimensions.
            assert possibleDimensions[fieldIndex] == null
                : "Duplicate field index: "
                    + fieldIndex
                    + " in object catalog: "
                    + objectCatalogPointsToSet
                    + ".";

            possibleDimensions[fieldIndex] = tensorDimensions;
            LOGGER.fine(
                "Added shape dimensions: "
                    + tensorDimensions
                    + " for field index: "
                    + fieldIndex
                    + ".");
          }

          // Build the Cartesian product of dimension possibilities across all positions. Empty
          // positions (where `possibleDimensions[k]` has no resolved constant, e.g., a non-literal
          // `BATCH_SIZE` in `tf.random.normal([BATCH_SIZE, 100])`) contribute
          // `UnresolvedDim.INSTANCE` as the single fallback option — wala/ML#721 (previously
          // `DynamicDim`, https://github.com/wala/ML/issues/545). The prior
          // implementation iterated each
          // position's set but only retained the last iterated element, producing a
          // non-deterministic single shape per `i` rather than the full product.
          List<Set<Dimension<?>>> resolved = new ArrayList<>(possibleDimensions.length);
          for (int k = 0; k < possibleDimensions.length; k++) {
            Set<Dimension<?>> s = possibleDimensions[k];
            if (s != null && !s.isEmpty()) {
              resolved.add(s);
              continue;
            }
            // An empty position holds no resolved constant. Before degrading, try the dimension
            // folds — a binary op over constant-valued operands (e.g. `self.heads *
            // self.out_features`), a shape-vector product/subscript, or a stored attribute — via
            // the analysis. `interpretAsInt` in `TensorType.shapeArg` only handles pure-literal
            // source text; this generator-side path resolves field reads and globals through the
            // PTS, reconciling the two shape-argument-extraction paths (wala/ML#581). A
            // multi-member source contributes one option per possibility, which the product below
            // expands into per-possibility members (wala/ML#748). An unfoldable position is a
            // fixed runtime size the analysis could not compute — `UnresolvedDim`, not
            // `DynamicDim`; an explicit `None` resolves through the constant path above
            // (wala/ML#721). An unfoldable tensor element is `DynamicDim`: TensorFlow's static
            // shape reports `None` for a dimension a runtime tensor supplies.
            Set<Dimension<?>> folded = this.foldArithmeticShapeDims(builder, asin, k);
            resolved.add(
                folded != null && !folded.isEmpty()
                    ? folded
                    : Collections.singleton(
                        tensorValued[k] ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE));
          }

          List<List<Dimension<?>>> shapes = new ArrayList<>();
          shapes.add(new ArrayList<>());
          for (Set<Dimension<?>> options : resolved) {
            List<List<Dimension<?>>> next = new ArrayList<>(shapes.size() * options.size());
            for (List<Dimension<?>> prefix : shapes) {
              for (Dimension<?> d : options) {
                List<Dimension<?>> extended = new ArrayList<>(prefix);
                extended.add(d);
                next.add(extended);
              }
            }
            shapes = next;
          }
          ret.addAll(shapes);
        } else if (asin.getNode()
            .getMethod()
            .getDeclaringClass()
            .getReference()
            .equals(CONSTANT.getDeclaringClass())) {
          // We have a `tf.constant(...)` result. Detect this by checking the
          // *containing method* of the allocation (the `tensorflow/functions/constant.do()`
          // CGNode), not the alloc's concrete type — the latter is the function-name
          // duplicate `Ltensorflow/python/framework/constant_op/constant`, which is a
          // load-bearing function-type signal we want to be able to migrate to canonical
          // `Ltensorflow/python/framework/ops/Tensor` later (wala/ML#459 PR 2). Reading
          // the containing method's declaring class instead decouples this recognition
          // from the alloc-class convention; the two are functionally equivalent today
          // because the only place that allocates `CONSTANT_OP_CONSTANT` is inside
          // `constant.do()`.
          //
          // We need the user-supplied value PTS to recurse into. The XML no longer
          // binds it to the alloc's `value` field (wala/ML#451 reopen — that binding
          // caused Hybridize's `Function.containsPrimitive` to traverse the alloc's
          // fields and find a primitive `ConstantKey` for `tf.constant(N)`-style calls,
          // classifying receiving parameters as primitive). Fall back to walking back
          // from the alloc's `do` CGNode to its calling sites and unioning each call's
          // value-arg PTS. Use the already-unwrapped {@code asin} from the loop header so
          // wrapping {@link InstanceKey}s (e.g. {@link
          // com.ibm.wala.cast.ipa.callgraph.ScopeMappingInstanceKey}) route through the
          // CG-walk just like raw {@link AllocationSiteInNode}s.
          OrdinalSet<InstanceKey> valuePts = getConstantCallValueArgPTS(asin, builder);
          if (valuePts == null || valuePts.isEmpty()) {
            // Defensive fallback in case the `value` field happens to be bound
            // in some other path (e.g. a future XML model that re-introduces
            // it for a sibling endpoint).
            IField valueField =
                builder.getClassHierarchy().resolveField(TensorFlowTypes.CONSTANT_VALUE);
            PointerKey valuePK = builder.getPointerKeyForInstanceField(asin, valueField);
            valuePts = excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(valuePK));
          }
          if (valuePts == null || valuePts.isEmpty()) return null;
          Set<List<Dimension<?>>> constantShapes =
              this.readNestedShapeArgument(builder, valuePts, onWalk);
          if (constantShapes == null) return null;
          ret.addAll(constantShapes);
        } else if (reference.equals(TensorFlowTypes.TENSOR_SPEC)
            || reference.equals(TensorFlowTypes.RAGGED_TENSOR_SPEC)
            || reference.equals(TensorFlowTypes.TENSOR_SHAPE)) {
          // We have a TensorSpec, RaggedTensorSpec, or TensorShape. These objects carry their shape
          // structure in a field ('shape' for the specs, the stored 'dims' argument for a
          // TensorShape constructor, wala/ML#789); extract it and recurse to parse the actual
          // structure (usually a tuple or list of integers).
          IField shapeField =
              builder
                  .getClassHierarchy()
                  .resolveField(
                      reference.equals(TensorFlowTypes.TENSOR_SPEC)
                          ? TensorFlowTypes.SPEC_SHAPE
                          : reference.equals(TensorFlowTypes.RAGGED_TENSOR_SPEC)
                              ? TensorFlowTypes.RAGGED_SPEC_SHAPE
                              : TensorFlowTypes.TENSOR_SHAPE_DIMS);
          PointerKey shapePK = builder.getPointerKeyForInstanceField(instanceKey, shapeField);
          OrdinalSet<InstanceKey> shapePts =
              excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(shapePK));
          if (shapePts == null || shapePts.isEmpty()) return null;
          Set<List<Dimension<?>>> specShapes =
              this.readNestedShapeArgument(builder, shapePts, onWalk);
          if (specShapes == null) return null;
          ret.addAll(specShapes);
        } else {
          // Unrecognized top-level shape form — e.g. a runtime tensor such as the result of
          // `tf.shape(y)`, an opaque builder value, or any type that isn't a list/tuple,
          // `tf.constant`,
          // `TensorSpec`, or `RaggedTensorSpec`. Return ⊤ ("tensor of unknown shape") rather than
          // aborting the analysis on otherwise-valid programs (wala/ML#471).
          LOGGER.fine(
              "Unrecognized shape argument form: "
                  + reference
                  + " for source: "
                  + this.getSource()
                  + "; treating the shape as unknown (⊤).");
          return null;
        }
      } finally {
        onWalk.remove(asin);
      }
    }

    return ret;
  }

  /**
   * Whether a structure's members are its positions, as a tuple's are and a namedtuple's are
   * besides its names (wala/ML#1210).
   *
   * @param type The structure's type.
   * @return {@code true} iff it is a tuple or a namedtuple.
   */
  protected static boolean isPositional(TypeReference type) {
    return type.equals(tuple)
        || type.equals(PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE);
  }

  /**
   * The field at a position of a tuple or a namedtuple. A namedtuple's positions are fields of
   * {@code Root}, as the copy of a dataset's element keys them (wala/ML#1210).
   *
   * @param type The structure's type.
   * @param index The position.
   * @return The field's reference.
   */
  protected static FieldReference positionField(TypeReference type, int index) {
    return FieldReference.findOrCreate(
        type.equals(PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE) ? Root : type,
        findOrCreateAsciiAtom(Integer.toString(index)),
        Root);
  }

  /**
   * Resolves the points-to set of the element at {@code fieldIndex} on the given list/tuple alloc,
   * or {@code null} if the field can't be resolved.
   */
  protected OrdinalSet<InstanceKey> getElementPts(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog,
      int fieldIndex) {
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer idx = getFieldIndex((ConstantKey<?>) catalogIK);
      if (idx == null || idx != fieldIndex) continue;
      FieldReference subscript =
          FieldReference.findOrCreate(
              Root, findOrCreateAsciiAtom(Integer.toString(fieldIndex)), Root);
      IField f = builder.getClassHierarchy().resolveField(subscript);
      if (f == null) continue;
      PointerKey pk = builder.getPointerKeyForInstanceField(listAsin, f);
      if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
      return excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    }
    return null;
  }

  /**
   * Returns the integer element index for an object-catalog key, or {@code null} when the key is
   * not an integer index. A Python list/tuple's object catalog accumulates <em>every</em> attribute
   * name accessed on the allocation, not just its integer element indices &mdash; e.g. a
   * method-name field like {@code "read_data"} left by a virtual-dispatch read on an aliased
   * receiver (<a href="https://github.com/wala/ML/issues/603">wala/ML#603</a>, root cause <a
   * href="https://github.com/wala/ML/issues/608">wala/ML#608</a>). Such non-integer keys are not
   * element indices, so this returns {@code null} and callers skip them. (Previously threw {@link
   * IllegalStateException}, treating a non-integer key as an invariant violation; it isn't one.)
   *
   * @param constantKey The object-catalog key.
   * @return The integer element index, or {@code null} if the key is not an integer index.
   */
  protected static Integer getFieldIndex(ConstantKey<?> constantKey) {
    Object constantKeyValue = constantKey.getValue();

    if (constantKeyValue instanceof Integer) return (Integer) constantKeyValue;
    // A non-integer attribute key (e.g. a method-name field) is not an element index. See
    // wala/ML#603.
    if (constantKeyValue instanceof String) return parseIntOrNull((String) constantKeyValue);

    return null;
  }

  /**
   * Whether a shape argument's points-to set holds any evidence a literal reader can use: a key
   * that is not a list synthesized by the repetition and concatenation model (wala/ML#960) or a
   * literal with a starred element (wala/ML#989). A set of synthesized keys alone is no evidence,
   * and reads as an empty set so that every caller takes its no-evidence route (the def-use vector
   * walk, or an unknown shape) rather than an empty or scalar shape set.
   *
   * @param builder The propagation call graph builder.
   * @param pointsToSet The shape argument's points-to set.
   * @return {@code true} iff some member is neither a synthesized list nor a starred literal.
   */
  protected static boolean hasLiteralShapeEvidence(
      PropagationCallGraphBuilder builder, Iterable<InstanceKey> pointsToSet) {
    for (InstanceKey ik : pointsToSet) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null || !(isListOperationResult(asin) || hasUnpositionedElements(builder, asin)))
        return true;
    }
    return false;
  }

  /**
   * Whether an allocation was synthesized by the list repetition and concatenation model
   * (wala/ML#960): such a key's allocation site is a binary-op instruction of its node, never a
   * {@code new}. Its elements sit under a single non-numeric field and its length is unknown, so a
   * reader counting numeric fields must not read it as a literal. An arithmetic result over arrays
   * is allocated at a binary-op site as well, but as an array, so only a list or tuple allocation
   * there is a list operation's result.
   *
   * @param asin The allocation to test.
   * @return {@code true} iff the allocation is a list or tuple whose site indexes a binary-op
   *     instruction.
   */
  protected static boolean isListOperationResult(AllocationSiteInNode asin) {
    TypeReference allocated = asin.getSite().getDeclaredType();
    if (!allocated.equals(list) && !allocated.equals(tuple)) return false;
    IR ir = asin.getNode().getIR();
    if (ir == null) return false;
    int pc = asin.getSite().getProgramCounter();
    SSAInstruction[] instructions = ir.getInstructions();
    return pc >= 0
        && pc < instructions.length
        && instructions[pc] instanceof SSABinaryOpInstruction;
  }

  /**
   * Whether a collection keeps elements whose positions are unknown under the operation-contents
   * name (wala/ML#989): a literal with a starred element, whose unpacked length leaves every
   * element's index unknown. Its numeric fields, if any, do not give its length, so a reader
   * counting them must not read it as a literal.
   *
   * @param builder The propagation call graph builder.
   * @param asin The allocation to test.
   * @return {@code true} iff the collection's catalog names the operation-contents property.
   */
  protected static boolean hasUnpositionedElements(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin) {
    OrdinalSet<InstanceKey> catalog =
        excludeClientOnlyCatalogKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));
    if (catalog == null) return false;
    for (InstanceKey name : catalog)
      if (name instanceof ConstantKey<?> constant
          && PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD.equals(
              constant.getValue())) return true;
    return false;
  }

  /**
   * Counts the integer-indexed entries of an object catalog, ignoring non-integer attribute keys
   * (see {@link #getFieldIndex}): the raw catalog size would be inflated by attribute-name
   * pollution (<a href="https://github.com/wala/ML/issues/603">wala/ML#603</a>). The count is the
   * underlying list or tuple's length only when {@link #getSequenceLength} knows one (<a
   * href="https://github.com/wala/ML/issues/1404">wala/ML#1404</a>), so a reader that wants the
   * length reads that instead.
   *
   * @param objectCatalog The object-catalog points-to set.
   * @return The number of integer-indexed (element) entries.
   */
  protected static int integerCatalogSize(OrdinalSet<InstanceKey> objectCatalog) {
    int count = 0;
    for (InstanceKey ik : objectCatalog)
      if (ik instanceof ConstantKey && getFieldIndex((ConstantKey<?>) ik) != null) count++;
    return count;
  }

  /**
   * The length of a list or tuple, when the analysis knows it: the number of its constant indices
   * ({@link #integerCatalogSize}), unless something is appended to it (<a
   * href="https://github.com/wala/ML/issues/1404">wala/ML#1404</a>). Its appended elements have no
   * position, so the indices count only those it was written with. Something is appended when the
   * list's appended contents are not empty, as a comprehension's trampoline and a copy such as
   * {@code list(x)} fill them, or when a call of {@code append} is made on it ({@link
   * com.ibm.wala.cast.python.util.ContainerMutations#isAppended}), even of a value whose points-to
   * set is empty, which adds nothing to those contents. A list an operation or a slice makes keeps
   * its count: the builder writes its elements at their positions.
   *
   * <p>A list the program may change otherwise, by {@code extend}, {@code insert}, a slice
   * assignment or an unresolved call, keeps its count too. {@link
   * com.ibm.wala.cast.python.util.ContainerMutations#mayRepositionUnappended} finds those, but it
   * also finds a literal an operation reads, such as the {@code [1]} of {@code [1] + t}, which no
   * operation changes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis models the list.
   * @param container The list or tuple.
   * @return The length, or empty when it is not known.
   */
  protected static OptionalInt getSequenceLength(
      PropagationCallGraphBuilder builder, AllocationSiteInNode container) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    // The appended contents unfiltered: an appended Python scalar of unknown value is an element
    // too.
    IField appended =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    Root,
                    findOrCreateAsciiAtom(
                        PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD),
                    Root));
    if (appended != null) {
      OrdinalSet<InstanceKey> contents =
          pointerAnalysis.getPointsToSet(
              builder.getPointerKeyForInstanceField(container, appended));
      if (contents != null && !contents.isEmpty()) return OptionalInt.empty();
    }
    if (ContainerMutations.of(builder).isAppended(builder, container)) return OptionalInt.empty();
    return OptionalInt.of(
        integerCatalogSize(
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(container)))));
  }

  /**
   * Attempts to fold the shape dimension at {@code fieldIndex} of the shape list/tuple allocated at
   * {@code listAsin} through the dimension-fold arms: a binary op over constant-valued operands
   * (e.g. {@code self.heads * self.out_features}), a shape-vector product, subscript, or subscript
   * arithmetic, or a stored attribute.
   *
   * <p>The element write is located in the list's allocating node IR, and the binary op's operands
   * are resolved to constants through the points-to analysis (so field reads and globals resolve,
   * not just source-text literals). This is the generator-side half of the shape-argument
   * reconciliation in wala/ML#581: {@link TensorType#shapeArg(CGNode, int,
   * PropagationCallGraphBuilder)} can fold literal source text via the embedded interpreter but has
   * no points-to analysis to resolve {@code self.X}. An element over a multi-member source (e.g. a
   * {@code tf.shape(x)[i]} extraction whose {@code x} unions several shapes) folds to one option
   * per source possibility rather than degrading (wala/ML#748).
   *
   * @param builder The propagation call graph builder, used to resolve operand points-to sets.
   * @param listAsin The allocation site of the shape list/tuple.
   * @param fieldIndex The position whose dimension is being folded.
   * @return The folded dimension options, or {@code null} if no arm resolves the element.
   */
  private Set<Dimension<?>> foldArithmeticShapeDims(
      PropagationCallGraphBuilder builder, AllocationSiteInNode listAsin, int fieldIndex) {
    CGNode node = listAsin.getNode();
    if (node.getIR() == null) return null;
    DefUse du = node.getDU();
    SymbolTable st = node.getIR().getSymbolTable();
    SSANewInstruction allocInstr = newInstructionOrNull(node.getIR(), listAsin.getSite());
    if (allocInstr == null) return null;
    int listVn = allocInstr.getDef();

    for (Iterator<SSAInstruction> uses = du.getUses(listVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      int objRef;
      int writtenVal;
      Integer index = null;

      if (use instanceof PythonPropertyWrite) {
        PythonPropertyWrite w = (PythonPropertyWrite) use;
        objRef = w.getObjectRef();
        writtenVal = w.getValue();
        int memberVn = w.getMemberRef();
        if (st.isNumberConstant(memberVn))
          index = ((Number) st.getConstantValue(memberVn)).intValue();
        else if (st.isStringConstant(memberVn)) {
          try {
            index = Integer.parseInt(st.getStringValue(memberVn));
          } catch (NumberFormatException e) {
            // not an index write.
          }
        }
      } else if (use instanceof SSAPutInstruction) {
        SSAPutInstruction p = (SSAPutInstruction) use;
        if (p.isStatic()) continue;
        objRef = p.getRef();
        writtenVal = p.getVal();
        try {
          index = Integer.parseInt(p.getDeclaredField().getName().toString());
        } catch (NumberFormatException e) {
          // not an index write.
        }
      } else continue;

      if (objRef != listVn || index == null || index.intValue() != fieldIndex) continue;

      return this.resolveValueDims(builder, node, writtenVal);
    }
    return null;
  }

  /**
   * Resolves a value to the dimension options it denotes, through the dimension-fold arms: a binary
   * op over constant-valued operands, a shape-vector product, subscript, or subscript arithmetic,
   * or a stored attribute. Shared by the shape-list elements {@link #foldArithmeticShapeDims} reads
   * and a layer's size argument (wala/ML#1112), so the two agree.
   *
   * @param builder The propagation call graph builder, used to resolve operand points-to sets.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value.
   * @return The dimension options, or {@code null} if no arm resolves the value.
   */
  protected Set<Dimension<?>> resolveValueDims(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0 || node.getIR() == null || node.getDU() == null) return null;
    DefUse du = node.getDU();
    SymbolTable st = node.getIR().getSymbolTable();
    // Shared with `TensorType.shapeArg` so the two shape-argument paths agree (wala/ML#581).
    // Each arm pairs the single-member resolver with its multi-member counterpart (wala/ML#717),
    // so an element over a multi-member source contributes one option per source possibility
    // instead of degrading the position wholesale (wala/ML#748).
    Dimension<?> folded = TensorType.foldArithmeticDim(builder, node, st, du, vn);
    if (folded != null) return Collections.singleton(folded);
    folded = this.prodOfShapeVectorDim(builder, node, st, vn);
    if (folded != null) return Collections.singleton(folded);
    Set<Dimension<?>> products = this.prodOfShapeVectorDims(builder, node, st, vn);
    if (products != null) return products;
    folded = this.resolveShapeVectorElementDim(builder, node, st, vn);
    if (folded != null) return Collections.singleton(folded);
    Set<Dimension<?>> elements = this.resolveShapeVectorElementDims(builder, node, st, vn);
    if (elements != null) return elements;
    Set<Dimension<?>> lengths = this.resolveLenOfTensorDims(builder, node, vn);
    if (lengths != null) return lengths;
    folded = this.resolveArithmeticOverSubscriptDim(builder, node, st, vn);
    if (folded != null) return Collections.singleton(folded);
    Set<Dimension<?>> arithmetic = this.resolveArithmeticOverSubscriptDims(builder, node, st, vn);
    if (arithmetic != null) return arithmetic;
    folded = this.resolveStoredAttributeDim(builder, node, vn);
    return folded == null ? null : Collections.singleton(folded);
  }

  /**
   * Resolves {@code len(x)} of a tensor or an ndarray to the size of {@code x}'s leading axis
   * (wala/ML#1254). Python's {@code len} of either is that size, which the value's static shape
   * often knows, while the call's points-to set holds only an unknown {@code int}, so without this
   * arm the size reads as unresolved.
   *
   * <p>The argument must be a tensor or an ndarray in every allocation it may be: {@code len} of a
   * list or a tuple is the points-to analysis's, which gives a literal its length until it may grow
   * (wala/ML#1246), and reading a list's shape here would bypass that growth check. Each member of
   * the argument's shapes contributes its leading size as one option, as a subscript of a
   * multi-member shape vector does (wala/ML#748). The arm declines, leaving the size unresolved,
   * when a member's leading axis is not a number (a {@code None} batch axis or a size the analysis
   * could not compute), when a member is a scalar, which {@code len} rejects, or when some member's
   * shape does not resolve.
   *
   * <p>A parameter resolves through its callers, as in {@code make(len(labels))}, where the length
   * is computed in the caller and reaches the shape through {@code make}'s parameter. Every
   * caller's argument must be an integer literal or a {@code len} result this arm resolves, and a
   * {@code len} result must reach the shape somewhere on the walk; otherwise the arm declines, and
   * a parameter only literals reach keeps the points-to analysis's reading. The {@code len} need
   * not be at the same level as the literals: in {@code def wrap(m): make(m)} called as {@code
   * wrap(10)} and {@code wrap(len(a))}, one {@code make} node is reached from two {@code wrap}
   * nodes, one of which only a literal reaches.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number of the candidate {@code len} result.
   * @return The leading sizes, or {@code null} when {@code vn} is not {@code len} of a tensor or an
   *     ndarray whose every shape has a numeric leading size.
   */
  private Set<Dimension<?>> resolveLenOfTensorDims(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    boolean[] sawLen = {false};
    Set<Dimension<?>> sizes =
        this.resolveLenOfTensorDims(builder, node, vn, HashSetFactory.make(), sawLen);
    return sawLen[0] ? sizes : null;
  }

  /**
   * {@link #resolveLenOfTensorDims(PropagationCallGraphBuilder, CGNode, int)}, on a walk through
   * callers.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number of the candidate {@code len} result.
   * @param visited The {@code (node, vn)} pairs already on this walk, breaking cycles.
   * @param sawLen Set when the walk resolves a {@code len} result.
   * @return The sizes, or {@code null} when the arm declines.
   */
  private Set<Dimension<?>> resolveLenOfTensorDims(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited,
      boolean[] sawLen) {
    if (vn <= 0 || node.getIR() == null || node.getDU() == null) return null;
    // The pair is on the walk only while its own resolution runs, so it breaks a cycle without
    // declining a second, acyclic route to the same value, such as a diamond of callers.
    Pair<CGNode, Integer> frame = Pair.make(node, vn);
    if (!visited.add(frame)) return null;
    try {
      return this.resolveLenOfTensorDimsOnWalk(builder, node, vn, visited, sawLen);
    } finally {
      visited.remove(frame);
    }
  }

  /**
   * The body of {@link #resolveLenOfTensorDims(PropagationCallGraphBuilder, CGNode, int, Set,
   * boolean[])}, with {@code (node, vn)} on the walk.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number of the candidate {@code len} result.
   * @param visited The {@code (node, vn)} pairs on this walk.
   * @param sawLen Set when the walk resolves a {@code len} result.
   * @return The sizes, or {@code null} when the arm declines.
   */
  private Set<Dimension<?>> resolveLenOfTensorDimsOnWalk(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited,
      boolean[] sawLen) {
    SSAInstruction def = node.getDU().getDef(vn);
    if (def == null && !node.getIR().getSymbolTable().isConstant(vn))
      return this.resolveLenOfTensorDimsViaCallers(builder, node, vn, visited, sawLen);
    if (!(def instanceof PythonInvokeInstruction invoke)) return null;
    // Exactly `len(x)`: the callable plus one positional argument.
    if (invoke.getNumberOfUses() != 2 || !callsOnlyLen(builder, node, invoke)) return null;
    int argVn = invoke.getUse(1);
    if (argVn <= 0) return null;
    OrdinalSet<InstanceKey> argument =
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(builder.getPointerKeyForLocal(node, argVn)));
    if (argument == null || argument.isEmpty()) return null;
    for (InstanceKey value : argument) {
      TypeReference type = value.concreteType().getReference();
      if (!LEN_IS_LEADING_SIZE_TYPES.contains(type)) {
        LOGGER.fine(
            () -> "The len fold of vn " + argVn + " in " + describe(node) + " meets " + type + ".");
        return null;
      }
    }
    ShapeResult shapes;
    try {
      shapes = this.getShapeResult(builder, node, argVn, true);
    } catch (IllegalArgumentException e) {
      LOGGER.log(Level.FINE, "The len fold could not read vn " + argVn + " in " + node + ".", e);
      return null;
    }
    if (shapes == null || shapes.hasUnknown() || shapes.members().isEmpty()) return null;
    Set<Dimension<?>> leading = HashSetFactory.make();
    for (List<Dimension<?>> member : shapes.members()) {
      if (member == null || member.isEmpty() || !(member.get(0) instanceof NumericDim)) {
        LOGGER.fine(
            () ->
                "The len fold of vn "
                    + argVn
                    + " in "
                    + describe(node)
                    + " declines on "
                    + shapes
                    + ".");
        return null;
      }
      leading.add(member.get(0));
    }
    LOGGER.fine(
        () ->
            "Folded len of vn "
                + argVn
                + " in "
                + describe(node)
                + " to "
                + leading
                + " (wala/ML#1254).");
    sawLen[0] = true;
    return leading;
  }

  /**
   * The parameter arm of {@link #resolveLenOfTensorDims(PropagationCallGraphBuilder, CGNode, int,
   * Set, boolean[])}: the union of what every caller passes, each an integer literal or a value the
   * arm resolves.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose parameter {@code vn} is.
   * @param vn The parameter's value number.
   * @param visited The {@code (node, vn)} pairs already on this walk, breaking cycles.
   * @param sawLen Set when the walk resolves a {@code len} result.
   * @return The sizes the callers pass, or {@code null} when some caller's argument declines or the
   *     parameter has no caller.
   */
  private Set<Dimension<?>> resolveLenOfTensorDimsViaCallers(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited,
      boolean[] sawLen) {
    int paramPos = parameterPosition(node, vn);
    if (paramPos < 0) return null;
    Set<Dimension<?>> sizes = HashSetFactory.make();
    boolean anyCaller = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, node)) {
      CGNode caller = callerInvoke.fst;
      anyCaller = true;
      // A defaulted, keyword-passed or starred-over argument is not mapped (wala/ML#751): decline.
      int argVn = callerArgumentValueNumber(callerInvoke.snd, paramPos);
      if (argVn <= 0 || caller.getIR() == null) return null;
      SymbolTable st = caller.getIR().getSymbolTable();
      if (st.isNumberConstant(argVn)) {
        Number literal = (Number) st.getConstantValue(argVn);
        if (literal.doubleValue() != literal.intValue()) return null;
        sizes.add(new NumericDim(literal.intValue()));
        continue;
      }
      Set<Dimension<?>> passed =
          this.resolveLenOfTensorDims(builder, caller, argVn, visited, sawLen);
      if (passed == null) return null;
      sizes.addAll(passed);
    }
    return anyCaller ? sizes : null;
  }

  /**
   * Resolves a constant-indexed subscript of a shape vector (e.g. {@code input_shape[2]}) to the
   * denoted dimension, with Python negative-index semantics (wala/ML#712).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate subscript result.
   * @return The subscripted {@link Dimension}, or {@code null} when the value isn't a
   *     constant-indexed subscript of a resolvable shape vector or the index is out of range.
   */
  Dimension<?> resolveShapeVectorElementDim(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0) return null;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof PythonPropertyRead)) return null;
    PythonPropertyRead read = (PythonPropertyRead) def;
    int memberVn = read.getMemberRef();
    Integer index;
    if (st.isStringConstant(memberVn)) {
      // Subscript indices can surface as string constants (like the index writes above); a
      // non-numeric string is an attribute read, not a subscript.
      try {
        index = Integer.parseInt(st.getStringValue(memberVn));
      } catch (NumberFormatException e) {
        return null;
      }
    } else {
      index = constantIntValueOrSentinel(builder, node, st, memberVn);
      if (index == null || Objects.equals(index, UNRESOLVED_BOUND)) return null;
    }

    Set<List<Dimension<?>>> shapes =
        this.getShapesOfShapeVector(builder, node, read.getObjectRef());
    if (shapes == null || shapes.size() != 1) return null; // Ambiguous ranks: not resolvable.
    List<Dimension<?>> dims = shapes.iterator().next();
    int k = index < 0 ? dims.size() + index : index;
    if (k < 0 || k >= dims.size()) return null;
    return dims.get(k);
  }

  /**
   * Folds an arithmetic expression whose operands may be shape-vector subscripts (e.g. {@code
   * int(input_shape[2] / self.num_attention_heads)}, NLPGNN's {@code ALBERTAttention.build}) to a
   * {@link NumericDim} (wala/ML#714). An {@code int(...)} builtin wrapper is peeled first; a
   * division only folds when the wrapper marked the truncation or the division is exact, since a
   * bare {@code /} is Python float division.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate expression result.
   * @return The folded {@link NumericDim}, or {@code null} when the expression doesn't resolve.
   */
  private Dimension<?> resolveArithmeticOverSubscriptDim(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0 || node.getDU() == null) return null;
    int peeled = peelIntBuiltin(builder, node, vn);
    boolean truncated = peeled != vn;
    SSAInstruction def = node.getDU().getDef(peeled);

    if (def instanceof SSABinaryOpInstruction) {
      SSABinaryOpInstruction binOp = (SSABinaryOpInstruction) def;
      Integer left = this.scalarOperandOrNull(builder, node, st, binOp.getUse(0));
      Integer right = this.scalarOperandOrNull(builder, node, st, binOp.getUse(1));
      if (left == null || right == null) {
        // When exactly one operand resolves and that operand derives from a shape vector, the
        // expression is dimension arithmetic and the result is one scalar dimension whose value
        // is unknown, so the value degrades rather than the element (wala/ML#717). NLPGNN's
        // `input_shape[-1] * self.embedding_size` with a config-sourced factor is the witness:
        // a fixed runtime size the analysis could not compute, i.e. `UnresolvedDim`, not
        // `DynamicDim` (wala/ML#721).
        if ((left == null) != (right == null)
            && this.derivesFromShapeVector(
                builder, node, st, left == null ? binOp.getUse(1) : binOp.getUse(0)))
          return UnresolvedDim.INSTANCE;
        return null;
      }
      if (binOp.getOperator() == IBinaryOpInstruction.Operator.DIV
          && !truncated
          && (right == 0 || left % right != 0)) return null; // Non-exact bare float division.
      Integer value = TensorType.applyIntBinOp(binOp.getOperator(), left, right);
      return value == null ? null : new NumericDim(value);
    }

    // A bare int(x) wrapper over a directly resolvable scalar.
    if (truncated) {
      Dimension<?> dim = this.resolveShapeVectorElementDim(builder, node, st, peeled);
      if (dim != null) return dim;
      return this.prodOfShapeVectorDim(builder, node, st, peeled);
    }
    return null;
  }

  /**
   * Decides whether a value derives from a shape vector: a shape-vector subscript (single- or
   * multi-member) or an {@code np.prod} fold. Evidence that arithmetic over the value is dimension
   * arithmetic (wala/ML#717).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number to test.
   * @return {@code true} iff the value resolves through a shape-vector path.
   */
  private boolean derivesFromShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    int peeled = peelIntBuiltin(builder, node, vn);
    if (this.resolveShapeVectorElementDim(builder, node, st, peeled) != null) return true;
    if (this.resolveShapeVectorElementDims(builder, node, st, peeled) != null) return true;
    return this.prodOfShapeVectorDim(builder, node, st, peeled) != null;
  }

  /**
   * Resolves an arithmetic operand to a constant integer: a points-to constant, a numeric
   * shape-vector subscript, an {@code np.prod} fold, or a nested arithmetic expression
   * (wala/ML#714).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The operand's value number.
   * @return The operand's integer value, or {@code null} when it doesn't resolve.
   */
  private Integer scalarOperandOrNull(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    int peeled = peelIntBuiltin(builder, node, vn);
    Integer constant = constantIntValueOrSentinel(builder, node, st, peeled);
    if (constant != null && !Objects.equals(constant, UNRESOLVED_BOUND)) return constant;
    Dimension<?> dim = this.resolveShapeVectorElementDim(builder, node, st, peeled);
    if (dim == null) dim = this.prodOfShapeVectorDim(builder, node, st, peeled);
    if (dim == null) dim = this.resolveArithmeticOverSubscriptDim(builder, node, st, peeled);
    return dim instanceof NumericDim ? ((NumericDim) dim).value() : null;
  }

  /**
   * The {@code new} instruction of an allocation site in the given IR, or {@code null} when the
   * site is not a {@code new} of that IR. A collection the analysis allocates at another
   * instruction (a list operation's result at its binop, wala/ML#960; a literal's slice at its
   * call, wala/ML#993) has such a site, and {@link IR#getNew} throws for it rather than answering
   * {@code null}.
   *
   * @param ir The IR of the allocation's node.
   * @param site The allocation site.
   * @return The {@code new} instruction, or {@code null}.
   */
  protected static SSANewInstruction newInstructionOrNull(IR ir, NewSiteReference site) {
    for (Iterator<NewSiteReference> sites = ir.iterateNewSites(); sites.hasNext(); )
      if (sites.next().equals(site)) return ir.getNew(site);
    return null;
  }

  /**
   * Resolves a single-element list/tuple allocation to its constant integer element (e.g. the
   * {@code axis=[-1]} form of {@code tf.expand_dims}, as in NLPGNN's {@code WDEmbedding.call}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param ik The candidate container {@link InstanceKey}.
   * @return The single element's constant value, or {@code null} when the key isn't a
   *     single-element list/tuple allocation of a resolvable constant (wala/ML#714).
   */
  protected static Integer singleElementConstant(
      PropagationCallGraphBuilder builder, InstanceKey ik) {
    AllocationSiteInNode asin = getAllocationSiteInNode(ik);
    if (asin == null) return null;
    TypeReference type = asin.getSite().getDeclaredType();
    if (!type.equals(list) && !type.equals(tuple)) return null;
    CGNode node = asin.getNode();
    if (node.getIR() == null || node.getDU() == null) return null;
    SSANewInstruction alloc = newInstructionOrNull(node.getIR(), asin.getSite());
    if (alloc == null) return null;
    int containerVn = alloc.getDef();
    SymbolTable st = node.getIR().getSymbolTable();
    Integer element = null;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(containerVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      int writtenVal;
      Integer index = null;
      if (use instanceof PythonPropertyWrite) {
        PythonPropertyWrite write = (PythonPropertyWrite) use;
        if (write.getObjectRef() != containerVn) continue;
        int memberVn = write.getMemberRef();
        if (st.isNumberConstant(memberVn))
          index = ((Number) st.getConstantValue(memberVn)).intValue();
        else if (st.isStringConstant(memberVn)) {
          try {
            index = Integer.parseInt(st.getStringValue(memberVn));
          } catch (NumberFormatException e) {
            continue;
          }
        }
        writtenVal = write.getValue();
      } else if (use instanceof SSAPutInstruction && !((SSAPutInstruction) use).isStatic()) {
        SSAPutInstruction put = (SSAPutInstruction) use;
        if (put.getRef() != containerVn) continue;
        try {
          index = Integer.parseInt(put.getDeclaredField().getName().toString());
        } catch (NumberFormatException e) {
          continue;
        }
        writtenVal = put.getVal();
      } else continue;
      if (index == null) continue;
      if (index != 0 || element != null) return null; // Not a single-element container.
      Integer constant = constantIntValueOrSentinel(builder, node, st, writtenVal);
      if (constant == null || Objects.equals(constant, UNRESOLVED_BOUND)) return null;
      element = constant;
    }
    return element;
  }

  /**
   * Whether a read's emptiness is the engine's interim ⊥ (a still-converging value) rather than a
   * final one, deferring the evaluating query to the settlement pass when it is (wala/ML#1020). A
   * walk that answered such a read with ⊤ would freeze the mark under the join (the wala/ML#758
   * clause 3 contract); it answers ⊥ instead, and the engine re-evaluates it when the read grows
   * and at settlement.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose engine (if any) is resolving.
   * @param result The read.
   * @return {@code true} iff the read is ⊥ and the observation is not provably final.
   */
  protected static boolean isInterimBottom(
      PropagationCallGraphBuilder builder, ShapeResult result) {
    return result.isBottom() && !isObservationFinal(builder);
  }

  /**
   * Returns the dtype {@code tf.keras.backend.floatx()} gives in the analyzed program: its
   * documented default, {@code float32}, where {@code tf.keras.backend.set_floatx} is unreachable,
   * and the unknown dtype where it is reachable, since that call changes the default program-wide
   * (<a href="https://github.com/wala/ML/issues/871">wala/ML#871</a>). The gate is whole-program
   * reachability, not flow sensitivity, which is the sound direction: it never assumes the default
   * where an override could be present.
   *
   * @param builder The propagation call graph builder.
   * @return {@link DType#FLOAT32}, or {@link DType#UNKNOWN} when {@code set_floatx} is reachable.
   */
  protected static DType getFloatxDType(PropagationCallGraphBuilder builder) {
    if (!builder.getCallGraph().getNodes(TensorFlowTypes.SET_FLOATX).isEmpty()) {
      LOGGER.fine(
          "tf.keras.backend.set_floatx is reachable, so floatx() is not statically knowable"
              + " (wala/ML#871).");
      return DType.UNKNOWN;
    }
    return FLOAT32;
  }

  /**
   * Decides whether an emptiness the calling arm just observed is provably final, registering the
   * evaluating query for a settled recomputation when it is not. Under the engine an observed
   * emptiness can be interim (a still-converging read), and a finality-dependent arm firing on it
   * violates the wala/ML#758 arm contract: the wala/ML#717 contract seed would join contract
   * members alongside the runtime members a later delivery adds (clause 1/2), and a legacy-⊤
   * fallback for a still-converging element read would freeze the transient mark (clause 3). The
   * observation is provably final outside the engine, outside an evaluation, during the settlement
   * (canonicalization) pass, and whenever no interim value is observable at all; otherwise the arm
   * defers, and the settled recomputation re-fires it against final reads with delivery guaranteed
   * (the read-version staleness scheduling re-runs the reader on any interim read's growth, and the
   * settlement pass replaces an interim firing's join history).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose engine (if any) is resolving.
   * @return {@code true} iff the observed emptiness is final and a finality-dependent arm may fire.
   */
  protected static boolean isObservationFinal(PropagationCallGraphBuilder builder) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null) return true;
    // A re-entered len fold in progress is a cycle the engine cannot see: the fold runs on the Java
    // stack, not as a query, so no on-stack read sets the cycle flag for it. An observed ⊥ is then
    // interim as under any cycle, in both phases (see RANK_FOLDS_REENTERED). During the fixpoint
    // the deferring query is registered for the settled recomputation like any other: a deferral
    // that left no such request would stay ⊥ in the settled state whenever none of its reads grew,
    // by query order. At the settlement pass a recomputation that still re-enters answers ⊥, which
    // never replaces a non-⊥ settled value, and is noted for the pass's diagnostic.
    if (!RANK_FOLDS_REENTERED.get().isEmpty()) {
      noteGuardDecision();
      if (engine.isSettling()) engine.noteReentryDeferralAtSettlement();
      else if (engine.isEvaluating()) engine.requestSettledRecomputation();
      return false;
    }
    if (!engine.isEvaluating() || engine.isSettling()) return true;
    if (!engine.mayObserveInterim()) return true;
    engine.requestSettledRecomputation();
    return false;
  }

  /**
   * Applies the explicit {@code model.build(input_shape=...)} contract seed when the given value is
   * the first input parameter of a Keras {@code call} body (wala/ML#717).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number being resolved.
   * @return The declared contract shapes, or {@code null} when the value isn't a {@code call} input
   *     or no contract resolves.
   */
  private Set<List<Dimension<?>>> contractSeedForCallInput(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    if (node.getDU() == null || node.getIR() == null) return null;
    if (node.getDU().getDef(valueNumber) != null) return null; // Not a parameter.
    if (node.getMethod().isStatic() || node.getIR().getNumberOfParameters() < 3) return null;
    if (node.getIR().getParameter(2) != valueNumber) return null; // Not the first input.

    // The recognizer scans the whole call graph and the result depends only on the call body's
    // class, so it is memoized per class. The contract's literal resolution can re-enter the seed
    // through the shape machinery, and the memo floors that re-entry to "no contract" (sound)
    // instead of recursing.
    ReentrantMemo<Set<List<Dimension<?>>>> cache =
        BUILD_CONTRACT_CACHE.computeIfAbsent(
            builder, b -> new ReentrantMemo<>(Collections.synchronizedMap(new HashMap<>())));
    // A bound resolution (wala/ML#1071) can differ, so it is memoized apart.
    Object key = this.boundKey(node.getMethod().getDeclaringClass());
    return cache
        .get(
            key,
            () -> {
              Set<List<Dimension<?>>> computed = this.explicitBuildContractShapes(builder, node);
              LOGGER.fine(
                  () ->
                      "Contract seed consulted for vn "
                          + valueNumber
                          + " of "
                          + describe(node)
                          + " -> "
                          + computed
                          + ".");
              return computed;
            })
        .orElse(null);
  }

  /**
   * The shapes an object has, refined by the explicit {@code model.build(input_shape=...)}
   * contracts of the Keras {@code call}s whose input it is ({@link #contractOfCallInput}, {@link
   * #refineByContract}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param asin The object.
   * @param shapes Its shapes.
   * @return The shapes, refined where a contract matches.
   */
  protected Set<List<Dimension<?>>> refineByCallInputContract(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode asin,
      Set<List<Dimension<?>>> shapes) {
    if (shapes.isEmpty()) return shapes;
    Set<List<Dimension<?>>> contract = this.contractOfCallInput(builder, asin);
    if (contract == null) return shapes;
    LOGGER.fine(
        () ->
            "Refining " + describe(asin) + "'s " + shapes + " by the contracts " + contract + ".");
    return refineByContract(shapes, contract);
  }

  /**
   * The explicit {@code model.build(input_shape=...)} contracts (wala/ML#717) of the Keras {@code
   * call}s whose input an object is: the copy {@code Layer.__call__} makes of the whole input
   * structure, keyed by the call that applies the layer (wala/ML#1428). The copy passes as it is
   * into any layer that {@code call} applies in turn, so the contract follows the input there too
   * (wala/ML#1358).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param asin The object.
   * @return The contracts' shapes, or {@code null} when the object is no such copy or no contract
   *     resolves.
   */
  private Set<List<Dimension<?>>> contractOfCallInput(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin) {
    if (!(asin instanceof CallInputKey copy) || copy.isLeaf() || !copy.getPath().isEmpty())
      return null;
    CGNode applier = copy.getNode();
    CallGraph callGraph = builder.getCallGraph();
    Set<List<Dimension<?>>> ret = null;
    for (Iterator<CallSiteReference> sites = applier.iterateCallSites(); sites.hasNext(); ) {
      CallSiteReference site = sites.next();
      if (site.getProgramCounter() != copy.getSite().getProgramCounter()) continue;
      for (CGNode body : callGraph.getPossibleTargets(applier, site)) {
        if (body.getIR() == null || body.getIR().getNumberOfParameters() < 3) continue;
        Set<List<Dimension<?>>> contract =
            this.contractSeedForCallInput(builder, body, body.getIR().getParameter(2));
        if (contract == null || contract.isEmpty()) continue;
        if (ret == null) ret = HashSetFactory.make();
        ret.addAll(contract);
      }
    }
    return ret;
  }

  /**
   * A call input's shapes with an explicit {@code model.build(input_shape=...)} contract's sizes in
   * place of the sizes the analysis could not compute (wala/ML#1358). The contract ties a built
   * layer's call inputs to the built shape (wala/ML#717), so a member of the contract's rank whose
   * every axis is {@link UnresolvedDim} or the contract's own size, such as the {@code [Unresolved,
   * Unresolved]} rows of a list a loop grows with {@code append}, has the contract's sizes, axis by
   * axis. A {@link DynamicDim} axis is TensorFlow's static {@code None}, which the contract does
   * not fix, a declared {@code None} leaves an unresolved axis as it is, and a member that differs
   * from the contract elsewhere stays as it is.
   *
   * @param members The input's shapes.
   * @param contract The declared contract shapes, or {@code null} when there is none.
   * @return The shapes, refined where a contract shape matches.
   */
  private static Set<List<Dimension<?>>> refineByContract(
      Set<List<Dimension<?>>> members, Set<List<Dimension<?>>> contract) {
    if (contract == null || contract.isEmpty()) return members;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> member : members) {
      boolean refined = false;
      for (List<Dimension<?>> declared : contract) {
        if (declared.size() != member.size()) continue;
        boolean matches = true;
        for (int i = 0; i < member.size() && matches; i++)
          matches = member.get(i) instanceof UnresolvedDim || member.get(i).equals(declared.get(i));
        if (!matches) continue;
        // Axis by axis: a declared `None` is no evidence that the input's own axis is TensorFlow's
        // static `None`, so only a declared size replaces an unresolved one.
        List<Dimension<?>> merged = new ArrayList<>(member.size());
        for (int i = 0; i < member.size(); i++)
          merged.add(
              member.get(i) instanceof UnresolvedDim && declared.get(i) instanceof NumericDim
                  ? declared.get(i)
                  : member.get(i));
        ret.add(merged);
        refined = true;
      }
      if (!refined) ret.add(member);
    }
    return ret;
  }

  /**
   * Resolves the input contract an explicitly invoked {@code model.build(input_shape=(...))}
   * declares for the given Keras {@code call} body (wala/ML#717). The Keras contract ties a built
   * layer's call inputs to the built shape, so when the runtime arguments do not resolve, the
   * declared literal is a sound seed for the {@code call} input's shape. Only non-trampoline
   * (user-written) {@code build} invocations count; the lazy-build trampoline passes no shape.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param callNode The code body of the Keras {@code call} whose input is being resolved.
   * @return The union of the declared shapes across explicit {@code build} callers, or {@code null}
   *     when there is none or none resolves.
   */
  private Set<List<Dimension<?>>> explicitBuildContractShapes(
      PropagationCallGraphBuilder builder, CGNode callNode) {
    String className = callNode.getMethod().getDeclaringClass().getReference().getName().toString();
    String callSuffix = "/" + CALLABLE_METHOD_NAME_FOR_KERAS_MODELS;
    if (!className.endsWith(callSuffix)) return null;
    String pythonClassName = className.substring(0, className.length() - callSuffix.length());

    // The receiving class commonly defines no `build` of its own (the explicit call hits Keras's
    // base implementation, which the analysis does not model), so the contract is recognized
    // syntactically: an invoke whose callable is a `build` attribute read off an instance of the
    // class, mirroring the `set_shape` recognizer.
    Set<List<Dimension<?>>> combined = null;
    for (CGNode caller : builder.getCallGraph()) {
      if (caller.getIR() == null || caller.getDU() == null) continue;
      if (!(caller.getMethod() instanceof AstMethod)) continue;
      SymbolTable st = caller.getIR().getSymbolTable();
      for (Iterator<SSAInstruction> it = caller.getIR().iterateAllInstructions(); it.hasNext(); ) {
        SSAInstruction inst = it.next();
        if (!(inst instanceof PythonInvokeInstruction)) continue;
        PythonInvokeInstruction call = (PythonInvokeInstruction) inst;
        if (call.getNumberOfUses() < 1) continue;
        SSAInstruction targetDef = caller.getDU().getDef(call.getUse(0));
        if (!(targetDef instanceof PythonPropertyRead)) continue;
        PythonPropertyRead prop = (PythonPropertyRead) targetDef;
        int memberVn = prop.getMemberRef();
        if (!st.isStringConstant(memberVn)
            || !KERAS_BUILD_METHOD_NAME.equals(st.getStringValue(memberVn))) continue;

        // The receiver must be an instance of the `call` body's class.
        PointerKey receiverKey =
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getPointerKeyForLocal(caller, prop.getObjectRef());
        boolean receiverMatches = false;
        for (InstanceKey ik :
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(receiverKey))) {
          AllocationSiteInNode asin = getAllocationSiteInNode(ik);
          if (asin != null
              && asin.getNode()
                  .getMethod()
                  .getDeclaringClass()
                  .getReference()
                  .getName()
                  .toString()
                  .equals(pythonClassName)) {
            receiverMatches = true;
            break;
          }
        }
        if (!receiverMatches) continue;

        int argVn = call.getUse("input_shape");
        if (argVn <= 0 && call.getNumberOfUses() >= 2) argVn = call.getUse(1);
        if (argVn <= 0) continue;
        Set<List<Dimension<?>>> declared =
            this.shapesOfShapeVectorOrLiteralList(builder, caller, argVn, HashSetFactory.make());
        int finalArgVn = argVn;
        LOGGER.fine(
            () ->
                "Explicit build contract for "
                    + pythonClassName
                    + " found in "
                    + describe(caller)
                    + " at "
                    + call
                    + " with input_shape vn "
                    + finalArgVn
                    + " -> "
                    + declared
                    + ".");
        if (declared == null || declared.isEmpty()) continue;
        if (combined == null) combined = HashSetFactory.make();
        combined.addAll(declared);
      }
    }
    return combined;
  }

  /**
   * Peels an {@code int(...)} builtin wrapper: for an invoke of the {@code int} builtin with a
   * single positional argument, returns the argument's value number; otherwise returns {@code vn}
   * unchanged (wala/ML#714).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the target.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to peel.
   * @return The wrapped argument's value number, or {@code vn} when it isn't an {@code int(x)}
   *     call.
   */
  private static int peelIntBuiltin(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0 || node.getDU() == null) return vn;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof PythonInvokeInstruction)) return vn;
    PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
    if (invoke.getNumberOfUses() != 2) return vn; // Exactly `int(x)`: the callable plus one arg.
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return vn;
    for (CGNode target : targets)
      if (!target
          .getMethod()
          .getDeclaringClass()
          .getReference()
          .getName()
          .toString()
          .equals("Lwala/builtin/int")) return vn;
    return invoke.getUse(1);
  }

  /**
   * Resolves a bare instance-attribute read off the enclosing method's {@code self} (e.g. {@code
   * self.hidden_size}) to a dimension by chasing the attribute's write sites in the receiver
   * class's method bodies and resolving each stored value in its defining node. Covers {@code
   * build}-computed sizes such as {@code self.hidden_size = input_shape[2]}, whose stored value has
   * an empty points-to set, so the constant-propagation path cannot see it (wala/ML#712).
   *
   * <p>The chase is depth-one by construction: a stored value that is itself another bare attribute
   * read does not resolve.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number of the candidate attribute read.
   * @return The stored value's dimension, or {@code null} when the value isn't a {@code self}
   *     attribute read, no write site resolves, or distinct write sites resolve to different
   *     dimensions.
   */
  private Dimension<?> resolveStoredAttributeDim(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0 || node.getDU() == null || node.getIR() == null) return null;
    SSAInstruction def = node.getDU().getDef(vn);
    // A user attribute read is always a PythonPropertyRead: the front end emits
    // SSAGetInstruction only for the inherited-member propagation of a class declaration, whose
    // temporaries never surface as chased stored values (wala/ML#725).
    if (!(def instanceof PythonPropertyRead)) return null;

    PythonPropertyRead read = (PythonPropertyRead) def;
    SymbolTable st = node.getIR().getSymbolTable();
    int memberVn = read.getMemberRef();
    if (!st.isStringConstant(memberVn)) return null;
    String attributeName = st.getStringValue(memberVn);
    int objectVn = read.getObjectRef();

    // Chase reads off the enclosing method's `self` through the receiver class's method bodies;
    // for any other local object, chase the write sites in the same code body (e.g. a
    // module-level `param.batch_size = 8` feeding `model.build(input_shape=(3, param.batch_size,
    // param.maxlen))`, wala/ML#717). The object's allocation site is commonly shared across
    // scripts (a helper-allocated parameter holder under one calling context), so the abstract
    // field unions every script's write and the constant-propagation path sees only the
    // ambiguous merge; the same-body write is the one that holds at the read.
    if (node.getMethod().getNumberOfParameters() < 2 || objectVn != node.getIR().getParameter(1))
      return this.resolveLocalObjectAttributeDim(builder, node, objectVn, attributeName);

    PointerKey selfPk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, objectVn);
    Dimension<?> found = null;
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(selfPk))) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) return null;
      // A user Python object allocates as `Lobject` inside its class's synthetic constructor, so
      // the class identity lives in the allocating node's declaring class.
      IClass pythonClass = asin.getNode().getMethod().getDeclaringClass();
      ReentrantMemo<Dimension<?>> cache =
          STORED_ATTRIBUTE_CACHE.computeIfAbsent(
              builder, b -> new ReentrantMemo<>(Collections.synchronizedMap(new HashMap<>())));
      // A bound chase (wala/ML#1071) can resolve differently, so it is memoized apart.
      Object key = this.boundKey(Pair.make(pythonClass, attributeName));
      // The chase can re-enter itself on the same key through the shape machinery (a
      // self-referential attribute), and the memo floors that re-entry to "unresolved" (sound)
      // instead of recursing.
      Dimension<?> stored =
          cache
              .get(
                  key,
                  () -> {
                    Dimension<?> chased =
                        this.resolveStoredAttributeDimInClass(builder, pythonClass, attributeName);
                    LOGGER.fine(
                        () ->
                            "resolveStoredAttributeDim: "
                                + pythonClass
                                + "."
                                + attributeName
                                + " resolved to "
                                + chased);
                    return chased;
                  })
              .orElse(null);
      if (stored == null) return null;
      if (found != null && !found.equals(stored)) return null; // Conflicting receivers.
      found = stored;
    }
    return found;
  }

  /**
   * Chases the write sites of {@code attributeName} on {@code self} across the given Python class's
   * method-body nodes and resolves each stored value in its defining node.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param pythonClass The Python class whose method bodies are scanned.
   * @param attributeName The attribute whose writes are chased.
   * @return The stored value's dimension, or {@code null} when no write resolves or distinct writes
   *     resolve to different dimensions.
   */
  private Dimension<?> resolveStoredAttributeDimInClass(
      PropagationCallGraphBuilder builder, IClass pythonClass, String attributeName) {
    String classPrefix = pythonClass.getReference().getName().toString() + "/";
    Dimension<?> found = null;
    for (CGNode candidate : builder.getCallGraph()) {
      if (candidate.getIR() == null || candidate.getDU() == null) continue;
      IMethod method = candidate.getMethod();
      if (!(method instanceof AstMethod)) continue; // Only real method bodies hold user writes.
      String declaringClassName = method.getDeclaringClass().getReference().getName().toString();
      if (!declaringClassName.startsWith(classPrefix)) continue;
      if (method.getNumberOfParameters() < 2) continue;
      int selfVn = candidate.getIR().getParameter(1);
      SymbolTable st = candidate.getIR().getSymbolTable();

      for (SSAInstruction inst : candidate.getIR().getInstructions()) {
        int storedVn = -1;
        // A `self` attribute write is always a PythonPropertyWrite: the front end emits
        // SSAPutInstruction only for module, function-binding, and class-declaration member
        // writes, whose receiver is the script or class object and can never be `self` (a method
        // body declaring a nested config class carries such puts, and they must be skipped, which
        // `tf2_test_build_stored_attr.py`'s nested-class cases pin). See wala/ML#725.
        if (inst instanceof PythonPropertyWrite) {
          PythonPropertyWrite write = (PythonPropertyWrite) inst;
          int memberVn = write.getMemberRef();
          if (write.getObjectRef() == selfVn
              && st.isStringConstant(memberVn)
              && attributeName.equals(st.getStringValue(memberVn))) storedVn = write.getValue();
        }
        if (storedVn <= 0) continue;

        Dimension<?> stored = this.resolveStoredValueDim(builder, candidate, st, storedVn);
        if (stored == null) return null; // An unresolvable write makes the attribute unresolvable.
        if (found != null && !found.equals(stored)) return null; // Conflicting writes.
        found = stored;
      }
    }
    return found;
  }

  /**
   * Chases the write sites of {@code attributeName} on the given local object within the same code
   * body and resolves each stored value (wala/ML#717). Covers NLPGNN's entry idiom, where a
   * module-level {@code param.batch_size = 8} feeds {@code model.build(input_shape=(3,
   * param.batch_size, param.maxlen))} but {@code param}'s helper-allocated holder is one abstract
   * object shared by every entry script, so the field's points-to set is the ambiguous union of all
   * scripts' writes. The chase is same-body and same-value-number by construction: it recovers the
   * per-script value that holds at the read, and writes through other references to the object are
   * not seen.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose code body holds the read and the chased writes.
   * @param objectVn The value number of the object whose attribute writes are chased.
   * @param attributeName The attribute whose writes are chased.
   * @return The stored value's dimension, or {@code null} when no write resolves or distinct writes
   *     resolve to different dimensions.
   */
  private Dimension<?> resolveLocalObjectAttributeDim(
      PropagationCallGraphBuilder builder, CGNode node, int objectVn, String attributeName) {
    SymbolTable st = node.getIR().getSymbolTable();
    Dimension<?> found = null;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(objectVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      int storedVn = -1;
      // A user attribute write is always a PythonPropertyWrite: the front end emits
      // SSAPutInstruction only for module, function-binding, and class-declaration member writes,
      // whose receiver is the script or class object rather than a chased local (wala/ML#725).
      if (use instanceof PythonPropertyWrite) {
        PythonPropertyWrite write = (PythonPropertyWrite) use;
        int memberVn = write.getMemberRef();
        if (write.getObjectRef() == objectVn
            && st.isStringConstant(memberVn)
            && attributeName.equals(st.getStringValue(memberVn))) storedVn = write.getValue();
      }
      if (storedVn <= 0) continue;

      Dimension<?> stored = this.resolveStoredValueDim(builder, node, st, storedVn);
      if (stored == null) return null; // An unresolvable write makes the attribute unresolvable.
      if (found != null && !found.equals(stored)) return null; // Conflicting writes.
      found = stored;
    }
    return found;
  }

  /**
   * Ceiling on the flow-sensitive constant resolution's recursion depth (wala/ML#769). The chase
   * crosses a handful of hops in practice (a same-body store, a receiver-matched constructor write,
   * and the constructor chain's argument forwarding); the cap bounds pathological chains.
   */
  static final int FLOW_SENSITIVE_CONSTANT_DEPTH_CAP = 8;

  /**
   * Resolves a value to the integer constant that holds at its read, preferring flow-refined stores
   * over the flow-insensitive points-to union (wala/ML#769). A library factory commonly writes a
   * default into a holder field that the caller immediately overwrites (NLPGNN's {@code
   * load_bert_param} defaults against the drivers' {@code param.maxlen} overrides), so the field's
   * points-to set unions the dead default with the live override, and every shape composed from the
   * union pairs values that co-occur at runtime nowhere. The resolution extends the wala/ML#717
   * contract chase's assumption &mdash; the same-body write is the one that holds at the read
   * &mdash; across the receiver and constructor hops:
   *
   * <ul>
   *   <li>a symbol-table constant resolves directly;
   *   <li>a non-{@code self} attribute read chases the same-body writes ({@link
   *       #resolveLocalObjectAttributeDim}'s criterion), recursing on the stored value;
   *   <li>a {@code self} attribute read chases the writes across the receiver class's method
   *       bodies, restricted to bodies whose {@code self} may alias the read's receiver instance
   *       (so sibling instances' constructors do not conflict), recursing on each stored value;
   *   <li>a parameter resolves through every caller invoke's argument, all of which must agree;
   *   <li>otherwise a singleton constant in the points-to set resolves, and anything else declines.
   * </ul>
   *
   * <p>Every multi-candidate step declines on disagreement rather than unioning, so the refinement
   * never invents a value: a {@code null} result leaves the caller on today's points-to-union
   * behavior.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @param visited The {@code (node, vn)} pairs already on this chase, breaking cycles.
   * @param depth The remaining recursion budget.
   * @return The flow-refined integer constant, or {@code null} when the chase declines.
   */
  static Integer resolveIntFlowSensitively(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited,
      int depth) {
    return resolveIntFlowSensitively(builder, node, vn, visited, depth, false);
  }

  /**
   * {@link #resolveIntFlowSensitively(PropagationCallGraphBuilder, CGNode, int, Set, int)}, which
   * either requires an exact integer or, under {@code int(x)}, truncates a float toward zero as
   * {@code int} does. The front end folds a float-valued operation over literals to its float (<a
   * href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>), so {@code int(n)} may reach a
   * float through a parameter, an attribute or a lexical read. The truncation carries through those
   * hops, which pass a value on unchanged, and not into an arithmetic operand, whose float the
   * operation reads exactly.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @param visited The {@code (node, vn)} pairs already on this chase, breaking cycles.
   * @param depth The remaining recursion budget.
   * @param truncate Whether a float truncates toward zero rather than declining.
   * @return The flow-refined integer constant, or {@code null} when the chase declines.
   */
  private static Integer resolveIntFlowSensitively(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited,
      int depth,
      boolean truncate) {
    if (vn <= 0 || depth <= 0 || node.getIR() == null || node.getDU() == null) return null;
    if (!visited.add(Pair.make(node, vn))) return null;
    SymbolTable st = node.getIR().getSymbolTable();
    if (st.isNumberConstant(vn))
      return intProjectionOrNull((Number) st.getConstantValue(vn), truncate);

    SSAInstruction def = node.getDU().getDef(vn);

    if (def instanceof SSABinaryOpInstruction) {
      Integer folded = foldIntBinaryOp(builder, node, (SSABinaryOpInstruction) def, visited, depth);
      if (folded != null) return folded;
      // Fall through: an unfoldable arithmetic result may still be a points-to constant.
    }

    if (def instanceof PythonInvokeInstruction) {
      // `int(x)` over an integral argument is the identity, over a float it truncates, and it is
      // the ordinary way a Python program turns a `/` quotient back into an index. Chasing through
      // it is what lets a bound like `int(total / parts)` resolve (wala/ML#841).
      Integer viaCoercion =
          resolveIntThroughIntBuiltin(builder, node, (PythonInvokeInstruction) def, visited, depth);
      if (viaCoercion != null) return viaCoercion;
    }

    if (def instanceof PythonPropertyRead) {
      PythonPropertyRead read = (PythonPropertyRead) def;
      int memberVn = read.getMemberRef();
      if (!st.isStringConstant(memberVn)) return null;
      String attributeName = st.getStringValue(memberVn);
      int objectVn = read.getObjectRef();

      if (node.getMethod().getNumberOfParameters() >= 2 && objectVn == node.getIR().getParameter(1))
        return resolveSelfAttributeIntFlowSensitively(
            builder, node, objectVn, attributeName, visited, depth, truncate);

      Integer viaObject =
          resolveObjectAttributeIntFlowSensitively(
              builder, node, objectVn, attributeName, visited, depth, truncate);
      if (viaObject != null) return viaObject;

      Integer viaArgparse =
          resolveArgparseDefaultInt(
              builder, node, objectVn, attributeName, visited, depth, truncate);
      if (viaArgparse != null) return viaArgparse;
      // No chased write resolved: fall through to the points-to fallback below.
    }

    // A comprehension body reads its enclosing frame's locals lexically; continue in the definer
    // frame(s), all of which must agree, mirroring the SSA-chain walkers' lexical arm
    // (wala/ML#851).
    if (def instanceof AstLexicalRead) {
      Integer agreed = null;
      boolean any = false;
      for (Pair<CGNode, Integer> definer : lexicalDefiners(builder, node, vn)) {
        // The walk pairs the variable's recovered write(s) with its merged exit phi, whose
        // substrate null default hides the write; the phi does not participate, and the writes
        // it merges are definers of their own.
        if (definer.snd > 0
            && definer.fst.getDU() != null
            && definer.fst.getDU().getDef(definer.snd) instanceof SSAPhiInstruction) continue;
        Integer viaDefiner =
            resolveIntFlowSensitively(
                builder, definer.fst, definer.snd, visited, depth - 1, truncate);
        if (viaDefiner == null) return null;
        if (agreed != null && !agreed.equals(viaDefiner)) return null; // Disagreeing definers.
        agreed = viaDefiner;
        any = true;
      }
      if (any) return agreed;
    }

    if (def == null) {
      // A parameter: resolve through every caller invoke's argument; all must agree.
      int paramPos = parameterPosition(node, vn);
      if (paramPos >= 0) {
        Integer agreed = null;
        boolean any = false;
        for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
            getCallerInvokes(builder, node)) {
          SSAAbstractInvokeInstruction call = callerInvoke.snd;
          int argVn = -1;
          if (call instanceof PythonInvokeInstruction) {
            if (paramPos + 1 < call.getNumberOfUses()) argVn = call.getUse(paramPos + 1);
          } else if (paramPos < call.getNumberOfUses()) argVn = call.getUse(paramPos);
          if (argVn <= 0) return null;
          // A method-dispatch trampoline on either end of the hop forwards the value without
          // user-code work, so it does not consume budget: charging trampoline hops starved
          // deep-but-shallow chains (a comprehension element's window length crossing two method
          // calls, wala/ML#851). The visited set still breaks cycles.
          boolean forwardingHop = isTrampolineNode(node) || isTrampolineNode(callerInvoke.fst);
          Integer viaCaller =
              resolveIntFlowSensitively(
                  builder,
                  callerInvoke.fst,
                  argVn,
                  visited,
                  forwardingHop ? depth : depth - 1,
                  truncate);
          if (viaCaller == null) return null;
          if (agreed != null && !agreed.equals(viaCaller)) return null; // Disagreeing callers.
          agreed = viaCaller;
          any = true;
        }
        if (any) return agreed;
      }
      return null;
    }

    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (pk == null || builder.getPropagationSystem().isImplicit(pk)) return null;
    InstanceKey only =
        onlyKeyWithoutClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    if (only == null) return null;
    if (!(only instanceof ConstantKey) || !(((ConstantKey<?>) only).getValue() instanceof Number))
      return null;
    return intProjectionOrNull((Number) ((ConstantKey<?>) only).getValue(), truncate);
  }

  /**
   * The arithmetic arm of {@link #resolveIntFlowSensitively}: folds a binary operation whose
   * operands both resolve to integer constants (wala/ML#841). A configuration size is routinely
   * written as an expression over other configuration constants ({@code batch = per_device *
   * devices}), and leaving the product unresolved makes every bound derived from it unresolved too.
   *
   * <p>Division folds only when it divides exactly. Python's {@code /} is true division and yields
   * a float, so an inexact quotient is not the integer this returns; declining there keeps the
   * chase from inventing a truncation the program may not perform. Remainder and the bitwise
   * operators are not folded, having no bearing on the sizes this resolver serves.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the operation.
   * @param op The binary operation to fold.
   * @param visited The {@code (node, vn)} pairs already on this chase, breaking cycles.
   * @param depth The remaining recursion budget.
   * @return The folded constant, or {@code null} when either operand declines, the operator is not
   *     folded, or the result does not fit an {@code int}.
   */
  private static Integer foldIntBinaryOp(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSABinaryOpInstruction op,
      Set<Pair<CGNode, Integer>> visited,
      int depth) {
    if (depth <= 1) return null;
    Integer lhs = resolveIntFlowSensitively(builder, node, op.getUse(0), visited, depth - 1);
    if (lhs == null) return null;
    Integer rhs = resolveIntFlowSensitively(builder, node, op.getUse(1), visited, depth - 1);
    if (rhs == null) return null;

    long result;
    if (op.getOperator() == IBinaryOpInstruction.Operator.ADD) result = (long) lhs + rhs;
    else if (op.getOperator() == IBinaryOpInstruction.Operator.SUB) result = (long) lhs - rhs;
    else if (op.getOperator() == IBinaryOpInstruction.Operator.MUL) result = (long) lhs * rhs;
    else if (op.getOperator() == IBinaryOpInstruction.Operator.DIV) {
      if (rhs == 0 || lhs % rhs != 0) return null; // Inexact or undefined: decline.
      result = lhs / rhs;
    } else return null;

    return result == (int) result ? (int) result : null;
  }

  /**
   * The {@code int(x)} arm of {@link #resolveIntFlowSensitively}: resolves through Python's integer
   * coercion when its argument already resolves to an integer (wala/ML#841). Recognised by the
   * callee's points-to set holding the {@code int} builtin, so a user function named {@code int} is
   * not mistaken for it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the call.
   * @param call The invoke to inspect.
   * @param visited The {@code (node, vn)} pairs already on this chase, breaking cycles.
   * @param depth The remaining recursion budget.
   * @return The argument's resolved constant, or {@code null} when the callee is not {@code int},
   *     the call is not unary, or the argument declines.
   */
  private static Integer resolveIntThroughIntBuiltin(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonInvokeInstruction call,
      Set<Pair<CGNode, Integer>> visited,
      int depth) {
    if (depth <= 1 || call.getNumberOfUses() != 2) return null; // callee plus exactly one argument.
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    if (targets == null || targets.size() != 1) return null; // Ambiguous callee: decline.
    String callee =
        targets
            .iterator()
            .next()
            .getMethod()
            .getDeclaringClass()
            .getReference()
            .getName()
            .toString();
    if (!INT_BUILTIN_TYPE_NAME.equals(callee)) return null;
    // `int` truncates a float argument, such as the folded 1365.33... of `int(4096 / 3)`, toward
    // zero (wala/ML#1143).
    return resolveIntFlowSensitively(builder, node, call.getUse(1), visited, depth - 1, true);
  }

  /** The Python {@code int} builtin's declared type, as the front end names it. */
  private static final String INT_BUILTIN_TYPE_NAME = "Lwala/builtin/int";

  /**
   * The {@code self}-attribute arm of {@link #resolveIntFlowSensitively}: chases the attribute's
   * writes across the receiver class's method-body nodes, keeping only bodies whose {@code self}
   * may alias the read's receiver instance, so a per-context constructor's write resolves for its
   * own receiver without conflicting with sibling instances' values.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the read.
   * @param objectVn The read's {@code self} value number.
   * @param attributeName The attribute being read.
   * @param visited The {@code (node, vn)} pairs already on this chase.
   * @param depth The remaining recursion budget.
   * @param truncate Whether a float truncates toward zero, under {@code int(x)}.
   * @return The flow-refined constant, or {@code null} when the chase declines.
   */
  private static Integer resolveSelfAttributeIntFlowSensitively(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int objectVn,
      String attributeName,
      Set<Pair<CGNode, Integer>> visited,
      int depth,
      boolean truncate) {
    PointerKey selfPk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, objectVn);
    Integer agreed = null;
    boolean any = false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(selfPk))) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) return null;
      String classPrefix =
          asin.getNode().getMethod().getDeclaringClass().getReference().getName().toString() + "/";
      Integer perInstance = null;
      for (CGNode candidate : methodBodiesUnder(builder, classPrefix)) {
        int selfVn = candidate.getIR().getParameter(1);
        // Receiver matching: only bodies whose `self` may alias the read's instance write it.
        boolean aliases = false;
        for (InstanceKey writerSelf :
            excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(
                        builder
                            .getPointerAnalysis()
                            .getHeapModel()
                            .getPointerKeyForLocal(candidate, selfVn))))
          if (writerSelf.equals(ik)) {
            aliases = true;
            break;
          }
        if (!aliases) continue;
        SymbolTable candidateSt = candidate.getIR().getSymbolTable();
        for (SSAInstruction inst : candidate.getIR().getInstructions()) {
          if (!(inst instanceof PythonPropertyWrite)) continue;
          PythonPropertyWrite write = (PythonPropertyWrite) inst;
          int memberVn = write.getMemberRef();
          if (write.getObjectRef() != selfVn
              || !candidateSt.isStringConstant(memberVn)
              || !attributeName.equals(candidateSt.getStringValue(memberVn))) continue;
          Integer stored =
              resolveIntFlowSensitively(
                  builder, candidate, write.getValue(), visited, depth - 1, truncate);
          if (stored == null) return null; // An unresolvable write declines the attribute.
          if (perInstance != null && !perInstance.equals(stored)) return null; // Conflict.
          perInstance = stored;
        }
      }
      if (perInstance == null) return null;
      if (agreed != null && !agreed.equals(perInstance)) return null; // Conflicting receivers.
      agreed = perInstance;
      any = true;
    }
    return any ? agreed : null;
  }

  /**
   * Per builder, the method-body nodes of the final call graph whose declaring class's name starts
   * with a class prefix and that take a receiver, by prefix; see {@link
   * #resolveSelfAttributeIntFlowSensitively}. Each query of an attribute's writes walked every node
   * of the call graph, building the IR and def-use information of each before checking its class,
   * so a whole program with many synthesized nodes spent its time rebuilding bodies no query could
   * use.
   */
  private static final Map<PropagationCallGraphBuilder, Map<String, List<CGNode>>>
      METHOD_BODIES_BY_CLASS_PREFIX = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The method-body nodes whose declaring class's name starts with the given prefix and that take a
   * receiver, computed once per builder and prefix.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph to read.
   * @param classPrefix The class-name prefix, ending in {@code /}.
   * @return The nodes, in call-graph order.
   */
  private static List<CGNode> methodBodiesUnder(
      PropagationCallGraphBuilder builder, String classPrefix) {
    Map<String, List<CGNode>> byPrefix =
        METHOD_BODIES_BY_CLASS_PREFIX.computeIfAbsent(builder, b -> new HashMap<>());
    synchronized (byPrefix) {
      return byPrefix.computeIfAbsent(
          classPrefix,
          prefix -> {
            List<CGNode> ret = new ArrayList<>();
            for (CGNode candidate : builder.getCallGraph()) {
              IMethod method = candidate.getMethod();
              if (!(method instanceof AstMethod) || method.getNumberOfParameters() < 2) continue;
              if (!method
                  .getDeclaringClass()
                  .getReference()
                  .getName()
                  .toString()
                  .startsWith(prefix)) continue;
              if (candidate.getIR() == null || candidate.getDU() == null) continue;
              ret.add(candidate);
            }
            return ret;
          });
    }
  }

  /**
   * The non-{@code self} arm of {@link #resolveIntFlowSensitively}: chases the attribute's writes
   * on the given local object within the same code body ({@link #resolveLocalObjectAttributeDim}'s
   * criterion), and when the body holds no write and the object is itself a parameter, hops to each
   * caller's argument and retries there (the constructor idiom {@code self.batch_size =
   * param.batch_size}, whose override write lives in the constructing driver's body), all callers
   * agreeing.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the read.
   * @param objectVn The read's object value number.
   * @param attributeName The attribute being read.
   * @param visited The {@code (node, vn)} pairs already on this chase.
   * @param depth The remaining recursion budget.
   * @param truncate Whether a float truncates toward zero, under {@code int(x)}.
   * @return The flow-refined constant, or {@code null} when no chased write resolves or distinct
   *     writes disagree.
   */
  private static Integer resolveObjectAttributeIntFlowSensitively(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int objectVn,
      String attributeName,
      Set<Pair<CGNode, Integer>> visited,
      int depth,
      boolean truncate) {
    if (depth <= 0 || node.getIR() == null || node.getDU() == null) return null;
    Integer sameBody =
        resolveSameBodyStoreInt(builder, node, objectVn, attributeName, visited, depth, truncate);
    if (sameBody != null) return sameBody;

    // The object is a parameter: the write may live in the frame the object came from.
    int paramPos =
        node.getDU().getDef(objectVn) == null
            ? parameterPosition(node, objectVn)
            : Integer.MIN_VALUE;
    if (paramPos < 0) return null;
    if (!visited.add(Pair.make(node, -objectVn))) return null; // Object-hop cycle break.
    Integer agreed = null;
    boolean any = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, node)) {
      SSAAbstractInvokeInstruction call = callerInvoke.snd;
      int argVn = -1;
      if (call instanceof PythonInvokeInstruction) {
        if (paramPos + 1 < call.getNumberOfUses()) argVn = call.getUse(paramPos + 1);
      } else if (paramPos < call.getNumberOfUses()) argVn = call.getUse(paramPos);
      if (argVn <= 0) return null;
      Integer viaCaller =
          resolveObjectAttributeIntFlowSensitively(
              builder, callerInvoke.fst, argVn, attributeName, visited, depth - 1, truncate);
      if (viaCaller == null) return null;
      if (agreed != null && !agreed.equals(viaCaller)) return null; // Disagreeing callers.
      agreed = viaCaller;
      any = true;
    }
    return any ? agreed : null;
  }

  /**
   * The {@code argparse} arm of {@link #resolveIntFlowSensitively} (wala/ML#852): resolves an
   * attribute read off a {@code parser.parse_args()} result to the literal {@code default=} of the
   * matching {@code add_argument} call on the same parser. A command-line size with a literal
   * default is a constant in the program's own text, one attribute-name match away from the read,
   * the same class as the stored-attribute chases; {@code argparse} itself is unmodeled, so the
   * namespace object is opaque to every points-to walk.
   *
   * <p>The match is purely structural and stays in the reading node's body: the namespace's
   * definition must be an invoke through a {@code parse_args} member read, and every {@code
   * add_argument} invoke through the same parser value whose destination is the attribute name
   * contributes its {@code default=} keyword. The destination is a constant {@code dest=} when one
   * is given (argparse's authoritative override), else the derivation from the option strings
   * (argparse's own rule: the first long option, else the first option, leading dashes stripped and
   * remaining dashes to underscores). All matches must agree, which also covers two arguments
   * writing one destination through different routes (a {@code dest=} retarget beside a derived
   * twin): their runtime value is decided by registration order, and disagreeing defaults decline
   * rather than pick. A matching argument with an absent {@code default}, a non-integer default
   * ({@code None}, a boolean, a string), or a non-constant {@code dest=} declines the whole chase
   * &mdash; recovering a literal is the point, and anything past it would trade an honest unknown
   * for an invented number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains both the read and the parser calls.
   * @param objectVn The value number of the namespace object being read.
   * @param attributeName The attribute being read.
   * @param visited The {@code (node, vn)} pairs already on this chase, breaking cycles.
   * @param depth The remaining recursion budget.
   * @param truncate Whether a float truncates toward zero, under {@code int(x)}.
   * @return The literal default, or {@code null} when the chase declines.
   */
  private static Integer resolveArgparseDefaultInt(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int objectVn,
      String attributeName,
      Set<Pair<CGNode, Integer>> visited,
      int depth,
      boolean truncate) {
    if (depth <= 0 || node.getIR() == null || node.getDU() == null) return null;
    IR ir = node.getIR();
    SymbolTable st = ir.getSymbolTable();

    SSAInstruction namespaceDef = node.getDU().getDef(objectVn);
    if (!(namespaceDef instanceof PythonInvokeInstruction)) return null;
    SSAInstruction parseCalleeDef =
        node.getDU().getDef(((PythonInvokeInstruction) namespaceDef).getUse(0));
    if (!(parseCalleeDef instanceof PythonPropertyRead)) return null;
    PythonPropertyRead parseRead = (PythonPropertyRead) parseCalleeDef;
    int parseMemberVn = parseRead.getMemberRef();
    if (!st.isStringConstant(parseMemberVn)
        || !"parse_args".equals(st.getStringValue(parseMemberVn))) return null;
    int parserVn = parseRead.getObjectRef();

    Integer agreed = null;
    for (SSAInstruction inst : ir.getInstructions()) {
      if (!(inst instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction call = (PythonInvokeInstruction) inst;
      if (call.getNumberOfPositionalParameters() < 2) continue;
      SSAInstruction addCalleeDef = node.getDU().getDef(call.getUse(0));
      if (!(addCalleeDef instanceof PythonPropertyRead)) continue;
      PythonPropertyRead addRead = (PythonPropertyRead) addCalleeDef;
      if (addRead.getObjectRef() != parserVn) continue;
      int addMemberVn = addRead.getMemberRef();
      if (!st.isStringConstant(addMemberVn)
          || !"add_argument".equals(st.getStringValue(addMemberVn))) continue;

      // An explicit `dest=` is argparse's authoritative destination and replaces the derivation:
      // a constant one is matched directly, and a non-constant one could name anything, including
      // the attribute being read, so it declines the whole chase.
      String dest = null;
      if (call.getKeywords().contains("dest")) {
        int destVn = call.getUse("dest");
        if (!st.isStringConstant(destVn)) return null;
        dest = st.getStringValue(destVn);
      } else {
        // Derive the destination from the option strings; a non-literal option string declines
        // the call as a candidate rather than the chase (it cannot match anything by name).
        for (int p = 1; p < call.getNumberOfPositionalParameters(); p++) {
          int optionVn = call.getUse(p);
          if (!st.isStringConstant(optionVn)) {
            dest = null;
            break;
          }
          String option = st.getStringValue(optionVn);
          if (option.startsWith("--")) {
            dest = argparseDestination(option);
            break; // The first long option names the destination.
          }
          if (dest == null) dest = argparseDestination(option);
        }
      }
      if (dest == null || !attributeName.equals(dest)) continue;

      if (!call.getKeywords().contains("default")) return null; // Matching argument, no default.
      Integer viaDefault =
          resolveIntFlowSensitively(
              builder, node, call.getUse("default"), visited, depth - 1, truncate);
      if (viaDefault == null) return null;
      if (agreed != null && !agreed.equals(viaDefault)) return null; // Disagreeing defaults.
      agreed = viaDefault;
    }
    return agreed;
  }

  /**
   * Derives the destination attribute name argparse gives one option string: leading dashes
   * stripped, remaining dashes to underscores.
   *
   * @param optionString The option string as written ({@code "--batch_size"}).
   * @return The destination attribute name ({@code "batch_size"}).
   */
  private static String argparseDestination(String optionString) {
    int start = 0;
    while (start < optionString.length() && optionString.charAt(start) == '-') start++;
    return optionString.substring(start).replace('-', '_');
  }

  /**
   * The same-body leg of {@link #resolveObjectAttributeIntFlowSensitively}: chases the attribute's
   * writes on the given local object within one code body, recursing on each stored value.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the read and the chased writes.
   * @param objectVn The read's object value number.
   * @param attributeName The attribute being read.
   * @param visited The {@code (node, vn)} pairs already on this chase.
   * @param depth The remaining recursion budget.
   * @param truncate Whether a float truncates toward zero, under {@code int(x)}.
   * @return The flow-refined constant, or {@code null} when no same-body write resolves or distinct
   *     writes disagree.
   */
  private static Integer resolveSameBodyStoreInt(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int objectVn,
      String attributeName,
      Set<Pair<CGNode, Integer>> visited,
      int depth,
      boolean truncate) {
    SymbolTable st = node.getIR().getSymbolTable();
    Integer found = null;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(objectVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof PythonPropertyWrite)) continue;
      PythonPropertyWrite write = (PythonPropertyWrite) use;
      int memberVn = write.getMemberRef();
      if (write.getObjectRef() != objectVn
          || !st.isStringConstant(memberVn)
          || !attributeName.equals(st.getStringValue(memberVn))) continue;
      Integer stored =
          resolveIntFlowSensitively(builder, node, write.getValue(), visited, depth - 1, truncate);
      if (stored == null) return null; // An unresolvable write makes the attribute unresolvable.
      if (found != null && !found.equals(stored)) return null; // Conflicting writes.
      found = stored;
    }
    return found;
  }

  /**
   * Refines a container field whose points-to set unions multiple constants to the single constant
   * its same-body store holds (wala/ML#769): finds the store into the container's field within the
   * allocating node and resolves the stored value via {@link #resolveIntFlowSensitively}. The
   * dead-default class this serves stores exactly once per container (a shape-literal element), so
   * multiple agreeing stores resolve and disagreeing ones decline.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param asin The container's allocation site.
   * @param fieldIndex The element index being read.
   * @return The flow-refined constant, or {@code null} when the chase declines.
   */
  private static Integer refineAmbiguousFieldConstant(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin, int fieldIndex) {
    CGNode node = asin.getNode();
    if (node.getIR() == null || node.getDU() == null) return null;
    int allocVn = findDefinition(node, asin);
    if (allocVn <= 0) return null;
    SymbolTable st = node.getIR().getSymbolTable();
    Integer found = null;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(allocVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof PythonPropertyWrite)) continue;
      PythonPropertyWrite write = (PythonPropertyWrite) use;
      int memberVn = write.getMemberRef();
      if (write.getObjectRef() != allocVn || !st.isConstant(memberVn)) continue;
      Object member = st.getConstantValue(memberVn);
      if (member == null || !String.valueOf(fieldIndex).equals(String.valueOf(member))) continue;
      Integer stored =
          resolveIntFlowSensitively(
              builder,
              node,
              write.getValue(),
              HashSetFactory.make(),
              FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
      if (stored == null) return null;
      if (found != null && !found.equals(stored)) return null;
      found = stored;
    }
    return found;
  }

  /**
   * Refines an ambiguous scalar argument of this generator's call to the flow-sensitive constant
   * that holds at the call (wala/ML#769): resolves the argument's value number through {@link
   * #resolveIntFlowSensitively} at the anchoring invoke, or, for a manual anchor, through every
   * caller invoke, all of which must agree. A {@code null} result leaves the caller on the
   * points-to union.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The argument's positional index (excluding {@code self}).
   * @param paramName The argument's keyword name, or {@code null}.
   * @return The flow-refined constant, or {@code null} when the chase declines.
   */
  protected Integer refineArgumentIntFlowSensitively(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    PythonInvokeInstruction call = this.getInvokeInstruction();
    if (call != null) {
      int argVn = paramName != null ? call.getUse(paramName) : -1;
      if (argVn == -1 && paramPos >= 0) {
        int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
        int numPosParams = call.getNumberOfUses() - 1 - numKeywords;
        if (paramPos < numPosParams) argVn = call.getUse(paramPos + 1);
      }
      if (argVn <= 0) return null;
      return resolveIntFlowSensitively(
          builder, this.getNode(), argVn, HashSetFactory.make(), FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
    }
    Integer agreed = null;
    boolean any = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) return null;
      PythonInvokeInstruction callerCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = paramName != null ? callerCall.getUse(paramName) : -1;
      if (argVn == -1 && paramPos >= 0) {
        int numKeywords = callerCall.getKeywords() != null ? callerCall.getKeywords().size() : 0;
        int numPosParams = callerCall.getNumberOfUses() - 1 - numKeywords;
        if (paramPos < numPosParams) argVn = callerCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) return null;
      Integer viaCaller =
          resolveIntFlowSensitively(
              builder,
              callerInvoke.fst,
              argVn,
              HashSetFactory.make(),
              FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
      if (viaCaller == null) return null;
      if (agreed != null && !agreed.equals(viaCaller)) return null;
      agreed = viaCaller;
      any = true;
    }
    return any ? agreed : null;
  }

  /**
   * Resolves a stored attribute value to a dimension in its defining node: an arithmetic fold, an
   * {@code np.prod} over a shape vector, a shape-vector subscript, arithmetic over a subscript, or
   * a constant.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code storedVn}.
   * @param st The node's symbol table.
   * @param storedVn The stored value's value number.
   * @return The stored value's dimension, or {@code null} when it doesn't resolve.
   */
  private Dimension<?> resolveStoredValueDim(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int storedVn) {
    Dimension<?> stored = TensorType.foldArithmeticDim(builder, node, st, node.getDU(), storedVn);
    if (stored == null) stored = this.prodOfShapeVectorDim(builder, node, st, storedVn);
    if (stored == null) stored = this.resolveShapeVectorElementDim(builder, node, st, storedVn);
    if (stored == null)
      stored = this.resolveArithmeticOverSubscriptDim(builder, node, st, storedVn);
    if (stored == null) {
      Integer constant = constantIntValueOrSentinel(builder, node, st, storedVn);
      if (constant != null && !Objects.equals(constant, UNRESOLVED_BOUND))
        stored = new NumericDim(constant);
    }
    return stored;
  }

  /**
   * Folds an {@code np.prod(v)} call over a resolvable shape vector into a {@link NumericDim}
   * holding the product of its static dimensions (wala/ML#707). Mirrors NLPGNN's {@code
   * einsum_via_matmul}, where {@code inner_dim = np.prod(input_shape[-num_inner_dims:])} feeds a
   * {@code tf.reshape} target shape.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate {@code np.prod} result.
   * @return The folded {@link NumericDim}, or {@code null} when the value isn't an {@code np.prod}
   *     call, its argument doesn't resolve to a single shape, any dimension is non-static, or the
   *     product exceeds the int range.
   */
  private Dimension<?> prodOfShapeVectorDim(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0) return null;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof PythonInvokeInstruction)) return null;
    PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
    // Fold only the plain `np.prod(v)` form: an extra positional or keyword argument (e.g.
    // `axis=...`) changes the semantics, including the result's rank.
    int numKeywords = invoke.getKeywords() != null ? invoke.getKeywords().size() : 0;
    if (invoke.getNumberOfUses() - numKeywords != 2 || numKeywords != 0) return null;
    SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
    if (!(funcDef instanceof PythonPropertyRead)) return null;
    int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
    if (!st.isStringConstant(memberVn) || !"prod".equals(st.getStringValue(memberVn))) return null;

    Set<List<Dimension<?>>> shapes = this.getShapesOfShapeVector(builder, node, invoke.getUse(1));
    if (shapes == null || shapes.size() != 1) return null;
    return prodOfDims(shapes.iterator().next());
  }

  /**
   * Folds one shape's dimension product: a fully numeric shape folds to a {@link NumericDim}; a
   * non-numeric member degrades the value rather than the element to null, since the product of a
   * shape vector is always one scalar dimension (wala/ML#718). Degradation taints toward {@link
   * DynamicDim} (wala/ML#721): a product over any {@code Dynamic} factor is itself {@code Dynamic}
   * (the runtime {@code TensorShape} reports {@code None} for arithmetic over a {@code None} axis),
   * while a product over merely unresolved factors — or one that overflows the representable range
   * — is a fixed runtime value the analysis could not compute, {@link UnresolvedDim}.
   *
   * @param dims The shape whose dimensions are folded.
   * @return The folded dimension.
   */
  private static Dimension<?> prodOfDims(List<Dimension<?>> dims) {
    for (Dimension<?> d : dims) if (d instanceof DynamicDim) return DynamicDim.INSTANCE;
    long product = 1;
    for (Dimension<?> d : dims) {
      if (!(d instanceof NumericDim)) return UnresolvedDim.INSTANCE; // Unknown fixed factor.
      try {
        product = Math.multiplyExact(product, ((NumericDim) d).value());
      } catch (ArithmeticException e) {
        return UnresolvedDim.INSTANCE; // The product overflows long: not representable.
      }
      if (product < 0 || product > Integer.MAX_VALUE) return UnresolvedDim.INSTANCE;
    }
    return new NumericDim((int) product);
  }

  /**
   * Multi-member counterpart of {@link #prodOfShapeVectorDim}: one product option per source-shape
   * member (wala/ML#718).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate {@code np.prod} result.
   * @return The product options, or {@code null} when the value isn't a plain {@code np.prod} over
   *     a resolvable multi-member shape vector (the singleton path covers size one).
   */
  private Set<Dimension<?>> prodOfShapeVectorDims(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0) return null;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof PythonInvokeInstruction)) return null;
    PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
    int numKeywords = invoke.getKeywords() != null ? invoke.getKeywords().size() : 0;
    if (invoke.getNumberOfUses() - numKeywords != 2 || numKeywords != 0) return null;
    SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
    if (!(funcDef instanceof PythonPropertyRead)) return null;
    int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
    if (!st.isStringConstant(memberVn) || !"prod".equals(st.getStringValue(memberVn))) return null;

    Set<List<Dimension<?>>> shapes = this.getShapesOfShapeVector(builder, node, invoke.getUse(1));
    if (shapes == null || shapes.size() < 2) return null; // The singleton path covers size one.
    Set<Dimension<?>> options = HashSetFactory.make();
    for (List<Dimension<?>> dims : shapes) options.add(prodOfDims(dims));
    return options;
  }

  /**
   * Returns the union of {@code value}-argument points-to sets across every caller call site that
   * resolved to the {@code do} {@link CGNode} of the given {@code tf.constant} allocation. Used by
   * {@link #getShapesFromShapeArgument} as a fallback when the alloc's {@code value} field PTS is
   * empty &mdash; which it now always is, since {@code tensorflow.xml} stopped binding the user's
   * value to that field to keep Hybridize's {@code Function.containsPrimitive} from finding a
   * primitive {@link ConstantKey} through the alloc's instance-field chain (wala/ML#451 reopen).
   *
   * <p>The walk is structural: {@code asin.getNode()} is the synthetic {@code constant_op.constant
   * .do} CGNode where the {@code <new>} fired; its CG predecessors are the user-side CGNodes that
   * called {@code tf.constant(...)}. For each such predecessor, every {@link CallSiteReference}
   * resolving to {@code asin.getNode()} contributes the value argument's PTS via {@code
   * call.getUse(1)} (use 0 is the function-object self).
   *
   * @param constAlloc The {@link AllocationSiteInNode} of a {@code Ltensorflow/python/framework/
   *     constant_op/constant} allocation.
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return The union of value-arg points-to sets across all matching caller sites; an empty {@link
   *     OrdinalSet} if the alloc's CGNode has no callers (defensive — shouldn't happen in practice
   *     for a reachable alloc).
   */
  protected OrdinalSet<InstanceKey> getConstantCallValueArgPTS(
      AllocationSiteInNode constAlloc, PropagationCallGraphBuilder builder) {
    CGNode allocNode = constAlloc.getNode();
    CallGraph cg = builder.getCallGraph();
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> all = HashSetFactory.make();
    for (Iterator<CGNode> it = cg.getPredNodes(allocNode); it.hasNext(); ) {
      CGNode caller = it.next();
      com.ibm.wala.ssa.IR callerIR = caller.getIR();
      if (callerIR == null) continue;
      for (SSAInstruction inst : callerIR.getInstructions()) {
        if (!(inst instanceof SSAAbstractInvokeInstruction call)) continue;
        // Check whether this call site resolves to allocNode. Iterating
        // `getPossibleSites(caller, allocNode)` and matching by `CallSiteReference`
        // sometimes returns empty under Python's CG modeling (the trampoline
        // target selector dispatches dynamically); the structural per-instruction
        // walk via `getPossibleTargets` is the reliable check.
        boolean targets = false;
        for (CGNode target : cg.getPossibleTargets(caller, call.getCallSite())) {
          if (target.equals(allocNode)) {
            targets = true;
            break;
          }
        }
        if (!targets) continue;
        // use(0) is the function-object (self); use(1) is the user's `value` argument.
        if (call.getNumberOfUses() < 2) continue;
        int valueVn = call.getUse(1);
        PointerKey pk = pa.getHeapModel().getPointerKeyForLocal(caller, valueVn);
        for (InstanceKey ik : excludeClientOnlyKeys(pa.getPointsToSet(pk))) all.add(ik);
      }
    }
    return OrdinalSet.toOrdinalSet(all, pa.getInstanceKeyMapping());
  }

  /**
   * Returns the default shapes when no explicit shape argument is provided. Implementations should
   * return {@code null} when the generator is known to produce a tensor but its shape cannot be
   * determined (unknown / ⊤). An empty set should be returned only when the variable is provably
   * not a tensor (⊥). A non-empty set carries concrete shape information.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The default shapes, or {@code null} if the shape is unknown.
   */
  protected abstract Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder);

  /**
   * Record-carrying counterpart of {@link #getDefaultShapes(PropagationCallGraphBuilder)}
   * (wala/ML#718). The default lifts the legacy result through virtual dispatch, so subclass
   * overrides of {@link #getDefaultShapes} apply and partials merely collapse; generators whose
   * default shape can be partially resolvable override this to keep the members.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The resolution result.
   */
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    return ShapeResult.fromLegacy(this.getDefaultShapes(builder));
  }

  /**
   * Returns the value number for the shape argument in the function call. A return value of a
   * number less than or equal to zero signifies that there is no shape parameter.
   *
   * @return The value number for the shape argument in the function call. May return a number less
   *     than or equal to 0 if there is no shape parameter.
   */
  protected int getShapeArgumentValueNumber() {
    return this.getArgumentValueNumber(this.getShapeParameterPosition());
  }

  /**
   * Returns the position of the shape parameter in the TensorFlow function.
   *
   * @return The position of the shape parameter in the TensorFlow function or a number less than 0
   *     if there is no shape parameter.
   */
  protected abstract int getShapeParameterPosition();

  /**
   * Returns the name of the shape parameter in the TensorFlow function.
   *
   * @return The name of the shape parameter in the TensorFlow function or <code>null</code> if
   *     there is no shape parameter.
   */
  protected abstract String getShapeParameterName();

  /**
   * Returns the possible shapes of the tensor returned by this generator.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return a set of shapes, where each shape is represented as a list of dimensions
   */
  protected Set<List<Dimension<?>>> getShapes(PropagationCallGraphBuilder builder) {
    int valNum =
        this.getArgumentValueNumber(
            builder, this.getShapeParameterPosition(), this.getShapeParameterName(), true);
    if (valNum <= 0) return this.getDefaultShapes(builder);

    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getShapeParameterPosition(), this.getShapeParameterName());

    // If the argument shape is not specified.
    if (pointsToSet == null || pointsToSet.isEmpty()) {
      // An `int` shape of unknown value, such as `len(xs)`, still allocates rank 1 (wala/ML#1159).
      if (this.isUnknownIntShapeArgument(builder, valNum))
        return Set.of(List.of(UnresolvedDim.INSTANCE));
      return getDefaultShapes(builder);
    } else
      // The shape points-to set is non-empty, meaning that the shape was explicitly set.
      return this.getShapesFromShapeArgument(builder, pointsToSet);
  }

  /**
   * Whether a shape argument is a Python {@code int} of unknown value: its points-to set, read
   * without the client-only mask, holds the type-level key of {@code int} (wala/ML#1148), and
   * otherwise only integer constants, as a loop counter does (wala/ML#1252). Such a shape allocates
   * rank 1, whatever its value (wala/ML#1159).
   *
   * <p>A source-anchored generator reads the argument in its own node, whose IR the value number
   * belongs to. A generator anchored on the allocating node, as a concatenation's read of its
   * elements creates, has no call of its own, so it reads the argument at each call that reaches
   * its node, and the shape is rank 1 only when every one of them passes such an {@code int} (<a
   * href="https://github.com/wala/ML/issues/1572">wala/ML#1572</a>).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valNum The shape argument's value number in this generator's node.
   * @return {@code true} iff the argument holds only an {@code int} of unknown value.
   */
  private boolean isUnknownIntShapeArgument(PropagationCallGraphBuilder builder, int valNum) {
    if (this.getSource() == null) return this.isUnknownIntShapeArgumentAtCallers(builder);

    // For the synthetic generator function, `getArgumentValueNumber` answers with the sentinel
    // `Integer.MAX_VALUE`, which is not a value number.
    if (valNum <= 0 || valNum == Integer.MAX_VALUE) return false;
    return holdsOnlyUnknownInt(builder, this.getNode(), valNum);
  }

  /**
   * Whether every call reaching this generator's node passes a Python {@code int} of unknown value
   * as the shape argument, found by name and then by position as {@link
   * #getArgumentPointsToSet(PropagationCallGraphBuilder, CGNode, int, String)} finds it in the
   * callers (<a href="https://github.com/wala/ML/issues/1572">wala/ML#1572</a>).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff there is such a call and every call passes such an {@code int}.
   */
  private boolean isUnknownIntShapeArgumentAtCallers(PropagationCallGraphBuilder builder) {
    int paramPos = this.getShapeParameterPosition();
    String paramName = this.getShapeParameterName();
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> callerInvokes =
        getCallerInvokes(builder, this.getNode());
    if (callerInvokes.isEmpty()) return false;

    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke : callerInvokes) {
      // A synthetic summary's call or a starred argument over the parameter has no argument this
      // reads: decline.
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction call)
          || spreadsOverParameter(call, paramName, paramPos)) return false;
      int argValNum = paramName == null ? -1 : call.getUse(paramName);

      if (argValNum == -1 && paramPos >= 0 && paramPos < call.getNumberOfPositionalParameters() - 1)
        argValNum = call.getUse(paramPos + 1);

      if (argValNum <= 0 || !holdsOnlyUnknownInt(builder, callerInvoke.fst, argValNum))
        return false;
    }
    return true;
  }

  /**
   * Whether a value's points-to set, read without the client-only mask, holds the type-level key of
   * a Python {@code int} and otherwise only integer constants.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The {@link CGNode} whose IR the value number belongs to.
   * @param valNum The value number.
   * @return {@code true} iff the value holds only an {@code int} of unknown value.
   */
  private static boolean holdsOnlyUnknownInt(
      PropagationCallGraphBuilder builder, CGNode node, int valNum) {
    OrdinalSet<InstanceKey> pts =
        builder
            .getPointerAnalysis()
            .getPointsToSet(
                builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, valNum));
    if (pts == null || pts.isEmpty()) return false;
    boolean key = false;
    for (InstanceKey ik : pts)
      if (ik instanceof ConcreteTypeKey
          && PythonTypes.PYTHON_INT.equals(ik.concreteType().getReference())) key = true;
      else if (!(ik instanceof ConstantKey<?> constant
          && (constant.getValue() instanceof Integer || constant.getValue() instanceof Long)))
        return false;
    return key;
  }

  /**
   * Record-carrying counterpart of {@link #getShapes(PropagationCallGraphBuilder)} (wala/ML#718).
   * The default lifts the legacy result, collapsing nothing; generators whose output shape can be
   * partially resolvable (e.g. {@link Reshape}, whose target may be a partially resolvable shape
   * vector) override this so the resolvable members survive the generator boundary.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The resolution result.
   */
  protected ShapeResult getShapeResult(PropagationCallGraphBuilder builder) {
    return ShapeResult.fromLegacy(this.getShapes(builder));
  }

  /**
   * Returns the possible shapes of the tensor returned by this generator. The shape is inferred
   * from the argument represented by the given value number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valueNumber The value number of the argument from which to infer the shape.
   * @return A set of possible shapes of the tensor returned by this generator.
   */
  protected Set<List<Dimension<?>>> getShapes(
      PropagationCallGraphBuilder builder, int valueNumber) {
    return getShapes(builder, this.getNode(), valueNumber);
  }

  /**
   * Returns the possible shapes of the tensor represented by the given value number in the
   * specified node. This method uses a multi-staged approach, falling back to interprocedural
   * generator-based tracing if standard points-to analysis fails.
   *
   * <p>Memoized on {@code (node, valueNumber)} per builder by the worklist engine (wala/ML#365) to
   * eliminate redundant recomputation across caller-walk / SSA-DU chain fallback recursion. The PA
   * is stable when {@link TensorGenerator} runs, so caching is correctness-safe.
   */
  protected Set<List<Dimension<?>>> getShapes(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    return getShapes(builder, node, valueNumber, false);
  }

  /**
   * Mode-aware variant of {@link #getShapes(PropagationCallGraphBuilder, CGNode, int)}
   * (wala/ML#716): in exact mode, any points-to member whose shapes do not resolve poisons the
   * result to ⊤, so the returned set is the complete set of possibilities; in the default mode,
   * unresolvable members drop and the result is the resolvable subset.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number to resolve.
   * @param exact Whether an unresolvable union member poisons the result to ⊤.
   * @return The possible shapes, {@code null} (⊤), or an empty set (⊥).
   */
  protected Set<List<Dimension<?>>> getShapes(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, boolean exact) {
    ShapeResult result = this.getShapeResult(builder, node, valueNumber, exact);
    // The default mode's contract has always been "the resolvable subset" (wala/ML#716), and a
    // partial's members are exactly that subset, so they stand; only an exact read collapses a
    // partial to ⊤ at this legacy view (wala/ML#718).
    if (!exact && result.isPartial()) return result.members();
    return result.toLegacy();
  }

  /**
   * Record-carrying core of {@link #getShapes(PropagationCallGraphBuilder, CGNode, int, boolean)}
   * (wala/ML#718): the {@link ShapeResult} keeps an unresolvable remainder explicit alongside the
   * resolvable members instead of collapsing the whole result to ⊤.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number to resolve.
   * @param exact Whether an unresolvable union member poisons the result rather than dropping.
   * @return The resolution result.
   */
  protected ShapeResult getShapeResult(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, boolean exact) {
    Object key = this.boundKey(new ShapeQuery(node, valueNumber, exact));
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    boolean bound = this.valueBinding != null && this.valueBinding.binds(node, valueNumber);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback.
    if (engine == null)
      return nullEngineRead(
          builder,
          key,
          bound
              ? () -> this.boundShapeResult(builder, exact)
              : () -> computeShapes(builder, node, valueNumber, exact),
          ShapeResult.unknown());
    java.util.function.Supplier<Object> transfer =
        bound
            ? () -> this.boundShapeResult(builder, exact)
            : () -> computeShapes(builder, node, valueNumber, exact);
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * Whether a binding's source is a dataset element's mirrored dict (wala/ML#1190). The per-key
   * reads below apply only there, as on master, where only such a source had no points-to set; a
   * plain dict's comprehension keeps the join (wala/ML#1077).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param binding The binding.
   * @return {@code true} iff the binding's source points to a mirrored structure.
   */
  static boolean overDatasetElement(PropagationCallGraphBuilder builder, ValueBinding binding) {
    PointerKey source =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(binding.sourceNode(), binding.sourceValueNumber());
    for (InstanceKey key : builder.getPointerAnalysis().getPointsToSet(source))
      if (key instanceof ElementMirrorKey mirror && !mirror.isLeaf()) return true;
    return false;
  }

  /**
   * Whether a read is a constant-key read of a dict a comprehension builds over a dataset element's
   * mirrored dict (wala/ML#1071, wala/ML#1190).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The node of the read.
   * @param read The read.
   * @return {@code true} iff the read is one.
   */
  private static boolean readsDatasetElementComprehension(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read) {
    DictComprehensionComponent.Read recognized =
        DictComprehensionComponent.recognizeRead(node, read, builder);
    if (recognized == null) return false;
    for (Pair<DictComprehensionComponent.Comprehension, ValueBinding> binding :
        recognized.bindings()) if (overDatasetElement(builder, binding.snd)) return true;
    return false;
  }

  /**
   * The dtypes of a value in this generator's node that is a constant-key read of a dict built by a
   * comprehension over {@code items()}, or a parameter a call passes such a read, read per key as
   * {@link #computeDTypes} reads them (wala/ML#1071, wala/ML#1190). A reader that takes an
   * argument's dtypes from its points-to set would otherwise join the values written under every
   * key.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param valueNumber The value number, in this generator's node.
   * @return The read's dtypes, or {@code null} when the value is no such read.
   */
  protected Set<DType> comprehensionReadDTypes(
      PropagationCallGraphBuilder builder, int valueNumber) {
    CGNode node = this.getNode();
    if (node == null || valueNumber <= 0) return null;
    TensorGenerator generator =
        node.getDU().getDef(valueNumber) instanceof PythonPropertyRead read
                && readsDatasetElementComprehension(builder, node, read)
            ? this.comprehensionReadGenerator(builder, node, valueNumber)
            : null;
    if (generator == null)
      generator = this.passedComprehensionReadGenerator(builder, node, valueNumber);
    return generator == null ? null : memoizedDTypes(builder, generator);
  }

  /**
   * Per builder, whether some call passes a parameter a key read of a comprehension over a dataset
   * element's dict ({@link #passesComprehensionRead}). The keys hold the builder's nodes, which
   * keep the weak key reachable, so {@link #clearCaches} removes the entry.
   */
  static final Map<PropagationCallGraphBuilder, Map<Pair<CGNode, Integer>, Boolean>>
      PASSED_COMPREHENSION_READS = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Whether some call passes a parameter a key read of a comprehension over a dataset element's
   * dict (wala/ML#1071, wala/ML#1190).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The parameter's node.
   * @param valueNumber The parameter's value number.
   * @return {@code true} iff a call in a caller passes it such a read.
   */
  private static boolean passesComprehensionRead(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    // A parameter's value number is one past its position among a call's uses, whose first is
    // the callee.
    int use = valueNumber - 1;
    CallGraph cg = builder.getCallGraph();
    for (CGNode caller : Iterator2Iterable.make(cg.getPredNodes(node))) {
      if (caller.getIR() == null || caller.getDU() == null) continue;
      for (CallSiteReference site : Iterator2Iterable.make(cg.getPossibleSites(caller, node)))
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site))
          if (use < call.getNumberOfUses()
              && caller.getDU().getDef(call.getUse(use)) instanceof PythonPropertyRead read
              && readsDatasetElementComprehension(builder, caller, read)) return true;
    }
    return false;
  }

  /**
   * The generator of a parameter some call passes a constant-key read of a dict built by a
   * comprehension over {@code items()} (wala/ML#1071, wala/ML#1190), carrying this generator's
   * binding, if any: the factory's generator for the parameter, whose creator walk reaches the
   * read. The parameter's own points-to set joins the values written under every key, which a
   * mirrored dataset element's components make non-empty; scoped to such reads, every other
   * parameter is read as before.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number to resolve.
   * @return The parameter's generator, or {@code null} when no call passes it such a read.
   */
  private TensorGenerator passedComprehensionReadGenerator(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    if (node.getIR() == null || !node.getIR().getSymbolTable().isParameter(valueNumber))
      return null;
    Map<Pair<CGNode, Integer>, Boolean> passes =
        PASSED_COMPREHENSION_READS.computeIfAbsent(
            builder, b -> new java.util.concurrent.ConcurrentHashMap<>());
    Pair<CGNode, Integer> parameter = Pair.make(node, valueNumber);
    Boolean passed = passes.get(parameter);
    if (passed == null) {
      passed = passesComprehensionRead(builder, node, valueNumber);
      passes.put(parameter, passed);
    }
    if (!passed) return null;
    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, valueNumber);
    if (builder.getPropagationSystem().isImplicit(pk)) return null;
    TensorGenerator generator =
        TensorGeneratorFactory.getGenerator(
            builder.getPropagationSystem().findOrCreatePointsToSet(pk), builder);
    if (generator == null || this.isSameOperation(generator)) return null;
    return this.inheritBinding(generator);
  }

  /**
   * The generator of a value that is a constant-key read of a dict built by a comprehension over
   * {@code items()} (wala/ML#1071), carrying this generator's binding, if any.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number to resolve.
   * @return The read's generator, or {@code null} when the value is no such read.
   */
  private TensorGenerator comprehensionReadGenerator(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    if (node.getDU() == null
        || !(node.getDU().getDef(valueNumber) instanceof PythonPropertyRead read)) return null;
    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, valueNumber);
    if (builder.getPropagationSystem().isImplicit(pk)) return null;
    PointsToSetVariable var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
    DictComprehensionComponent.Read recognized =
        DictComprehensionComponent.recognizeRead(node, read, builder);
    if (recognized == null) return null;
    TensorGenerator generator = new DictComprehensionComponent(var, recognized);
    if (this.isSameOperation(generator)) return null;
    return this.inheritBinding(generator);
  }

  /**
   * Resolves a subscript-defined value through its own subscript generator, bypassing the points-to
   * union that aliases it with its receiver (wala/ML#825; the generator-side counterpart of the
   * wala/ML#405 pin). The criterion mirrors the pin's: the value's factory dispatch must yield a
   * {@link SliceBuiltinOperation} or {@link NdarraySubscriptOperation}. Cheap structural gates run
   * first so ordinary reads do not pay a dispatch: the def must be a non-attribute property read (a
   * string-constant member key is an attribute access, never a subscript the pin covers) or a call
   * dispatching to the {@code slice} builtin.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code valueNumber}.
   * @param valueNumber The value number to resolve.
   * @param exact Whether an unresolvable remainder is marked; the direct-def branch evaluates the
   *     subscript generator through the default-mode memoized evaluation, like the factory-recovery
   *     path below it (wala/ML#365), while the caller walk threads the flag through per-caller
   *     resolutions.
   * @return The subscript generator's resolution, or {@code null} when the value is not a pinned
   *     subscript's result or its subscript resolution has no ranked members.
   */
  private ShapeResult shapeResultOfSubscript(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, boolean exact) {
    if (node.getDU() == null || node.getIR() == null) return null;
    SSAInstruction def = node.getDU().getDef(valueNumber);

    // A parameter's subscript, if any, sits at the CALL SITES: a synthetic `do()` node's
    // parameter unions every caller's points-to contribution, and for a subscript-fed argument
    // that union holds the receiver's allocation, invisible to any frame-local check here.
    if (def == null)
      return this.shapeResultOfSubscriptFedParameter(builder, node, valueNumber, exact);

    if (!isSubscriptShaped(builder, node, def)) return null;

    PointerKey pk =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, valueNumber);
    if (builder.getPropagationSystem().isImplicit(pk)) return null;
    PointsToSetVariable var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);

    TensorGenerator generator;
    try {
      generator = this.inheritBinding(TensorGeneratorFactory.getGenerator(var, builder));
    } catch (IllegalArgumentException e) {
      return null;
    }
    if (!(generator instanceof SliceBuiltinOperation)
        && !(generator instanceof NdarraySubscriptOperation)) return null;
    // The same-operation guard, as on the factory-recovery path below; the subscript generators'
    // source-keyed discriminator keeps a chain's inner subscript from matching as false
    // self-recursion.
    if (this.isSameOperation(generator)) return null;

    ShapeResult result = memoizedShapeResult(builder, generator);
    // Per the pin's own rule (wala/ML#405), an unranked subscript resolution offers no
    // replacement for what it would block, so it declines the bypass rather than asserting ⊤.
    if (result.members().isEmpty()) return null;
    LOGGER.fine(
        () ->
            "Subscript bypass: vn="
                + valueNumber
                + " in "
                + describe(node)
                + " resolves via its subscript generator to "
                + result
                + " (wala/ML#825).");
    return result;
  }

  /**
   * Resolves a subscript-fed parameter through its callers' frames, where the subscript defs are
   * visible (wala/ML#825). Gated in two passes so parameters with no subscript feed pay only a
   * cheap def inspection over the raw call-graph predecessors: the feasibility-filtered {@link
   * #getCallerInvokes} walk and the per-caller resolutions run only when at least one caller's
   * actual argument is subscript-shaped. The bypass declines (falling back to the ordinary
   * pipeline) whenever a caller's argument mapping is ambiguous — a keyword-bearing call whose
   * positional slots do not cover the parameter — or nothing resolves; a caller that simply omits
   * the (defaulted) argument is skipped, since a default value is not a subscript feed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose parameter {@code valueNumber} is.
   * @param valueNumber The parameter's value number.
   * @param exact Whether an unresolvable caller marks the unknown remainder (wala/ML#716); the
   *     default mode keeps the resolvable subset, as on the sibling caller walk.
   * @return The callers' union, or {@code null} when the bypass does not apply.
   */
  private ShapeResult shapeResultOfSubscriptFedParameter(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, boolean exact) {
    int paramPos = parameterPosition(node, valueNumber);
    // `self` (-1) is never subscript-fed; a non-parameter has no callers to walk.
    if (paramPos < 0) return null;

    // Pass 1: the cheap gate, over the raw call-graph predecessors — no feasibility filtering,
    // no resolution — so the common no-subscript parameter pays only def inspections.
    CallGraph callGraph = builder.getCallGraph();
    boolean anySubscript = false;
    for (Iterator<CGNode> preds = callGraph.getPredNodes(node); preds.hasNext(); ) {
      CGNode caller = preds.next();
      if (caller.getIR() == null || caller.getDU() == null) continue;
      for (Iterator<CallSiteReference> sites = callGraph.getPossibleSites(caller, node);
          sites.hasNext(); ) {
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next())) {
          int argVn = callerArgumentValueNumber(call, paramPos);
          if (argVn == AMBIGUOUS_ARGUMENT) return null;
          if (argVn <= 0) continue;
          SSAInstruction argDef = caller.getDU().getDef(argVn);
          if (argDef != null && isSubscriptShaped(builder, caller, argDef)) anySubscript = true;
        }
      }
    }
    if (!anySubscript) return null;

    // Pass 2: resolve every feasible caller's argument in its own frame, where the direct-def
    // branch above applies. The per-context union replaces the receiver-aliased points-to union.
    boolean unknown = false;
    Set<List<Dimension<?>>> members = HashSetFactory.make();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, node)) {
      CGNode caller = callerInvoke.fst;
      int argVn = callerArgumentValueNumber(callerInvoke.snd, paramPos);
      if (argVn == AMBIGUOUS_ARGUMENT) return null;
      if (argVn <= 0) continue;
      ShapeResult argShapes = this.getShapeResult(builder, caller, argVn, exact);
      // In exact mode an unresolvable caller marks the union's unknown remainder; the default
      // mode keeps the resolvable subset (wala/ML#716, wala/ML#718), as on the sibling walk.
      if (argShapes.hasUnknown() && exact) unknown = true;
      members.addAll(argShapes.members());
    }
    if (members.isEmpty()) return null;
    Set<List<Dimension<?>>> finalMembers = members;
    LOGGER.fine(
        () ->
            "Subscript-fed parameter bypass: vn="
                + valueNumber
                + " of "
                + describe(node)
                + " resolves via its callers to "
                + finalMembers
                + " (wala/ML#825).");
    return new ShapeResult(members, unknown);
  }

  /** The caller-argument mapping is ambiguous: a keyword-bearing call the position cannot cover. */
  protected static final int AMBIGUOUS_ARGUMENT = -1;

  /**
   * Maps a callee parameter position to the caller-side argument value number.
   *
   * @param call The caller's invoke.
   * @param paramPos The 0-based position of the positional parameter, {@code self} excluded.
   * @return The argument's value number; {@code 0} when the call does not supply the parameter
   *     positionally (a defaulted argument); {@link #AMBIGUOUS_ARGUMENT} when the call carries
   *     keyword arguments the positional slots do not cover, since a {@link
   *     PythonInvokeInstruction} stores keywords in call-site order and a positional index into
   *     them selects the wrong value; also {@link #AMBIGUOUS_ARGUMENT} when a starred argument at
   *     or before the parameter's slot spreads over a statically unknown number of parameters, so
   *     the slot's use is the unpacked sequence or a later argument, never the parameter's value
   *     (wala/ML#751).
   */
  protected static int callerArgumentValueNumber(SSAAbstractInvokeInstruction call, int paramPos) {
    if (call instanceof PythonInvokeInstruction pyCall) {
      int firstStarred = pyCall.firstStarredPosition();
      if (firstStarred > 0 && paramPos + 1 >= firstStarred) return AMBIGUOUS_ARGUMENT;
      int positionals = pyCall.getNumberOfPositionalParameters() - 1;
      if (paramPos < positionals) return pyCall.getUse(paramPos + 1);
      return pyCall.getNumberOfKeywordParameters() > 0 ? AMBIGUOUS_ARGUMENT : 0;
    }
    return paramPos < call.getNumberOfUses() ? call.getUse(paramPos) : 0;
  }

  /**
   * The 0-based position of a value number among a node's parameters, {@code self} excluded for
   * instance methods ({@code -1} is {@code self}).
   *
   * @param node The {@link CGNode} whose parameters are searched.
   * @param valueNumber The value number in question.
   * @return The position, or {@link Integer#MIN_VALUE} when the value is not a parameter.
   */
  protected static int parameterPosition(CGNode node, int valueNumber) {
    for (int i = 0; i < node.getIR().getNumberOfParameters(); i++)
      if (node.getIR().getParameter(i) == valueNumber)
        return node.getMethod().isStatic() ? i : i - 1;
    return Integer.MIN_VALUE;
  }

  /**
   * Whether a property read's member key resolves to a string constant — an attribute access, never
   * a subscript.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param node The {@link CGNode} containing the read.
   * @param read The property read.
   * @return {@code true} iff some member-key constant is a string.
   */
  private static boolean readsStringConstantMember(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read) {
    PointerKey memberKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, read.getMemberRef());
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey)))
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() instanceof String)
        return true;
    return false;
  }

  /**
   * Whether an instruction is a subscript read the wala/ML#405 pin covers: a non-attribute property
   * read (a string-constant member key is an attribute access, never a subscript) or a call
   * dispatching to the {@code slice} builtin, sharing {@link #dispatchesToSliceBuiltin}'s
   * classification rather than adding another copy of the predicate.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param node The {@link CGNode} containing the instruction.
   * @param def The instruction.
   * @return {@code true} iff the instruction is subscript-shaped.
   */
  private static boolean isSubscriptShaped(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction def) {
    if (def instanceof PythonPropertyRead read)
      return !readsStringConstantMember(builder, node, read);
    return def instanceof PythonInvokeInstruction invoke
        && dispatchesToSliceBuiltin(builder, node, invoke);
  }

  private ShapeResult computeShapes(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, boolean exact) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    PointerKey valuePK = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, valueNumber);
    OrdinalSet<InstanceKey> valuePointsToSet =
        excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(valuePK));

    LOGGER.fine(
        () ->
            "getShapes(node, vn): node="
                + describe(node)
                + ", vn="
                + valueNumber
                + ", ptsEmpty="
                + valuePointsToSet.isEmpty()
                + (valuePointsToSet.isEmpty() ? "" : ", pts=" + valuePointsToSet));

    // A φ-defined value's points-to set is the union over ALL arms, so arm feasibility must
    // decide BEFORE the points-to stage: when some arm's governing branch is constant-decidable
    // against its edge (wala/ML#746), only the feasible arms are read, and the both-arms union is
    // never consulted. When no arm prunes, the ordinary pipeline below is unchanged.
    SSAInstruction phiDef = node.getDU().getDef(valueNumber);
    if (phiDef instanceof SSAPhiInstruction) {
      ShapeResult feasibleArms =
          this.shapeResultOfFeasibleArms(builder, node, (SSAPhiInstruction) phiDef, exact);
      if (feasibleArms != null) return feasibleArms;
    }

    // A subscript result's points-to union aliases the RECEIVER's allocation — the aliasing the
    // wala/ML#405 pin neutralizes for dataflow state — so the subscript, like arm feasibility
    // above, must decide BEFORE the points-to stage. Without this, a generator reading a sliced
    // value as an argument sees the receiver's pre-subscript shape while the dataflow sink beside
    // it reports the pinned slice: the two disagree about the same value (wala/ML#825). The
    // dispatch criterion mirrors the pin's own (a slice-builtin call or an ndarray-subscript
    // read).
    // A key read of a comprehension-built dict re-derives the value written under the key, ahead
    // of the points-to set, which joins the values written under every key (wala/ML#1071), and
    // ahead of the subscript stage, which reads the same key of the dict through that set.
    TensorGenerator comprehensionRead = this.comprehensionReadGenerator(builder, node, valueNumber);
    if (comprehensionRead != null) return memoizedShapeResult(builder, comprehensionRead);

    // So is a parameter a call passes such a read (wala/ML#1190): the parameter's points-to set
    // holds the values written under every key, so the parameter is read through its creator,
    // which the factory walks to the read and re-derives.
    TensorGenerator passedComprehensionRead =
        this.passedComprehensionReadGenerator(builder, node, valueNumber);
    if (passedComprehensionRead != null)
      return memoizedShapeResult(builder, passedComprehensionRead);

    ShapeResult fromSubscript = this.shapeResultOfSubscript(builder, node, valueNumber, exact);
    if (fromSubscript != null) return fromSubscript;

    ShapeResult partial = null;
    if (!valuePointsToSet.isEmpty()) {
      ShapeResult fromValue = this.getShapeResultOfValue(builder, valuePointsToSet, exact);
      if (!fromValue.isBottom()) {
        if (!fromValue.hasUnknown()) {
          // A cleanly-resolved points-to union for a call result can still be arm-incomplete: a
          // callee return produced by a binary operator has no allocation site, so the PA cannot
          // represent that member in the union at all. Union the per-context callee-return
          // descent's members when they add anything, so the operator-produced arms surface
          // (wala/ML#739). A descent that adds no members leaves the resolved union untouched.
          SSAInstruction valueDef = node.getDU().getDef(valueNumber);
          // The gates below run under the engine only: their walks read the callers, the callees
          // and the arms, which read back into this value; the engine answers such a read with the
          // value's current state and iterates, while the null-engine path (a public read outside
          // an analysis run) would re-evaluate every producer on the way, once per path, and the
          // walks of a layer loop multiply. That path keeps the points-to union, as before.
          boolean gateOpen = WorklistTypeResolver.active(builder) != null;
          // The points-to union of a parameter or of a call result retains an allocation that
          // reaches it only through a return the governing guard makes infeasible, since the
          // substrate holds the allocation the feasibility machinery never removes; a
          // rank-heterogeneous union is the signature of such an arm (the wala/ML#900 gate, there
          // on the shape-vector walk's `.shape` read). The matrix round trip's `if
          // len(orig_shape_list) == 2: return output_tensor` arm delivers the flattened matrix to
          // a
          // layer loop's carried value this way (wala/ML#1020). Resolve the parameter through its
          // callers' arguments and the call result through its callees' feasible returns instead,
          // when the walk is complete; a walk incomplete on an interim read defers to the
          // settlement pass rather than answer the wide union, which the join would keep.
          if (gateOpen
              && valueDef instanceof SSAPhiInstruction
              && distinctRankCount(fromValue) >= 2) {
            ShapeResult arms =
                this.shapeResultOfPhiArms(builder, node, (SSAPhiInstruction) valueDef, exact);
            boolean complete = !arms.hasUnknown() && !arms.members().isEmpty();
            boolean deferred = !complete && !isObservationFinal(builder);
            LOGGER.fine(
                () ->
                    "Rank-heterogeneous phi union for vn "
                        + valueNumber
                        + " in "
                        + describe(node)
                        + ": points-to union "
                        + fromValue.members()
                        + ", arms "
                        + arms
                        + (complete
                            ? "; reading the arms."
                            : deferred ? "; deferred." : "; kept."));
            if (complete) return arms;
            if (deferred) return ShapeResult.bottom();
          }
          if (gateOpen && valueDef == null && distinctRankCount(fromValue) >= 2) {
            ShapeResult viaCallers =
                this.shapeResultOfTensorParameterViaCallers(builder, node, valueNumber, exact);
            boolean deferred = viaCallers == null && !isObservationFinal(builder);
            LOGGER.fine(
                () ->
                    "Rank-heterogeneous parameter union for vn "
                        + valueNumber
                        + " in "
                        + describe(node)
                        + ": points-to union "
                        + fromValue.members()
                        + ", via callers "
                        + viaCallers
                        + (deferred ? "; deferred." : "."));
            if (viaCallers != null) return viaCallers;
            if (deferred) return ShapeResult.bottom();
          }
          // An attribute read, `self.sequence_output`, whose union is rank-heterogeneous resolves
          // through the attribute's writers on the receiver's own instances, the stored values
          // read in their writing frames, where the gates above apply (a layer-call result, a
          // phi); the field's points-to set unions every allocation ever stored, dead arms
          // included (wala/ML#1021).
          if (gateOpen
              && valueDef instanceof PythonPropertyRead attributeRead
              && readsStringConstantMember(builder, node, attributeRead)
              && distinctRankCount(fromValue) >= 2) {
            ShapeResult viaWriters =
                this.shapeResultOfStoredAttributeViaWriters(builder, node, attributeRead, exact);
            // Only a complete read strictly narrower than the union replaces it; a writer still
            // converging defers the read, as the gates above do, so the wide union is not what the
            // join keeps meanwhile.
            boolean narrower =
                viaWriters != null
                    && !viaWriters.hasUnknown()
                    && !viaWriters.members().isEmpty()
                    && fromValue.members().containsAll(viaWriters.members())
                    && viaWriters.members().size() < fromValue.members().size();
            boolean deferred = viaWriters != null && isInterimBottom(builder, viaWriters);
            LOGGER.fine(
                () ->
                    "Rank-heterogeneous attribute union for vn "
                        + valueNumber
                        + " in "
                        + describe(node)
                        + ": points-to union "
                        + fromValue.members()
                        + ", via writers "
                        + viaWriters
                        + (narrower
                            ? "; reading the writers."
                            : deferred ? "; deferred." : "; kept."));
            if (narrower) return viaWriters;
            if (deferred) return ShapeResult.bottom();
          }
          // An element read by a constant index, `logits, past = model(...)`'s `logits`, whose
          // union is rank-heterogeneous resolves through the tuple literal that built the
          // receiver: each element is read in the literal's own frame, where the gates above apply
          // (a phi's feasible arms, a call result's feasible returns). The element's field
          // points-to set unions every allocation the literal's operand ever held, dead arms
          // included, as an attribute's does (wala/ML#1153).
          if (gateOpen
              && valueDef instanceof PythonPropertyRead elementRead
              && constantIndexMember(node, elementRead) != null
              && distinctRankCount(fromValue) >= 2) {
            ShapeResult viaLiteral =
                this.shapeResultOfTupleElementViaLiteral(builder, node, elementRead, exact);
            boolean narrower =
                viaLiteral != null
                    && !viaLiteral.hasUnknown()
                    && !viaLiteral.members().isEmpty()
                    && fromValue.members().containsAll(viaLiteral.members())
                    && viaLiteral.members().size() < fromValue.members().size();
            boolean deferred = viaLiteral != null && isInterimBottom(builder, viaLiteral);
            LOGGER.fine(
                () ->
                    "Rank-heterogeneous element union for vn "
                        + valueNumber
                        + " in "
                        + describe(node)
                        + ": points-to union "
                        + fromValue.members()
                        + ", via the tuple literal "
                        + viaLiteral
                        + (narrower
                            ? "; reading the literal."
                            : deferred ? "; deferred." : "; kept."));
            if (narrower) return viaLiteral;
            if (deferred) return ShapeResult.bottom();
          }
          if (valueDef instanceof SSAAbstractInvokeInstruction) {
            ShapeResult fromCallees =
                this.shapeResultOfCalleeReturnValues(
                    builder, node, (SSAAbstractInvokeInstruction) valueDef, exact);
            if (gateOpen && distinctRankCount(fromValue) >= 2) {
              boolean complete = !fromCallees.hasUnknown() && !fromCallees.members().isEmpty();
              boolean deferred = !complete && !isObservationFinal(builder);
              LOGGER.fine(
                  () ->
                      "Rank-heterogeneous call-result union for vn "
                          + valueNumber
                          + " in "
                          + describe(node)
                          + ": points-to union "
                          + fromValue.members()
                          + ", feasible returns "
                          + fromCallees
                          + (complete
                              ? "; reading the returns."
                              : deferred ? "; deferred." : "; kept."));
              if (complete) return fromCallees;
              if (deferred) return ShapeResult.bottom();
            }
            // The callees' feasible returns are not yet determinable: a guard on the way is still
            // converging, so the arms this union retains may be the ones it prunes. The union is
            // then no more final than the descent, whatever its ranks: a dead arm returning the
            // operation's own input delivers a member of the live arm's rank once that input is
            // read exactly, and the union read as complete would be the start of a self-consistent
            // wrong fixpoint, the guard declining on the member its own undecided arm supplied
            // (wala/ML#1021). Defer the read with the descent; the engine re-evaluates it when the
            // guard settles, and at the settlement pass the union stands as before.
            if (gateOpen && isInterimBottom(builder, fromCallees)) {
              LOGGER.fine(
                  () ->
                      "Call-result union for vn "
                          + valueNumber
                          + " in "
                          + describe(node)
                          + " ("
                          + fromValue.members()
                          + ") deferred with its callees' converging returns.");
              return ShapeResult.bottom();
            }
            if (!fromValue.members().containsAll(fromCallees.members())) {
              Set<List<Dimension<?>>> merged = HashSetFactory.make(fromValue.members());
              merged.addAll(fromCallees.members());
              return new ShapeResult(merged, fromCallees.hasUnknown());
            }
          }
          return fromValue;
        }
        // An unresolvable (⊤) result for a Keras call input can still be seeded from an explicit
        // `model.build(input_shape=...)` contract: the runtime value exists (non-empty PTS) but
        // its shape does not resolve, exactly the case the declared contract covers
        // (wala/ML#717). The seed fires only on a provably final emptiness; a possibly-interim
        // observation defers it to the settlement pass (wala/ML#758).
        if (fromValue.members().isEmpty() && isObservationFinal(builder)) {
          Set<List<Dimension<?>>> contract =
              this.contractSeedForCallInput(builder, node, valueNumber);
          if (contract != null && !contract.isEmpty()) return ShapeResult.of(contract);
        }
        // An unknown remainder commonly reflects context collapse in a synthetic parameter, not
        // genuine runtime possibilities, so fall through to the per-context producer and
        // caller-walk paths, which are themselves exact; when those also fail, the partial's
        // resolvable members still stand alongside the remainder (wala/ML#716, wala/ML#718).
        partial = fromValue;
      }
    }

    // A Python number or bool of unknown value, `float(n)` or an `enumerate` index, is a scalar;
    // a value reader leaves out what its points-to set holds, so it is read by its type. So is a
    // `str` of unknown value, as a string literal is (wala/ML#1242).
    if (partial == null
        && (pythonScalarDType(builder, node, valueNumber) != null
            || isPythonStringOfUnknownValue(builder, node, valueNumber)))
      return ShapeResult.of(Set.of(emptyList()));

    // points-to set is empty. Try to find a generator for this variable.
    boolean implicit = builder.getPropagationSystem().isImplicit(valuePK);
    PointsToSetVariable var = null;
    if (!implicit) {
      var = builder.getPropagationSystem().findOrCreatePointsToSet(valuePK);
    }

    Set<PointsToSetVariable> creators =
        var == null ? Set.of() : TensorGeneratorFactory.findCreators(var, builder);
    if (creators.size() > 1) {
      // A value with several creators is typed by all of them (wala/ML#1009); the factory's single
      // generator would be built from whichever creator its walk reaches first.
      ShapeResult viaCreators = this.creatorJoinShapeResult(builder, creators, exact);
      if (viaCreators != null) {
        if (viaCreators.members().isEmpty() && partial != null) return partial;
        return viaCreators;
      }
    } else if (var != null) {
      try {
        TensorGenerator generator =
            this.inheritBinding(TensorGeneratorFactory.getGenerator(var, builder));
        // Recurse into the generator as long as it does not model the *same operation* as `this`
        // (same class in the same method). Comparing classes alone blocked an
        // `ElementWiseOperation` from recursing into a different method's `ElementWiseOperation`
        // — exactly the read a layer-call descent needs when the callee returns a binary-operator
        // result (wala/ML#739).
        if (generator != null && !this.isSameOperation(generator)) {
          LOGGER.fine(
              () ->
                  "getShapes(node, vn): recovering via factory generator "
                      + generator.getClass().getSimpleName()
                      + " for vn="
                      + valueNumber);
          ShapeResult generatorShapes = memoizedShapeResult(builder, generator);
          // A ⊤ producer result cannot improve on a saved partial's members (wala/ML#718).
          if (generatorShapes.members().isEmpty() && partial != null) return partial;
          return generatorShapes;
        }
      } catch (IllegalArgumentException e) {
        LOGGER.log(
            Level.FINE,
            "getShapes(node, vn): factory IAE for vn=" + valueNumber + ": " + e.getMessage(),
            e);
      }
    }

    // No direct generator. Try tracing the definition or parameters.
    SSAInstruction def = node.getDU().getDef(valueNumber);

    // A `+` the factory declined to dispatch as an element-wise operation, for want of tensor
    // evidence on either operand, is Python's sequence concatenation. With a scalar list or tuple
    // literal on either side, the value is a rank-1 sequence whose length is the one thing left
    // unresolved; without this stage a binary-operator def that is neither an invoke, a φ, nor a
    // parameter floors to ⊥ below, and a consumer converting the value to a tensor (the gpt-2
    // sampler's `tf.expand_dims([bos] + sp.encode_as_ids(context), 0)`) loses its rank
    // (wala/ML#907).
    if (def instanceof SSABinaryOpInstruction binop) {
      ShapeResult fromConcatenation =
          this.shapeResultOfSequenceConcatenation(builder, node, binop, var, exact);
      if (fromConcatenation != null) return fromConcatenation;
    }

    // A value defined by an invoke that neither the points-to set nor the factory resolved is
    // typically a Python-callable result whose allocation the PA lost through a synthetic return
    // (e.g., a chained layer-call result in a `call` body). The callee's own return value still
    // resolves per context — recursing through a trampoline body reaches the underlying op result
    // and its generator — so descend into each callee's returns (wala/ML#718).
    if (def instanceof SSAAbstractInvokeInstruction) {
      ShapeResult fromCallees =
          this.shapeResultOfCalleeReturnValues(
              builder, node, (SSAAbstractInvokeInstruction) def, exact);
      if (!fromCallees.members().isEmpty()) return fromCallees;
      if (fromCallees.hasUnknown() && partial == null) partial = ShapeResult.unknown();
    }

    // A φ merges its arms' values (e.g. a return variable assigned on two branches, or a
    // loop-carried tensor), and the PA's assignment graph cannot see an operator-produced arm at
    // all (a binary-operator result has no allocation site), so read each arm directly and union
    // the results (wala/ML#739). The worklist engine bounds the loop-carried case, converging the
    // cycle from its non-cyclic arms. An arm whose governing branch condition is
    // constant-decidable in this node's context prunes when the runtime cannot take its edge
    // (wala/ML#746): with caller-node contexts propagating down helper chains, a flag like the
    // vendored einsum-via-matmul's inner-dimension count is a single constant per context, so
    // the conditional-reshape φ keeps only its runtime arm.
    if (def instanceof SSAPhiInstruction) {
      ShapeResult arms = this.shapeResultOfPhiArms(builder, node, (SSAPhiInstruction) def, exact);
      if (!arms.members().isEmpty()) return arms;
      if (arms.hasUnknown() && partial == null) partial = ShapeResult.unknown();
    }

    if (def == null) {
      // It's a parameter. Trace back to call sites.
      int paramPos = -1;
      for (int i = 0; i < node.getIR().getNumberOfParameters(); i++) {
        if (node.getIR().getParameter(i) == valueNumber) {
          paramPos = node.getMethod().isStatic() ? i : i - 1;
          break;
        }
      }

      if (paramPos >= -1) { // -1 is 'self'
        boolean callerUnknown = false;
        Set<List<Dimension<?>>> combinedRet = HashSetFactory.make();
        WorklistTypeResolver activeEngine = WorklistTypeResolver.active(builder);
        boolean replay = activeEngine != null && activeEngine.isReplaying();
        for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
            getCallerInvokes(builder, node)) {
          CGNode caller = callerInvoke.fst;
          SSAAbstractInvokeInstruction call = callerInvoke.snd;
          int argVn = -1;
          if (paramPos == -1) { // self
            argVn = call.getUse(0);
          } else if (call instanceof PythonInvokeInstruction) {
            // Try to find the argument index. This is simplified.
            if (paramPos + 1 < call.getNumberOfUses()) {
              argVn = call.getUse(paramPos + 1);
            }
          } else if (paramPos < call.getNumberOfUses()) {
            argVn = call.getUse(paramPos);
          }

          if (argVn != -1) {
            ShapeResult argShapes = this.getShapeResult(builder, caller, argVn, exact);
            // In exact mode an unresolvable caller marks the union's unknown remainder; the
            // default mode keeps the resolvable subset (wala/ML#716, wala/ML#718).
            if (argShapes.hasUnknown() && exact) callerUnknown = true;
            combinedRet.addAll(argShapes.members());
            if (replay) {
              int arg = argVn;
              LOGGER.fine(
                  () ->
                      "REPLAY caller arg v"
                          + arg
                          + " in "
                          + describe(caller)
                          + " => members="
                          + argShapes.members()
                          + ", unknown="
                          + argShapes.hasUnknown()
                          + ".");
            }
          }
        }
        if (!combinedRet.isEmpty()) return new ShapeResult(combinedRet, callerUnknown);

        // The runtime arguments did not resolve. For a Keras `call`'s first input, an explicitly
        // invoked `model.build(input_shape=(...))` with a resolvable literal declares the input
        // contract (built layers validate call inputs against the built shape), so seed the
        // parameter from it (wala/ML#717). The seed fires only on a provably final emptiness; a
        // possibly-interim observation defers it to the settlement pass (wala/ML#758).
        if (isObservationFinal(builder)) {
          Set<List<Dimension<?>>> contract =
              this.contractSeedForCallInput(builder, node, valueNumber);
          if (contract != null && !contract.isEmpty()) return ShapeResult.of(contract);
        }
        if (callerUnknown) partial = ShapeResult.unknown();
      }
    }

    // The value is untraceable (empty points-to set and no recoverable def/parameter chain). Floor
    // to ⊥ (not a tensor) rather than throwing: this preserves the behavior from when the throw was
    // caught upstream and treated as not-a-tensor, but removes the abort risk for any caller that
    // doesn't catch it. wala/ML#620, mirroring the non-aborting floors in wala/ML#604 and
    // wala/ML#611.
    // The exact-mode union stayed incomplete: the partial's resolvable members stand alongside
    // the unknown remainder (wala/ML#716, wala/ML#718).
    if (partial != null) return partial;
    LOGGER.fine(
        () ->
            "Could not trace shape for value number "
                + valueNumber
                + " in "
                + describe(node)
                + "; flooring to ⊥ (not a tensor). wala/ML#620.");
    return ShapeResult.bottom();
  }

  /**
   * Types a sequence concatenation, {@code literal + X} or {@code X + literal}, as a rank-1
   * sequence (wala/ML#907). The stage applies only when the factory has declined an {@link
   * ElementWiseOperation} dispatch for the binary operator because neither operand shows tensor
   * evidence ({@link TensorGeneratorFactory#isBinopWithoutTensorOperand}), so the {@code +} is
   * Python's list or tuple concatenation rather than a tensor op, and only when at least one
   * operand is a list or tuple literal whose own value shape resolves to rank 1, that is, a literal
   * of scalars.
   *
   * <p>The rank is forced by the scalar literal, not inferred from the other operand: a
   * concatenation that succeeds is a sequence whose elements include the literal's scalars, and
   * converting it to a tensor succeeds only if every element is a scalar, since a nested operand
   * would make the sequence ragged and the conversion raise. Conditional on the program converting
   * the value at all, the literal admits exactly one rank. The length is the sum of the operands'
   * lengths when both resolve to constants and {@link UnresolvedDim} otherwise: it is a fixed
   * runtime integer the analysis could not compute, never a runtime {@code None}. Recovering the
   * rank narrows what a consumer accepts, since an unknown rank suppresses a signature entirely, so
   * the claim must be true of every caller the program can make; it is, because any other value
   * would have failed the conversion the consumer performs.
   *
   * <p>The stage declines ({@code null}) when the operator is not {@code +}, the value's pointer
   * key is implicit (the gate cannot run), either operand carries tensor evidence, no operand is a
   * scalar-sequence literal, or the other operand resolves to members of some rank other than 1 (a
   * nested operand, whose conversion would raise; the ordinary pipeline's answer stands). It also
   * declines when a non-literal operand is the result of a call on a tensor-library value ({@link
   * TensorGeneratorFactory#isTensorLibraryCallResult}, wala/ML#911): Python tries the tensor's
   * {@code __radd__} before list concatenation, so {@code [1] + tf.unmodeled(...)} is a broadcast
   * add whose rank is the tensor's, and the forced-rank argument does not hold. Declining leaves
   * the prior bottom, which asserts nothing; that narrows the uncovered case to callers with no
   * library provenance the engine can see and does not close it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines the binary operator.
   * @param binop The binary operator instruction.
   * @param var The value's {@link PointsToSetVariable}, or {@code null} when its key is implicit.
   * @param exact Whether operand reads mark an unknown remainder (wala/ML#716); the result itself
   *     is never partial, since the rank is forced whatever the operand reads leave unresolved.
   * @return The rank-1 sequence's shapes, or {@code null} when the stage does not apply.
   */
  private ShapeResult shapeResultOfSequenceConcatenation(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSABinaryOpInstruction binop,
      PointsToSetVariable var,
      boolean exact) {
    if (binop.getOperator() != IBinaryOpInstruction.Operator.ADD || var == null) return null;
    if (!TensorGeneratorFactory.isBinopWithoutTensorOperand(var, builder, new DispatchPath()))
      return null;

    // Per operand, the candidate lengths of a resolved rank-1 sequence, or null when the operand
    // resolves to nothing. A literal operand must resolve; a non-literal one may not.
    boolean anyScalarLiteral = false;
    List<Set<Dimension<?>>> lengths = new ArrayList<>(2);
    for (int u = 0; u < 2; u++) {
      int operandVn = binop.getUse(u);
      // An ndarray's `shape`, a `tuple` or `list` of a literal, and a concatenation of either force
      // the rank as a literal of scalars does (wala/ML#1478).
      boolean literal = isFlatSequence(builder, node, operandVn, 0);
      if (!literal && TensorGeneratorFactory.isTensorLibraryCallResult(node, operandVn, builder))
        return null;
      Set<List<Dimension<?>>> members =
          this.getSequenceShapeResult(builder, node, operandVn, exact).members();
      Set<Dimension<?>> operandLengths = null;
      if (!members.isEmpty()) {
        // A resolved operand of any rank but 1 is not a flat sequence: a literal one is not the
        // scalar literal the rank argument needs, and any other one would make the conversion
        // raise. Either way the stage declines.
        for (List<Dimension<?>> member : members) if (member.size() != 1) return null;
        operandLengths = HashSetFactory.make();
        for (List<Dimension<?>> member : members) operandLengths.add(member.get(0));
      } else if (literal) return null;
      anyScalarLiteral |= literal;
      lengths.add(operandLengths);
    }
    if (!anyScalarLiteral) return null;

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    if (lengths.get(0) != null && lengths.get(1) != null)
      for (Dimension<?> left : lengths.get(0))
        for (Dimension<?> right : lengths.get(1))
          ret.add(
              List.of(
                  left instanceof NumericDim l && right instanceof NumericDim r
                      ? new NumericDim(l.value() + r.value())
                      : UnresolvedDim.INSTANCE));
    else ret.add(List.of(UnresolvedDim.INSTANCE));
    Set<List<Dimension<?>>> finalRet = ret;
    LOGGER.fine(
        () ->
            "Sequence concatenation: vn="
                + binop.getDef()
                + " in "
                + describe(node)
                + " is a rank-1 sequence "
                + finalRet
                + " (wala/ML#907).");
    return ShapeResult.of(ret);
  }

  /**
   * The shapes of a value read as a sequence an array is built of or a concatenation joins
   * (wala/ML#1478): an ndarray's {@code shape} is as long as the array's rank, and any other value
   * is read as {@link #getShapeResult(PropagationCallGraphBuilder, CGNode, int, boolean)} reads it.
   * The {@code shape} is a tuple of Python ints, not a tensor, so only these readers read its
   * length; the general read gives it no shape, and a slice of it or a parameter it is passed to is
   * typed as no tensor. A parameter every caller passes such a {@code shape} is read as those, as
   * the argument of {@code np.array} is where its summary allocates the array.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @param exact Whether the value is read exactly.
   * @return The value's shapes as a sequence.
   */
  protected ShapeResult getSequenceShapeResult(
      PropagationCallGraphBuilder builder, CGNode node, int vn, boolean exact) {
    int receiver = arrayShapeReceiver(builder, node, vn);
    if (receiver > 0) return this.shapeResultOfArrayShape(builder, node, receiver, exact);
    int position = vn > 0 && node.getIR() != null ? parameterPosition(node, vn) : Integer.MIN_VALUE;
    if (position >= 0) {
      List<Pair<CGNode, SSAAbstractInvokeInstruction>> callers = getCallerInvokes(builder, node);
      Set<List<Dimension<?>>> members = HashSetFactory.make();
      boolean unknown = false;
      boolean allShapes = !callers.isEmpty();
      for (Pair<CGNode, SSAAbstractInvokeInstruction> caller : callers) {
        int argument = callerArgumentValueNumber(caller.snd, position);
        int array = argument > 0 ? arrayShapeReceiver(builder, caller.fst, argument) : -1;
        if (array <= 0) {
          allShapes = false;
          break;
        }
        ShapeResult shape = this.shapeResultOfArrayShape(builder, caller.fst, array, exact);
        members.addAll(shape.members());
        unknown |= shape.hasUnknown();
      }
      if (allShapes) return new ShapeResult(members, unknown);
    }
    return this.getShapeResult(builder, node, vn, exact);
  }

  /**
   * The array whose {@code shape} attribute defines a value, when the value is such a read and the
   * receiver may only be ndarrays (wala/ML#1478). The attribute is a tuple of one Python int per
   * axis, which the builder allocates for points-to clients only (wala/ML#1159), so a shape reader
   * finds the read by its definition, not by its points-to set.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @return The receiver's value number, or {@code -1} when the value is no such read.
   */
  private static int arrayShapeReceiver(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0 || node.getDU() == null) return -1;
    if (!(node.getDU().getDef(vn) instanceof PythonPropertyRead read)) return -1;
    SymbolTable st = node.getIR().getSymbolTable();
    int member = read.getMemberRef();
    if (!st.isStringConstant(member) || !"shape".equals(st.getStringValue(member))) return -1;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> receivers =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef())));
    if (receivers == null || receivers.isEmpty()) return -1;
    for (InstanceKey receiver : receivers)
      if (!NumpyTypes.NDARRAY_TYPE.equals(receiver.concreteType().getReference())) return -1;
    return read.getObjectRef();
  }

  /**
   * The shape of an ndarray's {@code shape} attribute, a sequence as long as the array's rank (<a
   * href="https://github.com/wala/ML/issues/1478">wala/ML#1478</a>). An array of unknown rank gives
   * an unresolved length.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR holds the attribute read.
   * @param receiver The array's value number.
   * @param exact Whether the array is read exactly.
   * @return The attribute's shapes.
   */
  private ShapeResult shapeResultOfArrayShape(
      PropagationCallGraphBuilder builder, CGNode node, int receiver, boolean exact) {
    ShapeResult array = this.getShapeResult(builder, node, receiver, exact);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> member : array.members())
      ret.add(List.of(new NumericDim(member.size())));
    if (array.hasUnknown() || array.members().isEmpty()) ret.add(List.of(UnresolvedDim.INSTANCE));
    return ShapeResult.of(ret);
  }

  /**
   * The shapes of the value a list or tuple literal stores at an index, read in the literal's frame
   * (wala/ML#1478), for an element whose field no points-to set shows and that an integer index
   * ({@link #isIntegerIndex}) selects.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param literal The literal's allocation.
   * @param index The element's index.
   * @param exact Whether the element is read exactly.
   * @return The element's shapes, or {@code null} when the literal is no program display, writes
   *     the index more than once or not at all, or its value reads as nothing.
   */
  private Set<List<Dimension<?>>> storedElementShapes(
      PropagationCallGraphBuilder builder, AllocationSiteInNode literal, int index, boolean exact) {
    CGNode node = literal.getNode();
    if (node.getMethod().isWalaSynthetic() || node.getIR() == null || node.getDU() == null)
      return null;
    SSANewInstruction allocation = newInstructionOrNull(node.getIR(), literal.getSite());
    if (allocation == null) return null;
    SymbolTable st = node.getIR().getSymbolTable();
    int stored = -1;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(allocation.getDef());
        uses.hasNext(); ) {
      if (!(uses.next() instanceof PythonPropertyWrite write)
          || write.getObjectRef() != allocation.getDef()) continue;
      int member = write.getMemberRef();
      if (member <= 0 || !st.isConstant(member)) return null;
      Long value = integralValue(st.getConstantValue(member));
      if (value != null && value == index) {
        if (stored > 0) return null;
        stored = write.getValue();
      }
    }
    if (stored <= 0) return null;
    // Only an element an integer index selects, as an unpacked value is, is read this way; another
    // subscript's reading is not consulted here (wala/ML#1478).
    if (!(node.getDU().getDef(stored) instanceof PythonPropertyRead selection)
        || !isIntegerIndex(builder, node, selection.getMemberRef())) return null;
    ShapeResult element;
    try {
      element = this.getShapeResult(builder, node, stored, exact);
    } catch (IllegalArgumentException e) {
      return null;
    }
    // A partial element falls back to the field's read, which marks the union's remainder.
    return element.members().isEmpty() || element.hasUnknown() ? null : element.members();
  }

  /**
   * Whether an index is an integer: an integer constant, or a value whose points-to set holds only
   * integer constants and the key of a Python {@code int} of unknown value, as a {@code range}
   * loop's index does (wala/ML#1478). A {@code bool} is no index here.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param node The {@link CGNode} whose IR holds the index.
   * @param vn The index's value number.
   * @return {@code true} iff the index is an integer.
   */
  private static boolean isIntegerIndex(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return false;
    SymbolTable st = node.getIR().getSymbolTable();
    if (st.isConstant(vn)) return integralValue(st.getConstantValue(vn)) != null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts)
      if (!(ik instanceof ConstantKey<?> constant && integralValue(constant.getValue()) != null)
          && !(isPythonScalarKey(ik)
              && PythonTypes.PYTHON_INT.equals(ik.concreteType().getReference()))) return false;
    return true;
  }

  /**
   * Whether a field holds the key of a Python number of unknown value, which a value reader leaves
   * out (wala/ML#1478).
   *
   * @param pointerAnalysis The pointer analysis.
   * @param field The field's pointer key.
   * @return {@code true} iff the field holds such a key.
   */
  private static boolean holdsPythonScalarNumber(
      PointerAnalysis<InstanceKey> pointerAnalysis, PointerKey field) {
    OrdinalSet<InstanceKey> pts = pointerAnalysis.getPointsToSet(field);
    if (pts == null) return false;
    for (InstanceKey ik : pts)
      if (isPythonScalarKey(ik) && PythonTypes.isNumeric(ik.concreteType().getReference()))
        return true;
    return false;
  }

  /**
   * Whether a field holds Python numbers alone: its points-to set, read without the client-only
   * mask, is non-empty and holds only numeric constants and the keys of numbers of unknown value
   * (wala/ML#1148, wala/ML#1478). A value reader leaves those keys out, so such an element, as one
   * a {@code tuple} call copies from a list of a computed number, reads as nothing without this.
   *
   * @param pointerAnalysis The pointer analysis.
   * @param field The field's pointer key.
   * @return {@code true} iff the field holds such numbers only.
   */
  private static boolean holdsPythonNumbersOnly(
      PointerAnalysis<InstanceKey> pointerAnalysis, PointerKey field) {
    OrdinalSet<InstanceKey> pts = pointerAnalysis.getPointsToSet(field);
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts)
      if (!(ik instanceof ConstantKey<?> constant && constant.getValue() instanceof Number)
          && !(isPythonScalarKey(ik) && PythonTypes.isNumeric(ik.concreteType().getReference())))
        return false;
    return true;
  }

  /**
   * Whether a value is a sequence whose elements the program fixes as a literal's are, so that a
   * concatenation with it is flat (wala/ML#907, wala/ML#1478): a list or tuple literal, an
   * ndarray's {@code shape}, a call of {@code tuple} or {@code list} on a literal, or a
   * concatenation with one of these. Whether a literal's elements are scalars is the caller's check
   * of its shapes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @param depth The concatenations already followed, bounded.
   * @return {@code true} iff the value is such a sequence.
   */
  private static boolean isFlatSequence(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int depth) {
    if (vn <= 0 || depth > 8) return false;
    if (isSequenceLiteral(node, vn) || arrayShapeReceiver(builder, node, vn) > 0) return true;
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSABinaryOpInstruction binop
        && binop.getOperator() == IBinaryOpInstruction.Operator.ADD)
      return isFlatSequence(builder, node, binop.getUse(0), depth + 1)
          || isFlatSequence(builder, node, binop.getUse(1), depth + 1);
    if (def instanceof PythonInvokeInstruction call
        && call.getNumberOfPositionalParameters() == 2
        && call.getNumberOfKeywordParameters() == 0
        && isSequenceLiteral(node, call.getUse(1))) {
      Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
      if (targets.isEmpty()) return false;
      for (CGNode target : targets) {
        String type = target.getMethod().getDeclaringClass().getName().toString();
        if (!type.equals("Lwala/builtin/tuple") && !type.equals("Lwala/builtin/list")) return false;
      }
      return true;
    }
    return false;
  }

  /**
   * Whether a value is defined by a list or tuple literal's allocation.
   *
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number.
   * @return {@code true} iff {@code vn}'s def allocates a {@code list} or {@code tuple}.
   */
  private static boolean isSequenceLiteral(CGNode node, int vn) {
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof SSANewInstruction alloc)) return false;
    TypeReference allocated = alloc.getNewSite().getDeclaredType();
    return allocated.equals(list) || allocated.equals(tuple);
  }

  /**
   * Reads a φ's arms directly and unions them, pruning an arm whose governing branch is
   * constant-decidable against its edge (wala/ML#746); see the φ stage of {@link #getShapeResult}
   * for why the arms are read rather than the points-to union (wala/ML#739).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the φ.
   * @param phi The φ.
   * @param exact Whether the read is exact.
   * @return The feasible arms' union; ⊥ when no arm contributes and none is unknown.
   */
  private ShapeResult shapeResultOfPhiArms(
      PropagationCallGraphBuilder builder, CGNode node, SSAPhiInstruction phi, boolean exact) {
    boolean engineActive = WorklistTypeResolver.active(builder) != null;
    boolean armUnknown = false;
    Set<List<Dimension<?>>> armMembers = HashSetFactory.make();
    for (int i = 0; i < phi.getNumberOfUses(); i++) {
      int useVn = phi.getUse(i);
      if (useVn <= 0) {
        armUnknown = true;
        continue;
      }
      if (Boolean.FALSE.equals(computePhiArmFeasibility(builder, node, phi, i))) {
        final int arm = i;
        LOGGER.fine(
            () ->
                "Pruning infeasible arm "
                    + arm
                    + " (vn "
                    + useVn
                    + ") of the phi for vn "
                    + phi.getDef()
                    + " in "
                    + describe(node)
                    + " (wala/ML#746).");
        continue;
      }
      ShapeResult armResult;
      try {
        armResult = this.getShapeResult(builder, node, useVn, exact);
      } catch (IllegalArgumentException e) {
        armUnknown = true;
        continue;
      }
      // Under the engine a ⊥ arm read is still converging or holds no tensor; it contributes
      // nothing, and the pure-cycle promotion turns a finally-baseless arm into the marked ⊤,
      // which arrives here as hasUnknown on re-evaluation (wala/ML#758 clause 3). A mark taken
      // from an interim ⊥ would survive the join permanently. Outside the engine a ⊥ read is
      // final, so it keeps the conservative mark.
      if (armResult.hasUnknown() || (!engineActive && armResult.isBottom())) armUnknown = true;
      armMembers.addAll(armResult.members());
    }
    return new ShapeResult(armMembers, armUnknown);
  }

  /**
   * Reads a φ's feasible arms when at least one arm prunes (wala/ML#746): each arm whose governing
   * branch is constant-decidable against its edge drops, and the remaining arms' shape reads union.
   * Returns {@code null} when no arm prunes, so the caller's ordinary pipeline (whose points-to
   * stage sees the both-arms union) applies unchanged.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the φ.
   * @param phi The φ instruction.
   * @param exact Whether an unresolvable arm marks the unknown remainder.
   * @return The feasible arms' union, or {@code null} when no arm prunes.
   */
  private ShapeResult shapeResultOfFeasibleArms(
      PropagationCallGraphBuilder builder, CGNode node, SSAPhiInstruction phi, boolean exact) {
    boolean engineActive = WorklistTypeResolver.active(builder) != null;
    boolean pruned = false;
    boolean armUnknown = false;
    Set<List<Dimension<?>>> armMembers = HashSetFactory.make();
    for (int i = 0; i < phi.getNumberOfUses(); i++) {
      int useVn = phi.getUse(i);
      if (useVn <= 0) {
        armUnknown = true;
        continue;
      }
      if (Boolean.FALSE.equals(computePhiArmFeasibility(builder, node, phi, i))) {
        final int arm = i;
        LOGGER.fine(
            () ->
                "Pruning infeasible arm "
                    + arm
                    + " (vn "
                    + useVn
                    + ") of the phi defining vn "
                    + phi.getDef()
                    + " in "
                    + describe(node)
                    + " (wala/ML#746).");
        pruned = true;
        continue;
      }
      ShapeResult armResult;
      try {
        armResult = this.getShapeResult(builder, node, useVn, exact);
      } catch (IllegalArgumentException e) {
        armUnknown = true;
        continue;
      }
      // Same ⊥-arm convention as the unpruned φ union: under the engine a ⊥ read contributes
      // nothing and the pure-cycle promotion marks finally-baseless arms; outside the engine the
      // final ⊥ keeps the conservative mark (wala/ML#758 clause 3).
      if (armResult.hasUnknown() || (!engineActive && armResult.isBottom())) armUnknown = true;
      armMembers.addAll(armResult.members());
    }
    if (!pruned) return null;
    if (armMembers.isEmpty())
      // With no members, an unknown-marked arm set is the answered ⊤; an all-⊥ arm set under the
      // engine is the ⊥ that ascends when the arms resolve (wala/ML#758 clause 3).
      return armUnknown || !engineActive ? ShapeResult.unknown() : ShapeResult.bottom();
    return new ShapeResult(armMembers, armUnknown);
  }

  /**
   * Decides a basic block's feasibility from the governing branches above it: the block is
   * decidably dead when no path of normal edges that may be taken reaches it from a block that
   * runs. The entry block runs, and so does a block with no normal predecessor: a block reached
   * over an exceptional edge alone has none, so a handler is never decided dead by the guards above
   * the call that may throw into it. An edge is never taken when its source ends with a branch that
   * folds to the other successor (the wala/ML#746 comparison fold, per node, so a parameter bound
   * to one string constant in this node's context decides an {@code if mode == "..."} arm).
   *
   * <p>A block of an arm that is never taken is dead wherever it is in the arm (<a
   * href="https://github.com/wala/ML/issues/1316">wala/ML#1316</a>): a block after a branch inside
   * the arm has joined, and a block of a loop inside the arm, are reached from the arm's own blocks
   * alone. A loop's back edge keeps a block only when another edge has reached the loop.
   *
   * <p>The verdicts are memoized per builder by node: the analysis's passes over every block of
   * every node ask about each block several times (wala/ML#1132), and one walk decides every block
   * of a node. The verdicts depend on the builder's final pointer analysis, the node, and the shape
   * reads of the rank and {@code len} folds the branch folds may make. Those reads are settled when
   * the engine's passes ask, after resolution; a walk during which a fold declined on an interim
   * read is not memoized, so the node's verdicts are recomputed on the next ask.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR contains the block.
   * @param block The block.
   * @return {@link Boolean#FALSE} iff the block is decidably dead; {@code null} otherwise (kept).
   */
  static Boolean computeBlockFeasibility(
      PropagationCallGraphBuilder builder, CGNode node, ISSABasicBlock block) {
    // A block the call-graph builder deferred, in an arm a guard rules out, added no constraints
    // (wala/ML#1256).
    if (builder instanceof PythonSSAPropagationCallGraphBuilder python
        && python.isDeferred(node, block)) return Boolean.FALSE;
    // Under a phi fold, the fold's cycle break can make the walk's branch folds answer differently
    // than a fresh walk would, so such a verdict is neither read from nor written to the memo.
    if (!PHI_FOLD_ON_STACK.get().isEmpty()) {
      noteGuardDecision();
      return walkBlockFeasibility(builder, node).get(block.getNumber()) ? Boolean.FALSE : null;
    }
    BlockFeasibilities feasibilities =
        BLOCK_FEASIBILITIES.computeIfAbsent(builder, b -> new BlockFeasibilities());
    // The lock is held across the walk's shape reads. The engine's passes ask from one thread, so
    // it guards the memo's map only; passes asking in parallel would serialize their walks on it.
    synchronized (feasibilities) {
      BitSet dead = feasibilities.deadBlocks.get(node);
      if (dead == null) {
        int declinesBefore = interimGuardDeclines();
        dead = walkBlockFeasibility(builder, node);
        feasibilities.walks++;
        // A fold declined on an interim read, so the verdicts hold for this resolution only.
        if (interimGuardDeclines() == declinesBefore) feasibilities.deadBlocks.put(node, dead);
      }
      return dead.get(block.getNumber()) ? Boolean.FALSE : null;
    }
  }

  /**
   * The block-feasibility verdicts of one builder's analysis, and the number of walks that computed
   * them (wala/ML#1132).
   */
  static final class BlockFeasibilities {

    /** Each walked node's decidably dead blocks, by block number. */
    final Map<CGNode, BitSet> deadBlocks = HashMapFactory.make();

    /** The number of walks {@link #computeBlockFeasibility} made. */
    int walks;
  }

  /**
   * Per builder, the memoized verdicts of {@link #computeBlockFeasibility}. The values hold the
   * builder's nodes, which keep the weak key reachable, so {@link #clearCaches} removes the entry.
   */
  static final Map<PropagationCallGraphBuilder, BlockFeasibilities> BLOCK_FEASIBILITIES =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The walk behind {@link #computeBlockFeasibility}, unmemoized: forward from the entry block and
   * from each block with no normal predecessor, over every normal edge that does not fold to not
   * taken. The blocks it does not reach are the decidably dead ones.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} to walk, which has an IR.
   * @return The numbers of the node's decidably dead blocks.
   */
  static BitSet walkBlockFeasibility(PropagationCallGraphBuilder builder, CGNode node) {
    BitSet dead = new BitSet();
    SSACFG cfg = node.getIR().getControlFlowGraph();
    BitSet live = new BitSet();
    // A worklist, not a recursion: a body of a few thousand sequential branches is a path of as
    // many blocks (wala/ML#981).
    Deque<ISSABasicBlock> work = new ArrayDeque<>();
    for (ISSABasicBlock block : cfg)
      if (block.isEntryBlock() || cfg.getNormalPredecessors(block).isEmpty()) {
        live.set(block.getNumber());
        work.push(block);
      }
    while (!work.isEmpty()) {
      ISSABasicBlock block = work.pop();
      for (ISSABasicBlock successor : cfg.getNormalSuccessors(block)) {
        if (live.get(successor.getNumber())
            || Boolean.FALSE.equals(
                decideEdgeFromBranchBlock(builder, node, cfg, block, successor)))
          continue; // Reached already, or over an edge that is never taken.
        live.set(successor.getNumber());
        work.push(successor);
      }
    }
    for (ISSABasicBlock block : cfg) if (!live.get(block.getNumber())) dead.set(block.getNumber());
    return dead;
  }

  /**
   * Decides a φ arm's feasibility from its governing branch condition (wala/ML#746): when the arm's
   * incoming edge is controlled by a conditional branch whose comparison folds to a constant in
   * this node's context, the runtime takes exactly one edge, and the other arm prunes. Recognizes
   * the triangle and diamond forms: the arm's predecessor block either ends with the governing
   * branch itself or is the sole successor of a block that does.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR contains the φ.
   * @param phi The φ instruction.
   * @param armIndex The arm's use index, positionally matching the merge block's predecessor order.
   * @return {@link Boolean#FALSE} iff the arm is decidably infeasible; {@link Boolean#TRUE} when
   *     decidably taken; {@code null} when undecidable (the arm is kept).
   */
  static Boolean computePhiArmFeasibility(
      PropagationCallGraphBuilder builder, CGNode node, SSAPhiInstruction phi, int armIndex) {
    IR ir = node.getIR();
    if (ir == null) return null;
    SSACFG cfg = ir.getControlFlowGraph();

    // Locate the φ's merge block. Match by def value number rather than object identity: the φ
    // handed in may be a distinct instance from the one in this IR's blocks (it can arrive from a
    // DefUse built over a different IR snapshot for the same node), and an identity compare then
    // silently misses, leaving merge null and reporting a lookup failure as undecidability
    // (wala/ML#900). Regression coverage for this match is thin: the minimal in-module fixtures do
    // not reproduce the snapshot mismatch (their DefUse and IR agree), so the ONLY test that fails
    // if this reverts to `== phi` is the whole-project testNlpgnnFullEinsumViaMatmul, which runs in
    // a sharded job rather than the main build. Do not revert this to identity on the strength of a
    // green module run.
    ISSABasicBlock merge = null;
    for (ISSABasicBlock block : cfg) {
      for (Iterator<SSAPhiInstruction> it = block.iteratePhis(); it.hasNext(); )
        if (it.next().getDef() == phi.getDef()) {
          merge = block;
          break;
        }
      if (merge != null) break;
    }
    if (merge == null) return null;

    // The i-th φ use corresponds to the i-th predecessor in iteration order.
    List<ISSABasicBlock> preds = new ArrayList<>();
    for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(merge); it.hasNext(); )
      preds.add(it.next());
    if (armIndex >= preds.size()) return null;
    ISSABasicBlock armPred = preds.get(armIndex);

    // The governing branch either ends the arm's predecessor (the skip edge of a triangle) or
    // heads the chain of blocks the arm runs through. An arm with several calls spans several
    // blocks, since each call ends one, so walk up the chain while each block has exactly one
    // predecessor: every block on it runs iff the chain's first edge is taken, and the first
    // block reached that ends with a conditional branch governs that edge.
    Boolean viaOwn = decideEdgeFromBranchBlock(builder, node, cfg, armPred, merge);
    if (viaOwn != null) return viaOwn;
    ISSABasicBlock current = armPred;
    Set<ISSABasicBlock> visited = HashSetFactory.make();
    while (visited.add(current)) {
      List<ISSABasicBlock> currentPreds = new ArrayList<>();
      for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(current); it.hasNext(); )
        currentPreds.add(it.next());
      if (currentPreds.size() != 1) return null;
      ISSABasicBlock pred = currentPreds.get(0);
      if (endsWithConditionalBranch(pred))
        return decideEdgeFromBranchBlock(builder, node, cfg, pred, current);
      current = pred;
    }
    return null;
  }

  /**
   * Whether a block ends with a conditional branch.
   *
   * @param block The block.
   * @return {@code true} iff the block is non-empty and its last instruction is an {@link
   *     SSAConditionalBranchInstruction}.
   */
  private static boolean endsWithConditionalBranch(ISSABasicBlock block) {
    return block.getLastInstructionIndex() >= 0
        && block.getLastInstructionIndex() >= block.getFirstInstructionIndex()
        && block.getLastInstruction() instanceof SSAConditionalBranchInstruction;
  }

  /**
   * Decides whether the edge from the given block to the given successor is taken at runtime, when
   * the block ends with a conditional branch whose comparison folds to a constant.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR contains the blocks.
   * @param cfg The control-flow graph.
   * @param block The candidate branch block.
   * @param successor The edge's target block.
   * @return Whether the runtime takes the edge, or {@code null} when the block does not end with a
   *     decidable two-way conditional branch over the successor.
   */
  private static Boolean decideEdgeFromBranchBlock(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSACFG cfg,
      ISSABasicBlock block,
      ISSABasicBlock successor) {
    // An empty block (entry, exit, or a synthesized pass-through) has no last instruction, and
    // SSACFG's accessor indexes out of bounds rather than answering null.
    if (block.getLastInstructionIndex() < 0
        || block.getLastInstructionIndex() < block.getFirstInstructionIndex()) return null;
    SSAInstruction last = block.getLastInstruction();
    if (!(last instanceof SSAConditionalBranchInstruction)) return null;
    SSAConditionalBranchInstruction branch = (SSAConditionalBranchInstruction) last;

    Collection<ISSABasicBlock> successors = cfg.getNormalSuccessors(block);
    if (successors.size() != 2 || !successors.contains(successor)) return null;

    Boolean condition = evaluateBranchComparison(builder, node, branch);
    if (condition == null) return null;

    // The branch jumps to its target when the comparison holds; otherwise it falls through.
    ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
    if (target == null) return null;
    boolean edgeIsTarget = target.equals(successor);
    return condition == edgeIsTarget;
  }

  /**
   * Folds a conditional branch's comparison to a constant when both sides resolve: the branch
   * compares its condition value against a constant (typically {@code 0}), and the condition value
   * is either itself a resolvable constant or a comparison binop over resolvable constants.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR contains the branch.
   * @param branch The conditional branch.
   * @return The comparison's outcome, or {@code null} when either side does not fold.
   */
  private static Boolean evaluateBranchComparison(
      PropagationCallGraphBuilder builder, CGNode node, SSAConditionalBranchInstruction branch) {
    return evaluateBranchComparison(builder, node, branch, Collections.emptyMap());
  }

  /**
   * Environment-aware variant of {@link #evaluateBranchComparison(PropagationCallGraphBuilder,
   * CGNode, SSAConditionalBranchInstruction)} (wala/ML#746): the environment supplies per-call-site
   * constants for parameter value numbers, taking precedence over the node's points-to union.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR contains the branch.
   * @param branch The conditional branch.
   * @param env Per-call-site constants keyed by value number.
   * @return The comparison's outcome, or {@code null} when either side does not fold.
   */
  private static Boolean evaluateBranchComparison(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAConditionalBranchInstruction branch,
      Map<Integer, Object> env) {
    Object left = resolveComparableConstant(builder, node, branch.getUse(0), env);
    // An unresolved left operand leaves the comparison undecided whatever the right one resolves
    // to, so a read after the analysis does not resolve it, which can read shapes (wala/ML#1186).
    // Under the resolver it is still resolved, as its reads register the dependency edges cycle
    // detection relies on.
    if (left == null && afterAnalysisShortcuts && WorklistTypeResolver.active(builder) == null) {
      AFTER_ANALYSIS_SKIPS.incrementAndGet();
      LOGGER.finer(
          () ->
              "Branch comparison undecided in "
                  + describe(node)
                  + ": use "
                  + branch.getUse(0)
                  + " does not resolve.");
      return null;
    }
    Object right = resolveComparableConstant(builder, node, branch.getUse(1), env);
    if (left == null || right == null) {
      LOGGER.finer(
          () ->
              "Branch comparison undecided in "
                  + describe(node)
                  + ": uses "
                  + branch.getUse(0)
                  + " -> "
                  + left
                  + ", "
                  + branch.getUse(1)
                  + " -> "
                  + right
                  + ".");
      return null;
    }
    // A dtype tested for truth, as `if x.dtype:`, is unequal to the zero the branch tests it
    // against, and every NumPy and TensorFlow dtype is true. The front end compares a condition's
    // value with zero alone, so no branch compares two dtypes.
    if (!(branch.getOperator() instanceof IConditionalBranchInstruction.Operator)) return null;
    // The branch tests its condition's truth against zero, and `None` is false, as zero is
    // (wala/ML#1416). A comparison in the program, `x == 0`, is folded with the binops below,
    // where `None` equals no number.
    Object condition = left == NONE ? Integer.valueOf(0) : left;
    Object zero = right == NONE ? Integer.valueOf(0) : right;
    switch ((IConditionalBranchInstruction.Operator) branch.getOperator()) {
      case EQ:
        return constantsEqual(condition, zero);
      case NE:
        return !constantsEqual(condition, zero);
      default:
        return null;
    }
  }

  /**
   * Resolves a value number to a comparable constant: a symbol-table constant, a points-to set
   * holding a single {@link ConstantKey}, or a comparison binop over resolvable constants (folded
   * to {@code 1} or {@code 0}, matching the branch encoding of Python booleans).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value number.
   * @return The constant, or {@code null} when the value does not fold.
   */
  private Object resolveComparableConstant(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    return resolveComparableConstant(builder, node, vn, Collections.emptyMap());
  }

  /**
   * Environment-aware variant of {@link #resolveComparableConstant(PropagationCallGraphBuilder,
   * CGNode, int)} (wala/ML#746): a value number bound in the environment resolves to its
   * per-call-site constant before any other source.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to constant lookup.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value number.
   * @param env Per-call-site constants keyed by value number.
   * @return The constant, or {@code null} when the value does not fold.
   */
  private static Object resolveComparableConstant(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Map<Integer, Object> env) {
    return resolveComparableConstant(builder, node, vn, env, HashSetFactory.make());
  }

  /**
   * Whether a node is a module's own body, the code a script runs at its top level, rather than a
   * function or method defined in it.
   *
   * @param node The node.
   * @return Whether the node's method is a script's top-level body.
   */
  private static boolean isModuleBody(CGNode node) {
    String name = node.getMethod().getDeclaringClass().getName().toString();
    return name.startsWith("Lscript ") && name.endsWith(".py");
  }

  /**
   * The receiver of a read of a value's static shape: of its {@code shape} attribute, or of a call
   * of its {@code get_shape} method with no argument, which returns what the attribute reads (<a
   * href="https://github.com/wala/ML/issues/1280">wala/ML#1280</a>). The test is by name, as the
   * attribute's is, so it also answers for a receiver whose points-to set is empty. A call with a
   * target other than the tensor method's summary, such as a program's own {@code get_shape}
   * method, is not that form, and is left to the readings of a call to program code.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the call.
   * @param node The {@link CGNode} whose IR holds the read.
   * @param def The instruction defining the value read, or {@code null}.
   * @return The receiver's value number, or {@code -1} when {@code def} is neither form.
   */
  private static int staticShapeReadReceiver(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction def) {
    if (node.getIR() == null || node.getDU() == null) return -1;
    SymbolTable st = node.getIR().getSymbolTable();
    if (def instanceof PythonPropertyRead read)
      return st.isStringConstant(read.getMemberRef())
              && "shape".equals(st.getStringValue(read.getMemberRef()))
          ? read.getObjectRef()
          : -1;
    if (def instanceof PythonInvokeInstruction call
        && call.getNumberOfUses() == 1
        && node.getDU().getDef(call.getUse(0)) instanceof PythonPropertyRead method
        && st.isStringConstant(method.getMemberRef())
        && "get_shape".equals(st.getStringValue(method.getMemberRef()))
        && (builder.getCallGraph().getPossibleTargets(node, call.getCallSite()).isEmpty()
            || callsOnly(builder, node, call, TensorFlowTypes.STATIC_TENSOR_SHAPE_GET_SHAPE)))
      return method.getObjectRef();
    return -1;
  }

  /**
   * Whether every target of a call is the summary of the given type.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the call.
   * @param node The caller.
   * @param call The call.
   * @param type The summary's type.
   * @return Whether the call has targets and each is that summary or a trampoline into it.
   */
  private static boolean callsOnly(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      TypeReference type) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    return !targets.isEmpty()
        && targets.stream()
            .allMatch(t -> sanitize(t.getMethod().getDeclaringClass().getReference()).equals(type));
  }

  /**
   * Attribute names whose reading signals that a program's module code may run in graph mode, where
   * {@code tf.executing_eagerly()} is {@code False} (wala/ML#1110):
   *
   * <ul>
   *   <li>{@code disable_eager_execution} and {@code disable_v2_behavior} switch the whole program.
   *   <li>{@code as_default} enters a graph, as {@code with tf.Graph().as_default():} does.
   *   <li>{@code enable_eager_execution}, {@code placeholder} and {@code Session} mark a program
   *       written for TensorFlow 1, whose default is graph mode.
   * </ul>
   *
   * <p>The test is by name, so it also catches a call the analysis does not model, and a stray name
   * costs only precision.
   */
  private static final Set<String> GRAPH_MODE_ATTRIBUTES =
      Set.of(
          "disable_eager_execution",
          "disable_v2_behavior",
          "as_default",
          "enable_eager_execution",
          "placeholder",
          "Session");

  /** Per builder, whether the program reads any of {@link #GRAPH_MODE_ATTRIBUTES}. */
  private static final Map<PropagationCallGraphBuilder, Boolean> MAY_RUN_IN_GRAPH_MODE =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Whether the program's module code may run in graph mode: whether any program node reads an
   * attribute named in {@link #GRAPH_MODE_ATTRIBUTES}. The answer is for the whole program, since a
   * switch's reach depends on an order or a scope the branch fold does not track. A module imported
   * from inside a {@code tf.function} also runs in graph mode, which this does not detect.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph holds the program.
   * @return Whether a graph-mode switch is present.
   */
  private static boolean mayRunInGraphMode(PropagationCallGraphBuilder builder) {
    return MAY_RUN_IN_GRAPH_MODE.computeIfAbsent(
        builder,
        b -> {
          for (CGNode n : b.getCallGraph()) {
            if (!n.getMethod().getDeclaringClass().getName().toString().startsWith("Lscript ")
                || n.getIR() == null) continue;
            SymbolTable st = n.getIR().getSymbolTable();
            for (SSAInstruction instruction : n.getIR().getInstructions()) {
              String name = null;
              if (instruction instanceof SSAGetInstruction get)
                name = get.getDeclaredField().getName().toString();
              else if (instruction instanceof PythonPropertyRead read
                  && st.isStringConstant(read.getMemberRef()))
                name = st.getStringValue(read.getMemberRef());
              if (name != null && GRAPH_MODE_ATTRIBUTES.contains(name)) return true;
            }
          }
          return false;
        });
  }

  /** The phi folds on this thread's stack, breaking the guard-evaluates-its-own-phi cycle. */
  static final ThreadLocal<Set<Pair<CGNode, Integer>>> PHI_FOLD_ON_STACK =
      ThreadLocal.withInitial(HashSetFactory::make);

  private static Object resolveComparableConstant(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Map<Integer, Object> env,
      Set<Integer> visited) {
    if (vn <= 0 || node.getIR() == null || !visited.add(vn)) return null;
    if (env.containsKey(vn)) return env.get(vn);
    SymbolTable st = node.getIR().getSymbolTable();
    if (st.isConstant(vn)) return constantValueOf(st.getConstantValue(vn));

    SSAInstruction def = node.getDU().getDef(vn);

    // TensorFlow 2 runs a module's own body eagerly, so `tf.executing_eagerly()` there is `True`;
    // inside a function the call may run under `tf.function`, where it is `False`, and a program
    // that switches to graph mode makes it `False` in its module body too, so both are left
    // undecided (wala/ML#1110).
    if (def instanceof SSAAbstractInvokeInstruction call
        && isModuleBody(node)
        && callsOnly(builder, node, call, TensorFlowTypes.EXECUTING_EAGERLY_TYPE)
        && !mayRunInGraphMode(builder)) return 1;

    // A phi merges its predecessors' values, and its points-to union UNDER-represents them when
    // an arm's producer mints no instance key (wala/ML#805: a comparison result contributes
    // NOTHING rather than an unknown), so the singleton fallback below would read half a phi as
    // the whole value and decide a guard from it — pruning a branch the program runs
    // (wala/ML#832). A phi folds over its FEASIBLE arms (the wala/ML#746 machinery: control flow
    // picks one arm of a short-circuit merge, which is what makes such a guard decidable), all of
    // which must fold to the same constant; the fallback never applies to a phi.
    if (def instanceof SSAPhiInstruction phi) {
      Pair<CGNode, Integer> frame = Pair.make(node, vn);
      Set<Pair<CGNode, Integer>> onStack = PHI_FOLD_ON_STACK.get();
      // The feasibility check evaluates governing branches through this resolver with fresh
      // state, so a phi reachable from its own guard must break the cycle here.
      if (!onStack.add(frame)) {
        FOLD_REENTRIES.get()[0]++;
        noteGuardDecision();
        return null;
      }
      try {
        Object agreed = null;
        boolean any = false;
        for (int i = 0; i < phi.getNumberOfUses(); i++) {
          if (Boolean.FALSE.equals(computePhiArmFeasibility(builder, node, phi, i))) continue;
          Object operand = resolveComparableConstant(builder, node, phi.getUse(i), env, visited);
          if (operand == null) return null;
          if (any && !constantsEqual(agreed, operand)) return null;
          agreed = operand;
          any = true;
        }
        return any ? agreed : null;
      } finally {
        onStack.remove(frame);
      }
    }

    if (def instanceof SSABinaryOpInstruction) {
      SSABinaryOpInstruction binop = (SSABinaryOpInstruction) def;
      if (!(binop.getOperator() instanceof CAstBinaryOp)) return null;
      if (isLoweredLoopTest(node, binop)) return null;
      // A size read off a static shape whose every axis is known is never `None` (wala/ML#1399).
      Integer noneTest = resolveNoneTestOfKnownSize(builder, node, binop);
      if (noneTest != null) return noneTest;
      Object left = resolveComparableConstant(builder, node, binop.getUse(0), env, visited);
      Object right = resolveComparableConstant(builder, node, binop.getUse(1), env, visited);
      if (left == null || right == null) return null;
      if (left instanceof DTypeConstant || right instanceof DTypeConstant)
        return compareDTypes(left, right, (CAstBinaryOp) binop.getOperator());
      Boolean outcome;
      switch ((CAstBinaryOp) binop.getOperator()) {
        case EQ:
        case STRICT_EQ:
          outcome = constantsEqual(left, right);
          break;
        case NE:
        case STRICT_NE:
          outcome = !constantsEqual(left, right);
          break;
        case LT:
          outcome = compareNumbers(left, right, -1);
          break;
        case GT:
          outcome = compareNumbers(left, right, 1);
          break;
        case LE:
          outcome = negate(compareNumbers(left, right, 1));
          break;
        case GE:
          outcome = negate(compareNumbers(left, right, -1));
          break;
        default:
          return null;
      }
      return outcome == null ? null : (outcome ? 1 : 0);
    }

    // A rank predicate `x.shape.ndims` / `x.shape.rank` folds to the base tensor's statically-known
    // rank (wala/ML#882): guards like `if x.shape.ndims == 2:` decide when `x`'s rank is known, and
    // the infeasible arm otherwise contributes a spurious member. This reads the rank from the
    // operand node-intrinsically, so it serves both the wala/ML#746 return-arm fold and the
    // wala/ML#763 phi-arm fold; the latter is what removes the spurious member (the crf-layer group
    // of wala/ML#876).
    if (def instanceof PythonPropertyRead) {
      Integer rank = resolveRankPredicate(builder, node, (PythonPropertyRead) def);
      if (rank != null) return rank;
    }

    // A dtype predicate `x.dtype` folds to the base's one dtype (wala/ML#1053), so a conversion
    // guarded by `if x.dtype == np.float64:` is dead for an argument that is never float64.
    if (def instanceof PythonPropertyRead) {
      DType dtype = resolveDTypePredicate(builder, node, (PythonPropertyRead) def);
      if (dtype != null) return new DTypeConstant(dtype);
    }

    // A `len(v)` over a shape vector folds to the vector's common rank, as a rank predicate does:
    // the matrix round trip's guards `if len(tensor.shape) == 0:` and `if len(orig_shape_list) ==
    // 2:` decide when the vector's rank is known, and the infeasible arm otherwise returns the
    // input, or the flattened matrix, as the round trip's result, a member a layer loop then
    // carries into every later layer's input (wala/ML#1020).
    if (def instanceof PythonInvokeInstruction invoke) {
      Integer rank = resolveLenOfShapeVector(builder, node, invoke);
      if (rank != null) return rank;
    }

    // `not xs` of a list that is empty whenever the test runs is `True` (wala/ML#1399), so a guard
    // `if not xs: return` over a list whose every append is in a dead arm decides.
    if (def instanceof SSAUnaryOpInstruction not
        && not.getOpcode() == IUnaryOpInstruction.Operator.NEG
        && isEmptyListWhenRead(builder, node, not.getUse(0))) return 1;

    // A type test, `isinstance(x, list)` or `tf.is_tensor(x)`, folds when the objects `x` may be
    // that reach it decide it (wala/ML#1053), so a conversion guarded by it is dead for an argument
    // of another type, and so is the fall-through of a chain of tests that catch every object.
    if (def instanceof PythonInvokeInstruction invoke) {
      Integer instance = TypeTests.resolve(builder, node, invoke);
      if (instance != null) return instance;
    }

    // `not` of a type test is the test's negation (wala/ML#1053), so `if not tf.is_tensor(x):`
    // decides wherever `if tf.is_tensor(x):` does.
    if (def instanceof SSAUnaryOpInstruction not
        && not.getOpcode() == IUnaryOpInstruction.Operator.NEG
        && node.getDU().getDef(not.getUse(0)) instanceof PythonInvokeInstruction test) {
      Integer instance = TypeTests.resolve(builder, node, test);
      if (instance != null) return 1 - instance;
    }

    // A receiver-field read folds when every instance holds the same single constant in the
    // field (wala/ML#761): guards like `if self.use_einsum:` compare a configuration constant
    // the local points-to set cannot see.
    if (def instanceof PythonPropertyRead) {
      Object viaField = resolveInstanceFieldConstant(builder, node, (PythonPropertyRead) def);
      if (viaField != null) return viaField;
    }

    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(pk);
    InstanceKey only = onlyKeyWithoutClientOnlyKeys(pts);
    if (only == null) return null;
    // A `@click.option` default decides no guard (wala/ML#971): it is the value of the one
    // invocation that passes no option, not the only binding the command line admits.
    if (PythonSSAPropagationCallGraphBuilder.isClickDefault(only)) return null;
    // The operand's value: a constant's, or the dtype a token names (wala/ML#1053).
    Object value;
    if (only instanceof ConstantKey) {
      value = pointsToConstantValue(pts, (ConstantKey<?>) only);
      if (value == null) return null;
    } else {
      DType token = dtypeOfToken(builder, only);
      if (token == null) return null;
      value = new DTypeConstant(token);
    }
    // The one value stands for the operand only when every value that reaches it is seen: a write
    // of a field it reads, a callee's return, or an argument a caller passes for it.
    if (mayTakeUnseenValue(builder, node, vn, HashSetFactory.make())) {
      LOGGER.fine(
          () ->
              "Value "
                  + vn
                  + " in "
                  + describe(node)
                  + " may take a value no points-to set holds; the guard declines.");
      return null;
    }
    return value;
  }

  /**
   * The argument a call passes by keyword for a parameter, matched by the parameter's name.
   *
   * @param callee The callee.
   * @param vn The parameter's value number in the callee.
   * @param call The call.
   * @return The argument's value number, {@code 0} when the call passes none by keyword, or {@link
   *     #AMBIGUOUS_ARGUMENT} when the call is not one whose keywords can be read.
   */
  protected static int keywordArgument(CGNode callee, int vn, SSAAbstractInvokeInstruction call) {
    if (!(call instanceof PythonInvokeInstruction pyCall) || pyCall.firstStarredPosition() > 0)
      return AMBIGUOUS_ARGUMENT;
    String[] names = callee.getIR().getLocalNames(0, vn);
    if (names == null) return AMBIGUOUS_ARGUMENT;
    for (String keyword : pyCall.getKeywords())
      for (String name : names) if (keyword.equals(name)) return pyCall.getUse(keyword);
    return 0;
  }

  /**
   * Set while the call-graph builder checks a guard that keeps an arm closed (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>): the walk then reads the
   * points-to sets alone, not the branch folds, which can read shapes.
   */
  private static final ThreadLocal<Boolean> GUARD_CHECK_DURING_BUILD =
      ThreadLocal.withInitial(() -> false);

  /**
   * Whether a value may take a value no points-to set holds ({@link #mayTakeUnseenValue}), asked by
   * the call-graph builder of a guard that keeps an arm closed, between solves (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). A callee's every exit counts,
   * since its guards are not read then.
   *
   * @param builder The builder.
   * @param node The node whose IR defines the value.
   * @param vn The value.
   * @return Whether such a value may reach the value.
   */
  public static boolean mayTakeUnseenValueDuringBuild(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    GUARD_CHECK_DURING_BUILD.set(true);
    try {
      return mayTakeUnseenValue(builder, node, vn, HashSetFactory.make());
    } finally {
      GUARD_CHECK_DURING_BUILD.set(false);
    }
  }

  /**
   * Whether a dictionary may hold an entry no points-to set holds under a key ({@link
   * #mayHoldUnseenEntry}), asked by the call-graph builder of a read with a default between solves
   * (wala/ML#1339), as {@link #mayTakeUnseenValueDuringBuild} is of a value.
   *
   * @param builder The builder.
   * @param node The node whose IR holds the dictionary's value and the key's.
   * @param receiver The dictionary's value number.
   * @param key The key's value number.
   * @return Whether such an entry may be read under the key.
   */
  public static boolean mayHoldUnseenEntryDuringBuild(
      PropagationCallGraphBuilder builder, CGNode node, int receiver, int key) {
    GUARD_CHECK_DURING_BUILD.set(true);
    try {
      return mayHoldUnseenEntry(builder, node, receiver, key, HashSetFactory.make());
    } finally {
      GUARD_CHECK_DURING_BUILD.set(false);
    }
  }

  /**
   * Clears what {@link #mayTakeUnseenValue} reads off the pointer analysis and keeps, for a builder
   * whose analysis has grown since (wala/ML#1256): its write indexes and its callees' exits.
   *
   * @param builder The builder.
   */
  public static void clearUnseenValueCaches(PropagationCallGraphBuilder builder) {
    PROPERTY_WRITE_INDEX.remove(builder);
    UNSEEN_EXITS.remove(builder);
    UNSEEN_WRITES.remove(builder);
    UNSEEN_GLOBAL_WRITES.remove(builder);
  }

  /** How many values {@link #mayTakeUnseenValue} reads before it answers that one may be unseen. */
  private static final int UNSEEN_VALUE_WALK_LIMIT = 64;

  /**
   * The dictionary a read with a default reads, {@code d.pop(key, default)} or {@code d.get(key,
   * default)}, by its value number in the call's node: such a read yields the default whatever the
   * dictionary is, so its set is not empty even when the dictionary is one the analysis doesn't
   * allocate (wala/ML#1339), and whether it may take an unseen value is the dictionary's question.
   *
   * @param node The node whose IR holds the call.
   * @param call The call.
   * @return The dictionary's value number, or {@code -1} when the call is no such read.
   */
  private static int dictDefaultReadReceiver(CGNode node, SSAAbstractInvokeInstruction call) {
    if (!(call instanceof PythonInvokeInstruction python)
        || python.getNumberOfPositionalParameters() != 3
        || node.getIR() == null) return -1;
    if (!(node.getDU().getDef(call.getUse(0)) instanceof AstPropertyRead read)) return -1;
    SymbolTable st = node.getIR().getSymbolTable();
    if (!st.isStringConstant(read.getMemberRef())) return -1;
    String member = st.getStringValue(read.getMemberRef());
    return "pop".equals(member) || "get".equals(member) ? read.getObjectRef() : -1;
  }

  /**
   * Decides whether a value may take a value no points-to set holds, so that its points-to set does
   * not stand for every value it takes (wala/ML#1320, wala/ML#1321): a property read with a write
   * of such a value ({@link #readMayTakeUnseenValue}), a global read with one ({@link
   * #globalHasUnseenWrite}), a dictionary read with a default whose dictionary may take one ({@link
   * #dictDefaultReadReceiver}), a call whose callee may return one ({@link #mayReturnUnseenValue}),
   * a φ with such an operand, a lexical read whose definer frame holds one, or a parameter for
   * which a caller passes one. A caller that passes a {@code **} argument and no keyword of the
   * parameter's name may pass it in the spread, so its default does not stand for every value the
   * parameter takes. A walk longer than {@link #UNSEEN_VALUE_WALK_LIMIT} values answers that one
   * may be.
   *
   * @param builder The builder.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @param visited The values already read; grown.
   * @return Whether such a value may reach the value.
   */
  protected static boolean mayTakeUnseenValue(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> visited) {
    if (!visited.add(Pair.make(node, vn))) return false;
    if (visited.size() > UNSEEN_VALUE_WALK_LIMIT) return true;
    // A value no points-to set holds an object for is unseen whatever defines it, as a key of a
    // parsed configuration that reaches a φ or an argument is.
    if (holdsNoObject(builder.getPointerAnalysis(), node, vn)) return true;
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof PythonPropertyRead read)
      return readMayTakeUnseenValue(builder, node, read, visited);
    if (def instanceof AstGlobalRead global)
      return globalHasUnseenWrite(builder, global.getGlobalName());
    if (def instanceof SSAAbstractInvokeInstruction call) {
      // A read with a default from a dictionary that may be one the analysis doesn't allocate,
      // such as a parsed configuration, may take whatever value that dictionary holds, beside the
      // default its set holds (wala/ML#1339, wala/ML#1495).
      int receiver = dictDefaultReadReceiver(node, call);
      if (receiver > 0
          && (mayTakeUnseenValue(builder, node, receiver, visited)
              || mayHoldUnseenEntry(builder, node, receiver, call.getUse(1), visited))) return true;
      return mayReturnUnseenValue(builder, node, call, HashSetFactory.make());
    }
    if (def instanceof SSAPhiInstruction phi) {
      for (int i = 0; i < phi.getNumberOfUses(); i++)
        if (mayTakeUnseenValue(builder, node, phi.getUse(i), visited)) return true;
      return false;
    }
    // A comprehension reads its enclosing frame's locals lexically, so the value is what each
    // definer frame holds. A read no frame writes, such as one of a builtin like `list`, holds what
    // its set holds.
    if (def instanceof AstLexicalRead) {
      for (Pair<CGNode, Integer> definer : lexicalDefiners(builder, node, vn))
        if (definer.snd > 0 && mayTakeUnseenValue(builder, definer.fst, definer.snd, visited))
          return true;
      return false;
    }
    if (def != null) return false;
    int position = parameterPosition(node, vn);
    if (position < 0) return false;
    CallGraph cg = builder.getCallGraph();
    for (Iterator<CGNode> callers = cg.getPredNodes(node); callers.hasNext(); ) {
      CGNode caller = callers.next();
      if (caller.getIR() == null) continue;
      for (Iterator<CallSiteReference> sites = cg.getPossibleSites(caller, node); sites.hasNext(); )
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next())) {
          int argument = callerArgumentValueNumber(call, position);
          if (argument == AMBIGUOUS_ARGUMENT) argument = keywordArgument(node, vn, call);
          if (argument == AMBIGUOUS_ARGUMENT) return true;
          // A `**` argument may supply the parameter.
          if (argument == 0
              && call instanceof PythonInvokeInstruction pyCall
              && pyCall.getKeywords().contains(DOUBLE_STARRED_KEYWORD)) return true;
          if (argument > 0 && mayTakeUnseenValue(builder, caller, argument, visited)) return true;
        }
    }
    return false;
  }

  /**
   * Decides whether a dictionary a read with a default reads ({@link #dictDefaultReadReceiver}) may
   * hold, under the read's key, a value no points-to set holds, though the dictionary itself is one
   * the analysis allocates: a write of the key on it stores such a value ({@link
   * #unseenWriteTargets}), or a write on it through a member that is not a constant stores under a
   * key that may be unseen, which may be the read's, as a copy of a parsed configuration's items
   * does (wala/ML#1339). The latter's stored value is then none the read sees, since the pointer
   * analysis stores nothing under a key whose set is empty.
   *
   * @param builder The builder.
   * @param node The node whose IR holds the read.
   * @param receiver The dictionary's value number.
   * @param key The read's key's value number.
   * @param visited The values already read; grown.
   * @return Whether such an entry may reach the read.
   */
  private static boolean mayHoldUnseenEntry(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int receiver,
      int key,
      Set<Pair<CGNode, Integer>> visited) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> objects = HashSetFactory.make();
    pointsToSet(pa, node, receiver).forEach(objects::add);
    if (objects.isEmpty()) return false;
    String field = constantMemberName(node.getIR().getSymbolTable(), key);
    if (field != null && !Collections.disjoint(objects, unseenWriteTargets(builder, field)))
      return true;
    // A key that is not a constant may name any entry, so any catalogued field a write stores an
    // unseen value in may be the read's (wala/ML#1517).
    if (field == null && holdsUnseenCataloguedField(builder, objects)) return true;
    for (PropertyWriteSite write : propertyWriteIndex(builder).nonConstantMember())
      if (write.member() > 0)
        for (InstanceKey object : pointsToSet(pa, write.node(), write.object()))
          if (objects.contains(object)) {
            if (mayTakeUnseenValue(builder, write.node(), write.member(), visited)) return true;
            break;
          }
    return false;
  }

  /**
   * Decides whether a field one of the given objects catalogues, under a constant name, has a write
   * that stores a value no points-to set holds ({@link #hasUnseenWrite}), so that a read whose key
   * may name any field may take such a value (wala/ML#1517).
   *
   * @param builder The builder.
   * @param objects The objects.
   * @return Whether such a field exists.
   */
  private static boolean holdsUnseenCataloguedField(
      PropagationCallGraphBuilder builder, Set<InstanceKey> objects) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    AstPointerKeyFactory keys = (AstPointerKeyFactory) builder.getPointerKeyFactory();
    for (InstanceKey object : objects)
      for (InstanceKey name : pa.getPointsToSet(keys.getPointerKeyForObjectCatalog(object)))
        if (name instanceof ConstantKey<?> constant
            && (constant.getValue() instanceof String || constant.getValue() instanceof Number)
            && hasUnseenWrite(builder, object, String.valueOf(constant.getValue()))) return true;
    return false;
  }

  /**
   * Decides whether a property read may take a value no points-to set holds: one of the objects it
   * reads from has a write of the property that stores such a value ({@link #hasUnseenWrite}), or
   * one whose stored value may take one ({@link #mayTakeUnseenValue}), as a parameter's default
   * that a {@code **} argument may replace does. A read whose member is neither a string nor an
   * integer constant may read any field, and is decided so.
   *
   * @param builder The builder.
   * @param node The node whose IR holds the read.
   * @param read The read.
   * @param visited The values already read; grown.
   * @return Whether such a value may reach the read.
   */
  private static boolean readMayTakeUnseenValue(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonPropertyRead read,
      Set<Pair<CGNode, Integer>> visited) {
    String field = constantMemberName(node.getIR().getSymbolTable(), read.getMemberRef());
    if (field == null) return true;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> objects = HashSetFactory.make();
    for (InstanceKey object :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef())))) {
      // The copy `Layer.__call__` makes of a structure is written by no instruction: its fields
      // hold what its source's do (wala/ML#1428).
      while (object instanceof CallInputKey copy && !copy.isLeaf()) {
        if (hasUnseenWrite(builder, object, field)) return true;
        objects.add(object);
        object = copy.getSource();
      }
      if (readHasUnseenWrite(builder, node, read, object, field, visited)) return true;
      objects.add(object);
    }
    return mayWriteUnseenValue(builder, objects, field, visited);
  }

  /**
   * Decides, as {@link #hasUnseenWrite} does, whether a write of a field on an object stores a
   * value the points-to analysis does not hold, but for one read of the field once the analysis is
   * solved, so that a write through a member that is not a constant, as a comprehension's, counts
   * only when it may store what the read's set lacks (wala/ML#1418): a value the read's set does
   * not hold an object of, or one that may itself take a value no set holds ({@link
   * #mayTakeUnseenValue}). Whatever field such a write lands in, a value of the read's set adds
   * nothing to what the read takes. While the call-graph builder checks a guard, the sets are still
   * growing, so any such write counts, as before.
   *
   * @param builder The builder.
   * @param node The node whose IR holds the read.
   * @param read The read.
   * @param object The object whose field is read.
   * @param field The field's name.
   * @param visited The values already read; grown.
   * @return Whether such a write may reach the read.
   */
  private static boolean readHasUnseenWrite(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonPropertyRead read,
      InstanceKey object,
      String field,
      Set<Pair<CGNode, Integer>> visited) {
    UnseenWriteTargets targets =
        UNSEEN_WRITES.computeIfAbsent(builder, TensorGenerator::newUnseenWriteTargets);

    if (targets
        .byField()
        .computeIfAbsent(field, f -> unseenWriteTargets(builder, f))
        .contains(object)) return true;

    if (!targets.throughNonConstantMember().contains(object)) return false;

    if (GUARD_CHECK_DURING_BUILD.get()) return true;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> taken = HashSetFactory.make();
    for (InstanceKey key : pointsToSet(pa, node, read.getDef())) taken.add(key);
    for (PropertyWriteSite write : propertyWriteIndex(builder).nonConstantMember()) {
      boolean reaches = false;
      for (InstanceKey target : pointsToSet(pa, write.node(), write.object()))
        if (target.equals(object)) {
          reaches = true;
          break;
        }

      if (!reaches) continue;

      if (holdsNoObject(pa, write.node(), write.value())) return true;
      for (InstanceKey stored : pointsToSet(pa, write.node(), write.value()))
        if (!taken.contains(stored)) return true;

      if (mayTakeUnseenValue(builder, write.node(), write.value(), visited)) return true;
    }
    return false;
  }

  /**
   * Decides whether a write of a field on one of the given objects stores a value that may take a
   * value no points-to set holds ({@link #mayTakeUnseenValue}), such as a parameter's default that
   * a {@code **} argument may replace. Unlike {@link #hasUnseenWrite}, which asks only whether the
   * stored value's set is empty, this follows a stored value that is a parameter or a lexical read
   * back to its callers or its definer frames, and one that a dictionary read with a default
   * returns back to the dictionary ({@link #dictDefaultReadReceiver}).
   *
   * @param builder The builder.
   * @param objects The objects whose field is read.
   * @param field The field's name.
   * @param visited The values already read; grown.
   * @return Whether such a write may reach the field.
   */
  private static boolean mayWriteUnseenValue(
      PropagationCallGraphBuilder builder,
      Set<InstanceKey> objects,
      String field,
      Set<Pair<CGNode, Integer>> visited) {
    FieldWrites writes = fieldWrites(builder, field);
    BitSet reaching = new BitSet();
    for (InstanceKey object : objects) {
      BitSet positions = writes.positions().get(object);

      if (positions != null) reaching.or(positions);
    }

    // In the order of the field's writes: the walk's visited set grows with each write it follows,
    // and its limit makes the answer depend on that order.
    for (int i = reaching.nextSetBit(0); i >= 0; i = reaching.nextSetBit(i + 1)) {
      PropertyWriteSite write = writes.sites().get(i);
      // Only a parameter, a lexical read and a dictionary read with a default are followed: any
      // other stored value's set stands for what it holds unless it is empty, which hasUnseenWrite
      // already answers. A read with a default holds the default even when its dictionary is one
      // the analysis doesn't allocate (wala/ML#1339).
      SSAInstruction def = write.node().getDU().getDef(write.value());

      if ((def == null
              || def instanceof AstLexicalRead
              || (def instanceof SSAAbstractInvokeInstruction call
                  && dictDefaultReadReceiver(write.node(), call) > 0))
          && mayTakeUnseenValue(builder, write.node(), write.value(), visited)) return true;
    }
    return false;
  }

  /**
   * The field a property access's constant member names: a string's value, or an integer's, since a
   * list's or a tuple's positions are fields named by their integers. A subscript's integer is a
   * {@link Long} where a literal's position is an {@link Integer}, so both name the same field.
   *
   * @param st The symbol table of the access's node.
   * @param vn The member's value number.
   * @return The field's name, or {@code null} for a member that is neither.
   */
  private static String constantMemberName(SymbolTable st, int vn) {
    if (st.isStringConstant(vn)) return st.getStringValue(vn);
    if (!st.isConstant(vn)) return null;
    Object value = st.getConstantValue(vn);
    if (value instanceof Integer || value instanceof Long || value instanceof Short)
      return String.valueOf(((Number) value).longValue());
    return null;
  }

  /**
   * Decides whether a write of a field on an object stores a value the points-to analysis does not
   * hold, so that the field's points-to set does not stand for every value it takes. A value an
   * unmodeled call returns, as a key of a parsed configuration, has an empty set. So does a write
   * through a member that is not a string constant, which may name the field.
   *
   * @param builder The builder.
   * @param object The object whose field is read.
   * @param field The field's name.
   * @return Whether such a write may reach the field.
   */
  private static boolean hasUnseenWrite(
      PropagationCallGraphBuilder builder, InstanceKey object, String field) {
    UnseenWriteTargets targets =
        UNSEEN_WRITES.computeIfAbsent(builder, TensorGenerator::newUnseenWriteTargets);
    return targets.throughNonConstantMember().contains(object)
        || targets
            .byField()
            .computeIfAbsent(field, f -> unseenWriteTargets(builder, f))
            .contains(object);
  }

  /**
   * The objects a field write may store a value the points-to analysis does not hold in, for a
   * builder: per field, those a write of the field stores such a value in, computed when the field
   * is first asked of; and those a write through a member that is not a string constant reaches,
   * which may name any field. Collected once from the writes, so a field asked of many objects does
   * not scan its writes once per object.
   *
   * @param byField The objects per field.
   * @param throughNonConstantMember The objects a write through a non-constant member reaches.
   * @param writesByField The writes of each field asked of, by the objects they may write ({@link
   *     #fieldWrites}).
   */
  private record UnseenWriteTargets(
      Map<String, Set<InstanceKey>> byField,
      Set<InstanceKey> throughNonConstantMember,
      Map<String, FieldWrites> writesByField) {}

  /**
   * The writes of a field, in the order of the {@linkplain #propertyWriteIndex write index}, with,
   * for each object a write may store in, the positions of the writes that may.
   *
   * @param sites The writes.
   * @param positions The positions in {@code sites} of the writes that may store in each object.
   */
  private record FieldWrites(List<PropertyWriteSite> sites, Map<InstanceKey, BitSet> positions) {}

  /**
   * The writes of a field by the objects they may store in, for a builder, collected when the field
   * is first asked of. A read asks which of the field's writes may store in its objects, and
   * scanning the writes and their receivers' points-to sets for every read took most of a
   * whole-project analysis (wala/ML#1541).
   *
   * @param builder The builder.
   * @param field The field's name.
   * @return The field's writes.
   */
  private static FieldWrites fieldWrites(PropagationCallGraphBuilder builder, String field) {
    return UNSEEN_WRITES
        .computeIfAbsent(builder, TensorGenerator::newUnseenWriteTargets)
        .writesByField()
        .computeIfAbsent(
            field,
            f -> {
              PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
              List<PropertyWriteSite> sites =
                  propertyWriteIndex(builder).byAttribute().getOrDefault(f, List.of());
              Map<InstanceKey, BitSet> positions = HashMapFactory.make();
              for (int i = 0; i < sites.size(); i++)
                for (InstanceKey object :
                    pointsToSet(pa, sites.get(i).node(), sites.get(i).object()))
                  positions.computeIfAbsent(object, o -> new BitSet()).set(i);
              return new FieldWrites(sites, positions);
            });
  }

  /**
   * Collects the objects a write through a member that is not a string constant reaches, and an
   * empty memo of the objects per field ({@link UnseenWriteTargets}).
   *
   * @param builder The builder.
   * @return The builder's targets.
   */
  private static UnseenWriteTargets newUnseenWriteTargets(PropagationCallGraphBuilder builder) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> reached = HashSetFactory.make();
    for (PropertyWriteSite write : propertyWriteIndex(builder).nonConstantMember())
      for (InstanceKey object : pointsToSet(pa, write.node(), write.object())) reached.add(object);
    return new UnseenWriteTargets(new ConcurrentHashMap<>(), reached, new ConcurrentHashMap<>());
  }

  /**
   * Collects the objects a write of a field stores a value the points-to analysis does not hold in:
   * the objects of each write whose stored value points to no object.
   *
   * @param builder The builder.
   * @param field The field's name.
   * @return The objects.
   */
  private static Set<InstanceKey> unseenWriteTargets(
      PropagationCallGraphBuilder builder, String field) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> ret = HashSetFactory.make();
    for (PropertyWriteSite write :
        propertyWriteIndex(builder).byAttribute().getOrDefault(field, List.of()))
      if (holdsNoObject(pa, write.node(), write.value()))
        for (InstanceKey object : pointsToSet(pa, write.node(), write.object())) ret.add(object);
    return ret;
  }

  /**
   * The points-to set of a value of a node, apart from the keys only the client makes.
   *
   * @param pa The pointer analysis.
   * @param node The node.
   * @param vn The value number.
   * @return The set.
   */
  private static Iterable<InstanceKey> pointsToSet(
      PointerAnalysis<InstanceKey> pa, CGNode node, int vn) {
    return excludeClientOnlyKeys(
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
  }

  /** Per builder, the objects of {@link #hasUnseenWrite}, read from the final pointer analysis. */
  private static final Map<PropagationCallGraphBuilder, UnseenWriteTargets> UNSEEN_WRITES =
      Collections.synchronizedMap(new WeakHashMap<>());

  /** Per builder, the globals some write of which stores a value no points-to set holds. */
  private static final Map<PropagationCallGraphBuilder, Set<String>> UNSEEN_GLOBAL_WRITES =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Decides whether a write of a global stores a value no points-to set holds, as {@code DEBUG =
   * json.loads(text)["debug"]} does, so that the global's points-to set does not stand for every
   * value it takes. One scan of the call graph per builder.
   *
   * @param builder The builder.
   * @param global The global's name.
   * @return Whether such a write may reach the global.
   */
  private static boolean globalHasUnseenWrite(PropagationCallGraphBuilder builder, String global) {
    return UNSEEN_GLOBAL_WRITES
        .computeIfAbsent(
            builder,
            b -> {
              PointerAnalysis<InstanceKey> pa = b.getPointerAnalysis();
              Set<String> unseen = HashSetFactory.make();
              for (CGNode candidate : b.getCallGraph()) {
                IR ir = candidate.getIR();
                if (ir == null) continue;
                for (SSAInstruction instruction : ir.getInstructions())
                  if (instruction instanceof AstGlobalWrite write
                      && holdsNoObject(pa, candidate, write.getVal()))
                    unseen.add(write.getGlobalName());
              }
              return unseen;
            })
        .contains(global);
  }

  /**
   * Decides whether a call may return a value the points-to analysis does not hold: a callee of the
   * program's code with a normal path to its exit that returns no value, which returns {@code
   * None}, or that returns a value whose points-to set is empty. A path through a block a constant
   * guard never takes ({@link #computeBlockFeasibility}) is not one. A synthetic callee, as a
   * trampoline, is decided by the callees it calls in turn.
   *
   * @param builder The builder.
   * @param node The caller.
   * @param call The call.
   * @param visited The callees already decided; grown.
   * @return Whether such a return may reach the call's result.
   */
  private static boolean mayReturnUnseenValue(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      Set<CGNode> visited) {
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
      if (!visited.add(callee)) continue;
      IR ir = callee.getIR();
      if (ir == null) continue;
      if (!(callee.getMethod() instanceof AstMethod)) {
        for (SSAInstruction instruction : ir.getInstructions())
          if (instruction instanceof SSAAbstractInvokeInstruction inner
              && inner.hasDef()
              && mayReturnUnseenValue(builder, callee, inner, visited)) return true;
        continue;
      }
      List<ISSABasicBlock> exits = unseenExits(builder, callee);
      if (exits.isEmpty()) continue;
      // Deciding an exit's block reads the callee's guards, which may ask for this callee's return
      // again, as a recursive callee's does; that answer is not known, so it declines.
      Set<CGNode> inProgress = UNSEEN_RETURNS_IN_PROGRESS.get();
      if (!inProgress.add(callee)) {
        // Marked as the other folds' re-entries are, so a walk that reads this answer is not
        // memoized as if it were the callee's alone.
        FOLD_REENTRIES.get()[0]++;
        noteGuardDecision();
        if (!isObservationFinal(builder)) INTERIM_GUARD_DECLINES.get()[0]++;
        return true;
      }
      try {
        // While the call graph is built, the guards are not read: a branch fold can read shapes,
        // which are not settled then, so every exit counts (wala/ML#1256).
        if (GUARD_CHECK_DURING_BUILD.get()) return true;
        for (ISSABasicBlock exiting : exits) {
          // A block a constant guard never takes returns nothing; nor does a jump to the exit a
          // constant guard never takes, as the one out of `while True:`, whose target is -1.
          if (Boolean.FALSE.equals(computeBlockFeasibility(builder, callee, exiting))) continue;
          int last = exiting.getLastInstructionIndex();
          SSAInstruction instruction = last < 0 ? null : ir.getInstructions()[last];
          if (instruction instanceof SSAConditionalBranchInstruction branch
              && branch.getTarget() < 0
              && Boolean.FALSE.equals(evaluateBranchComparison(builder, callee, branch))) continue;
          return true;
        }
      } finally {
        inProgress.remove(callee);
      }
    }
    return false;
  }

  /** The callees whose return {@link #mayReturnUnseenValue} is deciding, on this thread. */
  private static final ThreadLocal<Set<CGNode>> UNSEEN_RETURNS_IN_PROGRESS =
      ThreadLocal.withInitial(HashSetFactory::make);

  /** Per builder, the memo of {@link #unseenExits}. */
  private static final Map<PropagationCallGraphBuilder, Map<CGNode, List<ISSABasicBlock>>>
      UNSEEN_EXITS = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The blocks of a callee that reach its exit from the entry, over a normal edge, without
   * returning a value the points-to analysis holds: one that ends in no return, or in a return of
   * no value, which returns {@code None}, or of a value with an empty points-to set. A block no
   * path from the entry reaches, as the one after a {@code while True:} loop, is not one. The
   * blocks depend on the final pointer analysis alone, so they are memoized per builder.
   *
   * @param builder The builder.
   * @param callee The callee, of the program's code.
   * @return The blocks.
   */
  private static List<ISSABasicBlock> unseenExits(
      PropagationCallGraphBuilder builder, CGNode callee) {
    Map<CGNode, List<ISSABasicBlock>> memo =
        UNSEEN_EXITS.computeIfAbsent(builder, b -> new java.util.concurrent.ConcurrentHashMap<>());
    return memo.computeIfAbsent(
        callee,
        c -> {
          PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
          IR ir = c.getIR();
          SSACFG cfg = ir.getControlFlowGraph();
          Set<ISSABasicBlock> reached = reachedFromEntry(cfg);
          List<ISSABasicBlock> exits = new ArrayList<>();
          for (ISSABasicBlock exiting : cfg.getNormalPredecessors(cfg.exit())) {
            if (!reached.contains(exiting)) continue;
            int last = exiting.getLastInstructionIndex();
            SSAInstruction instruction = last < 0 ? null : ir.getInstructions()[last];
            if (instruction instanceof SSAReturnInstruction ret
                && !ret.returnsVoid()
                && !holdsNoObject(pa, c, ret.getResult())) continue;
            exits.add(exiting);
          }
          return exits;
        });
  }

  /**
   * The blocks a path from the entry reaches, over normal and exceptional edges.
   *
   * @param cfg The control-flow graph.
   * @return The blocks reached.
   */
  private static Set<ISSABasicBlock> reachedFromEntry(SSACFG cfg) {
    Set<ISSABasicBlock> reached = HashSetFactory.make();
    Deque<ISSABasicBlock> work = new ArrayDeque<>();
    work.push(cfg.entry());
    reached.add(cfg.entry());
    while (!work.isEmpty())
      for (Iterator<ISSABasicBlock> it = cfg.getSuccNodes(work.pop()); it.hasNext(); ) {
        ISSABasicBlock successor = it.next();
        if (reached.add(successor)) work.push(successor);
      }
    return reached;
  }

  /**
   * Decides whether a value of a node points to no object, apart from the keys only the client
   * makes.
   *
   * @param pa The pointer analysis.
   * @param node The node.
   * @param vn The value number.
   * @return Whether the value's points-to set is empty.
   */
  private static boolean holdsNoObject(PointerAnalysis<InstanceKey> pa, CGNode node, int vn) {
    return excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)))
        .isEmpty();
  }

  /**
   * A dtype as the branch fold compares it: the dtype of an array or tensor ({@link
   * #resolveDTypePredicate}) or the one a token names ({@link #dtypeOfToken}). It equals no other
   * kind of constant, and {@link #compareDTypes} decides a comparison over it.
   *
   * @param dtype The dtype.
   */
  private record DTypeConstant(DType dtype) {}

  /**
   * Resolves a dtype predicate operand, {@code x.dtype}, to the base's one dtype (wala/ML#1053),
   * read through the engine as {@link #resolveRankPredicate} reads a rank.
   *
   * <p>Declines (returns {@code null}) when the base may have more than one creator ({@link
   * TensorGeneratorFactory#mayHaveSeveralCreators}), since the generator reads only the first one;
   * when the read is empty, which is the engine's interim ⊥ or no tensor; and unless the read holds
   * one known dtype.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for dtype resolution.
   * @param node The {@link CGNode} whose IR defines the operand.
   * @param read The {@code dtype} property read.
   * @return The base's dtype, or {@code null} when the operand is not a dtype predicate or the
   *     base's dtype is not one known dtype.
   */
  private static DType resolveDTypePredicate(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read) {
    if (!"dtype".equals(resolvePropertyName(builder, node, read))) return null;
    return dtypeOfValue(builder, node, read.getObjectRef());
  }

  /**
   * The one known dtype of a value, for {@link #resolveDTypePredicate}. A φ's is the dtype its
   * feasible arms agree on, so a value an earlier guard decides is not converted, as {@code x}
   * after {@code if isinstance(x, list): x = np.array(x)} for an array, keeps its argument's dtype.
   * Any other value's is its creator's.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for dtype resolution.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value number.
   * @return The dtype, or {@code null} when the value has no one known dtype.
   */
  private static DType dtypeOfValue(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (node.getDU().getDef(vn) instanceof SSAPhiInstruction phi) {
      Pair<CGNode, Integer> frame = Pair.make(node, vn);
      Set<Pair<CGNode, Integer>> onStack = PHI_FOLD_ON_STACK.get();
      if (!onStack.add(frame)) {
        FOLD_REENTRIES.get()[0]++;
        noteGuardDecision();
        return null;
      }
      try {
        DType agreed = null;
        for (int i = 0; i < phi.getNumberOfUses(); i++) {
          if (Boolean.FALSE.equals(computePhiArmFeasibility(builder, node, phi, i))) continue;
          DType arm = dtypeOfValue(builder, node, phi.getUse(i));
          if (arm == null || (agreed != null && agreed != arm)) return null;
          agreed = arm;
        }
        return agreed;
      } finally {
        onStack.remove(frame);
      }
    }
    // Under the engine only, as the len fold: the creator's generator walks to the callers, whose
    // reachable blocks evaluate their guards, and those may ask this fold again.
    if (WorklistTypeResolver.active(builder) == null) return null;
    PointerKey basePK = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (builder.getPropagationSystem().isImplicit(basePK)) return null;
    PointsToSetVariable baseVar = builder.getPropagationSystem().findOrCreatePointsToSet(basePK);
    if (TensorGeneratorFactory.mayHaveSeveralCreators(baseVar, builder)) return null;
    // A re-entry has no answer yet, and declines as the len fold's does (RANK_FOLDS_REENTERED).
    Pair<CGNode, Integer> frame = Pair.make(node, vn);
    Set<Pair<CGNode, Integer>> inProgress = RANK_FOLDS_IN_PROGRESS.get();
    if (inProgress.contains(frame)) {
      RANK_FOLDS_REENTERED.get().add(frame);
      FOLD_REENTRIES.get()[0]++;
      noteGuardDecision();
      if (!isObservationFinal(builder)) INTERIM_GUARD_DECLINES.get()[0]++;
      return null;
    }
    inProgress.add(frame);
    Set<DType> dtypes;
    try {
      TensorGenerator generator = TensorGeneratorFactory.getGenerator(baseVar, builder);
      if (generator == null) return null;
      dtypes = memoizedDTypes(builder, generator);
    } catch (RuntimeException e) {
      LOGGER.fine(
          () ->
              "Dtype fold of vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " declined on "
                  + e.getClass().getSimpleName()
                  + ".");
      return null;
    } finally {
      inProgress.remove(frame);
      RANK_FOLDS_REENTERED.get().remove(frame);
    }
    if (dtypes == null) return null;
    if (dtypes.isEmpty()) {
      // An interim ⊥ defers the evaluating query to the settlement pass, as a rank read's does.
      if (!isObservationFinal(builder)) INTERIM_GUARD_DECLINES.get()[0]++;
      return null;
    }
    if (dtypes.size() != 1) return null;
    DType only = dtypes.iterator().next();
    return only == UNKNOWN ? null : only;
  }

  /**
   * The dtype a dtype token names: the object a TensorFlow or NumPy dtype field holds ({@link
   * #dtypeOfModuleField}), or a NumPy scalar type ({@link NumpyTypes#SCALAR_TYPE_TO_DTYPE}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the fields.
   * @param token The value.
   * @return The dtype, or {@code null} when the value is no such token.
   */
  private static DType dtypeOfToken(PropagationCallGraphBuilder builder, InstanceKey token) {
    DType field = dtypeOfModuleField(builder, token);
    if (field != null) return field;
    return NumpyTypes.SCALAR_TYPE_TO_DTYPE.get(token.concreteType().getReference());
  }

  /**
   * Gathers the objects a value may be, for {@link TypeTests#resolve}: a φ's are its feasible
   * arms', and any other value's its points-to set's.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the sets.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value number.
   * @param objects The objects gathered; grown.
   * @return {@code false} when the objects are not known: a φ's arms re-enter the guard being
   *     decided, or a value's points-to set is empty.
   */
  static boolean feasibleObjects(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<InstanceKey> objects) {
    if (node.getDU().getDef(vn) instanceof SSAPhiInstruction phi) {
      Pair<CGNode, Integer> frame = Pair.make(node, vn);
      Set<Pair<CGNode, Integer>> onStack = PHI_FOLD_ON_STACK.get();
      if (!onStack.add(frame)) {
        FOLD_REENTRIES.get()[0]++;
        noteGuardDecision();
        return false;
      }
      try {
        for (int i = 0; i < phi.getNumberOfUses(); i++) {
          if (Boolean.FALSE.equals(computePhiArmFeasibility(builder, node, phi, i))) continue;
          if (!feasibleObjects(builder, node, phi.getUse(i), objects)) return false;
        }
        return true;
      } finally {
        onStack.remove(frame);
      }
    }
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    // An empty set holds no object the value may be, as for the value of a call nothing models. A
    // scalar constant and a scalar's type-level key are objects the value may be, a number, bool or
    // string, which no other client-only key is: a value reader leaves them out, but a verdict read
    // without them would cut the arm the scalar takes.
    boolean any = false;
    for (InstanceKey object :
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))) {
      if (!(object instanceof ConstantKey) && !isPythonScalarKey(object) && isClientOnlyKey(object))
        continue;
      objects.add(object);
      any = true;
    }
    return any;
  }

  /**
   * Decides a comparison one of whose operands is a {@link DTypeConstant}, or declines with {@code
   * null}. An array's or tensor's dtype compares equal ({@code ==}) to a token of the same dtype,
   * NumPy's or TensorFlow's, and unequal to one of another. An identity test ({@code is}, which the
   * front end lowers to the strict operators, wala/ML#1078) is decided only for two different
   * dtypes, which are not the same object: whether two equal dtypes are depends on the objects,
   * since {@code x.dtype is np.float64} is never true for an array while a tensor's dtype is
   * TensorFlow's own token. A dtype beside another kind of constant (such as a string naming it),
   * and any other operator, decline.
   *
   * @param left The left operand.
   * @param right The right operand.
   * @param operator The comparison.
   * @return {@code 1} or {@code 0} for a decided comparison, or {@code null}.
   */
  private static Integer compareDTypes(Object left, Object right, CAstBinaryOp operator) {
    if (!(left instanceof DTypeConstant l) || !(right instanceof DTypeConstant r)) return null;
    boolean same = l.dtype() == r.dtype();
    switch (operator) {
      case EQ:
        return same ? 1 : 0;
      case NE:
        return same ? 0 : 1;
      case STRICT_EQ:
        return same ? null : 0;
      case STRICT_NE:
        return same ? null : 1;
      default:
        return null;
    }
  }

  /**
   * Resolves a receiver-field read to a constant for the branch fold (wala/ML#761): every instance
   * the object resolves to must hold the same single {@link ConstantKey} in the named field.
   * Disagreeing instances, non-constant field values, and unresolvable names all decline.
   *
   * @param builder The propagation call graph builder.
   * @param node The CG node whose IR contains the property read.
   * @param propRead The property-read instruction.
   * @return The field's constant, or {@code null} when the read does not fold.
   */
  private static Object resolveInstanceFieldConstant(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead propRead) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    String fieldName = null;
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, propRead.getMemberRef())))) {
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() instanceof String) {
        fieldName = (String) ((ConstantKey<?>) ik).getValue();
        break;
      }
    }
    if (fieldName == null) {
      LOGGER.fine(() -> "ATTR-FOLD no field name in " + describe(node) + ".");
      return null;
    }
    String fn = fieldName;
    IField f =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldName), Root));
    if (f == null) {
      LOGGER.fine(() -> "ATTR-FOLD unresolved field " + fn + ".");
      return null;
    }
    Object constant = null;
    for (InstanceKey objIK :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, propRead.getObjectRef())))) {
      // An object with no allocation behind it, such as a builtin function, declines rather than
      // throws: the fold runs outside the resolver, so a throw here aborts the analysis
      // (wala/ML#1447).
      AllocationSiteInNode asin = findAllocationSiteInNode(objIK);
      if (asin == null) {
        LOGGER.fine(() -> "ATTR-FOLD non-allocation instance for " + fn + ".");
        return null;
      }
      InstanceKey only =
          onlyKeyWithoutClientOnlyKeys(
              pa.getPointsToSet(builder.getPointerKeyForInstanceField(asin, f)));
      if (only == null) {
        LOGGER.fine(
            () ->
                "ATTR-FOLD field holds no single value for " + fn + " on " + describe(asin) + ".");
        return null;
      }
      if (!(only instanceof ConstantKey)) {
        LOGGER.fine(() -> "ATTR-FOLD non-constant field value for " + fn + ".");
        return null;
      }
      if (PythonSSAPropagationCallGraphBuilder.isClickDefault(only)) {
        LOGGER.fine(() -> "ATTR-FOLD click-default field value for " + fn + " declines.");
        return null;
      }
      if (hasUnseenWrite(builder, objIK, fn)) {
        LOGGER.fine(
            () ->
                "ATTR-FOLD a write of "
                    + fn
                    + " on "
                    + describe(asin)
                    + " stores a value no points-to set holds; declines.");
        return null;
      }
      Object value = ((ConstantKey<?>) only).getValue();
      if (value == null || (constant != null && !constant.equals(value))) return null;
      constant = value;
    }
    Set<InstanceKey> objects = HashSetFactory.make();
    excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, propRead.getObjectRef())))
        .forEach(objects::add);
    if (mayWriteUnseenValue(builder, objects, fn, HashSetFactory.make())) {
      LOGGER.fine(
          () ->
              "ATTR-FOLD a write of "
                  + fn
                  + " stores a value that may take one no points-to set holds; declines.");
      return null;
    }
    Object folded = constant;
    LOGGER.fine(() -> "ATTR-FOLD " + fn + " => " + folded + " in " + describe(node) + ".");
    return constant;
  }

  /**
   * The allocation types whose {@code len} is the size of their leading axis and whose shape the
   * engine reads as the value's own (wala/ML#1254): a tensor, a variable and an ndarray. A dataset
   * is excluded, since its {@code len} is its cardinality while the engine types it by its element,
   * and so is any other object whose {@code len} means something else.
   */
  private static final Set<TypeReference> LEN_IS_LEADING_SIZE_TYPES =
      Set.of(
          TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.VARIABLES_VARIABLE, NumpyTypes.NDARRAY_TYPE);

  /** The type the {@code len} builtin's summary is declared on. */
  private static final String LEN_BUILTIN_TYPE_NAME = "Lwala/builtin/len";

  /**
   * Whether a call has a target and every target is the {@code len} builtin's summary, so a user
   * function named {@code len} is not mistaken for it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The {@link CGNode} whose IR contains the call.
   * @param invoke The call.
   * @return Whether the call is a call of the {@code len} builtin.
   */
  private static boolean callsOnlyLen(
      PropagationCallGraphBuilder builder, CGNode node, SSAAbstractInvokeInstruction invoke) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) {
      LOGGER.fine(() -> "The len call in " + describe(node) + " has no target.");
      return false;
    }
    for (CGNode target : targets)
      if (!LEN_BUILTIN_TYPE_NAME.equals(
          target.getMethod().getDeclaringClass().getReference().getName().toString())) {
        LOGGER.fine(
            () -> "The len call in " + describe(node) + " targets " + describe(target) + ".");
        return false;
      }
    return true;
  }

  /**
   * How many guard folds on this thread have declined because the value they compare read as the
   * engine's interim ⊥ (wala/ML#1020). Such a decline leaves the branch two-way for the evaluation,
   * so a return the guard will prune once its operand converges counts as feasible meanwhile; a
   * reader that unions a callee's feasible returns snapshots the count around its reachability
   * computation and answers ⊥ (converging) when it moved, instead of a union the join would keep.
   */
  private static final ThreadLocal<int[]> INTERIM_GUARD_DECLINES =
      ThreadLocal.withInitial(() -> new int[1]);

  /**
   * How many folds on this thread have declined because they re-entered themselves, a phi fold
   * through its own guard or a {@code len} fold through a descent into its own function. Such a
   * decline depends on what the thread is folding, not on the fold alone (wala/ML#863).
   */
  private static final ThreadLocal<long[]> FOLD_REENTRIES =
      ThreadLocal.withInitial(() -> new long[1]);

  /**
   * How many folds on this thread have declined because they re-entered themselves; see {@link
   * #FOLD_REENTRIES}. A computation that left this unchanged had no fold decline that way.
   *
   * @return The count.
   */
  static long foldReentries() {
    return FOLD_REENTRIES.get()[0];
  }

  /**
   * How many times a generator guard on this thread has decided what a computation did: cut it
   * where it re-entered a frame in progress, read a re-entered fold as interim, or computed a
   * verdict around a memo. A frame can be the computation's own or one that was open around it, so
   * such a decision can depend on what the thread was computing and not on the computation alone.
   */
  private static final ThreadLocal<long[]> GUARD_DECISIONS =
      ThreadLocal.withInitial(() -> new long[1]);

  /** Counts a decision of a generator guard on this thread; see {@link #guardDecisions}. */
  static void noteGuardDecision() {
    GUARD_DECISIONS.get()[0]++;
  }

  /**
   * How many times a generator guard on this thread has decided what a computation did. A
   * computation that left this unchanged ran as it would with no guard in progress around it, which
   * is what lets the settlement pass keep the record of a recomputation made inside one ({@link
   * #guardsInProgress}).
   *
   * @return The count.
   */
  static long guardDecisions() {
    return GUARD_DECISIONS.get()[0];
  }

  /**
   * A check, made now and asked after a computation, of whether the computation answered for itself
   * alone and not for what the thread was computing around it: no fold declined on re-entering
   * itself ({@link #foldReentries}), no dispatch walk was cut at a source the thread is resolving
   * ({@link DispatchPath#reachedOnThread}), and no memo read its own key's floor ({@link
   * ReentrantMemo#floorsOnThread}). A value {@link WorklistTypeResolver#tracked} keeps must pass
   * it.
   *
   * @return The check, {@code true} iff none of the three happened since this call.
   */
  static BooleanSupplier answeredForItself() {
    long reentries = foldReentries();
    long reached = DispatchPath.reachedOnThread();
    long floors = ReentrantMemo.floorsOnThread();
    return () ->
        foldReentries() == reentries
            && DispatchPath.reachedOnThread() == reached
            && ReentrantMemo.floorsOnThread() == floors;
  }

  /**
   * A check, made now and asked after a computation, of whether the computation's value is the one
   * it would have with nothing in progress around it on the thread: it answered for itself alone
   * ({@link #answeredForItself}) and, where a generator guard was in progress when the check was
   * made ({@link #guardsInProgress}), no guard decided what the computation did ({@link
   * #guardDecisions}). A guard's decision can depend on a frame that was open around the
   * computation, so a value computed past one may belong to that frame alone. With no guard in
   * progress at the start, every frame a decision read was opened by the computation itself, and
   * the decision is the computation's own.
   *
   * @return The check, {@code true} iff the computation since this call answered for any frame.
   */
  static BooleanSupplier answeredForAnyFrame() {
    BooleanSupplier forItself = answeredForItself();
    boolean guarded = guardsInProgress();
    long decisions = guardDecisions();
    return () -> forItself.getAsBoolean() && (!guarded || guardDecisions() == decisions);
  }

  /**
   * The {@code len} folds in progress on this thread, as {@code (node, operand)} frames, and those
   * among them that were re-entered: a guard whose vector is read through a descent into the
   * guard's own function asks for its own rank mid-computation. The re-entry has no answer yet, and
   * a re-entry read as final before an engine cycle was seen left both arms feasible and the dead
   * arm's member in the vector's own read. So while a re-entered fold is in progress an observed ⊥
   * is interim during the fixpoint (wala/ML#1021), the fold being a cycle the engine's own flag
   * cannot see: the descent that asked defers and is registered for the settled recomputation, the
   * dead arm contributes nothing, and the fold decides from the live members, the least fixpoint
   * the resolver computes from ⊥ everywhere else. At the settlement pass the re-entry stays
   * interim: the recomputation answers ⊥, which never replaces a non-⊥ settled value, where a final
   * decline there was measured to let both arms stand and widen the exact fixpoint values. On the
   * null-engine recursive path, where nothing iterates, the re-entry is the recursion the frames
   * exist to bound (as the phi fold's {@link #PHI_FOLD_ON_STACK} does) and declines outright.
   */
  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> RANK_FOLDS_IN_PROGRESS =
      ThreadLocal.withInitial(HashSetFactory::make);

  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> RANK_FOLDS_REENTERED =
      ThreadLocal.withInitial(HashSetFactory::make);

  /**
   * Records that a guard fold declined on an interim read (see {@link #INTERIM_GUARD_DECLINES}),
   * deferring the evaluating query to the settlement pass.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose engine (if any) is resolving.
   * @param read The fold's read.
   * @return {@code true} iff the read is an interim ⊥, now recorded.
   */
  private static boolean recordInterimGuardDecline(
      PropagationCallGraphBuilder builder, ShapeResult read) {
    if (!isInterimBottom(builder, read)) return false;
    INTERIM_GUARD_DECLINES.get()[0]++;
    return true;
  }

  /**
   * The current {@link #INTERIM_GUARD_DECLINES} count, for a reader's snapshot.
   *
   * @return The count.
   */
  private static int interimGuardDeclines() {
    return INTERIM_GUARD_DECLINES.get()[0];
  }

  /**
   * Resolves a {@code len(v)} call to the rank of the shape vector {@code v} denotes, when it does
   * (wala/ML#1020). The call must target the {@code len} builtin alone, and {@code v} is read by
   * the shape-vector walk ({@link #getShapeResultOfShapeVector(PropagationCallGraphBuilder, CGNode,
   * int)}): a tensor's {@code shape}, an {@code as_list()} result, a slice of one, a helper's
   * returned shape list, a parameter resolved through its callers. Declines unless every resolved
   * member is present and all agree on rank, as {@link #resolveRankPredicate} does: a read with no
   * members and no unknown mark is the engine's interim value of a cycle, and declining keeps the
   * branch two-way until the value grows, when the engine re-evaluates the reader.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and shape lookup.
   * @param node The {@link CGNode} whose IR contains the call.
   * @param invoke The call.
   * @return The vector's rank, or {@code null} when the call is not {@code len} of a shape vector
   *     or the vector's rank is not statically and unambiguously known.
   */
  private static Integer resolveLenOfShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke) {
    // Exactly `len(x)`: the callable plus one positional argument.
    if (invoke.getNumberOfUses() != 2 || invoke.getNumberOfReturnValues() == 0) return null;
    // Under the engine only: the fold's walk is a query the engine memoizes and converges, and a
    // decline on an interim read is revisited; on the null-engine path the walk re-evaluates every
    // producer it meets, once per guard evaluation, and a layer loop multiplies those. There the
    // guard stays undecided, as before this fold existed.
    if (WorklistTypeResolver.active(builder) == null) {
      LOGGER.fine(() -> "The len fold in " + describe(node) + " has no engine.");
      return null;
    }
    if (!callsOnlyLen(builder, node, invoke)) return null;
    int argVn = invoke.getUse(1);
    if (argVn <= 0) return null;
    // The operand must be a shape vector by construction: a tensor's `shape`, `tf.shape(x)`, an
    // `as_list()` result, a slice of one, a helper whose every return is one, or a parameter some
    // caller passes one to. `len(t)` of a tensor is its first extent and `len(xs)` of a list is the
    // list's length, neither a rank; the structural predicate decides, not whether the vector
    // reader happens to resolve the operand.
    if (!isShapeVectorChain(builder, node, argVn)) {
      LOGGER.fine(
          () ->
              "The len fold of vn "
                  + argVn
                  + " in "
                  + describe(node)
                  + " has no shape-vector operand.");
      return null;
    }
    ShapeResult shapes = readShapeVectorForFold(builder, node, argVn, "len");
    if (shapes == null) return null;
    Integer rank = null;
    for (List<Dimension<?>> member : shapes.members()) {
      if (member == null) return null;
      if (rank == null) rank = member.size();
      else if (rank != member.size()) {
        LOGGER.fine(
            () ->
                "The len fold of vn "
                    + argVn
                    + " in "
                    + describe(node)
                    + " declines on mixed ranks "
                    + shapes
                    + ".");
        return null;
      }
    }
    final Integer folded = rank;
    LOGGER.fine(
        () ->
            "Folded len of shape vector vn "
                + argVn
                + " in "
                + describe(node)
                + " to "
                + folded
                + " (wala/ML#1020).");
    return rank;
  }

  /**
   * Resolves a test of a value against {@code None}, {@code x is None}, {@code x is not None} or
   * their {@code ==} forms, where the value is a size read off a static shape whose every axis is
   * known ({@link #isKnownStaticSize}): such a size is a Python integer, so the test is {@code
   * False}, or {@code True} when negated (<a
   * href="https://github.com/wala/ML/issues/1399">wala/ML#1399</a>). A {@code get_shape_list}
   * utility collects the axes this test finds {@code None} and stores {@code tf.shape} elements at
   * them, so a fold here keeps the store from running where no axis is {@code None}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and shape lookup.
   * @param node The {@link CGNode} whose IR contains the comparison.
   * @param binop The comparison.
   * @return {@code 1} or {@code 0} for the test's outcome, or {@code null} when the comparison is
   *     not a test of such a size against {@code None}.
   */
  private static Integer resolveNoneTestOfKnownSize(
      PropagationCallGraphBuilder builder, CGNode node, SSABinaryOpInstruction binop) {
    boolean equal;
    switch ((CAstBinaryOp) binop.getOperator()) {
      case EQ:
      case STRICT_EQ:
        equal = true;
        break;
      case NE:
      case STRICT_NE:
        equal = false;
        break;
      default:
        return null;
    }
    SymbolTable st = node.getIR().getSymbolTable();
    int size;
    if (st.isNullConstant(binop.getUse(1))) size = binop.getUse(0);
    else if (st.isNullConstant(binop.getUse(0))) size = binop.getUse(1);
    else return null;
    if (binop.iIndex() < 0) return null;
    ISSABasicBlock test = node.getIR().getControlFlowGraph().getBlockForInstruction(binop.iIndex());
    if (!isKnownStaticSize(builder, node, size, test)) return null;
    LOGGER.fine(
        () ->
            "Folded a None test of the known size vn "
                + size
                + " in "
                + describe(node)
                + " (wala/ML#1399).");
    return equal ? 0 : 1;
  }

  /**
   * Whether a value is an element of a static shape's list whose every axis is known, so that it is
   * a Python integer (wala/ML#1399). The value is the element a loop takes, {@code for dim in
   * shape} or {@code for i, dim in enumerate(shape)}, of a list {@code shape} this node reads off a
   * tensor, {@code t.shape} or {@code t.shape.as_list()}. Every member of the list's shape-vector
   * read must have every axis a {@link NumericDim}: an axis that is {@link TensorType.DynamicDim}
   * is {@code None} at run time, and one that is otherwise unknown carries no evidence either way.
   *
   * <p>The list is the program's own, so it may hold what the program stores in it. A store into it
   * in this node, a call of one of its methods, or a call it is passed to must come only after the
   * test, or store a value that holds no {@code None} ({@link #mayStoreNone}). The list read off a
   * tensor is new on each read, so only this node holds it until it is passed on.
   *
   * <p>Not in a node that may run traced ({@link PythonTensorAnalysisEngine#mayRunTraced}): a
   * traced function may see {@code None} on an axis a call gives a size, as one with an {@code
   * input_signature} does (<a href="https://github.com/wala/ML/issues/915">wala/ML#915</a>), and
   * the shape read there gives the call's size. Under the engine only, as the {@code len} fold
   * reads its vector ({@link #resolveLenOfShapeVector}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and shape lookup.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value.
   * @param test The block of the test of the value.
   * @return {@code true} iff the value is such an element.
   */
  private static boolean isKnownStaticSize(
      PropagationCallGraphBuilder builder, CGNode node, int vn, ISSABasicBlock test) {
    if (WorklistTypeResolver.active(builder) == null
        || MAY_RUN_TRACED
            .computeIfAbsent(builder, PythonTensorAnalysisEngine::mayRunTraced)
            .contains(node)) return false;
    DefUse du = node.getDU();
    SymbolTable st = node.getIR().getSymbolTable();
    SSAInstruction def = du.getDef(vn);
    int list;
    if (def instanceof PythonPropertyRead read) {
      // `for i, dim in enumerate(shape)`: the element is field 1 of the pair the loop takes.
      if (!st.isConstant(read.getMemberRef())
          || !(st.getConstantValue(read.getMemberRef()) instanceof Number member)
          || member.doubleValue() != 1) return false;
      int enumerated = iteratedValue(builder, node, du.getDef(read.getObjectRef()));
      if (enumerated <= 0
          || !(du.getDef(enumerated) instanceof PythonInvokeInstruction enumerate)
          || enumerate.getNumberOfUses() != 2
          || !callsOnlyBuiltin(builder, node, enumerate, PythonTypes.ENUMERATE_BUILTIN))
        return false;
      list = enumerate.getUse(1);
    } else list = iteratedValue(builder, node, def); // `for dim in shape`.
    if (list <= 0
        || !isStaticShapeListRead(builder, node, list)
        || mayStoreNone(builder, node, list, test)) return false;
    ShapeResult shapes = readShapeVectorForFold(builder, node, list, "None-test");
    if (shapes == null) return false;
    for (List<Dimension<?>> member : shapes.members()) {
      if (member == null) return false;
      for (Dimension<?> dim : member) if (!(dim instanceof NumericDim)) return false;
    }
    LOGGER.fine(
        () ->
            "The list vn "
                + list
                + " in "
                + describe(node)
                + " reads as "
                + shapes
                + ", every axis known (wala/ML#1399).");
    return true;
  }

  /**
   * Per builder, the nodes that may run traced ({@link PythonTensorAnalysisEngine#mayRunTraced}).
   * The values hold the builder's nodes, which keep the weak key reachable, so {@link #clearCaches}
   * removes the entry.
   */
  private static final Map<PropagationCallGraphBuilder, Set<CGNode>> MAY_RUN_TRACED =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The list a loop iterates, when a value is the element a loop takes: {@code next} of the
   * iterator {@code iter} makes of the list.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the calls.
   * @param node The {@link CGNode} whose IR holds the instruction.
   * @param def The instruction defining the element, or {@code null}.
   * @return The list's value number, or {@code -1} when {@code def} is not such a {@code next}.
   */
  private static int iteratedValue(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction def) {
    if (!(def instanceof PythonInvokeInstruction next)
        || next.getNumberOfUses() != 2
        || !callsOnlyBuiltin(builder, node, next, PythonTypes.NEXT_BUILTIN)
        || !(node.getDU().getDef(next.getUse(1)) instanceof PythonInvokeInstruction iter)
        || iter.getNumberOfUses() != 2
        || !callsOnlyBuiltin(builder, node, iter, PythonTypes.ITER_BUILTIN)) return -1;
    return iter.getUse(1);
  }

  /**
   * Whether every target of a call is the given builtin.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the call.
   * @param node The caller.
   * @param call The call.
   * @param builtin The builtin's type.
   * @return Whether the call has targets and each is the builtin.
   */
  private static boolean callsOnlyBuiltin(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      TypeReference builtin) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    return !targets.isEmpty()
        && targets.stream()
            .allMatch(t -> t.getMethod().getDeclaringClass().getReference().equals(builtin));
  }

  /**
   * Whether a value is a static shape this node reads off a tensor: its {@code shape} attribute, a
   * call of its {@code get_shape()}, or an {@code as_list()} call on either.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the calls.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value.
   * @return {@code true} iff the value is such a read.
   */
  private static boolean isStaticShapeListRead(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    SSAInstruction def = node.getDU().getDef(vn);
    if (staticShapeReadReceiver(builder, node, def) > 0) return true;
    if (!(def instanceof PythonInvokeInstruction call)
        || call.getNumberOfUses() != 1
        || !(node.getDU().getDef(call.getUse(0)) instanceof PythonPropertyRead method))
      return false;
    SymbolTable st = node.getIR().getSymbolTable();
    return st.isStringConstant(method.getMemberRef())
        && "as_list".equals(st.getStringValue(method.getMemberRef()))
        && staticShapeReadReceiver(builder, node, node.getDU().getDef(method.getObjectRef())) > 0;
  }

  /**
   * Whether this node may store {@code None} into a list before a test reads it: a use of the list
   * from which the test may be reached, other than a read, a truth test, {@code enumerate}, {@code
   * iter}, {@code len} or a return, and other than a store, or a call of one of the methods {@link
   * #LIST_METHOD_STORES} names, whose stored values may not be {@code None}. A value may be {@code
   * None} unless its points-to set is non-empty and holds no {@code None} constant. A method that
   * stores an iterable's elements, as {@code extend} does, is not read: its argument's points-to
   * set says nothing of the elements.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis reads the values.
   * @param node The {@link CGNode} whose IR holds the list.
   * @param list The list's value number.
   * @param test The block of the test.
   * @return {@code true} unless every use of the list is one of those.
   */
  private static boolean mayStoreNone(
      PropagationCallGraphBuilder builder, CGNode node, int list, ISSABasicBlock test) {
    DefUse du = node.getDU();
    SymbolTable st = node.getIR().getSymbolTable();
    SSACFG cfg = node.getIR().getControlFlowGraph();
    for (Iterator<SSAInstruction> uses = du.getUses(list); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (use.iIndex() >= 0 && !reaches(cfg, cfg.getBlockForInstruction(use.iIndex()), test))
        continue; // It runs only after the test.
      if (use instanceof PythonPropertyWrite write) {
        if (write.getObjectRef() == list && write.getValue() != list) {
          if (mayBeNone(builder, node, write.getValue())) return true;
          continue;
        }
        return true;
      }
      if (use instanceof PythonPropertyRead read && read.getObjectRef() == list) {
        if (!st.isStringConstant(read.getMemberRef())) continue; // A subscript.
        // A method of the list: each call of it stores nothing that may be `None`.
        Set<Integer> stored = LIST_METHOD_STORES.get(st.getStringValue(read.getMemberRef()));
        if (stored == null) return true;
        for (Iterator<SSAInstruction> calls = du.getUses(read.getDef()); calls.hasNext(); ) {
          if (!(calls.next() instanceof PythonInvokeInstruction call)
              || call.getUse(0) != read.getDef()
              || !call.getKeywords().isEmpty()
              || call.firstStarredPosition() > 0) return true;
          for (int position : stored)
            if (position >= call.getNumberOfUses()
                || mayBeNone(builder, node, call.getUse(position))) return true;
        }
        continue;
      }
      if (use instanceof EachElementGetInstruction
          || use instanceof SSAReturnInstruction
          || use instanceof SSAUnaryOpInstruction
          || use instanceof SSAConditionalBranchInstruction) continue;
      if (use instanceof PythonInvokeInstruction call
          && call.getUse(0) != list
          && (callsOnlyBuiltin(builder, node, call, PythonTypes.ENUMERATE_BUILTIN)
              || callsOnlyBuiltin(builder, node, call, PythonTypes.ITER_BUILTIN)
              || LEN_BUILTIN_TYPE_NAME.equals(builtinName(builder, node, call)))) continue;
      return true;
    }
    return false;
  }

  /**
   * The methods of a list {@link #mayStoreNone} reads, each with the positions of the call's uses
   * whose values it stores: {@code append(v)} and {@code insert(i, v)} store {@code v}, and the
   * others store nothing.
   */
  private static final Map<String, Set<Integer>> LIST_METHOD_STORES =
      Map.ofEntries(
          Map.entry("append", Set.of(1)),
          Map.entry("insert", Set.of(2)),
          Map.entry("pop", Set.of()),
          Map.entry("remove", Set.of()),
          Map.entry("sort", Set.of()),
          Map.entry("reverse", Set.of()),
          Map.entry("index", Set.of()),
          Map.entry("count", Set.of()),
          Map.entry("copy", Set.of()),
          Map.entry("clear", Set.of()));

  /**
   * Whether a block may run before another: a path of the control-flow graph's edges leads from the
   * one to the other, or they are the same block.
   *
   * @param cfg The control-flow graph.
   * @param from The first block.
   * @param to The second block.
   * @return {@code true} iff {@code to} is reachable from {@code from}.
   */
  private static boolean reaches(SSACFG cfg, ISSABasicBlock from, ISSABasicBlock to) {
    Set<ISSABasicBlock> seen = HashSetFactory.make();
    Deque<ISSABasicBlock> work = new ArrayDeque<>();
    work.push(from);
    while (!work.isEmpty()) {
      ISSABasicBlock block = work.pop();
      if (block.equals(to)) return true;
      if (!seen.add(block)) continue;
      for (ISSABasicBlock successor : Iterator2Iterable.make(cfg.getSuccNodes(block)))
        work.push(successor);
    }
    return false;
  }

  /**
   * The type name of a call's one target, or {@code null} when it has none or several.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the call.
   * @param node The caller.
   * @param call The call.
   * @return The name, or {@code null}.
   */
  private static String builtinName(
      PropagationCallGraphBuilder builder, CGNode node, SSAAbstractInvokeInstruction call) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
    return targets.size() == 1
        ? targets
            .iterator()
            .next()
            .getMethod()
            .getDeclaringClass()
            .getReference()
            .getName()
            .toString()
        : null;
  }

  /**
   * Whether a value may be {@code None}: its points-to set is empty, or holds the {@code None}
   * constant.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis reads the value.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value.
   * @return {@code true} unless the value's points-to set is non-empty and holds no {@code None}.
   */
  private static boolean mayBeNone(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0 || node.getIR().getSymbolTable().isNullConstant(vn)) return true;
    if (node.getIR().getSymbolTable().isConstant(vn)) return false;
    OrdinalSet<InstanceKey> pts =
        builder
            .getPointerAnalysis()
            .getPointsToSet(
                builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn));
    if (pts.isEmpty()) return true;
    for (InstanceKey key : pts)
      if (PythonSSAPropagationCallGraphBuilder.isNoneConstant(key)) return true;
    return false;
  }

  /**
   * The lists whose emptiness {@link #isEmptyListWhenRead} is deciding on this thread: a list whose
   * every append is guarded by a test of the list itself is not decided.
   */
  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> EMPTY_LIST_FOLDS_IN_PROGRESS =
      ThreadLocal.withInitial(HashSetFactory::make);

  /**
   * Whether a value is a list that is empty wherever this node reads it (wala/ML#1399): a list
   * literal {@code []} this node makes, every use of which that may add to it is in a block that
   * never runs ({@link #isDeadByGuard}). A use that may add to it is a store into it, a call of one
   * of its methods, or a use other than a read, a truth test, {@code iter}, {@code len} or a
   * return.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and guard lookup.
   * @param node The {@link CGNode} whose IR defines the value.
   * @param vn The value.
   * @return {@code true} iff the value is such a list.
   */
  private static boolean isEmptyListWhenRead(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    DefUse du = node.getDU();
    if (!(du.getDef(vn) instanceof SSANewInstruction literal)
        || !literal.getConcreteType().equals(PythonTypes.list)) return false;
    Pair<CGNode, Integer> frame = Pair.make(node, vn);
    if (!EMPTY_LIST_FOLDS_IN_PROGRESS.get().add(frame)) return false;
    try {
      SSACFG cfg = node.getIR().getControlFlowGraph();
      SymbolTable st = node.getIR().getSymbolTable();
      for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); ) {
        SSAInstruction use = uses.next();
        if (use instanceof EachElementGetInstruction
            || use instanceof SSAReturnInstruction
            || use instanceof SSAUnaryOpInstruction
            || use instanceof SSAConditionalBranchInstruction
            || (use instanceof PythonPropertyRead read
                && read.getObjectRef() == vn
                && !st.isStringConstant(read.getMemberRef()))
            || (use instanceof PythonInvokeInstruction call
                && call.getUse(0) != vn
                && (callsOnlyBuiltin(builder, node, call, PythonTypes.ITER_BUILTIN)
                    || LEN_BUILTIN_TYPE_NAME.equals(builtinName(builder, node, call))))) continue;
        if (use.iIndex() < 0
            || !isDeadByGuard(builder, node, cfg, cfg.getBlockForInstruction(use.iIndex())))
          return false;
      }
      LOGGER.fine(
          () ->
              "The list vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " is empty when read (wala/ML#1399).");
      return true;
    } finally {
      EMPTY_LIST_FOLDS_IN_PROGRESS.get().remove(frame);
    }
  }

  /**
   * Whether a block never runs because a guard above it is never taken toward it: going up from the
   * block while each block has one normal predecessor, some edge folds to not taken ({@link
   * #decideEdgeFromBranchBlock}). This decides a block of a dead arm without walking the whole
   * node, which a fold made during that walk cannot do.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for guard lookup.
   * @param node The {@link CGNode} whose IR holds the block.
   * @param cfg The node's control-flow graph.
   * @param block The block.
   * @return {@code true} iff such an edge is found.
   */
  private static boolean isDeadByGuard(
      PropagationCallGraphBuilder builder, CGNode node, SSACFG cfg, ISSABasicBlock block) {
    Set<ISSABasicBlock> seen = HashSetFactory.make();
    while (block != null && seen.add(block)) {
      Collection<ISSABasicBlock> preds = cfg.getNormalPredecessors(block);
      if (preds.size() != 1) return false;
      ISSABasicBlock pred = preds.iterator().next();
      if (Boolean.FALSE.equals(decideEdgeFromBranchBlock(builder, node, cfg, pred, block)))
        return true;
      block = pred;
    }
    return false;
  }

  /**
   * Reads a shape vector for a guard fold, under the guards the folds over a vector share
   * (wala/ML#1020): the read is computed per evaluation, a fold that re-enters itself declines, and
   * a read that is the engine's interim value of a cycle declines and is recorded as such.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and shape lookup.
   * @param node The {@link CGNode} whose IR defines the vector.
   * @param vn The vector's value number.
   * @param fold The fold's name, for the log.
   * @return The vector's read, or {@code null} when the fold declines: the read re-entered the
   *     fold, failed, is interim, has an unknown remainder or has no member.
   */
  private static ShapeResult readShapeVectorForFold(
      PropagationCallGraphBuilder builder, CGNode node, int vn, String fold) {
    // The fold is computed per evaluation, never joined: a guard whose vector is read through a
    // descent into the guard's own function (a layer loop whose layers share one instance key)
    // re-enters the fold, and the re-entry has no answer yet. During the fixpoint it is an interim
    // decline whether or not the engine saw a cycle (RANK_FOLDS_REENTERED): the descent that asked
    // defers and is registered for the settled recomputation, the dead arm contributes nothing to
    // the vector's own read, and the fold decides from the live members, the least fixpoint the
    // resolver computes from ⊥ everywhere else. At the settlement pass it stays interim, the
    // recomputation's ⊥ never replacing a non-⊥ settled value; on the null-engine path it is a
    // plain decline, both arms standing. A joined query was measured to freeze one evaluation's
    // unknown for good; a re-entry read as final during the fixpoint was measured to leave three
    // contexts of a transformer stack undecided, and one read as final at settlement to widen the
    // exact values the fixpoint had reached.
    Pair<CGNode, Integer> frame = Pair.make(node, vn);
    Set<Pair<CGNode, Integer>> inProgress = RANK_FOLDS_IN_PROGRESS.get();
    if (inProgress.contains(frame)) {
      RANK_FOLDS_REENTERED.get().add(frame);
      FOLD_REENTRIES.get()[0]++;
      noteGuardDecision();
      if (!isObservationFinal(builder)) INTERIM_GUARD_DECLINES.get()[0]++;
      LOGGER.fine(
          () ->
              "The "
                  + fold
                  + " fold of vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " re-entered itself.");
      return null;
    }
    inProgress.add(frame);
    ShapeResult shapes;
    try {
      shapes = new ShapeVectorReader(node).getShapeResultOfShapeVector(builder, node, vn);
    } catch (RuntimeException e) {
      return null;
    } finally {
      inProgress.remove(frame);
      RANK_FOLDS_REENTERED.get().remove(frame);
    }
    if (recordInterimGuardDecline(builder, shapes)) {
      LOGGER.fine(
          () ->
              "The "
                  + fold
                  + " fold of vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " read a converging vector.");
      return null;
    }
    if (shapes.hasUnknown() || shapes.members().isEmpty()) {
      LOGGER.fine(
          () ->
              "The "
                  + fold
                  + " fold of vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " declines on "
                  + shapes
                  + ".");
      return null;
    }
    return shapes;
  }

  /**
   * A generator that exists only to run the shape-vector walk from a static fold (wala/ML#1020).
   * The walk resolves the node and value number it is handed and consults no anchor, and under the
   * engine its steps are {@code (node, vn)}-keyed queries, so which instance runs it does not
   * matter; the fold has no generator of its own, since a shape list held in a local has no tensor
   * to anchor one on. It produces nothing itself.
   */
  private static final class ShapeVectorReader extends TensorGenerator {

    ShapeVectorReader(CGNode node) {
      super(node);
    }

    @Override
    protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
      return null;
    }

    @Override
    protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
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

    @Override
    protected int getDTypeParameterPosition() {
      return UNDEFINED_PARAMETER_POSITION;
    }

    @Override
    protected String getDTypeParameterName() {
      return null;
    }
  }

  /**
   * Resolves a rank predicate operand — {@code x.shape.ndims} or {@code x.shape.rank} — to the base
   * tensor's statically-known rank (wala/ML#882). The operand's def is a property read of {@code
   * ndims}/{@code rank} whose object is itself a {@code shape} property read; the base tensor's
   * rank is the common rank of its resolved shapes, read node-intrinsically through the same {@link
   * TensorGeneratorFactory#getGenerator} path the shape machinery uses. Being env-free, it serves
   * both the wala/ML#746 return-arm fold and the wala/ML#763 phi-arm fold; the phi-arm fold is what
   * removes the spurious member a rank guard's infeasible arm contributes.
   *
   * <p>Declines (returns {@code null}) when the base may have more than one creator ({@link
   * TensorGeneratorFactory#mayHaveSeveralCreators}), since the generator reads only the first one
   * (wala/ML#1188), and otherwise unless every resolved shape member is present and all agree on
   * rank. That agreement is load-bearing in the field: a single embedding parameter resolves to
   * seven different shapes across call contexts — {@code (8,10)}, {@code (16,100)}, {@code
   * (1,512)}, {@code (2,10)}, {@code (6,128)}, {@code (2,4)}, {@code (8,100)} — all rank 2.
   * Reducing to the shared rank decides; a design carrying the shape would find seven disagreeing
   * values and give up. Reducing rather than carrying the shape is what makes the fold fire on the
   * real site.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for shape resolution.
   * @param node The {@link CGNode} whose IR defines the operand.
   * @param outer The {@code ndims}/{@code rank} property read.
   * @return The base tensor's rank, or {@code null} when the operand is not a rank predicate or the
   *     base's rank is not statically and unambiguously known.
   */
  private static Integer resolveRankPredicate(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead outer) {
    String outerName = resolvePropertyName(builder, node, outer);
    if (!"ndims".equals(outerName) && !"rank".equals(outerName)) return null;
    SSAInstruction innerDef = node.getDU().getDef(outer.getObjectRef());
    int baseVn;
    if (innerDef instanceof PythonPropertyRead inner) {
      if (!"shape".equals(resolvePropertyName(builder, node, inner))) return null;
      baseVn = inner.getObjectRef();
    } else
      // The shape `x.get_shape()` returns is the one `x.shape` reads (wala/ML#1280).
      baseVn = staticShapeReadReceiver(builder, node, innerDef);
    if (baseVn <= 0) return null;
    PointerKey basePK =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, baseVn);
    if (builder.getPropagationSystem().isImplicit(basePK)) return null;
    PointsToSetVariable baseVar = builder.getPropagationSystem().findOrCreatePointsToSet(basePK);
    if (baseVar == null) return null;
    // The generator below reads the first creator the walk back from the base reaches. A base
    // merged from several creators, such as a φ over a rank-2 and a rank-3 tensor, may take a rank
    // that one does not have, so the guard is left undecided (wala/ML#1188).
    if (TensorGeneratorFactory.mayHaveSeveralCreators(baseVar, builder)) return null;
    Set<List<Dimension<?>>> shapes;
    try {
      TensorGenerator generator = TensorGeneratorFactory.getGenerator(baseVar, builder);
      if (generator == null) return null;
      // Diverted through the engine's memo layer, as ModelCall.getDefaultShapes is (wala/ML#753):
      // the direct one-argument read recursed outside the engine when the base's generator walked
      // to the callers, whose branch-reachability filter evaluated this same predicate, and the
      // analysis died by StackOverflowError (wala/ML#923). Through the engine the first read is a
      // query evaluation and the re-entrant read observes its interim value, so the predicate
      // declines and the branch stays two-way. The legacy collapse is kept deliberately: the direct
      // read saw a partial result as null through every generator's legacy path, so the predicate
      // declined on it, and toLegacy() holds that; members() would have decided a rank from the
      // resolvable subset while an unknown remainder may hold another (wala/ML#934).
      ShapeResult read = memoizedShapeResult(builder, generator);
      if (recordInterimGuardDecline(builder, read)) return null;
      shapes = read.toLegacy();
    } catch (RuntimeException e) {
      return null;
    }
    if (shapes == null || shapes.isEmpty()) return null;
    Integer rank = null;
    for (List<Dimension<?>> member : shapes) {
      if (member == null) return null;
      if (rank == null) rank = member.size();
      else if (rank != member.size()) return null;
    }
    return rank;
  }

  /**
   * Resolves a property read's member name to a constant string, reading the {@link String} {@link
   * ConstantKey} the member reference points to.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to lookup.
   * @param node The {@link CGNode} whose IR contains the read.
   * @param read The property read.
   * @return The member name, or {@code null} when it is not a resolvable string constant.
   */
  static String resolvePropertyName(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, read.getMemberRef())))) {
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() instanceof String)
        return (String) ((ConstantKey<?>) ik).getValue();
    }
    return null;
  }

  /**
   * Compares two folded constants for equality under Python semantics: numbers numerically, other
   * kinds by {@link Object#equals}.
   *
   * @param left One constant.
   * @param right The other constant.
   * @return Whether the two are equal.
   */
  private static boolean constantsEqual(Object left, Object right) {
    // Python booleans are integers: `False == 0` and `True == 1` hold, and the lowered branch
    // tests the guard value against the integer zero, so the boolean normalizes before comparing
    // (getting this wrong inverts the branch polarity and prunes the runtime arm).
    Object l = normalizeBoolean(left);
    Object r = normalizeBoolean(right);
    if (l instanceof Number && r instanceof Number)
      return ((Number) l).doubleValue() == ((Number) r).doubleValue();
    return l.equals(r);
  }

  /**
   * Computes a call site's constant parameter bindings for a callee (wala/ML#746): each callee
   * parameter value number whose argument at this site folds to a constant maps to that constant.
   * Positional and keyword arguments mirror {@code
   * PythonSSAPropagationCallGraphBuilder.processCallingConstraints}'s binding, and an unpassed
   * defaulted parameter takes its materialized default global's constant (wala/ML#743). Every
   * source is analysis-stable substrate (symbol tables, the finished pointer analysis), so the
   * binding is a function of the call site alone.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for constant lookup.
   * @param caller The calling {@link CGNode}.
   * @param invoke The call-site invoke.
   * @param callee The callee {@link CGNode}.
   * @return The bindings, keyed by callee parameter value number; empty when none fold.
   */
  static Map<Integer, Object> computeCallSiteConstantBindings(
      PropagationCallGraphBuilder builder,
      CGNode caller,
      SSAAbstractInvokeInstruction invoke,
      CGNode callee) {
    if (!(invoke instanceof PythonInvokeInstruction)) return Collections.emptyMap();
    PythonInvokeInstruction call = (PythonInvokeInstruction) invoke;
    IR calleeIR = callee.getIR();
    if (calleeIR == null) return Collections.emptyMap();
    int numParams = callee.getMethod().getNumberOfParameters();
    Map<Integer, Object> bindings = HashMapFactory.make();
    Set<Integer> boundParams = HashSetFactory.make();

    for (int i = 0; i < call.getNumberOfPositionalParameters() && i < numParams; i++) {
      boundParams.add(i);
      Object constant = resolveFrameConstant(builder, caller, call.getUse(i));
      if (constant != null) bindings.put(i + 1, constant);
    }

    for (String argName : call.getKeywords()) {
      for (int i = 0; i < numParams; i++) {
        String[] paramNames = calleeIR.getLocalNames(0, i + 1);
        if (paramNames == null) continue;
        boolean matches = false;
        for (String destName : paramNames) matches |= argName.equals(destName);
        if (!matches) continue;
        boundParams.add(i);
        Object constant = resolveFrameConstant(builder, caller, call.getUse(argName));
        if (constant != null) bindings.put(i + 1, constant);
        break;
      }
    }

    int firstDefaulted = numParams - callee.getMethod().getNumberOfDefaultParameters();
    for (int i = firstDefaulted; i < numParams; i++) {
      if (boundParams.contains(i)) continue;
      Object constant = resolveDefaultGlobalConstant(builder, callee, i);
      if (constant != null) bindings.put(i + 1, constant);
    }
    return bindings;
  }

  /**
   * Resolves a caller-frame value number to a constant: a symbol-table constant, or a points-to set
   * holding a single {@link ConstantKey}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to lookup.
   * @param caller The frame's {@link CGNode}.
   * @param vn The value number.
   * @return The constant, or {@code null} when the value does not fold.
   */
  private static Object resolveFrameConstant(
      PropagationCallGraphBuilder builder, CGNode caller, int vn) {
    if (vn <= 0 || caller.getIR() == null) return null;
    SymbolTable st = caller.getIR().getSymbolTable();
    if (st.isConstant(vn)) return constantValueOf(st.getConstantValue(vn));
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, vn);
    OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(pk);
    InstanceKey only = onlyKeyWithoutClientOnlyKeys(pts);
    if (only == null) return null;
    // A `@click.option` default decides no guard (wala/ML#971): it is the value of the one
    // invocation that passes no option, not the only binding the command line admits.
    if (PythonSSAPropagationCallGraphBuilder.isClickDefault(only)) return null;
    if (!(only instanceof ConstantKey)) return null;
    // As in the guard fold: the one constant does not stand for a value no points-to set holds.
    if (mayTakeUnseenValue(builder, caller, vn, HashSetFactory.make())) return null;
    return pointsToConstantValue(pts, (ConstantKey<?>) only);
  }

  /**
   * Resolves a defaulted parameter's materialized default to a constant, reading the {@code
   * <class>_defaults_<i>} global the translator writes and the call processing binds unpassed
   * parameters to (wala/ML#743).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for points-to lookup.
   * @param callee The callee {@link CGNode}.
   * @param paramIndex The zero-based parameter index.
   * @return The default's constant, or {@code null} when the global holds anything but a single
   *     constant.
   */
  private static Object resolveDefaultGlobalConstant(
      PropagationCallGraphBuilder builder, CGNode callee, int paramIndex) {
    String name = callee.getMethod().getDeclaringClass().getName() + "_defaults_" + paramIndex;
    FieldReference global =
        FieldReference.findOrCreate(Root, Atom.findOrCreateUnicodeAtom("global " + name), Root);
    IField f = builder.getClassHierarchy().resolveField(global);
    if (f == null) return null;
    OrdinalSet<InstanceKey> pts =
        builder.getPointerAnalysis().getPointsToSet(new StaticFieldKey(f));
    InstanceKey only = onlyKeyWithoutClientOnlyKeys(pts);
    if (only == null) return null;
    // A `@click.option` default is written under a global of its own, but it reaches this one
    // when a nested function's Python default IS the click parameter (`def pick(flag=wide)`):
    // the parameter's marker key flows into the nested function's defaults global through an
    // ordinary assignment, so the refusal is needed here as well (wala/ML#971).
    if (PythonSSAPropagationCallGraphBuilder.isClickDefault(only)) return null;
    return only instanceof ConstantKey ? pointsToConstantValue(pts, (ConstantKey<?>) only) : null;
  }

  /**
   * Computes the callee blocks reachable from entry when every conditional branch decidable under
   * the call site's constant bindings takes only its decided edge (wala/ML#746). Undecidable
   * branches keep both edges, and exceptional edges always follow, so the walk only ever prunes
   * edges the site's constants prove untaken.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for constant lookup.
   * @param callee The callee {@link CGNode}.
   * @param env The call site's constant bindings, keyed by parameter value number.
   * @return The reachable blocks.
   */
  static Set<ISSABasicBlock> computeReachableBlocksUnderBindings(
      PropagationCallGraphBuilder builder, CGNode callee, Map<Integer, Object> env) {
    return computeReachableBlocksUnderBindings(builder, callee, env, null);
  }

  /**
   * As {@link #computeReachableBlocksUnderBindings(PropagationCallGraphBuilder, CGNode, Map)}, but
   * deciding only the branches in blocks that can reach one of the given blocks. A branch no path
   * to them passes through cannot change whether they are reachable, so their membership in the
   * result is the same, and a block that cannot reach them may be in it where the full walk would
   * prune it. Deciding such a branch can read a value its own block's call computes, as a guard on
   * a call's result after the call does, so a read of that call's argument re-entered itself.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for constant lookup.
   * @param callee The callee {@link CGNode}.
   * @param env The call site's constant bindings, keyed by parameter value number.
   * @param targets The blocks whose reachability is asked, or {@code null} for every block.
   * @return The reachable blocks.
   * @implNote The walk is written by hand so that it decides a branch only in a block it reaches:
   *     deciding one reads shapes and constants, and can re-enter a read in progress. WALA's {@link
   *     com.ibm.wala.ipa.cfg.PrunedCFG} does not fit, since building it also walks backward from
   *     the exit, deciding branches in blocks this walk never reaches, and keeps only the blocks on
   *     a path from the entry to the exit.
   */
  static Set<ISSABasicBlock> computeReachableBlocksUnderBindings(
      PropagationCallGraphBuilder builder,
      CGNode callee,
      Map<Integer, Object> env,
      Set<ISSABasicBlock> targets) {
    SSACFG cfg = callee.getIR().getControlFlowGraph();
    Set<ISSABasicBlock> deciding = null;
    if (targets != null) {
      deciding = HashSetFactory.make(targets);
      Deque<ISSABasicBlock> back = new ArrayDeque<>(targets);
      while (!back.isEmpty())
        for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(back.poll()); it.hasNext(); ) {
          ISSABasicBlock pred = it.next();
          if (deciding.add(pred)) back.add(pred);
        }
    }
    Set<ISSABasicBlock> reachable = HashSetFactory.make();
    Deque<ISSABasicBlock> work = new ArrayDeque<>();
    reachable.add(cfg.entry());
    work.add(cfg.entry());
    while (!work.isEmpty()) {
      ISSABasicBlock block = work.poll();
      Collection<ISSABasicBlock> normals = cfg.getNormalSuccessors(block);
      Collection<ISSABasicBlock> kept = normals;
      if (normals.size() == 2
          && (deciding == null || deciding.contains(block))
          && block.getLastInstructionIndex() >= block.getFirstInstructionIndex()
          && block.getLastInstructionIndex() >= 0
          && block.getLastInstruction() instanceof SSAConditionalBranchInstruction) {
        SSAConditionalBranchInstruction branch =
            (SSAConditionalBranchInstruction) block.getLastInstruction();
        Boolean condition = evaluateBranchComparison(builder, callee, branch, env);
        if (condition != null) {
          ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
          if (target != null && normals.contains(target)) {
            List<ISSABasicBlock> taken = new ArrayList<>();
            for (ISSABasicBlock successor : normals)
              if (successor.equals(target) == condition) taken.add(successor);
            kept = taken;
          }
        }
      }
      for (ISSABasicBlock successor : kept) if (reachable.add(successor)) work.add(successor);
      for (ISSABasicBlock successor : cfg.getExceptionalSuccessors(block))
        if (reachable.add(successor)) work.add(successor);
    }
    return reachable;
  }

  /**
   * Computes a callee's feasible return value numbers under the given (possibly empty) constant
   * bindings (wala/ML#746): with an empty environment the fold still decides guards whose compared
   * values are node-wide points-to singletons, which covers callees whose contexts are per call
   * site. Returns {@code null} when no return-bearing block prunes, so callers can skip filtering
   * entirely.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for constant lookup.
   * @param callee The callee {@link CGNode}.
   * @param env The call site's constant bindings, possibly empty.
   * @return The feasible return value numbers, or {@code null} when nothing prunes.
   */
  static Set<Integer> computeFeasibleReturnValueNumbers(
      PropagationCallGraphBuilder builder, CGNode callee, Map<Integer, Object> env) {
    if (callee.getIR() == null) return null;
    // A callee with fewer than two returns prunes none and keeps one, so the answer is null
    // whatever the walk finds. A read after the analysis skips the walk's branch folds, which can
    // read shapes (wala/ML#1186); under the resolver the walk still runs, as its reads register the
    // dependency edges cycle detection relies on.
    if (afterAnalysisShortcuts
        && WorklistTypeResolver.active(builder) == null
        && countReturns(callee.getIR()) < 2) {
      AFTER_ANALYSIS_SKIPS.incrementAndGet();
      return null;
    }
    Set<ISSABasicBlock> reachable = computeReachableBlocksUnderBindings(builder, callee, env);
    Set<Integer> feasible = HashSetFactory.make();
    boolean pruned = false;
    for (ISSABasicBlock block : callee.getIR().getControlFlowGraph())
      for (SSAInstruction instruction : block) {
        if (!(instruction instanceof SSAReturnInstruction)) continue;
        if (!reachable.contains(block)) pruned = true;
        else feasible.add(((SSAReturnInstruction) instruction).getResult());
      }
    return pruned && !feasible.isEmpty() ? feasible : null;
  }

  /**
   * Whether a read after the analysis skips the branch-fold work whose result it discards (<a
   * href="https://github.com/wala/ML/issues/1186">wala/ML#1186</a>). Only a test turns it off, to
   * compare the answers either way.
   */
  static volatile boolean afterAnalysisShortcuts = true;

  /** The number of times a read after the analysis skipped such work, for tests. */
  static final AtomicLong AFTER_ANALYSIS_SKIPS = new AtomicLong();

  /**
   * Counts the returns in an IR.
   *
   * @param ir The IR.
   * @return The number of its {@link SSAReturnInstruction}s.
   */
  private static int countReturns(IR ir) {
    int ret = 0;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction instanceof SSAReturnInstruction) ret++;
    return ret;
  }

  /**
   * The value the guard folds read for Python's {@code None}: the folds answer {@code null} for a
   * value that does not fold, and {@code None}'s constant value is {@code null}, so without a
   * stand-in a comparison with {@code None} never folds, whatever the other side holds
   * (wala/ML#1416). The comparison a {@code for} loop's lowering makes is excluded where it is read
   * ({@link #isLoweredLoopTest}).
   */
  static final Object NONE =
      new Object() {
        @Override
        public String toString() {
          return "None";
        }
      };

  /**
   * A constant's value as the guard folds read it: {@link #NONE} for {@code None}, the value itself
   * otherwise.
   *
   * @param value A symbol-table constant or a {@link ConstantKey}'s value.
   * @return The value to compare.
   */
  private static Object constantValueOf(Object value) {
    return value == null ? NONE : value;
  }

  /**
   * The value of the one constant a points-to set holds beside its keys for clients only, as the
   * guard folds read it. A {@code None} reads as {@link #NONE} only when it is the set's one key: a
   * scalar's type-level key beside it, which {@link
   * com.ibm.wala.cast.python.util.Util#onlyKeyWithoutClientOnlyKeys} leaves out, says the value may
   * also be a number, bool or string of unknown value, so the set does not decide a test of {@code
   * None} (wala/ML#1416).
   *
   * @param pts The points-to set.
   * @param only Its one constant beside its keys for clients only.
   * @return The value, or {@code null} for a {@code None} that is not the set's one key.
   */
  private static Object pointsToConstantValue(OrdinalSet<InstanceKey> pts, ConstantKey<?> only) {
    if (only.getValue() != null) return only.getValue();
    return pts.size() == 1 ? NONE : null;
  }

  /**
   * Whether a comparison is the test a {@code for} loop's lowering makes: the key the loop reads
   * off its collection ({@code a property name of}) compared with {@code None}, which ends the loop
   * when the collection has no more keys. The key's points-to set holds the collection's keys, not
   * that {@code None}, so the comparison does not fold (wala/ML#1416).
   *
   * @param node The {@link CGNode} whose IR holds the comparison.
   * @param binop The comparison.
   * @return Whether it compares a loop's key with {@code None}.
   */
  private static boolean isLoweredLoopTest(CGNode node, SSABinaryOpInstruction binop) {
    SymbolTable st = node.getIR().getSymbolTable();
    for (int i = 0; i < 2; i++)
      if (st.isNullConstant(binop.getUse(i))
          && node.getDU().getDef(binop.getUse(1 - i)) instanceof EachElementGetInstruction)
        return true;
    return false;
  }

  /**
   * Normalizes a Python boolean constant to its integer value.
   *
   * @param value The constant.
   * @return {@code 1} or {@code 0} for a boolean; the value itself otherwise.
   */
  private static Object normalizeBoolean(Object value) {
    if (value instanceof Boolean) return ((Boolean) value) ? 1 : 0;
    return value;
  }

  /**
   * Compares two numeric constants, expecting the given sign.
   *
   * @param left One constant.
   * @param right The other constant.
   * @param expectedSign {@code -1} for less-than, {@code 1} for greater-than.
   * @return The comparison outcome, or {@code null} when either side is not a number.
   */
  private static Boolean compareNumbers(Object left, Object right, int expectedSign) {
    Object l = normalizeBoolean(left);
    Object r = normalizeBoolean(right);
    if (!(l instanceof Number) || !(r instanceof Number)) return null;
    int sign = Double.compare(((Number) l).doubleValue(), ((Number) r).doubleValue());
    return Integer.signum(sign) == expectedSign;
  }

  /**
   * Negates a nullable boolean.
   *
   * @param value The value to negate, or {@code null}.
   * @return The negation, or {@code null}.
   */
  private static Boolean negate(Boolean value) {
    return value == null ? null : !value;
  }

  /**
   * Resolves an argument's shapes by the points-to walk, falling back through the SSA chain when
   * the walk yields nothing. A value can reach a parameter with exact dataflow state and an empty
   * points-to set (a destructured tuple dataset element's read has an implicit pointer key), and a
   * generator whose input read stops at the bare walk floors its whole downstream chain at ⊤ there
   * (wala/ML#845); the fallback re-dispatches on the caller-side value number, where the factory's
   * trace-back reaches the value's producer (wala/ML#358, wala/ML#855).
   *
   * @param builder The propagation call graph builder.
   * @param index The argument's positional index.
   * @param name The argument's keyword name.
   * @return The resolved shapes, or {@code null} when neither path resolves (⊤ for a tensor-valued
   *     argument).
   */
  protected Set<List<Dimension<?>>> getArgumentShapesWithFallback(
      PropagationCallGraphBuilder builder, int index, String name) {
    // The value flowing into a composed layer is the fold's running shape, which no argument of
    // this generator's anchoring names (wala/ML#832).
    if (this.composedArguments != null && index == LAYER_INPUTS_ARGUMENT_POSITION)
      return this.composedArguments.inputShapes();

    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, index, name);
    if (pts != null && !pts.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, pts);
      if (shapes != null && !shapes.isEmpty()) return shapes;
    }
    int vn = this.getArgumentValueNumber(builder, index, name, true);
    if (vn > 0) {
      LOGGER.fine(
          () ->
              "PTS walk produced no shapes for argument "
                  + name
                  + "; attempting SSA-chain fallback on vn="
                  + vn
                  + ".");
      try {
        Set<List<Dimension<?>>> viaSsa = this.getShapes(builder, this.getNode(), vn);
        if (viaSsa != null && !viaSsa.isEmpty()) return viaSsa;
      } catch (IllegalArgumentException e) {
        LOGGER.fine(() -> "SSA-chain fallback IAE for vn=" + vn + ": " + e.getMessage() + ".");
      }
    }
    return null;
  }

  /**
   * The dtype counterpart of {@link #getArgumentShapesWithFallback(PropagationCallGraphBuilder,
   * int, String)} (wala/ML#855).
   *
   * @param builder The propagation call graph builder.
   * @param index The argument's positional index.
   * @param name The argument's keyword name.
   * @return The resolved dtypes, or {@code null} when neither path resolves.
   */
  protected Set<DType> getArgumentDTypesWithFallback(
      PropagationCallGraphBuilder builder, int index, String name) {
    // The dtype twin of the shape seam above (wala/ML#832).
    if (this.composedArguments != null && index == LAYER_INPUTS_ARGUMENT_POSITION)
      return this.composedArguments.inputDTypes();

    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, index, name);
    if (pts != null && !pts.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, pts);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }
    int vn = this.getArgumentValueNumber(builder, index, name, true);
    if (vn > 0) {
      try {
        Set<DType> viaSsa = this.getDTypes(builder, this.getNode(), vn);
        if (viaSsa != null && !viaSsa.isEmpty()) return viaSsa;
      } catch (IllegalArgumentException e) {
        LOGGER.fine(
            () -> "Dtype SSA-chain fallback IAE for vn=" + vn + ": " + e.getMessage() + ".");
      }
    }
    return null;
  }

  /**
   * Resolves a parameter's producing sites through the caller chain (bounded): the (frame, value
   * number) pairs whose definitions are actual instructions rather than parameters. A trampoline
   * caller's actual is itself a parameter, so the resolution recurses until a real definition or
   * the depth bound. wala/ML#796.
   *
   * @param builder The propagation call graph builder.
   * @param node The frame holding the parameter.
   * @param vn The parameter's value number.
   * @param depth The current recursion depth; resolution stops at 8.
   * @return The (frame, value number) pairs with non-parameter definitions.
   */
  private static Set<Pair<CGNode, Integer>> producingInvokeSites(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int depth) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    if (depth > 8 || node.getIR() == null) return ret;
    if (vn > node.getIR().getSymbolTable().getNumberOfParameters()) return ret;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, node)) {
      int useIdx = vn - 1;
      if (useIdx < 0 || useIdx >= callerInvoke.snd.getNumberOfUses()) continue;
      int actualVn = callerInvoke.snd.getUse(useIdx);
      SSAInstruction actualDef = callerInvoke.fst.getDU().getDef(actualVn);
      if (actualDef == null)
        ret.addAll(producingInvokeSites(builder, callerInvoke.fst, actualVn, depth + 1));
      else ret.add(Pair.make(callerInvoke.fst, actualVn));
    }
    return ret;
  }

  /**
   * Core of {@code findCalleeTupleFieldStores}: peel the given field from the return-tuples of the
   * invoke's user-body callees (trampoline-expanded, bounded).
   *
   * @param builder The propagation call graph builder.
   * @param node The CG node whose IR contains {@code call}.
   * @param call The invoke producing the tuple.
   * @param fieldName The read field's name.
   * @return The (callee node, stored value number) pairs.
   */
  private static Set<Pair<CGNode, Integer>> calleeTupleFieldStoresOf(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      String fieldName) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    // Method dispatch interposes synthetic trampolines between the invoke and the user body;
    // expand through them (bounded) to the AstMethod callees that hold the tuple.
    Deque<CGNode> work = new ArrayDeque<>();
    Set<CGNode> seen = HashSetFactory.make();
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite()))
      if (seen.add(callee)) work.add(callee);
    Set<CGNode> bodies = HashSetFactory.make();
    while (!work.isEmpty() && seen.size() < 32) {
      CGNode callee = work.poll();
      if (callee.getMethod() instanceof AstMethod) {
        bodies.add(callee);
        continue;
      }
      for (Iterator<CGNode> it = builder.getCallGraph().getSuccNodes(callee); it.hasNext(); ) {
        CGNode next = it.next();
        if (seen.add(next)) work.add(next);
      }
    }
    LOGGER.fine(
        () ->
            "Peeling field "
                + fieldName
                + " from "
                + bodies.size()
                + " callee body(ies) in "
                + describe(node)
                + ".");
    for (CGNode callee : bodies) {
      IR calleeIr = callee.getIR();
      if (calleeIr == null) continue;
      for (SSAInstruction instruction : calleeIr.getInstructions()) {
        if (!(instruction instanceof SSAReturnInstruction returnInstruction)
            || returnInstruction.getResult() <= 0) continue;
        SSAInstruction returnDef = callee.getDU().getDef(returnInstruction.getResult());
        if (!(returnDef instanceof SSANewInstruction)) continue;
        int allocVn = returnInstruction.getResult();
        for (SSAInstruction store : calleeIr.getInstructions()) {
          if (store instanceof SSAPutInstruction put
              && !put.isStatic()
              && put.getRef() == allocVn
              && fieldName.equals(put.getDeclaredField().getName().toString()))
            ret.add(Pair.make(callee, put.getVal()));
          else if (store instanceof AstPropertyWrite write && write.getObjectRef() == allocVn) {
            int storeMemberVn = write.getMemberRef();
            SymbolTable calleeSymbols = calleeIr.getSymbolTable();
            if (calleeSymbols.isConstant(storeMemberVn)
                && fieldName.equals(String.valueOf(calleeSymbols.getConstantValue(storeMemberVn))))
              ret.add(Pair.make(callee, write.getValue()));
          }
        }
      }
    }
    return ret;
  }

  /**
   * Expands a set of call targets through synthetic trampolines to the user-code bodies they reach,
   * bounded (wala/ML#796; shared with the {@code from_generator} yields reader, wala/ML#903, so one
   * walk serves both the direct-call and the dataset-callback forms).
   *
   * @param builder The propagation call graph builder.
   * @param targets The call's immediate targets.
   * @return The user-code ({@link AstMethod}) bodies reached.
   */
  static Set<CGNode> generatorBodiesReachedBy(
      PropagationCallGraphBuilder builder, Collection<CGNode> targets) {
    Deque<CGNode> work = new ArrayDeque<>();
    Set<CGNode> seen = HashSetFactory.make();
    for (CGNode callee : targets) if (seen.add(callee)) work.add(callee);
    Set<CGNode> bodies = HashSetFactory.make();
    while (!work.isEmpty() && seen.size() < 32) {
      CGNode callee = work.poll();
      if (callee.getMethod() instanceof AstMethod) {
        bodies.add(callee);
        continue;
      }
      for (Iterator<CGNode> it = builder.getCallGraph().getSuccNodes(callee); it.hasNext(); ) {
        CGNode next = it.next();
        if (seen.add(next)) work.add(next);
      }
    }
    return bodies;
  }

  /**
   * Collects, over generator bodies, the values stored under {@code fieldName} on every tuple the
   * body yields: a {@code yield a, b} lowers to a tuple allocation stored into the generator's
   * {@code __content__} field, and the tuple's field stores carry the yielded components
   * (wala/ML#796; shared with wala/ML#903). A body that yields nothing contributes nothing, so a
   * component that never resolves stays unknown for its own index rather than poisoning its
   * siblings.
   *
   * @param bodies The generator bodies.
   * @param fieldName The tuple field, the component's index as a string.
   * @return The (generator node, stored value number) pairs.
   */
  static Set<Pair<CGNode, Integer>> yieldTupleFieldStores(Set<CGNode> bodies, String fieldName) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    for (CGNode gen : bodies) {
      IR genIr = gen.getIR();
      if (genIr == null) continue;
      SymbolTable genSymbols = genIr.getSymbolTable();
      for (SSAInstruction instruction : genIr.getInstructions()) {
        int yieldedVn = -1;
        if (instruction instanceof SSAPutInstruction put
            && !put.isStatic()
            && "__content__".equals(put.getDeclaredField().getName().toString()))
          yieldedVn = put.getVal();
        else if (instruction instanceof AstPropertyWrite write
            && genSymbols.isConstant(write.getMemberRef())
            && "__content__"
                .equals(String.valueOf(genSymbols.getConstantValue(write.getMemberRef()))))
          yieldedVn = write.getValue();
        if (yieldedVn <= 0) continue;
        for (SSAInstruction store : genIr.getInstructions()) {
          if (store instanceof SSAPutInstruction put2
              && !put2.isStatic()
              && put2.getRef() == yieldedVn
              && fieldName.equals(put2.getDeclaredField().getName().toString()))
            ret.add(Pair.make(gen, put2.getVal()));
          else if (store instanceof AstPropertyWrite write2 && write2.getObjectRef() == yieldedVn) {
            int storeMemberVn = write2.getMemberRef();
            if (genSymbols.isConstant(storeMemberVn)
                && fieldName.equals(String.valueOf(genSymbols.getConstantValue(storeMemberVn))))
              ret.add(Pair.make(gen, write2.getValue()));
          }
        }
      }
    }
    return ret;
  }

  /**
   * Resolves the frames defining a lexically-read variable: the two-hop predecessor walk in the
   * propagation graph from the read's pointer key to the {@link AstLexicalWrite} writers' local
   * keys (the {@code PythonTurtleAnalysisEngine} recipe), yielding the (definer node, value number)
   * pairs the SSA-chain walkers continue in. Comprehension bodies read their enclosing frame's
   * locals this way, which previously dead-ended both walkers (wala/ML#796). It must be asked only
   * of a lexical read's value: a local of another frame flowing straight into it is then one of the
   * read's reaching writes, where for another value it would be an argument passed to a call.
   *
   * @param builder The propagation call graph builder.
   * @param node The reading node.
   * @param vn The lexical read's definition value number.
   * @return The definer (node, value number) pairs; empty if none resolve.
   */
  static Set<Pair<CGNode, Integer>> lexicalDefiners(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    PointerKey pk = builder.getPointerKeyForLocal(node, vn);
    if (builder.getPropagationSystem().isImplicit(pk)) return ret;
    PointsToSetVariable av = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
    Graph<PointsToSetVariable> flow =
        builder.getPropagationSystem().getFlowGraphIncludingImplicitConstraints();
    if (!flow.containsNode(av)) return ret;
    for (Iterator<PointsToSetVariable> outer = flow.getPredNodes(av); outer.hasNext(); ) {
      PointsToSetVariable p = outer.next();
      // A local of another frame flowing straight into the read is a value the defining frame
      // writes to its lexical scope ahead of the closure's creation: the builder links the read to
      // the writes that reach the closure (wala/ML#1026), which a frame has for every name an
      // enclosed comprehension reads (wala/ML#1066).
      if (p.getPointerKey() instanceof LocalPointerKey direct && !direct.getNode().equals(node)) {
        ret.add(Pair.make(direct.getNode(), direct.getValueNumber()));
        continue;
      }
      // Otherwise the read's immediate predecessor is the upward-funarg key linking the closure to
      // its enclosing frame; its own predecessors are the defining locals. A comprehension whose
      // frame writes no capture flows through the funarg key by direct constraint, so the funarg
      // hop itself is the discriminator.
      if (!p.getPointerKey().getClass().getSimpleName().contains("UpwardFunarg")) continue;
      for (Iterator<PointsToSetVariable> inner = flow.getPredNodes(p); inner.hasNext(); ) {
        PointsToSetVariable pp = inner.next();
        if (pp.getPointerKey() instanceof LocalPointerKey lpk)
          ret.add(Pair.make(lpk.getNode(), lpk.getValueNumber()));
      }
    }
    // The funarg's local predecessor is the variable's merged EXIT state (an SSA phi whose arms
    // are the substrate null default and post-rebinding values), which loses the capture-time
    // write: `xs = [f(x) for ...]` rebinds `xs` to a value built FROM the capture, so the phi's
    // only real arm is self-referential and the cycle guard rightly kills it. Recover the
    // individual writes by scanning each definer frame's `AstLexicalWrite`s for the same
    // variable name and adding their written values as definers. wala/ML#796.
    SSAInstruction readDef = node.getDU().getDef(vn);
    if (readDef instanceof AstLexicalRead read && read.getAccessCount() > 0) {
      String name = read.getAccess(0).getName().fst;
      Set<CGNode> definerNodes = HashSetFactory.make();
      for (Pair<CGNode, Integer> d : ret) definerNodes.add(d.fst);
      for (CGNode definer : definerNodes) {
        IR ir = definer.getIR();
        if (ir == null) continue;
        SSAInstruction[] insts = ir.getInstructions();
        for (int i = 0; i < insts.length; i++) {
          SSAInstruction inst = insts[i];
          if (inst == null || !inst.hasDef()) continue;
          int d = inst.getDef();
          String[] names = ir.getLocalNames(i, d);
          if (names == null) continue;
          for (String nm : names) if (name.equals(nm)) ret.add(Pair.make(definer, d));
        }
      }
    }
    LOGGER.fine(
        () ->
            "Resolved "
                + ret.size()
                + " lexical definer(s) for vn="
                + vn
                + " in "
                + describe(node)
                + ".");
    return ret;
  }

  /**
   * The join of the shapes of every creator of a value with several: a value assigned on several
   * paths is any of its creators at run time, so the factory's single generator, built from the
   * first creator its walk reaches, would type it as that path's alone (wala/ML#1009). Under an
   * exact read, a creator whose generator leaves its shape unresolved contributes an unknown
   * remainder; a default-mode read returns the members the creators prove. A creator that is no
   * tensor contributes nothing. A creator with no generator (a user layer call's result, typed by
   * the dataflow) and one that is the read's own operation (its recursion over a loop-carried
   * value) add nothing, as they do when they are a value's only creator.
   *
   * @param builder The propagation call graph builder.
   * @param creators The value's creators, more than one.
   * @param exact Whether an unresolved creator marks the unknown remainder.
   * @return The join, or {@code null} when no creator has a generator, leaving the read on its
   *     definition and parameter paths.
   */
  private ShapeResult creatorJoinShapeResult(
      PropagationCallGraphBuilder builder, Set<PointsToSetVariable> creators, boolean exact) {
    ShapeResult joined = ShapeResult.bottom();
    boolean typed = false;
    for (PointsToSetVariable creator : creators) {
      TensorGenerator generator;
      try {
        generator = this.inheritBinding(TensorGeneratorFactory.getGenerator(creator, builder));
      } catch (IllegalArgumentException e) {
        generator = null;
      }
      // A creator with no generator, such as a user layer call's result, is typed by the dataflow
      // rather than by a generator, as it is when it is a value's only creator; the read's own
      // operation is its recursion over a loop-carried value, which the engine iterates. Neither
      // adds anything here.
      if (generator == null || this.isSameOperation(generator)) continue;
      typed = true;
      ShapeResult result = memoizedShapeResult(builder, generator);
      // An exact read marks what a creator leaves unresolved; a default-mode read returns what the
      // creators prove, as every value read does (wala/ML#716).
      // A creator that is no tensor (a path that cannot execute) adds nothing.
      if (exact) joined = joined.union(result);
      else joined = joined.union(ShapeResult.of(result.members()));
    }
    return typed ? joined : null;
  }

  /**
   * The dtype counterpart of {@link #creatorJoinShapeResult}, with the dtype path's class-based
   * same-operation guard.
   *
   * @param builder The propagation call graph builder.
   * @param creators The value's creators, more than one.
   * @return The join, or {@code null} when no creator has a generator.
   */
  private Set<DType> creatorJoinDTypes(
      PropagationCallGraphBuilder builder, Set<PointsToSetVariable> creators) {
    Set<DType> joined = EnumSet.noneOf(DType.class);
    boolean typed = false;
    for (PointsToSetVariable creator : creators) {
      TensorGenerator generator;
      try {
        generator = this.inheritBinding(TensorGeneratorFactory.getGenerator(creator, builder));
      } catch (IllegalArgumentException e) {
        generator = null;
      }
      if (generator == null || generator.getClass().equals(this.getClass())) continue;
      typed = true;
      // A creator that is no tensor (a path that cannot execute) adds nothing.
      joined.addAll(memoizedDTypes(builder, generator));
    }
    return typed ? joined : null;
  }

  /**
   * Names of dtype-preserving TensorFlow ops: each returns a tensor with the same dtype as its
   * first tensor operand. Recognized syntactically by {@link #dtypesFromSSAChain} so chains through
   * them recover the underlying dtype, even when an op is unmodeled. See wala/ML#602.
   */
  private static final Set<String> DTYPE_PRESERVING_OP_NAMES =
      Set.of("reshape", "pad", "expand_dims", "squeeze", "transpose", "identity", "tolist");

  /**
   * Returns true iff {@code vn} is a Python float-literal constant in {@code node}'s symbol table
   * &mdash; i.e., a {@link Double} or {@link Float} value with no defining instruction. Used for
   * scalar-literal dtype-promotion in binops ({@code int_tensor / 255.0} → float32).
   *
   * @param node The CG node whose symbol table to query.
   * @param vn The SSA value number to check.
   * @return {@code true} iff {@code vn} is a {@link Double} or {@link Float} literal constant.
   */
  protected static boolean isFloatLiteralVn(CGNode node, int vn) {
    if (vn <= 0) return false;
    if (node.getDU().getDef(vn) != null) return false;
    if (!node.getIR().getSymbolTable().isConstant(vn)) return false;
    Object val = node.getIR().getSymbolTable().getConstantValue(vn);
    return val instanceof Double || val instanceof Float;
  }

  /**
   * Returns true iff {@code vn} is a Python integer-literal constant in {@code node}'s symbol
   * table, an {@link Integer} or {@link Long} value with no defining instruction (wala/ML#922). A
   * Python integer scalar decides nothing about an elementwise result's dtype: NumPy keeps the
   * array's dtype against an integer scalar and TensorFlow converts the constant to the tensor's
   * dtype, so the non-literal operand is the one to read.
   *
   * @param node The CG node whose symbol table to query.
   * @param vn The SSA value number to check.
   * @return {@code true} iff {@code vn} is an {@link Integer} or {@link Long} literal constant.
   */
  protected static boolean isIntegerLiteralVn(CGNode node, int vn) {
    if (vn <= 0) return false;
    if (node.getDU().getDef(vn) != null) return false;
    if (!node.getIR().getSymbolTable().isConstant(vn)) return false;
    Object val = node.getIR().getSymbolTable().getConstantValue(vn);
    return val instanceof Integer || val instanceof Long;
  }

  /**
   * Returns the possible shapes of the tensor returned by this generator.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The points-to set of the value from which the shape will be derived.
   * @return A set of possible shapes of the tensor returned by this generator.
   */
  protected Set<List<Dimension<?>>> getShapesOfValue(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {
    return getShapesOfValue(builder, valuePointsToSet, false);
  }

  /**
   * Adds a value's shapes to a union being built, for a caller of {@link
   * #getShapesOfValue(PropagationCallGraphBuilder, OrdinalSet)}, which returns {@code null} (⊤) for
   * a value whose shape is unknown (wala/ML#978). A ⊤ member makes the whole union ⊤, so the caller
   * returns {@code null} when this returns {@code false} instead of dereferencing the null.
   *
   * @param union The union being built.
   * @param shapes A member's shapes, or {@code null} when unknown.
   * @return Whether the shapes were known and added; {@code false} means the union is ⊤.
   */
  protected static boolean addShapesOrTop(
      Set<List<Dimension<?>>> union, Set<List<Dimension<?>>> shapes) {
    if (shapes == null) return false;
    union.addAll(shapes);
    return true;
  }

  /**
   * Mode-aware variant of {@link #getShapesOfValue(PropagationCallGraphBuilder, OrdinalSet)}
   * (wala/ML#716): in exact mode, a member whose shapes do not resolve poisons the union to ⊤
   * instead of silently dropping.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The points-to set of the value from which the shape will be derived.
   * @param exact Whether an unresolvable union member poisons the result to ⊤.
   * @return A set of possible shapes of the tensor returned by this generator.
   */
  protected Set<List<Dimension<?>>> getShapesOfValue(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> valuePointsToSet,
      boolean exact) {
    return this.getShapeResultOfValue(builder, valuePointsToSet, exact).toLegacy();
  }

  /**
   * Reads a container element's shapes through the engine (wala/ML#758): the list/tuple arm's
   * direct recursion was the largest engine-invisible transfer population of the wala/ML#753
   * witness (the zero-edge {@code get_shape_list} queries), so an element whose shapes were
   * consumed interim had no dependency edge to reschedule its reader. The query is keyed by the
   * element's pointer key and the exactness mode, both of which determine the transfer.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param elementKey The container element's pointer key, identifying the query.
   * @param elementPointsToSet The element's points-to set, the transfer's input.
   * @param exact Whether an unresolvable union member marks the unknown remainder.
   * @return The resolution result.
   */
  private ShapeResult readElementShapes(
      PropagationCallGraphBuilder builder,
      PointerKey elementKey,
      OrdinalSet<InstanceKey> elementPointsToSet,
      boolean exact) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback.
    if (engine == null) return this.getShapeResultOfValue(builder, elementPointsToSet, exact);
    Object key = this.boundKey(HashedPair.of("element-shapes", Pair.make(elementKey, exact)));
    java.util.function.Supplier<Object> transfer =
        () -> this.getShapeResultOfValue(builder, elementPointsToSet, exact);
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * The shapes a list or tuple of tensors has when an operation packs it into one tensor
   * (wala/ML#1016): one shape every element can have. A packing requires every element to have the
   * same shape at run time, so the result's element shapes are the combinations of one shape per
   * element that agree on rank and on every numeric extent, an unresolved extent agreeing with any
   * and taking the numeric one; a combination that cannot pack contributes nothing. The union the
   * value read takes over the fields (each element contributing every shape it may have) is right
   * for a container read as a container and wrong for a packing, so the constraint sits at the
   * packing operation, not in the shared read: a Keras multi-input list is not a stack.
   *
   * @param builder The propagation call graph builder.
   * @param container The list or tuple allocation.
   * @return The packable element shapes, without the leading count; empty when no combination
   *     packs; {@code null} when the container has no indexed element whose shapes are known.
   */
  protected Set<List<Dimension<?>>> packedElementShapes(
      PropagationCallGraphBuilder builder, AllocationSiteInNode container) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> catalog =
        excludeClientOnlyCatalogKeys(
            pointerAnalysis.getPointsToSet(
                ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                    .getPointerKeyForObjectCatalog(container)));
    TreeMap<Integer, Set<List<Dimension<?>>>> fields = new TreeMap<>();
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer index = getFieldIndex((ConstantKey<?>) catalogIK);
      if (index == null) continue;
      IField field =
          builder
              .getClassHierarchy()
              .resolveField(
                  FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(index.toString()), Root));
      if (field == null) return null;
      PointerKey key = builder.getPointerKeyForInstanceField(container, field);
      OrdinalSet<InstanceKey> elementPts =
          excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(key));
      // A static shape element, `t.shape[k]`, is a scalar, as the value walk reads it.
      Set<List<Dimension<?>>> shapes =
          (elementPts == null || elementPts.isEmpty())
                  && isStaticShapeElementWrite(builder, container, index)
              ? Set.of(emptyList())
              : this.readElementShapes(builder, key, elementPts, false).toLegacy();
      // An element whose shapes are unknown constrains nothing: the packed shape is what the known
      // elements share, and the unknown one has that shape at run time or the packing raises.
      if (shapes == null) continue;
      fields.put(index, shapes);
    }
    if (fields.isEmpty()) return null;
    Set<List<Dimension<?>>> packed = null;
    for (Set<List<Dimension<?>>> shapes : fields.values()) {
      if (packed == null) {
        packed = HashSetFactory.make(shapes);
        continue;
      }
      Set<List<Dimension<?>>> next = HashSetFactory.make();
      for (List<Dimension<?>> a : packed)
        for (List<Dimension<?>> b : shapes) {
          List<Dimension<?>> merged = packableShape(a, b);
          if (merged != null) next.add(merged);
        }
      packed = next;
      if (packed.isEmpty()) break;
    }
    return packed;
  }

  /**
   * The one shape two packed elements share, or {@code null} when they cannot pack: the ranks
   * differ, or two numeric extents differ. A numeric extent fixes an unresolved one.
   *
   * @param a One element's shape.
   * @param b Another element's shape.
   * @return The shared shape, or {@code null}.
   */
  private static List<Dimension<?>> packableShape(List<Dimension<?>> a, List<Dimension<?>> b) {
    if (a.size() != b.size()) return null;
    List<Dimension<?>> merged = new ArrayList<>(a.size());
    for (int i = 0; i < a.size(); i++) {
      Dimension<?> x = a.get(i), y = b.get(i);
      if (x instanceof NumericDim && y instanceof NumericDim) {
        if (!x.equals(y)) return null;
        merged.add(x);
      } else if (x instanceof NumericDim) merged.add(x);
      else if (y instanceof NumericDim) merged.add(y);
      else merged.add(x);
    }
    return merged;
  }

  /**
   * Returns whether the argument at the given position or keyword name is SYNTACTICALLY supplied,
   * independent of whether its value resolves to anything.
   *
   * <p>This is deliberately a question about the program text rather than about the points-to set,
   * because the two answer different things and conflating them is a defect this class has carried
   * (wala/ML#865). An argument that is absent has a correct API default; an argument that is
   * present but whose value could not be resolved has no evidence at all, and giving it the default
   * asserts a guess with the authority of a specification. A points-to set cannot tell those apart:
   * it is empty in both cases.
   *
   * <p>THREE-VALUED, following {@code ConvolutionCall}'s constructor-argument detection
   * (wala/ML#843 family), because a third state exists and the unmarked case is the one that
   * borrows confidence: {@code TRUE} when a reachable call site visibly supplies the argument,
   * {@code FALSE} only when every consulted site was readable, none supplies it, and none carries
   * an unpack that could: neither a starred positional unpack (alignment past a star is unreliable,
   * wala/ML#751) nor a keyword ({@code **}) spread (surfaced by the Python 3 front end as a keyword
   * named per {@link #KEYWORD_SPREAD_NAME}; the Python 2 front end drops call-site spreads
   * entirely, so absence claims are only as strong as that front end's encoding). {@code null}
   * means the detection cannot tell. Presence is evaluated PER CALL SITE: a source-based anchor
   * reads its one invoke exactly, and a caller-walk anchor folds the per-site answers rather than
   * testing an aggregated arity set, whose ANY-site reading reports an argument supplied at one
   * site as supplied at all of them.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The 0-based positional index of the argument, or a negative value if it has no
   *     positional form.
   * @param paramName The keyword name of the argument, or {@code null}.
   * @return {@code TRUE}, {@code FALSE}, or {@code null} as above.
   */
  protected Boolean isArgumentSyntacticallySupplied(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) return invokeSuppliesArgument(call, paramPos, paramName);
    return isArgumentSyntacticallySuppliedAt(builder, this.getNode(), paramPos, paramName);
  }

  /**
   * The caller-walk half of {@link #isArgumentSyntacticallySupplied(PropagationCallGraphBuilder,
   * int, String)} for an arbitrary callee: folds the per-site answers over every reachable invoke
   * that dispatches to the given node. A generator reading a constructor argument stored on an
   * instance consults the constructor's own call sites this way, since an omitted argument and a
   * supplied but unresolvable one leave the same empty points-to set behind (wala/ML#896).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param callee The {@link CGNode} whose calling invokes are read.
   * @param paramPos The 0-based positional index of the argument, or a negative value if it has no
   *     positional form.
   * @param paramName The keyword name of the argument, or {@code null}.
   * @return {@code TRUE}, {@code FALSE}, or {@code null} as for the instance method.
   */
  protected static Boolean isArgumentSyntacticallySuppliedAt(
      PropagationCallGraphBuilder builder, CGNode callee, int paramPos, String paramName) {
    boolean sawSite = false;
    boolean indeterminate = false;

    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, callee)) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) {
        indeterminate = true;
        continue;
      }

      sawSite = true;
      Boolean here =
          invokeSuppliesArgument((PythonInvokeInstruction) callerInvoke.snd, paramPos, paramName);
      if (Boolean.TRUE.equals(here)) return true;
      if (here == null) indeterminate = true;
    }

    if (indeterminate) return null;
    return sawSite ? Boolean.FALSE : null;
  }

  /**
   * The keyword-parameter name under which the Python 3 front end records a call-site {@code **}
   * spread. The parser receives the spread as a {@code keyword} whose name is {@code null} (the
   * CPython AST convention for {@code f(**d)}) and makes a {@code null} name constant of it, which
   * the CAst-to-IR translator stringifies via {@code String.valueOf}, so the spread surfaces in
   * {@link PythonInvokeInstruction#getKeywords()} as a keyword literally named {@code "null"}. A
   * program's own keyword argument named {@code null} (a legal Python identifier) is
   * indistinguishable from a spread under this encoding; both are treated as a spread, which errs
   * toward indeterminacy rather than toward a fabricated absence.
   */
  private static final String KEYWORD_SPREAD_NAME = String.valueOf((Object) null);

  /**
   * Returns whether the given invoke supplies the argument at the given position or keyword name:
   * the per-call-site half of {@link #isArgumentSyntacticallySupplied(PropagationCallGraphBuilder,
   * int, String)}.
   *
   * @param call The {@link PythonInvokeInstruction} to read.
   * @param paramPos The 0-based positional index of the argument, or a negative value if it has no
   *     positional form.
   * @param paramName The keyword name of the argument, or {@code null}.
   * @return {@code TRUE} if the invoke supplies the argument by keyword or position, {@code null}
   *     if it carries a starred unpack or a keyword ({@code **}) spread that could (see {@link
   *     #KEYWORD_SPREAD_NAME}), and {@code FALSE} otherwise.
   */
  protected static Boolean invokeSuppliesArgument(
      PythonInvokeInstruction call, int paramPos, String paramName) {
    if (paramName != null && call.getKeywords().contains(paramName)) return true;
    if (paramPos >= 0 && call.getNumberOfPositionalParameters() - 1 > paramPos) return true;
    if (call.getStarredPositions().length > 0) return null;
    if (call.getKeywords().contains(KEYWORD_SPREAD_NAME)) return null;
    return false;
  }

  /**
   * Emits a dtype API default only when the {@code dtype} argument is determinately absent,
   * degrading to {@link DType#UNKNOWN} otherwise (wala/ML#865). The terminal step of a {@link
   * #getDefaultDTypes(PropagationCallGraphBuilder)} override: every richer reading (the points-to
   * walk, a token reader, a field walk) has already run dry by the time the override reaches its
   * default constant, so what remains is exactly the absent-versus-unresolved question that an
   * empty points-to set cannot answer. An absent argument takes the documented default, which is
   * genuinely correct; a supplied one whose value nothing could read has no evidence, and the
   * default would assert a guess indistinguishable downstream from a real resolution.
   *
   * <p>The decision, in order: a non-empty points-to set that is all {@code None} constants takes
   * the default, because an explicit {@code dtype=None} documents "use the default" (the same
   * reading {@code getDTypesFromDTypeArgument} gives it); any other non-empty set that reached the
   * default emission is a supplied argument every reader failed on, so it degrades. An empty set
   * defers to {@link #isArgumentSyntacticallySupplied(PropagationCallGraphBuilder, int, String)}:
   * only determinate absence earns the default, and both supplied and indeterminate degrade,
   * because treating indeterminate as absence re-opens the default-patching defect for exactly the
   * call shapes least likely to have witnesses (the wala/ML#843 family's lesson).
   *
   * <p>UNWITNESSED CONTRACT GUARD: the non-empty-but-unreadable arm (a points-to member that is
   * neither a {@code None} constant nor anything {@code getDTypesFromDTypeArgument} could map, e.g.
   * a skipped non-allocation key) has no exercising fixture on this corpus; the witnessed arms are
   * absent (default), supplied-with-empty-set (degrade), explicit {@code None} (default), and the
   * starred and keyword-spread indeterminates (degrade), all pinned by {@code
   * TestDTypeAbsentVersusUnresolved} (which also pins a positionally supplied resolvable dtype, a
   * case that resolves before reaching this helper but would land in it wrongly if the positional
   * offset broke).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param apiDefault The API's documented default dtypes for an absent argument.
   * @return {@code apiDefault} when the argument is determinately absent or an explicit {@code
   *     None}; {@code EnumSet.of(DType.UNKNOWN)} otherwise.
   */
  protected Set<DType> dTypeApiDefaultOrUnknown(
      PropagationCallGraphBuilder builder, Set<DType> apiDefault) {
    // A generator whose modeled API has no dtype parameter at all cannot have one supplied, so
    // the default is unconditionally correct; without this guard, a starred call site would read
    // as indeterminate for an argument that cannot exist.
    if (this.getDTypeParameterPosition() < 0 && this.getDTypeParameterName() == null)
      return apiDefault;

    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getDTypeParameterPosition(), this.getDTypeParameterName());

    if (pointsToSet != null && !pointsToSet.isEmpty()) {
      if (allNullConstants(pointsToSet)) return apiDefault;

      LOGGER.fine(
          () ->
              "DType argument of "
                  + describe(this.getSource())
                  + " is supplied but no member could be read; degrading to "
                  + DType.UNKNOWN
                  + " instead of the API default (wala/ML#865).");
      return EnumSet.of(DType.UNKNOWN);
    }

    Boolean supplied =
        this.isArgumentSyntacticallySupplied(
            builder, this.getDTypeParameterPosition(), this.getDTypeParameterName());

    if (Boolean.FALSE.equals(supplied)) return apiDefault;

    LOGGER.fine(
        () ->
            "DType argument of "
                + describe(this.getSource())
                + " is "
                + (supplied == null ? "indeterminately" : "syntactically")
                + " supplied with an unresolvable value; degrading to "
                + DType.UNKNOWN
                + " instead of the API default (wala/ML#865).");
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * A tensor argument of an operation, by its position and its keyword name.
   *
   * @param position The argument's position, after any {@code self} receiver, or {@link
   *     #UNDEFINED_PARAMETER_POSITION} when the operation has none.
   * @param name The argument's keyword name.
   */
  protected record TensorArgument(int position, String name) {}

  /**
   * The tensor arguments this operation raises on when one of them is {@code None}, as TensorFlow
   * does for an argument it converts to a tensor (<a
   * href="https://github.com/wala/ML/issues/961">wala/ML#961</a>). None by default. An operation
   * that lists an argument here reads no tensor in a frame where that argument is exactly the None
   * constant; see {@link #cannotExecute(PropagationCallGraphBuilder)}.
   *
   * @return The arguments, in any order.
   */
  protected List<TensorArgument> argumentsRaisingOnNone() {
    return emptyList();
  }

  /**
   * The given arguments followed by more, for an operation that adds tensor arguments to those its
   * superclass {@linkplain #argumentsRaisingOnNone() raises on when None}.
   *
   * @param arguments The superclass's arguments.
   * @param more The arguments to add.
   * @return A list of both.
   */
  protected static List<TensorArgument> plus(
      List<TensorArgument> arguments, TensorArgument... more) {
    List<TensorArgument> ret = new ArrayList<>(arguments);
    ret.addAll(Arrays.asList(more));
    return ret;
  }

  /**
   * Whether this operation cannot execute in this generator's frame: an argument of {@link
   * #argumentsRaisingOnNone()} is exactly the None constant, which is positive evidence that the
   * call raises, so its result is no tensor on both axes (<a
   * href="https://github.com/wala/ML/issues/961">wala/ML#961</a>). This is infeasible-arm pruning
   * in the sense of wala/ML#746, decided per context: an arm the guard {@code if x is not None:}
   * keeps reads no tensor where {@code x} is None, even when the analysis cannot decide the guard.
   * An empty points-to set is no evidence, and a set holding anything beside the None constant may
   * execute. A manual anchor's node may serve several calls, so every caller must pass exactly
   * None: a node that a None-passing caller and a tensor-passing caller share answers {@code
   * false}, and so does one with a caller whose argument cannot be read.
   *
   * <p>The memoized reads ({@link #memoizedShapeResult}, {@link #memoizedDTypes} and the legacy
   * delegated read) ask this before the generator's own read, so a generator need not repeat it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the argument reads.
   * @return {@code true} iff an argument this operation raises on when {@code None} is exactly the
   *     None constant.
   */
  public boolean cannotExecute(PropagationCallGraphBuilder builder) {
    for (TensorArgument argument : this.argumentsRaisingOnNone()) {
      if (argument.position() == UNDEFINED_PARAMETER_POSITION) continue;

      if (this.isNoneOnly(builder, argument)) {
        LOGGER.fine(
            () ->
                "wala/ML#961 "
                    + this.getClass().getSimpleName()
                    + " cannot execute: "
                    + argument.name()
                    + " is None in "
                    + this.getNode()
                    + ".");
        return true;
      }
    }
    return false;
  }

  /**
   * Whether an argument is exactly the None constant in this generator's frame. A source-anchored
   * generator reads it at its own call, by position or keyword. A manual anchor's node may serve
   * several calls, so every caller must pass exactly None, and a caller whose argument cannot be
   * read makes the answer {@code false}, the silent-skip class of wala/ML#900.
   *
   * <p>Both read points-to sets directly, and neither asks which callers' guards are decided
   * feasible ({@link #getCallerInvokes}): deciding a rank guard reads a shape, which asks this
   * again, so a chain of guarded operations nests one such round per link and overflows a reading
   * thread's stack before the read depth limit cuts it. Leaving the guards undecided only adds the
   * values of call sites they would prove dead, so it can only turn a {@code true} to {@code
   * false}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the argument reads.
   * @param argument The argument.
   * @return {@code true} iff the argument is exactly the None constant in every frame.
   */
  private boolean isNoneOnly(PropagationCallGraphBuilder builder, TensorArgument argument) {
    CGNode node = this.getNode();
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();

    if (this.getSource() != null) {
      int vn = this.argumentValueNumberIfAny(builder, argument.position(), argument.name());
      // A `read_data` node's arguments answer `Integer.MAX_VALUE`, which is not a value number.
      return vn > 0
          && vn != Integer.MAX_VALUE
          && allNullConstants(
              excludeClientOnlyKeys(
                  pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))));
    }

    int vn = this.getArgumentValueNumber(argument.position());

    if (vn <= 0) return false;
    int paramPos = parameterPosition(node, vn);

    if (paramPos < 0) return false;
    return this.inEveryCaller(
        builder,
        node,
        paramPos,
        (caller, argVn) ->
            allNullConstants(
                excludeClientOnlyKeys(
                    pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(caller, argVn)))));
  }

  /**
   * Whether every caller of a node passes, at a parameter position, a value that passes a test.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph gives the callers.
   * @param node The called node.
   * @param paramPos The parameter's position.
   * @param test The test, given a caller's node and the value number of its argument there.
   * @return {@code true} iff the node has a caller and every caller's argument is readable and
   *     passes the test.
   */
  private boolean inEveryCaller(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int paramPos,
      BiPredicate<CGNode, Integer> test) {
    // Every call site the call graph has, not only those {@link #getCallerInvokes} keeps: deciding
    // a caller's guards reads shapes, which re-enters this (see {@link #isNoneOnly}).
    CallGraph callGraph = builder.getCallGraph();
    boolean anyCaller = false;
    for (CGNode caller : Iterator2Iterable.make(callGraph.getPredNodes(node))) {
      if (caller.getIR() == null) return false;

      for (CallSiteReference site :
          Iterator2Iterable.make(callGraph.getPossibleSites(caller, node)))
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(site)) {
          anyCaller = true;
          int argVn = callerArgumentValueNumber(call, paramPos);
          if (argVn <= 0 || !test.test(caller, argVn)) return false;
        }
    }
    return anyCaller;
  }

  /**
   * Whether a list or tuple argument of this operation cannot become a tensor in this generator's
   * frame: every frame passes it lists or tuples only, all visible, and each has an element that is
   * the {@code None} constant (wala/ML#961) or a value every producer of which cannot run on its
   * {@code None}-only input (wala/ML#962). TensorFlow converts each element to a tensor, so such a
   * call raises, and its result is no tensor. A caller whose argument has no allocation the
   * points-to analysis sees could pass a list that executes, so it makes the answer {@code false}
   * rather than being left out (the silent-skip class of wala/ML#900).
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param position The list argument's position.
   * @return {@code true} iff every frame's every list has such an element.
   */
  protected boolean listArgumentCannotExecute(PropagationCallGraphBuilder builder, int position) {
    int valuesVn = getArgumentValueNumber(position);
    if (valuesVn <= 0) return false;
    CGNode node = this.getNode();
    // Anchored on the call's result, the generator reads the argument at that one call site, in
    // the calling frame; anchored on the operation's own body, every caller passes it.
    if (this.getInvokeInstruction() != null) return listsCannotExecute(builder, node, valuesVn);
    int paramPos = parameterPosition(node, valuesVn);
    if (paramPos < 0) return false;
    return this.inEveryCaller(
        builder, node, paramPos, (caller, argVn) -> listsCannotExecute(builder, caller, argVn));
  }

  /**
   * Whether a value is visible, only lists or tuples, and each has an element that cannot execute.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param node The node whose frame holds the value.
   * @param vn The value's number.
   * @return {@code true} iff the value's points-to set is non-empty and every member is a list or
   *     tuple with an element that cannot execute.
   */
  private boolean listsCannotExecute(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    // A literal list's key is implicitly represented; the pointer analysis computes its contents.
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey valIk : pts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valIk);
      if (asin == null) return false;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) return false;
      OrdinalSet<InstanceKey> catalog =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      if (!holdsElementThatCannotExecute(builder, asin, catalog)) return false;
    }
    return true;
  }

  /**
   * Whether a list or tuple has an element that cannot execute; see {@link
   * #listArgumentCannotExecute(PropagationCallGraphBuilder, int)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param listAsin The list or tuple.
   * @param catalog The list's object catalog.
   * @return {@code true} iff some element cannot execute.
   */
  private boolean holdsElementThatCannotExecute(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog) {
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
      if (fieldIndex == null) continue;
      OrdinalSet<InstanceKey> elemPts = getElementPts(builder, listAsin, catalog, fieldIndex);
      if (elemPts != null && (allNullConstants(elemPts) || allInfeasible(builder, elemPts)))
        return true;
    }
    return false;
  }

  /**
   * Whether an element is infeasible (wala/ML#962): its points-to set is non-empty and every member
   * is produced by an operation that cannot execute on its None-only input, or by a concat with
   * such an element. The quantifier is universal, as {@link #allNullConstants}'s is: a set mixing
   * an infeasible piece with a live tensor (a merged arm, or a producer shared by a None-passing
   * and a tensor-passing caller) says the element may be live, so the operation may execute and
   * stays typed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving producers.
   * @param elemPts The element's points-to set.
   * @return {@code true} iff the set is non-empty and every member is provably infeasible.
   */
  protected static boolean allInfeasible(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> elemPts) {
    return allInfeasible(builder, elemPts, HashSetFactory.make());
  }

  /**
   * {@link #allInfeasible(PropagationCallGraphBuilder, OrdinalSet)} over a walk that has already
   * visited some allocations.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving producers.
   * @param elemPts The element's points-to set.
   * @param visited The allocation keys already on the walk.
   * @return {@code true} iff the set is non-empty and every member is provably infeasible.
   */
  protected static boolean allInfeasible(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> elemPts,
      Set<InstanceKey> visited) {
    if (elemPts == null || elemPts.isEmpty()) return false;
    for (InstanceKey ik : elemPts) {
      boolean infeasible = isInfeasibleByNoneInput(builder, ik, visited);
      LOGGER.fine(() -> "wala/ML#962 element " + ik + " infeasible=" + infeasible);
      if (!infeasible) return false;
    }
    return true;
  }

  /**
   * Whether a value is infeasible because the operation that produced it cannot execute
   * (wala/ML#962): its allocation's producer, reached by producer delegation, {@linkplain
   * #cannotExecute(PropagationCallGraphBuilder) cannot execute} because an argument it raises on
   * when {@code None} is exactly the None constant (wala/ML#961), or is a concat with such an
   * element, recursively. This is #961's predicate applied along def-use, not a new lattice fact: a
   * list or ndarray element, or a value whose read merely resolved nothing, is not infeasible. The
   * walk carries a visited set and answers {@code false} on a revisit (a loop-carried concat that
   * feeds itself), so "not provably infeasible" stays ⊤.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph and pointer analysis
   *     resolve the producer.
   * @param key The value's instance key.
   * @param visited The allocation keys already on the walk.
   * @return {@code true} iff the value's producer provably cannot execute.
   */
  protected static boolean isInfeasibleByNoneInput(
      PropagationCallGraphBuilder builder, InstanceKey key, Set<InstanceKey> visited) {
    AllocationSiteInNode asin = getAllocationSiteInNode(key);
    if (asin == null || !visited.add(asin)) return false;
    TensorGenerator producer;
    try {
      producer = createManualGenerator(asin.getNode(), asin, builder);
    } catch (IllegalArgumentException e) {
      LOGGER.fine(() -> "wala/ML#962 no producer for " + key + ": " + e.getMessage());
      return false;
    }
    if (producer == null) return false;
    LOGGER.fine(
        () -> "wala/ML#962 producer of " + key + " is " + producer.getClass().getSimpleName());
    if (producer instanceof Concat)
      return ((Concat) producer).hasInfeasibleElement(builder, visited);
    return producer.cannotExecute(builder);
  }

  /**
   * Returns whether every member of the given points-to set is a {@code null} {@link ConstantKey},
   * i.e., the value is statically an explicit Python {@code None}. Consumers of optional arguments
   * use this to treat an explicit {@code None} the same as an omitted argument, since the shape and
   * dtype walks deliberately produce nothing for {@code null} constants (wala/ML#796) and composing
   * with the resulting empty set would annihilate the composition.
   *
   * @param pointsToSet The {@link OrdinalSet} of {@link InstanceKey}s to examine.
   * @return {@code true} iff {@code pointsToSet} is non-empty and every member is a {@code null}
   *     constant.
   */
  protected static boolean allNullConstants(OrdinalSet<InstanceKey> pointsToSet) {
    if (pointsToSet == null || pointsToSet.isEmpty()) return false;

    for (InstanceKey ik : pointsToSet)
      if (!(ik instanceof ConstantKey) || ((ConstantKey<?>) ik).getValue() != null) return false;

    return true;
  }

  /**
   * Returns whether any member of the given points-to set is a {@code null} {@link ConstantKey},
   * i.e., the value may be an explicit Python {@code None} at runtime. The existentially quantified
   * counterpart of {@link #allNullConstants(OrdinalSet)}, for the opposite kind of consumer: where
   * that predicate serves a positive claim ("this value <em>is</em> an omitted argument", so every
   * member must agree), this one serves a universal claim over the values that may arrive (e.g., a
   * client declaring a tensor specification for a value), which a single {@code None} member
   * defeats even when tensor-typed members sit beside it on the same key (wala/ML#867). A mixed
   * set, part {@code None} and part tensor, is {@code true} here and {@code false} there; that
   * mixed state—tensor may-evidence and a {@code None} constant coexisting on one pointer key—is
   * precisely the configuration wala/ML#867 is about.
   *
   * <p>An EMPTY (or {@code null}) set yields {@code false}, because no {@code None} member is
   * present—but "no {@code None} was seen" and "nothing was seen" are different facts with the same
   * return value here. A consumer gating a universal claim on this predicate alone would accept a
   * value with no evidence at all, which is the same unsound claim this predicate exists to
   * prevent, one step over (the absent-versus-unresolved conflation of wala/ML#865): such a
   * consumer must ALSO require the evidence to be non-empty.
   *
   * @param pointsToSet The {@link OrdinalSet} of {@link InstanceKey}s to examine.
   * @return {@code true} iff {@code pointsToSet} has at least one {@code null}-constant member.
   */
  public static boolean anyNullConstant(OrdinalSet<InstanceKey> pointsToSet) {
    if (pointsToSet == null) return false;

    for (InstanceKey ik : pointsToSet)
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() == null) return true;

    return false;
  }

  /**
   * The dtypes TensorFlow converts a Python scalar to, keyed by the builtin that builds the scalar:
   * the dtypes {@link #getDTypesOfValue(PropagationCallGraphBuilder, OrdinalSet)} gives a literal
   * of the builtin's type.
   */
  private static final Map<String, DType> PYTHON_SCALAR_BUILTIN_DTYPES =
      Map.of(
          "Lwala/builtin/float", FLOAT32, "Lwala/builtin/int", INT32, "Lwala/builtin/bool", BOOL);

  /**
   * The dtypes TensorFlow converts a Python scalar to, keyed by the scalar's type: the dtypes
   * {@link #PYTHON_SCALAR_BUILTIN_DTYPES} gives the builtin that builds one.
   */
  private static final Map<TypeReference, DType> PYTHON_SCALAR_TYPE_DTYPES =
      Map.of(
          PythonTypes.PYTHON_FLOAT,
          FLOAT32,
          PythonTypes.PYTHON_INT,
          INT32,
          PythonTypes.PYTHON_BOOL,
          BOOL);

  /**
   * The dtype NumPy converts a Python scalar to, given the dtype TensorFlow converts it to: NumPy
   * promotes a Python {@code float} to float64 and an {@code int} to int64 on 64-bit platforms, and
   * a {@code bool} is the boolean dtype in both.
   *
   * @param tensorFlowDType The dtype TensorFlow converts the scalar to, one of {@link
   *     #PYTHON_SCALAR_BUILTIN_DTYPES}'s values.
   * @return NumPy's dtype for the scalar.
   */
  protected static DType numpyDTypeOfPythonScalar(DType tensorFlowDType) {
    return switch (tensorFlowDType) {
      case FLOAT32 -> DType.FLOAT64;
      case INT32 -> DType.INT64;
      default -> tensorFlowDType;
    };
  }

  /**
   * Whether this generator reads a Python builtin type passed as a dtype ({@code dtype=float}) as
   * NumPy does, rather than as TensorFlow does: true for the generators whose result is an ndarray,
   * those whose {@link #getOrigins} is {@link TensorOrigin#NUMPY} alone.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff this generator models a NumPy API.
   */
  protected boolean readsNumpyDTypeTokens(PropagationCallGraphBuilder builder) {
    return this.getOrigins(builder).equals(EnumSet.of(TensorOrigin.NUMPY));
  }

  /**
   * Whether a value is a Python {@code str} of unknown value: its points-to set is not empty and
   * holds only the type-level key of such a {@code str} (wala/ML#1232), the key a {@code str(...)},
   * a concatenation or a string's method gives. A value reader filters that key out, as a key for
   * points-to clients only, so without this the value reads as having no points-to set and, through
   * its producer, as a tensor of unknown type (wala/ML#1242).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the value.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @return {@code true} iff every key the value may point to is that of a {@code str} of unknown
   *     value.
   */
  protected static boolean isPythonStringOfUnknownValue(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return false;
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pointsToSet =
        pointerAnalysis.getPointsToSet(
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, vn));
    if (pointsToSet == null || pointsToSet.isEmpty()) return false;
    for (InstanceKey ik : pointsToSet)
      if (!isPythonScalarKey(ik) || !ik.concreteType().getReference().equals(PythonTypes.string))
        return false;
    return true;
  }

  /**
   * The dtype TensorFlow converts a value to when the value is a Python number or bool of unknown
   * value, which a value reader reads as having no points-to set. It is one in either of two cases:
   *
   * <ul>
   *   <li>The value is the result of a call to the {@code float}, {@code int} or {@code bool}
   *       builtin. The builtins' summaries allocate a primitive type, for which the heap model
   *       makes no instance key, so the result's points-to set is empty and the call is read
   *       structurally instead.
   *   <li>The value's points-to set holds the type-level key of one of those types (<a
   *       href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>), and otherwise only
   *       constants of that type (see {@link #pythonNumberOfUnknownValueDType}).
   * </ul>
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph holds the call's
   *     targets.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @return The dtype, or {@code null} when the value is neither, or when the call's targets are
   *     not all one such builtin.
   */
  protected static DType pythonScalarDType(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (vn <= 0) return null;
    if (node.getDU() != null
        && node.getDU().getDef(vn) instanceof SSAAbstractInvokeInstruction call) {
      Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
      DType ret = null;
      for (CGNode target : targets) {
        DType dtype =
            PYTHON_SCALAR_BUILTIN_DTYPES.get(
                target.getMethod().getDeclaringClass().getName().toString());
        if (dtype == null || (ret != null && ret != dtype)) {
          ret = null;
          break;
        }
        ret = dtype;
      }
      if (ret != null) return ret;
    }
    return pythonNumberOfUnknownValueDType(builder, node, vn);
  }

  /**
   * The dtype TensorFlow converts a value to when the value's points-to set holds the type-level
   * key of a Python {@code int}, {@code float} or {@code bool} (<a
   * href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>), and otherwise only constants
   * of that type. Such a value is a number or bool whose value is unknown, an {@code enumerate}
   * index over a list that may grow among them (<a
   * href="https://github.com/wala/ML/issues/780">wala/ML#780</a>). Its value is unknown, but its
   * type is not, and TensorFlow converts it as a literal of that type. A value reader leaves the
   * key out, with the constants beside it, so without this the value reads as having no points-to
   * set.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the value.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @return The dtype, or {@code null} when the points-to set holds no such key, holds keys of more
   *     than one type, or holds anything but such keys and constants of their type.
   */
  private static DType pythonNumberOfUnknownValueDType(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pointsToSet =
        pointerAnalysis.getPointsToSet(
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, vn));
    if (pointsToSet == null) return null;
    DType ret = null;
    boolean key = false;
    for (InstanceKey ik : pointsToSet) {
      DType dtype;
      if (isPythonScalarKey(ik)) {
        dtype = PYTHON_SCALAR_TYPE_DTYPES.get(ik.concreteType().getReference());
        key = true;
      } else if (ik instanceof ConstantKey<?> constant) dtype = constantDType(constant.getValue());
      else return null;
      if (dtype == null || (ret != null && ret != dtype)) return null;
      ret = dtype;
    }
    return key ? ret : null;
  }

  /**
   * The dtype TensorFlow converts a Python number or bool constant to, as {@link
   * #getDTypesOfValue(PropagationCallGraphBuilder, OrdinalSet)} reads a literal: the published
   * mapping (<a href="https://github.com/wala/ML/issues/1459">wala/ML#1459</a>).
   *
   * @param value The constant's value.
   * @return The dtype, or {@code null} when the value is not a number or bool.
   */
  private static DType constantDType(Object value) {
    return PythonScalarDTypes.literalDType(value);
  }

  /**
   * The dtype TensorFlow converts an argument to when the argument is a Python number or bool of
   * unknown value, which a value reader reads as having no points-to set (see {@link
   * #pythonScalarDType}). The argument is read off this generator's own invocation when it has one,
   * and otherwise off each invocation of its node, all of which must agree.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param position The argument's position.
   * @param name The argument's keyword name, or {@code null}.
   * @return The dtype, or {@code null} when the argument is not such a value.
   */
  protected DType getArgumentScalarDType(
      PropagationCallGraphBuilder builder, int position, String name) {
    if (this.getInvokeInstruction() != null) {
      int vn = this.getArgumentValueNumber(builder, position, name, true);
      return vn > 0 ? pythonScalarDType(builder, this.getNode(), vn) : null;
    }
    DType ret = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction call)) return null;
      int vn = name != null ? call.getUse(name) : -1;
      if (vn == -1 && position >= 0 && position < call.getNumberOfPositionalParameters() - 1)
        vn = call.getUse(position + 1);
      DType dtype = vn > 0 ? pythonScalarDType(builder, callerInvoke.fst, vn) : null;
      if (dtype == null || (ret != null && ret != dtype)) return null;
      ret = dtype;
    }
    return ret;
  }

  /**
   * Whether an argument may be a Python number of unknown value, such as the result of {@code
   * int(...)}: its points-to set, read without the client-only mask, holds the type-level key of a
   * Python number. A value reader leaves that key out, so an argument that may be {@code None} or
   * such a number reads as {@code None} alone without this (wala/ML#1569). The argument is read off
   * this generator's own invocation when it has one, and otherwise off each invocation of its node,
   * any of which may pass one.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param position The argument's position.
   * @param name The argument's keyword name, or {@code null}.
   * @return {@code true} iff some invocation passes such a number.
   */
  protected boolean mayBeArgumentNumberOfUnknownValue(
      PropagationCallGraphBuilder builder, int position, String name) {
    if (this.getInvokeInstruction() != null)
      return holdsPythonNumberOfUnknownValue(
          builder, this.getNode(), this.getArgumentValueNumber(builder, position, name, true));

    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction call)) continue;
      int vn = name != null ? call.getUse(name) : -1;
      if (vn == -1 && position >= 0 && position < call.getNumberOfPositionalParameters() - 1)
        vn = call.getUse(position + 1);
      if (holdsPythonNumberOfUnknownValue(builder, callerInvoke.fst, vn)) return true;
    }
    return false;
  }

  /**
   * Whether a value's points-to set, read without the client-only mask, holds the type-level key of
   * a Python number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the value.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @return {@code true} iff the set holds such a key.
   */
  private static boolean holdsPythonNumberOfUnknownValue(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    // The synthetic generator function's argument reads answer with a sentinel past the IR's
    // values, which is not a value number.
    if (vn <= 0 || vn > node.getIR().getSymbolTable().getMaxValueNumber()) return false;
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    return holdsPythonScalarNumber(
        pointerAnalysis, pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, vn));
  }

  /**
   * The dtype TensorFlow converts a list or tuple literal's element at an index to, when every
   * write of that element in the literal's own method stores a Python number or bool of unknown
   * value of one type, as {@link #pythonScalarDType} reads it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph holds the calls'
   *     targets.
   * @param literal The literal's allocation.
   * @param index The element's index.
   * @return The dtype, or {@code null} when there is no such write, some write stores anything
   *     else, or the writes disagree.
   */
  protected static DType pythonScalarElementDType(
      PropagationCallGraphBuilder builder, AllocationSiteInNode literal, int index) {
    CGNode node = literal.getNode();
    IR ir = node.getIR();
    DefUse du = node.getDU();
    if (ir == null || du == null) return null;
    SymbolTable symtab = ir.getSymbolTable();
    SSANewInstruction alloc = newInstructionOrNull(ir, literal.getSite());
    if (alloc == null) return null;
    DType ret = null;
    for (Iterator<SSAInstruction> uses = du.getUses(alloc.getDef()); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof AstPropertyWrite write) || write.getObjectRef() != alloc.getDef())
        continue;
      int member = write.getMemberRef();
      if (!symtab.isConstant(member)
          || !(symtab.getConstantValue(member) instanceof Number number)
          || number.intValue() != index) continue;
      DType dtype = pythonScalarDType(builder, node, write.getValue());
      if (dtype == null || (ret != null && ret != dtype)) return null;
      ret = dtype;
    }
    return ret;
  }

  /**
   * Whether a list or tuple literal's element at an index is written, in the literal's own method,
   * from an element of a tensor's static shape: a constant-index read of a {@code shape} attribute,
   * {@code t.shape[k]}, of a value every member of whose points-to set is a TensorFlow or NumPy
   * value. Such an element is a Python int, or {@code None} for an axis whose size is unknown, and
   * a scalar either way; only its rank is read, never its value. A {@code shape} attribute of any
   * other object, such as a configuration's list of lists read from a file, or of a value with an
   * empty points-to set, may hold anything and is not read.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the {@code
   *     shape} attribute's receiver.
   * @param literal The literal's allocation.
   * @param index The element's index.
   * @return {@code true} iff every write of that element in the allocating method stores such a
   *     read, and there is at least one.
   */
  protected static boolean isStaticShapeElementWrite(
      PropagationCallGraphBuilder builder, AllocationSiteInNode literal, int index) {
    CGNode node = literal.getNode();
    IR ir = node.getIR();
    DefUse du = node.getDU();
    if (ir == null || du == null) return false;
    SymbolTable symtab = ir.getSymbolTable();
    SSANewInstruction alloc = newInstructionOrNull(ir, literal.getSite());
    if (alloc == null) return false;
    boolean found = false;
    for (Iterator<SSAInstruction> uses = du.getUses(alloc.getDef()); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof AstPropertyWrite write) || write.getObjectRef() != alloc.getDef())
        continue;
      int member = write.getMemberRef();
      if (!symtab.isConstant(member)
          || !(symtab.getConstantValue(member) instanceof Number number)
          || number.intValue() != index) continue;
      if (!(du.getDef(write.getValue()) instanceof AstPropertyRead element)
          || !symtab.isConstant(element.getMemberRef())
          || !(symtab.getConstantValue(element.getMemberRef()) instanceof Number)) return false;
      int shapeReceiver = staticShapeReadReceiver(builder, node, du.getDef(element.getObjectRef()));
      if (shapeReceiver <= 0) return false;
      OrdinalSet<InstanceKey> receiver =
          excludeClientOnlyKeys(
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(builder.getPointerKeyForLocal(node, shapeReceiver)));
      if (receiver == null || receiver.isEmpty()) return false;
      for (InstanceKey value : receiver) {
        String type = value.concreteType().getName().toString();
        if (!type.startsWith("Ltensorflow") && !type.startsWith("Lnumpy")) return false;
      }
      found = true;
    }
    return found;
  }

  /**
   * The objects of a set that are not a {@code tf_sparse} {@code SparseMatrix}, for an operation
   * that makes no tensor of one (<a
   * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): {@code tf.cast} raises on a
   * matrix, and {@code np.array} wraps it in an array of {@code object} dtype and rank 0, so
   * neither gives a matrix's shape or dtype to its result.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose analysis indexes the objects.
   * @param objects The objects.
   * @return {@code objects} itself when none is a matrix, and otherwise the others.
   */
  protected static OrdinalSet<InstanceKey> withoutSparseMatrices(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> objects) {
    List<InstanceKey> kept = new ArrayList<>();
    boolean dropped = false;
    for (InstanceKey object : objects)
      if (TfSparseTypes.SPARSE_MATRIX_TYPE.equals(object.concreteType().getReference()))
        dropped = true;
      else kept.add(object);

    if (!dropped) return objects;
    return OrdinalSet.toOrdinalSet(kept, builder.getPointerAnalysis().getInstanceKeyMapping());
  }

  /**
   * Record-carrying core of {@link #getShapesOfValue(PropagationCallGraphBuilder, OrdinalSet,
   * boolean)} (wala/ML#718): in exact mode, a member whose shapes do not resolve marks the unknown
   * remainder and the resolvable members keep collecting, so a partially resolvable points-to union
   * degrades per member instead of collapsing to ⊤. In the default mode unresolvable members still
   * drop silently.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The points-to set of the value from which the shape will be derived.
   * @param exact Whether an unresolvable union member marks the unknown remainder rather than
   *     dropping.
   * @return The resolution result.
   */
  protected ShapeResult getShapeResultOfValue(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> valuePointsToSet,
      boolean exact) {
    if (valuePointsToSet == null || valuePointsToSet.isEmpty()) {
      LOGGER.fine(
          () ->
              "Empty points-to set for value in source: "
                  + this.getSource()
                  + ". Returning unknown (⊤).");
      return ShapeResult.unknown();
    }

    boolean hasUnknown = false;
    boolean sawUnknown = false;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    WorklistTypeResolver activeEngine = WorklistTypeResolver.active(builder);
    boolean replay = activeEngine != null && activeEngine.isReplaying();

    for (InstanceKey valueIK : valuePointsToSet)
      if (valueIK instanceof ElementMirrorKey mirror) {
        // A mirrored dataset element's structure is no tensor, and its leaf is its own reading,
        // not the summary allocation's (wala/ML#1190).
        if (!mirror.isLeaf()) continue;
        ShapeResult leaf = getShapeResultOfMirroredLeaf(builder, mirror);
        ret.addAll(leaf.members());
        if (leaf.hasUnknown()) hasUnknown = true;
      } else if (valueIK instanceof DescriptorKey descriptor) {
        // What describes a value has the value's shape, and a structure of descriptors has none
        // (wala/ML#1280).
        if (!descriptor.isLeaf()) continue;
        // A description with a receiver is read from the receiver's element, at its path, and not
        // from the value it copies, which stands for every dataset made from the one it is of.
        ShapeResult described =
            descriptor.getReceiver() != null
                ? getShapeResultOfDescribedElement(builder, descriptor)
                : getShapeResultOfValue(
                    builder,
                    OrdinalSet.toOrdinalSet(
                        List.of(descriptor.getDescribed()), valuePointsToSet.getMapping()),
                    exact);
        ret.addAll(described.members());
        if (described.hasUnknown()) hasUnknown = true;
      } else if (valueIK instanceof ConstantKey) {
        // A null constant is analysis substrate (loop-carried phi defaults, the generator
        // iteration protocol) or an explicit `None` argument, never a scalar value; typing it as
        // shape [] fabricates a scalar member the downstream pass-throughs then propagate (the
        // shape twin of the dtype walk's null skip, wala/ML#796). A consumer of an *optional*
        // argument must treat an all-null points-to set as an absent argument rather than
        // composing with the resulting empty set (see `Gamma.getShapes` and
        // `allNullConstants(OrdinalSet)`).
        if (((ConstantKey<?>) valueIK).getValue() != null) ret.add(emptyList()); // Scalar value.
      } else if (valueIK instanceof AllocationSiteInNode) {
        AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
        TypeReference reference = asin.concreteType().getReference();

        if (reference.equals(list) || reference.equals(tuple)) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  pointerAnalysis.getPointsToSet(
                      ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                          .getPointerKeyForObjectCatalog(asin)));

          LOGGER.fine(
              "The object catalog points-to set size is: " + objectCatalogPointsToSet.size() + ".");

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
            Integer fieldIndex = getFieldIndex(constantKey);
            // Skip non-integer attribute keys (e.g. method-name fields); they aren't elements.
            // See wala/ML#603.
            if (fieldIndex == null) continue;

            FieldReference subscript =
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

            IField f = builder.getClassHierarchy().resolveField(subscript);
            LOGGER.fine("Found field: " + f);

            PointerKey pointerKeyForInstanceField = builder.getPointerKeyForInstanceField(asin, f);
            LOGGER.fine(
                "Found pointer key for instance field: "
                    + describe(pointerKeyForInstanceField)
                    + ".");

            OrdinalSet<InstanceKey> instanceFieldPointsToSet =
                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKeyForInstanceField));
            LOGGER.fine(
                "Points-to set for instance field: " + describe(instanceFieldPointsToSet) + ".");

            // An element of a tensor's static shape, `t.shape[k]`, is a Python int (or `None`):
            // a scalar, whose value the points-to set does not carry because `shape` is
            // unmodeled. A list of such elements, `[t.shape[0], t.shape[1]]`, is then a vector as
            // long as the list.
            boolean emptyField =
                instanceFieldPointsToSet == null || instanceFieldPointsToSet.isEmpty();
            Set<List<Dimension<?>>> shapesOfField = null;
            if (emptyField
                && (isStaticShapeElementWrite(builder, asin, fieldIndex)
                    || pythonScalarElementDType(builder, asin, fieldIndex) != null
                    || holdsPythonNumbersOnly(pointerAnalysis, pointerKeyForInstanceField)))
              shapesOfField = Set.of(emptyList());
            // An element no points-to set shows, such as one unpacked from an array `numpy()`
            // returns, is read as the literal stores it, in the literal's frame (wala/ML#1478).
            else if (emptyField)
              shapesOfField = this.storedElementShapes(builder, asin, fieldIndex, exact);
            if (shapesOfField == null)
              shapesOfField =
                  this.readElementShapes(
                          builder, pointerKeyForInstanceField, instanceFieldPointsToSet, exact)
                      .toLegacy();

            if (shapesOfField == null) {
              // An unresolvable element makes the union incomplete: mark the remainder and keep
              // collecting the resolvable members (wala/ML#718).
              if (exact) hasUnknown = true;
              sawUnknown = true;
              continue;
            }

            for (List<Dimension<?>> shapeList : shapesOfField) {
              List<Dimension<?>> shape = new ArrayList<>();

              // Leading dim is the element count, when it is known (wala/ML#1404).
              OptionalInt length = getSequenceLength(builder, asin);
              shape.add(
                  length.isPresent() ? new NumericDim(length.getAsInt()) : UnresolvedDim.INSTANCE);
              shape.addAll(shapeList);

              ret.add(shape);
            }
          }

          // A list whose length is not known holds, besides its positioned elements, those it was
          // appended or built with, which have no position (wala/ML#1358). Each is an element of
          // the leading axis, whose extent is a count the analysis does not compute.
          if (getSequenceLength(builder, asin).isEmpty()) {
            for (String channel :
                List.of(
                    PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD,
                    PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD)) {
              IField f =
                  builder
                      .getClassHierarchy()
                      .resolveField(
                          FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(channel), Root));
              if (f == null) continue;
              PointerKey channelKey = builder.getPointerKeyForInstanceField(asin, f);
              // A Python number of unknown value, which the mask below leaves out, is a scalar
              // element, as one a `tuple` call copies from a list of a computed number is
              // (wala/ML#1478).
              if (holdsPythonScalarNumber(pointerAnalysis, channelKey))
                ret.add(List.of(UnresolvedDim.INSTANCE));
              OrdinalSet<InstanceKey> channelPointsToSet =
                  excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(channelKey));
              if (channelPointsToSet == null || channelPointsToSet.isEmpty()) continue;
              Set<List<Dimension<?>>> shapesOfChannel =
                  this.readElementShapes(builder, channelKey, channelPointsToSet, exact).toLegacy();
              if (shapesOfChannel == null) {
                if (exact) hasUnknown = true;
                sawUnknown = true;
                continue;
              }
              for (List<Dimension<?>> shapeList : shapesOfChannel) {
                List<Dimension<?>> shape = new ArrayList<>();
                shape.add(UnresolvedDim.INSTANCE);
                shape.addAll(shapeList);
                ret.add(shape);
              }
            }
            // An element the list's recorded ones do not hold, such as one an `extend` adds, may
            // have any shape.
            if (ContainerMutations.of(builder).mayHoldUnrecordedElement(builder, asin)) {
              if (exact) hasUnknown = true;
              sawUnknown = true;
            }
          }
        } else if (reference.equals(TensorFlowTypes.D_TYPE)
            || NumpyTypes.SCALAR_TYPE_TO_DTYPE.containsKey(reference)) {
          // A dtype token names a dtype; it has no shape of its own. A NumPy scalar type is such a
          // token as well as a constructor (wala/ML#827), so it is ignored here for the same
          // reason: the shape belongs to what the constructor returns, not to the type object.
          LOGGER.fine("Ignoring DType: " + describe(asin));
        } else if (reference.equals(TensorFlowTypes.FEATURE)) {
          LOGGER.fine("Ignoring feature: " + describe(asin));
        } else {
          // Assume the value is a tensor and attempt to find the generator that created it
          // to ask for its shape.
          LOGGER.fine(
              "Encountered "
                  + reference.getName()
                  + ". Attempting to retrieve shape from producer.");
          ShapeResult fromTensor = this.getShapeResultFromTensor(builder, asin, exact);
          LOGGER.fine(
              () ->
                  "DIAG creator [alloc="
                      + asin.getNode().getMethod().getDeclaringClass().getName()
                      + "@"
                      + asin.getSite().getProgramCounter()
                      + "] => members="
                      + fromTensor.members().size()
                      + " unk="
                      + fromTensor.hasUnknown());
          if (replay)
            LOGGER.fine(
                () ->
                    "REPLAY member "
                        + describe(asin)
                        + " => members="
                        + fromTensor.members()
                        + ", unknown="
                        + fromTensor.hasUnknown()
                        + ".");
          // An empty result means no producer resolved for this member, not a scalar. A producer
          // reading as the engine's interim ⊥ is still converging: it contributes nothing yet and
          // does not mark the union, which the join would keep (wala/ML#1020).
          if (fromTensor.hasUnknown()
              || (fromTensor.isBottom() && !isInterimBottom(builder, fromTensor))) {
            if (exact) hasUnknown = true; // The union is incomplete, wala/ML#718.
          }
          sawUnknown |= fromTensor.hasUnknown();
          ret.addAll(fromTensor.members());
        }
      } else if (findAllocationSiteInNode(valueIK) != null) {
        // Unwrap ScopeMappingInstanceKey or similar wrapping keys
        // A key with no allocation behind it (a builtin's type token reaching a value read) falls
        // through above and contributes nothing, where a throw floored the whole query
        // (wala/ML#925).
        AllocationSiteInNode asin = findAllocationSiteInNode(valueIK);

        // Instead of forcing a points-to set, try to get the generator for this allocation site
        PointerKey pk =
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getPointerKeyForLocal(asin.getNode(), asin.getSite().getProgramCounter());
        PointsToSetVariable var = null;
        if (!builder.getPropagationSystem().isImplicit(pk)) {
          var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
        }
        try {
          TensorGenerator generator =
              this.inheritBinding(TensorGeneratorFactory.getGenerator(var, builder));
          if (generator != null && !this.isSameOperation(generator)) {
            ShapeResult generatorShapes = memoizedShapeResult(builder, generator);
            ret.addAll(generatorShapes.members());
            if (exact && generatorShapes.hasUnknown())
              hasUnknown = true; // Incomplete union, wala/ML#718.
            sawUnknown |= generatorShapes.hasUnknown();
            if (replay) {
              TensorGenerator dispatched = generator;
              LOGGER.fine(
                  () ->
                      "REPLAY member "
                          + describe(asin)
                          + " via "
                          + dispatched.getClass().getSimpleName()
                          + " => members="
                          + generatorShapes.members()
                          + ", unknown="
                          + generatorShapes.hasUnknown()
                          + ".");
            }
          } else {
            if (exact) hasUnknown = true;
            if (replay)
              LOGGER.fine(
                  () ->
                      "REPLAY member "
                          + describe(asin)
                          + " => no dispatchable generator (same operation or unresolved).");
          }
        } catch (IllegalArgumentException e) {
          // Not a recognized generator.
          LOGGER.log(Level.FINE, "No generator found for variable: " + var, e);
          if (exact) hasUnknown = true;
          if (replay) LOGGER.fine(() -> "REPLAY member " + describe(asin) + " => factory IAE.");
        }
      } else {
        // A key that is neither a constant, an allocation nor a recognized token (a builtin's type
        // object reaching a value read through a parameter, say) is not a tensor value and
        // contributes nothing; in exact mode it marks the remainder unknown. It used to be
        // unreachable, since the allocation-site extractor threw first and the resolver floored the
        // whole query (wala/ML#925); a throw here would escape the resolver's catch and end the
        // analysis, so it declines.
        LOGGER.fine(
            () ->
                "getShapeResultOfValue: "
                    + valueIK.getClass().getSimpleName()
                    + " is not a tensor value; contributes nothing.");
        if (exact) hasUnknown = true;
      }

    return finishShapeResult(ret, hasUnknown, sawUnknown);
  }

  /**
   * Finalizes a shape resolution over a member union: when no members resolved but an unknown
   * remainder was sighted, the value is a tensor of unknown shape (⊤), not a non-tensor (⊥). In the
   * default (non-exact) mode the per-member unknown flags drop from the result (the resolvable
   * subset contract, wala/ML#718), which without this floor collapses an all-unknown union to ⊥ and
   * silently drops the value from downstream analysis (wala/ML#788).
   *
   * @param members The resolvable shape members collected over the union.
   * @param hasUnknown Whether the result carries an unknown remainder under the current mode.
   * @param sawUnknown Whether any union member resolved to an unknown remainder, regardless of
   *     mode.
   * @return The finalized resolution result.
   */
  private static ShapeResult finishShapeResult(
      Set<List<Dimension<?>>> members, boolean hasUnknown, boolean sawUnknown) {
    if (members.isEmpty() && (hasUnknown || sawUnknown)) return ShapeResult.unknown();
    return new ShapeResult(members, hasUnknown);
  }

  /**
   * Retrieves the shapes of a tensor that is the result of another TensorFlow operation (the
   * "producer").
   *
   * <p>This method traces the tensor back to its allocation site to identify the operation that
   * created it. It handles two main scenarios:
   *
   * <ol>
   *   <li><b>Direct Allocation in `do`:</b> The tensor is allocated directly within the `do` method
   *       of the operation. It attempts to find the definition of the tensor and trace it back to a
   *       {@link PointsToSetVariable}. If successful, it delegates to the generator for that
   *       source. If points-to analysis fails (e.g., due to implicit pointer keys), it attempts to
   *       create a manual generator using {@link #createManualGenerator(CGNode,
   *       PropagationCallGraphBuilder)}.
   *   <li><b>Helper Method (`read_data`):</b> The tensor is allocated in a helper method (like
   *       `read_data`) called by `do`. It identifies the call site in `do` that invoked the helper
   *       and recursively delegates to the generator for the result of that call.
   * </ol>
   *
   * @param builder the propagation call graph builder
   * @param asin the allocation site of the tensor
   * @return the resolution result; ⊥ when no producer resolves
   */
  protected ShapeResult getShapeResultFromTensor(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin, boolean exact) {
    // A producer chain that re-encounters an allocation site is a cycle in the value's producer
    // graph (a loop-carried tensor whose points-to union includes its own downstream producers).
    // The engine converges the cycle from its non-cyclic base instead of recursing without bound
    // or inheriting a whole-read ⊤ (wala/ML#718).
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback; only that
    // recursive path needs the in-body self-recursion guards. The cycle guard on that path
    // (wala/ML#1174) would also stop a self-recursion, one read deeper, and turning the in-body
    // guards off there left every test that reads outside an analysis run reading the same values.
    // They stay: the dtype twin's guards also run under the engine, where the cycle guard does not,
    // and keeping the shape side's lets both axes answer a self-read where they always have.
    Object key = this.boundKey(HashedPair.of("shape-delegation", Pair.make(asin, exact)));
    if (engine == null)
      return nullEngineRead(
          builder,
          key,
          () -> this.doGetShapeResultFromTensor(builder, asin, exact, true),
          ShapeResult.unknown());
    // The key carries everything the transfer depends on: the query is shared by every reader of
    // the allocation site, so a closure capturing the first reader's identity or mode would
    // settle the value by sighting order (wala/ML#753) — a self-reader first-sighting would pin
    // the query at an edge-free ⊥ invisible to promotion and canonicalization. The guards are
    // recursion breaks, and engine reads never recurse, so the transfer runs unguarded; the
    // self-read participates as an ordinary cycle edge that converges from the acyclic base.
    java.util.function.Supplier<Object> transfer =
        () -> this.doGetShapeResultFromTensor(builder, asin, exact, false);
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * The shapes of a mirrored dataset element leaf (wala/ML#1190): those of its types ({@link
   * TensorGeneratorFactory#mirroredLeafTypes}), with an unknown remainder when one of them has an
   * unknown shape.
   *
   * <p>A leaf's reading reads its dataset's element at each path, and a member of that element can
   * be a leaf of an upstream dataset, as a {@code map} function's return is, whose reading reads it
   * in turn, on both axes. Read directly, a shape read of a value nested a reading of every leaf
   * upstream once per value and per axis (wala/ML#1270). So it is a query of the resolver, keyed by
   * the leaf alone, since the reading depends on nothing else: no generator's binding enters it,
   * and the transfer captures no reader. Outside an analysis it is read as the other queries are.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param leaf The leaf.
   * @return Its shapes.
   */
  static ShapeResult getShapeResultOfMirroredLeaf(
      PropagationCallGraphBuilder builder, ElementMirrorKey leaf) {
    Object key = HashedPair.of("mirrored-leaf-shape", leaf);
    java.util.function.Supplier<Object> transfer =
        () -> {
          boolean unknown = false;
          Set<List<Dimension<?>>> members = HashSetFactory.make();
          for (TensorType type : TensorGeneratorFactory.mirroredLeafTypes(leaf, builder))
            if (type.getDims() == null) unknown = true;
            else members.add(type.getDims());
          return new ShapeResult(members, unknown);
        };
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null)
      return nullEngineRead(
          builder, key, () -> (ShapeResult) transfer.get(), ShapeResult.unknown());
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * The dtypes of a mirrored dataset element leaf, those of its types: the dtype twin of {@link
   * #getShapeResultOfMirroredLeaf}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param leaf The leaf.
   * @return Its dtypes.
   */
  static Set<DType> getDTypesOfMirroredLeaf(
      PropagationCallGraphBuilder builder, ElementMirrorKey leaf) {
    Object key = HashedPair.of("mirrored-leaf-dtype", leaf);
    java.util.function.Supplier<Object> transfer =
        () -> {
          Set<DType> dtypes = EnumSet.noneOf(DType.class);
          for (TensorType type : TensorGeneratorFactory.mirroredLeafTypes(leaf, builder))
            dtypes.add(type.getDType());
          return dtypes;
        };
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    @SuppressWarnings("unchecked")
    Set<DType> ret =
        engine == null
            ? nullEngineRead(builder, key, () -> (Set<DType>) transfer.get(), EnumSet.of(UNKNOWN))
            : (Set<DType>)
                (engine.isEvaluating()
                    ? engine.read(key, transfer, false)
                    : engine.demand(key, transfer, false));
    return ret;
  }

  /**
   * The shapes a description from a located source describes (wala/ML#1280): those of the types its
   * dataset's element has at its path ({@link TensorGeneratorFactory#describedElementTypes}), read
   * through the resolver as a mirrored leaf's are ({@link #getShapeResultOfMirroredLeaf}), since
   * the element's read may reach the description again.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param descriptor The description, with a receiver.
   * @return Its shapes.
   */
  static ShapeResult getShapeResultOfDescribedElement(
      PropagationCallGraphBuilder builder, DescriptorKey descriptor) {
    Object key = HashedPair.of("described-element-shape", descriptor);
    java.util.function.Supplier<Object> transfer =
        () -> {
          boolean unknown = false;
          Set<List<Dimension<?>>> members = HashSetFactory.make();
          for (TensorType type : TensorGeneratorFactory.describedElementTypes(descriptor, builder))
            if (type.getDims() == null) unknown = true;
            else members.add(type.getDims());
          return new ShapeResult(members, unknown);
        };
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null)
      return nullEngineRead(
          builder, key, () -> (ShapeResult) transfer.get(), ShapeResult.unknown());
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * The dtypes a description from a located source describes: the dtype twin of {@link
   * #getShapeResultOfDescribedElement}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param descriptor The description, with a receiver.
   * @return Its dtypes.
   */
  static Set<DType> getDTypesOfDescribedElement(
      PropagationCallGraphBuilder builder, DescriptorKey descriptor) {
    Object key = HashedPair.of("described-element-dtype", descriptor);
    java.util.function.Supplier<Object> transfer =
        () -> {
          Set<DType> dtypes = EnumSet.noneOf(DType.class);
          for (TensorType type : TensorGeneratorFactory.describedElementTypes(descriptor, builder))
            dtypes.add(type.getDType());
          return dtypes;
        };
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    @SuppressWarnings("unchecked")
    Set<DType> ret =
        engine == null
            ? nullEngineRead(builder, key, () -> (Set<DType>) transfer.get(), EnumSet.of(UNKNOWN))
            : (Set<DType>)
                (engine.isEvaluating()
                    ? engine.read(key, transfer, false)
                    : engine.demand(key, transfer, false));
    return ret;
  }

  /**
   * The points-to set variable of the {@code slice} call an allocation was made at, when the
   * allocation is a slice result's own (wala/ML#916): such an allocation's site is the slice call's
   * program counter in the calling node, where the instruction is the call rather than a {@code
   * new}. Its shape and dtype are the call's own generator's (the slice operation over the
   * receiver), so delegation resolves the call's result rather than treating the allocation as a
   * generic tensor with no producer.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param asin The allocation.
   * @return The slice call's result variable, or {@code null} when the allocation is not one.
   */
  static PointsToSetVariable sliceCallSource(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin) {
    CGNode node = asin.getNode();
    IR ir = node.getIR();
    if (ir == null) return null;
    int pc = asin.getSite().getProgramCounter();
    // The site's program counter is the allocating instruction's index, which need not be its
    // position in the instruction array.
    SSAInstruction at = null;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction != null && instruction.iIndex() == pc) at = instruction;
    if (at == null) return null;
    // A binary operator's result allocated at the operator, and an array's element allocated at
    // the read that binds it (wala/ML#1009), resolve the same way: the shape and dtype are the
    // operator's, or the read's, own generator's.
    if ((at instanceof SSABinaryOpInstruction || at instanceof PythonPropertyRead) && at.hasDef()) {
      PointerKey key =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, at.getDef());
      if (builder.getPropagationSystem().isImplicit(key)) return null;
      return builder.getPropagationSystem().findOrCreatePointsToSet(key);
    }
    if (!(at instanceof PythonInvokeInstruction) || !at.hasDef()) return null;
    PythonInvokeInstruction call = (PythonInvokeInstruction) at;
    boolean toSlice = false;
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite()))
      if (callee.getMethod().getDeclaringClass().getReference().equals(PythonTypes.SLICE_BUILTIN))
        toSlice = true;
    if (!toSlice) return null;
    PointerKey key =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, call.getDef());
    if (builder.getPropagationSystem().isImplicit(key)) return null;
    return builder.getPropagationSystem().findOrCreatePointsToSet(key);
  }

  /**
   * Body of {@link #getShapeResultFromTensor(PropagationCallGraphBuilder, AllocationSiteInNode,
   * boolean)}, running as its engine query's transfer.
   *
   * @param builder the propagation call graph builder
   * @param asin the allocation site of the tensor
   * @param exact whether an unresolvable member marks the unknown remainder
   * @param applyRecursionGuards whether the reader's self-recursion guards run; {@code true} only
   *     on the null-engine recursive path, since an engine transfer must not depend on the reader
   *     that first sighted its query (wala/ML#753)
   * @return the resolution result; ⊥ when no producer resolves
   */
  private ShapeResult doGetShapeResultFromTensor(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode asin,
      boolean exact,
      boolean applyRecursionGuards) {
    // A tensor `Layer.__call__` converts its input to (wala/ML#1428) is allocated by no operation:
    // its shape is what it converts.
    if (asin instanceof CallInputKey input && input.isLeaf())
      return memoizedShapeResult(builder, this.inheritBinding(new KerasCallInput(input)));
    // A tensor at a position of the list a function returns for a list of result types
    // (wala/ML#1436) is allocated by no operation: its type is its position's result type.
    if (asin instanceof FunctionResultKey slot && !slot.isList())
      return memoizedShapeResult(builder, this.inheritBinding(new FunctionResultSlot(slot)));

    boolean hasUnknown = false;
    boolean sawUnknown = false;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    CGNode readDataNode = asin.getNode();
    WorklistTypeResolver activeEngine = WorklistTypeResolver.active(builder);
    boolean replay = activeEngine != null && activeEngine.isReplaying();

    // A slice result allocated at its own call (wala/ML#916): the allocation's site is the slice
    // call's program counter in the calling node, so the shape is the call's own generator's.
    PointsToSetVariable sliceSource = sliceCallSource(builder, asin);
    if (sliceSource != null) {
      // Self-recursion: this generator IS the slice call's, and the allocation it is reading is the
      // call's own result (a loop-carried slice, `x = x[:, 1:]`, puts it in the receiver's set).
      // This guard runs only on the null-engine path (applyRecursionGuards, wala/ML#753); under the
      // WorklistTypeResolver, which every analysis run installs, reads never recurse and the query
      // iterates to a fixpoint (a loop-carried slice reads every extent from the receiver's own
      // down
      // to zero), so this line is unreachable there by construction and no test reaches it. Without
      // that iteration the read happens once, so an optimistic ⊥ would ship as read, and ⊥ vanishes
      // from a union and lets another member decide alone (the wala/ML#924 class); the extent
      // depends
      // on how many times the loop ran, which a single read cannot fold, so the value is ⊤. It is
      // also the resolver's own policy for the same question (its Javadoc: bottom-valued members of
      // a nontrivial SCC are promoted to the unknown-marked element), so the two paths now agree
      // where they used to differ. Paired with ⊤ on the dtype twin.
      if (applyRecursionGuards && this.getSource() != null && this.getSource().equals(sliceSource))
        return ShapeResult.unknown();
      TensorGenerator generator;
      try {
        generator = this.inheritBinding(TensorGeneratorFactory.getGenerator(sliceSource, builder));
      } catch (IllegalArgumentException e) {
        // Not expected: the source was verified to be a slice call's result, which the factory
        // always dispatches. Kept as a decline to ⊤ because the factory's contract is its own.
        LOGGER.log(Level.FINE, "Delegating shape inference: factory IAE for " + sliceSource, e);
        generator = null;
      }
      if (generator == null) return finishShapeResult(ret, exact, true);
      LOGGER.fine("Delegating shape inference to: " + generator);
      ShapeResult delegatedShapes = memoizedShapeResult(builder, generator);
      ret.addAll(delegatedShapes.members());
      if (exact && delegatedShapes.hasUnknown()) hasUnknown = true;
      return finishShapeResult(ret, hasUnknown, delegatedShapes.hasUnknown());
    }

    // Support allocations directly in 'do' methods (preferred for 1-CFA context separation).
    if (readDataNode.getMethod().getName().toString().equals(DO_METHOD_NAME)) {
      int def = findDefinition(readDataNode, asin);
      if (def != -1) {
        // Only the manual registry can resolve an allocation made in a synthetic method. The local
        // defined by a `new` is an implicit points-to set in WALA (SSAPropagationCallGraphBuilder's
        // visitNew records it so whenever contentsAreInvariant holds, and that is true for every
        // SSANewInstruction def under SHORT_CIRCUIT_INVARIANT_SETS; WALA 1.8.0, not overridden by
        // the Python builder), so a read through the definition's points-to variable never had a
        // variable to read. The branch that tried was dead code and is deleted (wala/ML#930); if
        // WALA or the builder changes that rule, this is the place a definition-variable fallback
        // would return to.
        TensorGenerator generator =
            this.inheritBinding(createManualGenerator(readDataNode, asin, builder));

        if (generator != null) {
          // Self-recursion: this manual generator is reading an allocation made in its own node (a
          // loop-carried producer, `x = tf.add(x, 1.0)`, puts the call's own result in its
          // operand's
          // set). The guard runs only on the null-engine path (applyRecursionGuards, wala/ML#753):
          // under the resolver reads never recurse and a self-dependent query iterates to a
          // fixpoint.
          // Here the read happens once, so the value ships as read: ⊥ would vanish from the union
          // and let the other members stand alone as the whole answer, while the extent depends on
          // how many times the loop ran, which one read cannot fold. So ⊤, the resolver's own
          // policy
          // for a cycle (wala/ML#928). Measured, the ⊤ is not observable at any read constructed so
          // far: a manual generator reads its operands through the default set view, whose contract
          // is the resolvable subset (wala/ML#718), so the unknown mark is dropped one hop up and
          // the set stays whatever the other members make it. The value is right wherever a read is
          // exact; no test witnesses it. The dtype twin reads ⊤ too on this path (wala/ML#862).
          if (applyRecursionGuards
              && this.manualNode != null
              && this.manualNode.equals(readDataNode)) {
            if (replay)
              LOGGER.fine(
                  () ->
                      "REPLAY delegation "
                          + describe(asin)
                          + " => ⊤ by the manual self-recursion guard of "
                          + this.getClass().getSimpleName()
                          + ".");
            return ShapeResult.unknown();
          }
          LOGGER.fine("Delegating shape inference to: " + generator);
          ShapeResult delegatedShapes = memoizedShapeResult(builder, generator);
          ret.addAll(delegatedShapes.members());
          if (exact && delegatedShapes.hasUnknown())
            hasUnknown = true; // Incomplete union, wala/ML#718.
          sawUnknown |= delegatedShapes.hasUnknown();
          if (replay) {
            TensorGenerator manual = generator;
            LOGGER.fine(
                () ->
                    "REPLAY delegation "
                        + describe(asin)
                        + " via manual "
                        + manual.getClass().getSimpleName()
                        + " => members="
                        + delegatedShapes.members()
                        + ", unknown="
                        + delegatedShapes.hasUnknown()
                        + ".");
          }
        }
      }
      return finishShapeResult(ret, hasUnknown, sawUnknown);
    }

    // 1. read_data is called by the operation's 'do' method; the call-graph edges identify the
    // calling instructions.
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, readDataNode)) {
      CGNode doNode = callerInvoke.fst;
      SSAAbstractInvokeInstruction call = callerInvoke.snd;

      // Construct a source for the result of this call (which is the tensor object).
      if (call.getNumberOfDefs() > 0) {
        int def = call.getDef();
        PointerKey defKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(doNode, def);
        PointsToSetVariable defSource = null;
        if (!builder.getPropagationSystem().isImplicit(defKey)) {
          defSource = builder.getPropagationSystem().findOrCreatePointsToSet(defKey);
        }

        // Try to create a manual generator for the caller (doNode) first.
        TensorGenerator generator = this.inheritBinding(createManualGenerator(doNode, builder));
        if (generator == null) {
          try {
            generator =
                this.inheritBinding(TensorGeneratorFactory.getGenerator(defSource, builder));
          } catch (IllegalArgumentException e) {
            // Factory couldn't resolve — treat as "no generator". See wala/ML#363.
            LOGGER.log(Level.FINE, "Delegating shape inference: factory IAE for " + defSource, e);
            generator = null;
          }
        }

        if (generator != null) {
          LOGGER.fine("Delegating shape inference to: " + generator);
          Set<List<Dimension<?>>> delegatedShapes = legacyDelegatedShapes(builder, generator);
          if (delegatedShapes != null) ret.addAll(delegatedShapes);
          else {
            if (exact) hasUnknown = true; // Incomplete union, wala/ML#718.
            sawUnknown = true;
          }
          if (replay) {
            TensorGenerator dispatched = generator;
            LOGGER.fine(
                () ->
                    "REPLAY delegation "
                        + describe(asin)
                        + " via caller "
                        + dispatched.getClass().getSimpleName()
                        + " => "
                        + (delegatedShapes == null ? "⊤" : delegatedShapes)
                        + ".");
          }
        } else {
          if (exact) hasUnknown = true;
          if (replay)
            LOGGER.fine(
                () -> "REPLAY delegation " + describe(asin) + " => no caller generator resolved.");
        }
      }
    }
    return finishShapeResult(ret, hasUnknown, sawUnknown);
  }

  /**
   * The points-to set of the component a path of selectors reaches within a structure (<a
   * href="https://github.com/wala/ML/issues/993">wala/ML#993</a>): an {@link Integer} selects a
   * tuple's field by index and a {@link String} a dict's field by key, each applied to every
   * container the previous step reached.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param root The structure's points-to set.
   * @param path The selectors, outermost first.
   * @return The component's points-to set, or {@code null} when a step reaches nothing.
   */
  protected static OrdinalSet<InstanceKey> selectComponent(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> root, List<Object> path) {
    OrdinalSet<InstanceKey> current = root;
    for (Object selector : path) {
      if (current == null || current.isEmpty()) return null;
      OrdinalSet<InstanceKey> next = null;
      for (InstanceKey ik : current) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin == null) continue;
        TypeReference type = asin.concreteType().getReference();
        String fieldName;
        if (selector instanceof Integer index && isPositional(type)) fieldName = index.toString();
        // A position whose numbered field its reader has found to be exact, a list's included
        // (wala/ML#1486).
        else if (selector instanceof VerifiedPosition position
            && (type.equals(list) || type.equals(tuple)))
          fieldName = Integer.toString(position.index());
        else if (selector instanceof String key && type.equals(PythonTypes.dict)) fieldName = key;
        // The members of a list or tuple whose positions are unknown, as a starred part leaves
        // them, are held under its contents channel, which a dataset element's copy keeps as a
        // path (wala/ML#1212).
        else if (selector instanceof String channel
            && (type.equals(PythonTypes.tuple) || type.equals(PythonTypes.list))
            && (channel.equals(PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD)
                || channel.equals(PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD)))
          fieldName = channel;
        else continue;
        IField f =
            builder
                .getClassHierarchy()
                .resolveField(
                    FieldReference.findOrCreate(Root, Atom.findOrCreateAsciiAtom(fieldName), Root));
        if (f == null) continue;
        PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
        if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
        OrdinalSet<InstanceKey> fieldPts =
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
        if (fieldPts == null) continue;
        next = next == null ? fieldPts : OrdinalSet.unify(next, fieldPts);
      }
      current = next;
    }
    return current;
  }

  /**
   * The dtype a module's dtype field names, when a value is the object such a field holds, as
   * {@code tf.float32} or {@code np.float32} is. The owner allocation may be a {@code
   * TENSORFLOW_TYPE} (when the dtype came from {@code tf.float32}) or a {@code NUMPY_TYPE} (when it
   * came from {@code np.float32}); both are allocated in the same synthetic import-method node that
   * allocates the dtype itself.
   *
   * <p>Only a {@code tf.DType} or a NumPy scalar type is such an object, so any other value
   * declines before the fields are matched, and each answer is kept per builder. The branch fold
   * asks this of every guard operand that is one object and no constant, such as {@code self.x} in
   * {@code if self.x is not None:}, and matching each against every dtype field, with a points-to
   * lookup per field, made a whole-project analysis markedly slower (wala/ML#1053).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the fields.
   * @param instanceKey The value.
   * @return The dtype, or {@code null} when no module's dtype field holds the value.
   */
  static DType dtypeOfModuleField(PropagationCallGraphBuilder builder, InstanceKey instanceKey) {
    if (!(instanceKey instanceof AllocationSiteInNode)) return null;
    TypeReference type = instanceKey.concreteType().getReference();
    if (!type.equals(TensorFlowTypes.D_TYPE) && !NumpyTypes.SCALAR_TYPE_TO_DTYPE.containsKey(type))
      return null;
    return MODULE_FIELD_DTYPES
        .computeIfAbsent(builder, b -> new ConcurrentHashMap<>())
        .computeIfAbsent(
            instanceKey, k -> Optional.ofNullable(matchModuleField(builder, instanceKey)))
        .orElse(null);
  }

  /**
   * The answers of {@link #dtypeOfModuleField} per builder, an absent dtype among them
   * (wala/ML#1053).
   */
  private static final Map<PropagationCallGraphBuilder, Map<InstanceKey, Optional<DType>>>
      MODULE_FIELD_DTYPES = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Matches a value against every module's dtype field, as {@link #dtypeOfModuleField} describes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis holds the fields.
   * @param instanceKey The value, an allocation.
   * @return The dtype, or {@code null} when no module's dtype field holds the value.
   */
  private static DType matchModuleField(
      PropagationCallGraphBuilder builder, InstanceKey instanceKey) {
    CGNode importNode = ((AllocationSiteInNode) instanceKey).getNode();
    if (importNode == null) return null;
    LOGGER.fine(() -> "Found import node of interest: " + describe(importNode) + ".");
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    for (TypeReference ownerType :
        new TypeReference[] {TENSORFLOW_TYPE, TensorFlowTypes.NUMPY_TYPE}) {
      InstanceKey ownerIK =
          pointerAnalysis
              .getHeapModel()
              .getInstanceKeyForAllocation(importNode, NewSiteReference.make(0, ownerType));

      // Check dtype literals.
      for (Entry<FieldReference, DType> entry : FIELD_REFERENCE_TO_DTYPE.entrySet()) {
        IField field = builder.getClassHierarchy().resolveField(entry.getKey());
        if (field == null) continue;
        PointerKey pk =
            pointerAnalysis.getHeapModel().getPointerKeyForInstanceField(ownerIK, field);
        OrdinalSet<InstanceKey> pts = excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
        if (pts != null)
          for (InstanceKey ik : pts) if (ik.equals(instanceKey)) return entry.getValue();
      }
    }
    return null;
  }

  /**
   * Returns the possible dtypes of the tensor returned by this generator.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param pointsToSet The points-to set of the dtype argument, which is expected to be a set of
   *     type literals.
   * @return A set of possible dtypes of the tensor returned by this generator.
   */
  protected Set<DType> getDTypesFromDTypeArgument(
      PropagationCallGraphBuilder builder, Iterable<InstanceKey> pointsToSet) {
    if (pointsToSet == null || !pointsToSet.iterator().hasNext())
      throw new IllegalArgumentException(
          "Empty points-to set for dtype argument in source: " + describe(this.getSource()) + ".");

    Set<DType> ret = EnumSet.noneOf(DType.class);
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    Boolean numpyReader = null;
    for (InstanceKey instanceKey : pointsToSet) {
      // Python builtin type objects passed as dtype tokens (`np.array(x, dtype=int)`), checked
      // before the allocation-site extraction below, which throws for the builtin's
      // `ConcreteTypeKey`. The two libraries read them differently: numpy promotes the builtins to
      // its 64-bit defaults on 64-bit platforms (wala/ML#775), while TensorFlow reads `float` as
      // float32 and cannot convert `int` at all. `bool` is the boolean dtype in both.
      String builtinTypeName = instanceKey.concreteType().getReference().getName().toString();
      DType builtinTypeDType = PYTHON_SCALAR_BUILTIN_DTYPES.get(builtinTypeName);
      if (builtinTypeDType != null) {
        if (numpyReader == null) numpyReader = this.readsNumpyDTypeTokens(builder);
        if (numpyReader) ret.add(numpyDTypeOfPythonScalar(builtinTypeDType));
        // TensorFlow raises on the `int` token, so no dtype is knowable for it.
        else ret.add(builtinTypeDType == INT32 ? DType.UNKNOWN : builtinTypeDType);
        continue;
      }

      // A declining lookup (wala/ML#925): a token that is neither a recognized builtin, a constant
      // nor an allocation contributes nothing, where a throw floored the whole query.
      AllocationSiteInNode asin = findAllocationSiteInNode(instanceKey);
      if (asin == null && !(instanceKey instanceof ConstantKey)) continue;
      // First, check for `None`.
      if (instanceKey instanceof ConstantKey) {
        ConstantKey<?> constantKey = (ConstantKey<?>) instanceKey;
        Object value = constantKey.getValue();

        if (value == null) {
          LOGGER.fine(
              "DType argument is None for source: "
                  + this.getSource()
                  + "; using default dtypes."
                  + ".");
          return getDefaultDTypes(builder);
        }
      }

      // Check if it matches a known DType field (e.g., tf.float32 or np.float32). The owner
      // allocation may be a TENSORFLOW_TYPE (when the dtype came from `tf.float32`) or a
      // NUMPY_TYPE (when it came from `np.float32`); both are allocated in the same synthetic
      // import-method node that allocates the dtype itself.
      DType fieldDType = dtypeOfModuleField(builder, instanceKey);
      boolean found = fieldDType != null;
      if (found) {
        ret.add(fieldDType);
        LOGGER.fine(
            "Found dtype: "
                + fieldDType
                + " for source: "
                + describe(this.getSource())
                + " from dType: "
                + describe(instanceKey)
                + ".");
      }

      if (found) continue;

      IClass concreteType = instanceKey.concreteType();
      TypeReference typeReference = concreteType.getReference();

      DType scalarTypeDType = NumpyTypes.SCALAR_TYPE_TO_DTYPE.get(typeReference);
      if (scalarTypeDType != null) {
        // A NumPy scalar type passed as a dtype token, e.g. `np.zeros(n, dtype=np.float64)`. The
        // identity-keyed match above normally resolves it, since the token is the very object the
        // module's field of that name holds; this arm keys on the type object's own class instead,
        // so a token that reaches here by a route the module-field walk does not cover still names
        // its dtype rather than falling to the terminal throw below. wala/ML#827.
        LOGGER.fine(
            () ->
                "Found dtype: "
                    + scalarTypeDType
                    + " for source: "
                    + describe(this.getSource())
                    + " from the NumPy scalar type: "
                    + describe(instanceKey)
                    + ".");
        ret.add(scalarTypeDType);
      } else if (asin != null
          && asin.getNode()
              .getMethod()
              .getDeclaringClass()
              .getReference()
              .equals(FLOATX.getDeclaringClass())) {
        // A `tf.keras.backend.floatx()` result (wala/ML#870). Its class is the generic `DType`, so
        // the field-identity walk above cannot see it and the `D_TYPE` degrade below would take
        // it: a call result is not a module field. Detected here by the ALLOCATING method's
        // declaring class, before that degrade, exactly as the `tf.constant` arm below detects its
        // result by its containing method. `float32` is the documented default of `floatx()`, but
        // `tf.keras.backend.set_floatx` can change it program-wide, so the default holds only where
        // `set_floatx` is not reachable. When it is reachable the value is not statically knowable,
        // so this degrades to the unknown dtype rather than assuming the default and being
        // confidently wrong (wala/ML#871). This is the same adopter contract as the API-default
        // arms (wala/ML#804, wala/ML#809): emit a documented default only where its override is
        // determinately absent. The gate is WHOLE-PROGRAM reachability of `set_floatx`, not flow
        // sensitivity: a program that calls it anywhere degrades every `floatx()` token, including
        // on paths the call cannot affect and tokens created before the call runs. That is the
        // sound
        // direction, since it never assumes the default where an override could be present, at the
        // cost of precision where `set_floatx` is reachable but provably irrelevant to a token.
        DType floatx = getFloatxDType(builder);
        LOGGER.fine(
            () ->
                "Found dtype: "
                    + floatx
                    + " for source: "
                    + describe(this.getSource())
                    + " from a tf.keras.backend.floatx() result: "
                    + describe(instanceKey)
                    + ".");
        ret.add(floatx);
      } else if (typeReference.equals(TensorFlowTypes.D_TYPE)) {
        // An unmodeled dtype: a `tf.DType` instance with no entry in `FIELD_REFERENCE_TO_DTYPE`
        // (e.g. a half-precision or quantized dtype not yet enumerated). Degrade to UNKNOWN (the ⊤
        // dtype) rather than throwing. When this resolves a parameter dtype during entrypoint
        // creation from an `input_signature`, throwing empties the entrypoint set and aborts the
        // whole call graph (wala/ML#637). Lose dtype precision for this one value rather than
        // killing the analysis, but log it so the modeling gap is still visible.
        LOGGER.warning(
            () ->
                "Unmodeled dtype: "
                    + describe(instanceKey)
                    + "; degrading to "
                    + DType.UNKNOWN
                    + ".");
        ret.add(DType.UNKNOWN);
      } else if (asin != null
          && asin.getNode()
              .getMethod()
              .getDeclaringClass()
              .getReference()
              .equals(CONSTANT.getDeclaringClass())) {
        // We have a `tf.constant(...)` result. Detect this by checking the
        // *containing method* of the allocation (the `tensorflow/functions/constant.do()`
        // CGNode), not the alloc's concrete type. The latter is the function-name
        // duplicate `Ltensorflow/python/framework/constant_op/constant`, which we want
        // to be able to migrate to canonical `Ltensorflow/python/framework/ops/Tensor`
        // later (wala/ML#459 PR 2). Reading the containing method's declaring class
        // instead decouples this recognition from the alloc-class convention.
        //
        // Use the already-unwrapped {@code asin} from the loop header (line 1299) so
        // wrapping {@link InstanceKey}s (e.g. {@link
        // com.ibm.wala.cast.ipa.callgraph.ScopeMappingInstanceKey}) route through this
        // branch correctly — the prior {@code instanceof AllocationSiteInNode} check
        // would have skipped wrapped keys (Copilot review on PR #216).
        //
        // Extract the alloc's `dtype` field and recurse to resolve the actual DType.
        IField valueField =
            builder.getClassHierarchy().resolveField(TensorFlowTypes.CONSTANT_DTYPE);
        PointerKey valuePK = builder.getPointerKeyForInstanceField(instanceKey, valueField);
        OrdinalSet<InstanceKey> valuePts =
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(valuePK));
        if (valuePts != null && !valuePts.isEmpty()) {
          ret.addAll(this.getDTypesFromDTypeArgument(builder, valuePts));
        }
      } else if (typeReference.equals(TensorFlowTypes.TENSOR_SPEC)
          || typeReference.equals(TensorFlowTypes.RAGGED_TENSOR_SPEC)) {
        // We have a TensorSpec or RaggedTensorSpec. We extract the 'dtype' field and recurse to
        // resolve the actual DType value (usually a tf.DType instance).
        IField dtypeField =
            builder
                .getClassHierarchy()
                .resolveField(
                    typeReference.equals(TensorFlowTypes.TENSOR_SPEC)
                        ? TensorFlowTypes.SPEC_DTYPE
                        : TensorFlowTypes.RAGGED_SPEC_DTYPE);
        PointerKey dtypePK = builder.getPointerKeyForInstanceField(instanceKey, dtypeField);
        OrdinalSet<InstanceKey> dtypePts =
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(dtypePK));
        if (dtypePts != null && !dtypePts.isEmpty()) {
          ret.addAll(this.getDTypesFromDTypeArgument(builder, dtypePts));
        }
      } else if (typeReference.equals(tuple) || typeReference.equals(list)) {
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        for (InstanceKey catalogIK : objectCatalogPointsToSet) {
          ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
          Integer fieldIndex = getFieldIndex(constantKey);
          // Skip non-integer attribute keys (e.g. method-name fields); they aren't elements.
          // See wala/ML#603.
          if (fieldIndex == null) continue;

          FieldReference subscript =
              FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

          IField f = builder.getClassHierarchy().resolveField(subscript);
          if (f != null) {
            PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
            OrdinalSet<InstanceKey> fieldPts =
                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
            ret.addAll(this.getDTypesFromDTypeArgument(builder, fieldPts));
          }
        }
      } else if (typeReference.equals(dict)) {
        // A dict-structured dtype specification, e.g. `output_types={"feature": tf.int32, ...}`.
        // `tf.data.Dataset.from_generator` accepts a nested structure of dtypes; the values (keyed
        // by arbitrary string names) are the per-leaf dtype specs. Recurse into each value and
        // union the results, mirroring the tuple/list handling above. See
        // https://github.com/wala/ML/issues/615.
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        for (InstanceKey catalogIK : objectCatalogPointsToSet) {
          ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
          Object keyValue = constantKey.getValue();
          // Dict keys are strings; the value is stored as an instance field named by the key.
          if (!(keyValue instanceof String)) continue;

          FieldReference subscript =
              FieldReference.findOrCreate(Root, findOrCreateAsciiAtom((String) keyValue), Root);

          IField f = builder.getClassHierarchy().resolveField(subscript);
          if (f != null) {
            PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
            OrdinalSet<InstanceKey> fieldPts =
                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
            ret.addAll(this.getDTypesFromDTypeArgument(builder, fieldPts));
          }
        }
      } else if (instanceKey instanceof ConstantKey
          && ((ConstantKey<?>) instanceKey).getValue() instanceof String) {
        String value = (String) ((ConstantKey<?>) instanceKey).getValue();
        DType dtype = null;

        try {
          dtype = DType.valueOf(value.toUpperCase()); // Validate the dtype string.
        } catch (IllegalArgumentException | NullPointerException e) {
          if (value.equals("float")) {
            dtype = FLOAT32;
          } else {
            // A string that names no dtype is a specification this cannot read, which is the same
            // condition as the unreadable member below and takes the same disposition
            // (wala/ML#860).
            LOGGER.fine(() -> "Unknown dtype string: " + value + "; contributing UNKNOWN for it.");
            ret.add(DType.UNKNOWN);
            continue;
          }
        }

        ret.add(dtype);
        LOGGER.fine(
            "Found dtype: "
                + dtype
                + " for source: "
                + this.getSource()
                + " from string: "
                + value
                + ".");
      } else {
        // An argument member this cannot read is a dtype the analysis does not know, which is an
        // ordinary precision gap. It was an `IllegalStateException`, and because nothing between
        // here and `performAnalysis` catches it, ONE unreadable member ended the analysis of the
        // whole project rather than of the one value (wala/ML#860). The condition is a property of
        // the operation rather than of the type that happened to arrive, so every unreadable
        // member declines the same way and the resolvable ones still stand.
        LOGGER.fine(
            () ->
                "Expected a "
                    + TensorFlowTypes.D_TYPE
                    + " for the dtype, but got: "
                    + typeReference
                    + "; contributing UNKNOWN for it.");
        // UNKNOWN rather than nothing, so the union carries its own incompleteness. Skipping the
        // member silently would leave a SHORT union indistinguishable from a complete one, and
        // that difference is read: `ElementWiseOperation` decides on `dtypes.size() != 1`. The
        // dtype axis has no analogue of `ShapeResult`'s explicit unknown remainder, so a member
        // valued UNKNOWN is the only way it can say a union is partial.
        ret.add(DType.UNKNOWN);
      }
    }

    return ret;
  }

  /**
   * Returns a set of possible dtypes of the tensor returned by this generator when an explicit
   * dtype isn't provided as an argument.
   *
   * <p>Implementations should return {@link DType#UNKNOWN} (i.e., {@code EnumSet.of(DType.UNKNOWN)}
   * or {@code Set.of(DType.UNKNOWN)}) to indicate that the dtype cannot be determined. An empty set
   * means the variable is not a tensor at all (⊥). A set of concrete dtypes means the dtype is
   * known.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The set of possible dtypes of the tensor returned by this generator when an explicit
   *     dtype isn't provided as an argument, or a set containing {@link DType#UNKNOWN} if the dtype
   *     cannot be determined.
   */
  protected abstract Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder);

  /**
   * Returns the libraries whose operations produce the value modeled by this generator
   * (wala/ML#724).
   *
   * <p>The default is {@link TensorOrigin#TENSORFLOW}: generators model TensorFlow APIs unless they
   * specifically model numpy ones ({@link NpArray}, {@link AstypeOperation}, etc.), which override
   * this to {@link TensorOrigin#NUMPY}. A generator implementing {@link DelegatingTensorGenerator}
   * answers with its underlying generator's origins, since the modeled value (a collection element,
   * an enumerated item) is produced by whatever produced the underlying container's contents.
   *
   * <p>Classification is by the runtime type of the produced value, not the namespace of the
   * invoked API; see {@link TensorOrigin}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The producing libraries of the modeled value.
   */
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    if (this instanceof DelegatingTensorGenerator) {
      TensorGenerator underlying = ((DelegatingTensorGenerator) this).getUnderlying();
      if (underlying == null || underlying == this)
        // The value this generator delegates to never resolved, so there is no producer to
        // classify: no origin evidence, not the TensorFlow default (wala/ML#730).
        return EnumSet.noneOf(TensorOrigin.class);
      return underlying.getOrigins(builder);
    }
    return EnumSet.of(TensorOrigin.TENSORFLOW);
  }

  /**
   * Returns the value number for the dtype argument in the function call.
   *
   * @return The value number for the dtype argument in the function call or -1 if the dtype
   *     argument is not supported.
   */
  protected int getDTypeArgumentValueNumber() {
    return this.getArgumentValueNumber(this.getDTypeParameterPosition());
  }

  protected abstract int getDTypeParameterPosition();

  protected abstract String getDTypeParameterName();

  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    int valNum =
        this.getArgumentValueNumber(
            builder, this.getDTypeParameterPosition(), this.getDTypeParameterName(), true);
    if (valNum <= 0) return this.getDefaultDTypes(builder);

    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getDTypeParameterPosition(), this.getDTypeParameterName());

    // An empty points-to set cannot distinguish an omitted argument from a supplied one whose
    // value did not resolve (wala/ML#865), and `getDefaultDTypes` overrides are not mere API
    // constants: several read the supplied argument by non-points-to means (`NpArray`'s token
    // reader, the wala/ML#570 field walk), so this routing must stay. The absent-versus-unresolved
    // distinction is made where the API-default CONSTANT is finally emitted, after those readers
    // have run dry; see `dTypeApiDefaultOrUnknown`.
    if (pointsToSet == null || pointsToSet.isEmpty()) return getDefaultDTypes(builder);

    // The dtype points-to set is non-empty, meaning that the dtype was explicitly set.
    Set<DType> fromArgument = this.getDTypesFromDTypeArgument(builder, pointsToSet);

    // An argument none of whose members could be read still routes to `getDefaultDTypes` for the
    // same reason as above: the override may resolve it by other means, and an adopter of
    // `dTypeApiDefaultOrUnknown` degrades to UNKNOWN there rather than patching the default
    // (wala/ML#865). Returning the empty set would say something stronger and wrong (that the
    // value is not a tensor at all), which is the lattice mistake the class Javadoc warns about
    // (wala/ML#860).
    return fromArgument.isEmpty() ? this.getDefaultDTypes(builder) : fromArgument;
  }

  /**
   * Returns the possible dtypes of the tensor returned by this generator. The dtype is inferred
   * from the argument represented by the given value number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valueNumber The value number of the argument from which to infer the dtype.
   * @return A set of possible dtypes of the tensor returned by this generator.
   */
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder, int valueNumber) {
    return getDTypes(builder, this.getNode(), valueNumber);
  }

  /**
   * Returns the possible dtypes of the tensor represented by the given value number in the
   * specified node. Memoized on {@code (node, valueNumber)} per builder by the worklist engine
   * (wala/ML#365); see {@link #getShapes(PropagationCallGraphBuilder, CGNode, int)} for the
   * rationale.
   */
  protected Set<DType> getDTypes(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    Object key = this.boundKey(HashedPair.of(node, valueNumber));
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    boolean bound = this.valueBinding != null && this.valueBinding.binds(node, valueNumber);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback.
    if (engine == null)
      return nullEngineRead(
          builder,
          key,
          bound ? () -> this.boundDTypes(builder) : () -> computeDTypes(builder, node, valueNumber),
          EnumSet.of(UNKNOWN));
    java.util.function.Supplier<Object> transfer =
        bound ? () -> this.boundDTypes(builder) : () -> computeDTypes(builder, node, valueNumber);
    @SuppressWarnings("unchecked")
    Set<DType> diverted =
        (Set<DType>)
            (engine.isEvaluating()
                ? engine.read(key, transfer, false)
                : engine.demand(key, transfer, false));
    return diverted;
  }

  private Set<DType> computeDTypes(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    // See the comprehension-read bypass in computeShapes (wala/ML#1071).
    TensorGenerator comprehensionRead = this.comprehensionReadGenerator(builder, node, valueNumber);
    if (comprehensionRead != null) return memoizedDTypes(builder, comprehensionRead);
    TensorGenerator passedComprehensionRead =
        this.passedComprehensionReadGenerator(builder, node, valueNumber);
    if (passedComprehensionRead != null) return memoizedDTypes(builder, passedComprehensionRead);

    // wala/ML#570: a property read of a NamedTuple/object field (e.g. `inputs.node_embeddings`)
    // often has no usable points-to set at the read site when the object was constructed in a
    // caller and threaded in as a parameter. Resolve its dtype by reading the named field off the
    // object's instance in the heap, where the positional-field write (wala/ML#579) is
    // materialized. Only a concrete result is returned, so this strictly adds precision over the
    // existing paths below.
    SSAInstruction propDef = node.getDU().getDef(valueNumber);
    if (propDef instanceof PythonPropertyRead) {
      Set<DType> viaField =
          this.dtypesFromInstanceField(builder, node, (PythonPropertyRead) propDef);
      // A partial field read falls through like a ⊤ one, so a complete route below is not
      // shadowed (wala/ML#862).
      if (isResolvedDTypes(viaField)) return viaField;
    }

    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    PointerKey valuePK = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, valueNumber);
    OrdinalSet<InstanceKey> valuePointsToSet =
        excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(valuePK));

    if (valuePointsToSet != null && !valuePointsToSet.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, valuePointsToSet);
      if (!dtypes.isEmpty()) {
        return dtypes;
      }
    }

    // A Python number or bool of unknown value, such as one built by a builtin, converts as a
    // literal of its type does (the shape read's twin).
    DType scalarBuiltin = pythonScalarDType(builder, node, valueNumber);
    if (scalarBuiltin != null) return EnumSet.of(scalarBuiltin);
    // So does a `str` of unknown value, as a string literal does (wala/ML#1242).
    if (isPythonStringOfUnknownValue(builder, node, valueNumber)) return EnumSet.of(STRING);

    // points-to set is empty or yielded no dtypes. Try to find a generator for this variable.
    PointsToSetVariable var = null;
    if (!builder.getPropagationSystem().isImplicit(valuePK)) {
      var = builder.getPropagationSystem().findOrCreatePointsToSet(valuePK);
    }

    Set<PointsToSetVariable> creators =
        var == null ? Set.of() : TensorGeneratorFactory.findCreators(var, builder);
    if (creators.size() > 1) {
      // The dtype twin of the shape read's creator join (wala/ML#1009).
      Set<DType> viaCreators = this.creatorJoinDTypes(builder, creators);
      if (viaCreators != null) return viaCreators;
    } else if (var != null) {
      try {
        TensorGenerator generator =
            this.inheritBinding(TensorGeneratorFactory.getGenerator(var, builder));
        // Unlike the shape path's evaluation-identity guard (wala/ML#739), this guard stays
        // class-based: the dtype axis's legacy ⊥ convention makes a cyclically-converged or
        // mid-cycle evaluation read as "not a tensor" at seeding, so widening the recursion here
        // demotes reachable {UNKNOWN} results to ⊥ (observed on the vendored gpt-2 `get_loss`
        // reduction chain).
        if (generator != null && !generator.getClass().equals(this.getClass())) {
          return memoizedDTypes(builder, generator);
        }
      } catch (IllegalArgumentException e) {
        LOGGER.log(Level.FINE, "Not a recognized generator: " + var, e);
      }
    }

    // No direct generator. Try tracing the definition or parameters.
    SSAInstruction def = node.getDU().getDef(valueNumber);
    if (def == null) {
      // It's a parameter. Trace back to call sites.
      int paramPos = -1;
      for (int i = 0; i < node.getIR().getNumberOfParameters(); i++) {
        if (node.getIR().getParameter(i) == valueNumber) {
          paramPos = node.getMethod().isStatic() ? i : i - 1;
          break;
        }
      }

      if (paramPos >= -1) {
        Set<DType> combinedRet = EnumSet.noneOf(DType.class);
        for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
            getCallerInvokes(builder, node)) {
          CGNode caller = callerInvoke.fst;
          SSAAbstractInvokeInstruction call = callerInvoke.snd;
          int argVn = -1;
          if (paramPos == -1) { // self
            argVn = call.getUse(0);
          } else if (call instanceof PythonInvokeInstruction) {
            if (paramPos + 1 < call.getNumberOfUses()) {
              argVn = call.getUse(paramPos + 1);
            }
          } else if (paramPos < call.getNumberOfUses()) {
            argVn = call.getUse(paramPos);
          }

          if (argVn != -1) {
            combinedRet.addAll(this.getDTypes(builder, caller, argVn));
          }
        }
        if (!combinedRet.isEmpty()) return combinedRet;
      }
    }

    // The value is untraceable (empty points-to set and no recoverable def/parameter chain). Floor
    // to ⊥ (not a tensor), paired with the shape floor above, rather than throwing: this preserves
    // the behavior from when the throw was caught upstream and treated as not-a-tensor, but removes
    // the abort risk for any caller that doesn't catch it. wala/ML#620.
    LOGGER.fine(
        () ->
            "Could not trace dtype for value number "
                + valueNumber
                + " in "
                + describe(node)
                + "; flooring to ⊥ (not a tensor). wala/ML#620.");
    return Collections.emptySet();
  }

  /**
   * Resolves the dtypes of a property read ({@code obj.field}) by reading the named field off
   * {@code obj}'s instance(s) in the heap, rather than from the read result's (often empty)
   * points-to set. This recovers the type of a field whose value was written in a different frame
   * &mdash; e.g. a {@code NamedTuple} constructed in a caller and threaded in as a parameter, whose
   * positional fields are materialized by the synthesized constructor (wala/ML#579). Generalizes
   * the receiver-field read that generators like {@link DenseCall} already use. See <a
   * href="https://github.com/wala/ML/issues/570">wala/ML#570</a>.
   *
   * @param builder The propagation call graph builder.
   * @param node The CG node whose IR contains the property read.
   * @param propRead The property-read instruction.
   * @return The dtypes read from the field, or {@code null} if the field name, field, or any
   *     instance field could not be resolved.
   */
  protected Set<DType> dtypesFromInstanceField(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead propRead) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    String fieldName = null;
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, propRead.getMemberRef())))) {
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() instanceof String) {
        fieldName = (String) ((ConstantKey<?>) ik).getValue();
        break;
      }
    }
    if (fieldName == null) return null;
    IField f =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldName), Root));
    if (f == null) return null;
    Set<DType> ret = null;
    for (InstanceKey objIK :
        excludeClientOnlyKeys(
            pa.getPointsToSet(
                pa.getHeapModel().getPointerKeyForLocal(node, propRead.getObjectRef())))) {
      AllocationSiteInNode asin = getAllocationSiteInNode(objIK);
      if (asin == null) continue;
      OrdinalSet<InstanceKey> fieldPTS =
          excludeClientOnlyKeys(pa.getPointsToSet(builder.getPointerKeyForInstanceField(asin, f)));
      Set<DType> d = this.getDTypesOfValue(builder, fieldPTS);
      if (d != null && !d.isEmpty()) {
        if (ret == null) ret = EnumSet.noneOf(DType.class);
        ret.addAll(d);
      }
    }
    return ret;
  }

  /**
   * Returns the possible dtypes of the tensor returned by this generator. The dtype is inferred
   * from the given points-to set.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The points-to set of the value from which the dtype will be derived.
   * @return A set of possible dtypes of the tensor returned by this generator.
   */
  protected Set<DType> getDTypesOfValue(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {
    return getDTypesOfValue(builder, valuePointsToSet, new HashSet<>());
  }

  /**
   * The recursive worker for {@link #getDTypesOfValue(PropagationCallGraphBuilder, OrdinalSet)},
   * threading the set of already-visited instance keys through the container-element descent. A
   * points-to cycle among container allocations (e.g. a loop-carried phi whose list elements reach
   * the list itself) otherwise recurses without bound (wala/ML#796).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The points-to set of the value from which the dtype will be derived.
   * @param visited The instance keys already descended through in this resolution.
   * @return A set of possible dtypes of the tensor returned by this generator.
   */
  private Set<DType> getDTypesOfValue(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> valuePointsToSet,
      Set<InstanceKey> visited) {
    if (valuePointsToSet == null || valuePointsToSet.isEmpty()) {
      LOGGER.fine(
          () ->
              "Empty points-to set for value in source: "
                  + this.getSource()
                  + ". Returning null (unknown).");
      return null;
    }

    Set<DType> ret = EnumSet.noneOf(DType.class);
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey valueIK : valuePointsToSet) {
      if (valueIK instanceof ElementMirrorKey mirror) {
        // As in the shape read, a mirrored dataset element (wala/ML#1190).
        if (mirror.isLeaf()) ret.addAll(getDTypesOfMirroredLeaf(builder, mirror));
        continue;
      }
      if (valueIK instanceof DescriptorKey descriptor) {
        // As in the shape read, what describes a value has the value's dtype (wala/ML#1280).
        if (descriptor.isLeaf()) {
          Set<DType> described =
              descriptor.getReceiver() != null
                  ? getDTypesOfDescribedElement(builder, descriptor)
                  : getDTypesOfValue(
                      builder,
                      OrdinalSet.toOrdinalSet(
                          List.of(descriptor.getDescribed()), valuePointsToSet.getMapping()),
                      visited);
          if (described != null) ret.addAll(described);
        }
        continue;
      }
      if (valueIK instanceof AllocationSiteInNode && !visited.add(valueIK)) continue;
      if (valueIK instanceof ConstantKey) { // It's a scalar value.
        ConstantKey<?> constantKey = (ConstantKey<?>) valueIK;
        Object value = constantKey.getValue();
        if (value instanceof Float || value instanceof Double) {
          ret.add(FLOAT32);
          LOGGER.fine(
              "Inferred dtype: "
                  + FLOAT32
                  + " for source: "
                  + this.getSource()
                  + " from value: "
                  + value
                  + ".");
        } else if (value instanceof Integer || value instanceof Long) {
          // An int too large for int32 is int64, as the published mapping has it (wala/ML#1459).
          DType converted = PythonScalarDTypes.literalDType(value);
          ret.add(converted);
          LOGGER.fine(
              "Inferred dtype: "
                  + converted
                  + " for source: "
                  + this.getSource()
                  + " from value: "
                  + value
                  + ".");
        } else if (value instanceof String) {
          ret.add(STRING);
          LOGGER.fine(
              "Inferred dtype: "
                  + STRING
                  + " for source: "
                  + this.getSource()
                  + " from value: "
                  + value
                  + ".");
        } else if (value instanceof Boolean) {
          ret.add(BOOL);
          LOGGER.fine(
              "Inferred dtype: "
                  + BOOL
                  + " for source: "
                  + this.getSource()
                  + " from value: "
                  + value
                  + ".");
        } else if (value != null) {
          // Unrecognized value type. Add UNKNOWN to `ret` and let the
          // end-of-function lattice-collapse normalize: if any path produces
          // UNKNOWN, the final result is {UNKNOWN} regardless of what other
          // iterations contributed. Same shape as the prior Boolean-case fix
          // (#447): missing types should fall through to ⊤ in the lattice
          // rather than terminate the analysis.
          ret.add(UNKNOWN);
          LOGGER.fine(
              "Unrecognized constant type for source: "
                  + this.getSource()
                  + " value: "
                  + value
                  + " ("
                  + value.getClass()
                  + "); contributing UNKNOWN dtype.");
        }
      } else if (valueIK instanceof AllocationSiteInNode) {
        AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
        TypeReference reference = asin.concreteType().getReference();

        if (reference.equals(list) || reference.equals(tuple)) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  pointerAnalysis.getPointsToSet(
                      ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                          .getPointerKeyForObjectCatalog(asin)));

          LOGGER.fine(
              "The object catalog points-to set size is: " + objectCatalogPointsToSet.size() + ".");

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
            Integer fieldIndex = getFieldIndex(constantKey);
            // Skip non-integer attribute keys (e.g. method-name fields); they aren't elements.
            // See wala/ML#603.
            if (fieldIndex == null) continue;

            FieldReference subscript =
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

            IField f = builder.getClassHierarchy().resolveField(subscript);
            LOGGER.fine("Found field: " + f);

            PointerKey pointerKeyForInstanceField = builder.getPointerKeyForInstanceField(asin, f);
            LOGGER.fine(
                "Found pointer key for instance field: "
                    + describe(pointerKeyForInstanceField)
                    + ".");

            OrdinalSet<InstanceKey> instanceFieldPointsToSet =
                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKeyForInstanceField));
            LOGGER.fine(
                "Points-to set for instance field: " + describe(instanceFieldPointsToSet) + ".");

            // A static shape element, `t.shape[k]`, is a Python int, which converts to int32; a
            // Python number or bool of unknown value converts as a literal of its type does.
            boolean emptyField =
                instanceFieldPointsToSet == null || instanceFieldPointsToSet.isEmpty();
            DType scalarElement =
                emptyField ? pythonScalarElementDType(builder, asin, fieldIndex) : null;
            Set<DType> fieldDTypes =
                emptyField && isStaticShapeElementWrite(builder, asin, fieldIndex)
                    ? EnumSet.of(DType.INT32)
                    : scalarElement != null
                        ? EnumSet.of(scalarElement)
                        : this.getDTypesOfValue(builder, instanceFieldPointsToSet, visited);
            if (fieldDTypes != null) ret.addAll(fieldDTypes);
          }

          // A list operation's result (`[bos] + ids`) keeps the elements it carries in an
          // order-free field rather than numbered ones (wala/ML#960). A dtype does not depend on
          // position, so they are elements here as the numbered ones are, as `NpArray` reads them;
          // skipping the field left a concatenation with no element, and a tensor converted from
          // it an unknown dtype.
          OrdinalSet<InstanceKey> operationContents =
              getInstanceFieldPointsToSet(
                  builder,
                  asin,
                  PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD);
          if (operationContents != null && !operationContents.isEmpty()) {
            Set<DType> contentsDTypes = this.getDTypesOfValue(builder, operationContents, visited);
            if (contentsDTypes != null) ret.addAll(contentsDTypes);
          }
        } else if (reference.equals(TensorFlowTypes.FEATURE)) {
          // Ignore features.
          LOGGER.fine("Ignoring feature: " + describe(asin));
        } else if (reference.equals(TensorFlowTypes.D_TYPE)
            || NumpyTypes.SCALAR_TYPE_TO_DTYPE.containsKey(reference)) {
          // Ignore DTypes. A NumPy scalar type is such a token as well as a constructor
          // (wala/ML#827); this walk asks what dtype a *tensor* has, and a type object is not one,
          // so it is ignored here exactly as a `tf.DType` is. Reading a token as a dtype is the
          // dtype-argument resolver's job, not this walk's.
          LOGGER.fine("Ignoring DType: " + describe(asin));
        } else {
          // Assume the value is a tensor and attempt to find the generator that created it
          // to ask for its dtype.
          LOGGER.fine(
              "Encountered "
                  + reference.getName()
                  + ". Attempting to retrieve dtype from producer.");
          ret.addAll(this.getDTypesFromTensor(builder, asin));
        }
      } else if (findAllocationSiteInNode(valueIK) != null) {
        // Unwrap ScopeMappingInstanceKey or similar wrapping keys
        // A key with no allocation behind it (a builtin's type token reaching a value read) falls
        // through above and contributes nothing, where a throw floored the whole query
        // (wala/ML#925).
        AllocationSiteInNode asin = findAllocationSiteInNode(valueIK);

        // Instead of forcing a points-to set, try to get the generator for this allocation site
        PointerKey pk =
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getPointerKeyForLocal(asin.getNode(), asin.getSite().getProgramCounter());
        PointsToSetVariable var = null;
        if (!builder.getPropagationSystem().isImplicit(pk)) {
          var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
        }
        try {
          TensorGenerator generator =
              this.inheritBinding(TensorGeneratorFactory.getGenerator(var, builder));
          // Class-based like the other dtype-path guard; see `computeDTypes` on why the
          // evaluation-identity comparison (wala/ML#739) stays shape-only.
          if (generator != null && !generator.getClass().equals(this.getClass())) {
            ret.addAll(memoizedDTypes(builder, generator));
          }
        } catch (IllegalArgumentException e) {
          // Factory couldn't resolve — skip this instance. See wala/ML#363.
          LOGGER.log(Level.FINE, "getDTypesOfValue: factory IAE for " + var, e);
        }
      } else {
        // Not a tensor value (the shape twin explains); contributes nothing rather than throwing
        // past the resolver's catch (wala/ML#925).
        LOGGER.fine(
            () ->
                "getDTypesOfValue: "
                    + valueIK.getClass().getSimpleName()
                    + " is not a tensor value; contributes nothing.");
      }
    }

    // A member that contributed UNKNOWN beside members that resolved leaves a PARTIAL union, the
    // resolved members plus UNKNOWN for the rest, and it is returned as such (wala/ML#862): an
    // UNKNOWN member marks the union as partial, the convention the dtype-argument resolver already
    // uses (wala/ML#860). Collapsing it to {UNKNOWN} erased the members that did resolve, so an
    // operation over a value known at some of its allocations read as unknown at all of them. A
    // consumer deciding on a dtype set's size or single member reads a set with an UNKNOWN member
    // as partial, never as a confident plurality or singleton; see isResolvedDTypes.
    return ret;
  }

  /**
   * Whether a dtype resolution is complete: present, non-empty, and with no {@link DType#UNKNOWN}
   * member. A set with an {@link DType#UNKNOWN} member is ⊤ when that is its only member and
   * partial otherwise, its other members the dtypes that resolved (wala/ML#862); neither is a
   * confident answer, so a reader with another route to the same value takes that route for both.
   *
   * @param dtypes A dtype resolution, possibly {@code null}.
   * @return {@code true} iff every member is a known dtype.
   */
  protected static boolean isResolvedDTypes(Set<DType> dtypes) {
    return dtypes != null && !dtypes.isEmpty() && !dtypes.contains(UNKNOWN);
  }

  /**
   * Whether a dtype resolution names at least one known dtype: complete or partial, but neither ⊤
   * nor ⊥ (wala/ML#862).
   *
   * @param dtypes A dtype resolution, possibly {@code null}.
   * @return {@code true} iff some member is a known dtype.
   */
  protected static boolean hasKnownDType(Set<DType> dtypes) {
    return dtypes != null && dtypes.stream().anyMatch(d -> d != UNKNOWN);
  }

  /**
   * Chooses between two routes to the same value's dtypes: the first when it is complete, else the
   * alternative when that is complete, else the first when it is partial, else the alternative
   * (wala/ML#862). A partial first route still consults the alternative, exactly as a ⊤ one does,
   * so a route that resolves the value outright is never shadowed by one that resolved it only in
   * part; only when no route is complete does the partial one stand in for ⊤.
   *
   * @param first The first route's dtypes, possibly {@code null}.
   * @param alternative The alternative route, evaluated only when the first is not complete.
   * @return The preferred resolution.
   */
  protected static Set<DType> preferResolvedDTypes(
      Set<DType> first, java.util.function.Supplier<Set<DType>> alternative) {
    if (isResolvedDTypes(first)) return first;
    Set<DType> other = alternative.get();
    if (isResolvedDTypes(other) || !hasKnownDType(first)) return other;
    return first;
  }

  protected Set<DType> getDTypesFromTensor(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin) {
    // Dtype counterpart of the producer-cycle handling in `getShapeResultFromTensor`
    // (wala/ML#718): the engine's bottom for an unconverged dtype read is the empty set rather
    // than UNKNOWN, chosen when an in-band UNKNOWN collapsed the caller's union to {UNKNOWN} and
    // erased the sibling members' resolved dtypes; the union now keeps them beside an UNKNOWN
    // member (wala/ML#862).
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback. Unlike the shape
    // side, the transfer keeps the reader's self-recursion guards: an unguarded dtype delegation
    // feeds the null-⊤ delegated result's UNKNOWN into unions whose normalization absorbs it,
    // composing unknown-dtype twins of otherwise-resolved members (the wala/ML#753 round-6
    // measurement); the shared-query first-sighting hazard stands for the shape side only.
    Object key = this.boundKey(HashedPair.of("dtype-delegation", asin));
    if (engine == null)
      return nullEngineRead(
          builder, key, () -> this.doGetDTypesFromTensor(builder, asin, true), EnumSet.of(UNKNOWN));
    java.util.function.Supplier<Object> transfer =
        () -> this.doGetDTypesFromTensor(builder, asin, true);
    @SuppressWarnings("unchecked")
    Set<DType> diverted =
        (Set<DType>)
            (engine.isEvaluating()
                ? engine.read(key, transfer, false)
                : engine.demand(key, transfer, false));
    return diverted;
  }

  /**
   * Body of {@link #getDTypesFromTensor(PropagationCallGraphBuilder, AllocationSiteInNode)},
   * running as its engine query's transfer.
   *
   * @param builder the propagation call graph builder
   * @param asin the allocation site of the tensor
   * @param applyRecursionGuards whether the reader's self-recursion guards run; {@code true} only
   *     on the null-engine recursive path, since an engine transfer must not depend on the reader
   *     that first sighted its query (wala/ML#753)
   * @return the resolved dtypes; empty when no producer resolves
   */
  private Set<DType> doGetDTypesFromTensor(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode asin,
      boolean applyRecursionGuards) {
    // A tensor `Layer.__call__` converts its input to (wala/ML#1428); the shape twin above
    // explains.
    if (asin instanceof CallInputKey input && input.isLeaf())
      return memoizedDTypes(builder, this.inheritBinding(new KerasCallInput(input)));
    // A tensor at a position of a function's returned list (wala/ML#1436); the shape twin above
    // explains.
    if (asin instanceof FunctionResultKey slot && !slot.isList())
      return memoizedDTypes(builder, this.inheritBinding(new FunctionResultSlot(slot)));

    Set<DType> ret = EnumSet.noneOf(DType.class);
    CGNode readDataNode = asin.getNode();

    // A slice result allocated at its own call (wala/ML#916); the shape twin above explains.
    PointsToSetVariable sliceSource = sliceCallSource(builder, asin);
    if (sliceSource != null) {
      // Self-recursion: the slice's own result; see selfRecursionDTypes.
      if (applyRecursionGuards && this.getSource() != null && this.getSource().equals(sliceSource))
        return selfRecursionDTypes(builder);
      TensorGenerator generator;
      try {
        generator = this.inheritBinding(TensorGeneratorFactory.getGenerator(sliceSource, builder));
      } catch (IllegalArgumentException e) {
        // Not expected (the shape twin explains); a decline to ⊤.
        LOGGER.log(Level.FINE, "Delegating dtype inference: factory IAE for " + sliceSource, e);
        generator = null;
      }
      if (generator == null) return EnumSet.of(UNKNOWN);
      LOGGER.fine("Delegating dtype inference to: " + generator);
      Set<DType> delegated = memoizedDTypes(builder, generator);
      ret.addAll(delegated == null ? EnumSet.of(UNKNOWN) : delegated);
      return ret;
    }

    // Support allocations directly in 'do' methods (preferred for 1-CFA context separation).
    if (readDataNode.getMethod().getName().toString().equals(DO_METHOD_NAME)) {
      int def = findDefinition(readDataNode, asin);
      if (def != -1) {
        // Only the manual registry can resolve an allocation made in a synthetic method. The local
        // defined by a `new` is an implicit points-to set in WALA (SSAPropagationCallGraphBuilder's
        // visitNew records it so whenever contentsAreInvariant holds, and that is true for every
        // SSANewInstruction def under SHORT_CIRCUIT_INVARIANT_SETS; WALA 1.8.0, not overridden by
        // the Python builder), so a read through the definition's points-to variable never had a
        // variable to read. The branch that tried was dead code and is deleted (wala/ML#930); if
        // WALA or the builder changes that rule, this is the place a definition-variable fallback
        // would return to.
        TensorGenerator generator =
            this.inheritBinding(createManualGenerator(readDataNode, asin, builder));

        if (generator != null) {
          // Self-recursion: a loop-carried producer reading its own result; see
          // selfRecursionDTypes.
          if (applyRecursionGuards
              && this.manualNode != null
              && this.manualNode.equals(readDataNode)) {
            return selfRecursionDTypes(builder);
          }
          LOGGER.fine("Delegating dtype inference to: " + generator);
          Set<DType> delegated = memoizedDTypes(builder, generator);
          // A null delegation result is ⊤ (e.g., an argument dtype that resolves through neither
          // the points-to set nor the caller walk); contribute UNKNOWN rather than NPE-ing.
          ret.addAll(delegated == null ? EnumSet.of(UNKNOWN) : delegated);
        }
      }
      return ret;
    }

    // Trace back to the user-level call that invoked this generator.
    // 1. read_data is called by the operation's 'do' method; the call-graph edges identify the
    // calling instructions.
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, readDataNode)) {
      CGNode doNode = callerInvoke.fst;
      SSAAbstractInvokeInstruction call = callerInvoke.snd;

      // Construct a source for the result of this call (which is the tensor object).
      if (call.getNumberOfDefs() > 0) {
        int def = call.getDef();
        PointerKey defKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(doNode, def);
        PointsToSetVariable defSource = null;
        if (!builder.getPropagationSystem().isImplicit(defKey)) {
          defSource = builder.getPropagationSystem().findOrCreatePointsToSet(defKey);
        }

        // Try to create a manual generator for the caller (doNode) first.
        TensorGenerator generator = this.inheritBinding(createManualGenerator(doNode, builder));
        if (generator == null) {
          try {
            generator =
                this.inheritBinding(TensorGeneratorFactory.getGenerator(defSource, builder));
          } catch (IllegalArgumentException e) {
            // Factory couldn't resolve — treat as "no generator". See wala/ML#363.
            LOGGER.log(Level.FINE, "Delegating dtype inference: factory IAE for " + defSource, e);
            generator = null;
          }
        }

        if (generator != null) {
          LOGGER.fine("Delegating dtype inference to: " + generator);
          ret.addAll(memoizedDTypes(builder, generator));
        }
      }
    }
    return ret;
  }

  /**
   * What a dtype producer self-recursion guard in {@link #doGetDTypesFromTensor} contributes for
   * the self-referential member: a producer reading its own allocation, a loop-carried slice or
   * operation.
   *
   * <p>On the null-engine path (wala/ML#753) the read runs once and ships as read, so the member
   * contributes {@link DType#UNKNOWN}, the marked remainder of a partial union (wala/ML#862),
   * paired with the shape twin's ⊤ as the lattice table requires. Contributing nothing there
   * presented the siblings' dtypes as the whole answer, an optimism nothing revises; it was taken
   * only while an {@link DType#UNKNOWN} member collapsed the union to {@link DType#UNKNOWN} and
   * erased the siblings' dtypes (wala/ML#928), and the union now keeps them beside it.
   *
   * <p>Under the {@link WorklistTypeResolver}, whose transfer also runs these guards, the member
   * contributes nothing: the query iterates to a fixpoint, so ⊥ is the iteration's bottom and is
   * revised, while an {@link DType#UNKNOWN} member could never be, the dtype join being a union.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@link DType#UNKNOWN} on the null-engine path, and the empty set under the resolver.
   */
  private static Set<DType> selfRecursionDTypes(PropagationCallGraphBuilder builder) {
    return WorklistTypeResolver.active(builder) == null
        ? EnumSet.of(UNKNOWN)
        : EnumSet.noneOf(DType.class);
  }

  protected PointsToSetVariable getSource() {
    return this.source;
  }

  /**
   * Two generators are equal iff they are of the same concrete class AND share the same identity on
   * both the source and the manual-node axes. For factory-constructed generators the source is
   * populated; for manually-constructed generators the manual node is. Both fields participate in
   * the comparison so that a source-based generator and a manual-node-based generator are not
   * accidentally considered equal when they happen to share one half of the identity but not the
   * other.
   *
   * <p>Used by {@link #getShapes(PropagationCallGraphBuilder, CGNode, int)} and its dtype
   * counterpart to avoid infinite recursion when dispatching back through {@link
   * TensorGeneratorFactory#getGenerator}. A coarser class-only equality would incorrectly conflate
   * two different generators on different value numbers or different call graph nodes — blocking
   * legitimate recursion such as nested {@link ElementWiseOperation} binop chains.
   */
  @Override
  public boolean equals(Object obj) {
    if (this == obj) return true;
    if (obj == null) return false;
    if (this.getClass() != obj.getClass()) return false;
    TensorGenerator other = (TensorGenerator) obj;
    return this.source == other.source && this.manualNode == other.manualNode;
  }

  @Override
  public int hashCode() {
    int result = this.getClass().hashCode();
    result = 31 * result + System.identityHashCode(this.source);
    result = 31 * result + System.identityHashCode(this.manualNode);
    return result;
  }

  /**
   * Resolves the points-to set of the synthetic {@code __list_append_contents__} field on the given
   * list allocation: the union of all values accumulated onto the list through {@code append}
   * (modeled in {@code PythonSSAPropagationCallGraphBuilder.processListAppend}). Element order and
   * multiplicity are not represented; generators reading elements through this helper should treat
   * the result as an unordered value union (wala/ML#570).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param listAsin The list allocation whose appended contents to read.
   * @return The union points-to set of the appended values, or {@code null} if the list has none.
   */
  protected static OrdinalSet<InstanceKey> getAppendedContentsPts(
      PropagationCallGraphBuilder builder, AllocationSiteInNode listAsin) {
    return getContentsPts(
        builder, listAsin, PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD);
  }

  /**
   * Resolves the points-to set of the synthetic {@code __list_operation_contents__} field on the
   * given list or tuple allocation: the union of the elements an operation such as a slice or a
   * concatenation put there without positions (wala/ML#1487). As with {@link
   * #getAppendedContentsPts}, the result is an unordered value union.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param listAsin The list or tuple allocation whose operation contents to read.
   * @return The union points-to set of the contents, or {@code null} if the allocation has none.
   */
  protected static OrdinalSet<InstanceKey> getOperationContentsPts(
      PropagationCallGraphBuilder builder, AllocationSiteInNode listAsin) {
    return getContentsPts(
        builder, listAsin, PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD);
  }

  /**
   * Resolves the points-to set of a synthetic contents field on the given allocation.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param listAsin The allocation whose contents to read.
   * @param field The contents field's name.
   * @return The field's points-to set, or {@code null} if it is empty.
   */
  private static OrdinalSet<InstanceKey> getContentsPts(
      PropagationCallGraphBuilder builder, AllocationSiteInNode listAsin, String field) {
    FieldReference contentsRef =
        FieldReference.findOrCreate(
            PythonTypes.Root, findOrCreateAsciiAtom(field), PythonTypes.Root);
    IField f = builder.getClassHierarchy().resolveField(contentsRef);
    if (f == null) return null;
    PointerKey pk = builder.getPointerKeyForInstanceField(listAsin, f);
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    return pts == null || pts.isEmpty() ? null : pts;
  }

  protected CGNode getNode() {
    if (this.manualNode != null) {
      return this.manualNode;
    }
    PointerKey k = this.getSource().getPointerKey();
    if (k instanceof LocalPointerKey) {
      return ((LocalPointerKey) k).getNode();
    } else if (k instanceof ReturnValueKey) {
      return ((ReturnValueKey) k).getNode();
    }
    throw new IllegalArgumentException("Unsupported PointerKey type: " + k.getClass());
  }

  @Override
  public String toString() {
    return this.getSignature();
  }

  /**
   * Returns the TensorFlow or NumPy function signature represented by this generator.
   *
   * @return The TensorFlow or NumPy function signature represented by this generator, or {@code
   *     <unmapped:...>} if the function has no mapped signature in either {@link TensorFlowTypes}
   *     or {@link NumpyTypes}.
   */
  protected String getSignature() {
    TypeReference function;
    if (this.manualNode != null) {
      function = this.manualNode.getMethod().getDeclaringClass().getReference();
    } else {
      function = getFunction(this.getSource());
    }
    // TensorFlow signatures live in TensorFlowTypes; numpy signatures in NumpyTypes. Consult both.
    String signature =
        TYPE_REFERENCE_TO_SIGNATURE.getOrDefault(
            function, NumpyTypes.TYPE_REFERENCE_TO_SIGNATURE.get(function));
    if (signature == null) {
      return "<unmapped:" + function + ">";
    }
    return signature;
  }

  protected static final int RECEIVER_PARAMETER_POSITION = -2;

  /**
   * The position a Keras layer's {@code __call__} binds its layer instance at, and the position its
   * {@code inputs} follow at. Every layer-call generator in this package reads its two arguments at
   * these positions, which is what lets one pair of seams serve the whole family when a {@code
   * Sequential} fold supplies them directly (wala/ML#832).
   */
  protected static final int LAYER_SELF_ARGUMENT_POSITION = 0;

  /**
   * @see #LAYER_SELF_ARGUMENT_POSITION
   */
  protected static final int LAYER_INPUTS_ARGUMENT_POSITION = 1;

  protected static final String SELF = "self";

  protected int getArgumentValueNumber(int parameterPosition) {
    if (parameterPosition == RECEIVER_PARAMETER_POSITION)
      return this.getNode().getIR().getParameter(0);
    if (parameterPosition < 0) return UNDEFINED_PARAMETER_POSITION; // No such argument.

    int index = this.getNode().getMethod().isStatic() ? parameterPosition : parameterPosition + 1;

    if (index >= this.getNode().getIR().getNumberOfParameters())
      return UNDEFINED_PARAMETER_POSITION;

    return this.getNode().getIR().getParameter(index);
  }

  /**
   * Resolves a scalar integer argument to its static constant value, when one exists. Reads the
   * argument's points-to set (via {@link #getArgumentPointsToSet(PropagationCallGraphBuilder, int,
   * String)}, which handles the invoke-side, binary-op-side, and context-sensitive-caller cases)
   * and returns the integer carried by a {@link ConstantKey} if every key in the set agrees on the
   * same numeric value.
   *
   * <p>Returns {@code null} (signalling "not statically known") when the points-to set is empty,
   * contains a non-{@link ConstantKey} key (a runtime value — e.g. a {@code tf.shape(...)} result),
   * carries a non-numeric constant, or carries two differing numeric values. Used by generators
   * whose output shape depends on a statically-supplied integer (e.g. {@code num_segments} for the
   * unsorted-segment reductions), so the shape is recovered only when the value is genuinely a
   * compile-time constant and left at ⊤ otherwise.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The 0-based positional index of the argument (excluding {@code self}).
   * @param paramName The keyword name of the argument, or {@code null}.
   * @return The argument's static integer value, or {@code null} if it is not a single statically
   *     resolvable integer.
   */
  protected Integer resolveStaticIntArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, paramPos, paramName);
    if (pts == null || pts.isEmpty()) return null;
    Integer resolved = null;
    for (InstanceKey instanceKey : pts) {
      if (!(instanceKey instanceof ConstantKey)) return null;
      Object value = ((ConstantKey<?>) instanceKey).getValue();
      if (!(value instanceof Number)) return null;
      int candidate = ((Number) value).intValue();
      if (resolved != null && resolved != candidate) return null;
      resolved = candidate;
    }
    return resolved;
  }

  /** How a type feed composes the fed members from its operand state (wala/ML#736, wala/ML#682). */
  public enum TypeFeedKind {
    /**
     * Each operand member's dtype is lifted as an unknown-shape member: the operation preserves its
     * input's dtype but TRANSFORMS its shape, so it declares no operand-to-result shape relation.
     */
    DTYPE_ONLY,

    /**
     * Each operand member's shape is taken while the result's own dtype stands: the mirror of
     * {@link #DTYPE_ONLY} for an operation that preserves its input's shape but TRANSFORMS its
     * dtype, so it declares no operand-to-result DTYPE relation. Feeding one anyway would assert
     * the input dtype as the result's, which for a cast is the one thing the call exists to change
     * (wala/ML#481).
     */
    SHAPE_ONLY,

    /**
     * Each operand member's dtype AND RANK are lifted, with every extent degraded: the operation
     * preserves its input's rank but recomputes its extents from values the analysis cannot read
     * (wala/ML#876). Weaker than {@link #PASS_THROUGH}, which keeps the extents too, and stronger
     * than {@link #DTYPE_ONLY}, which discards the rank a rank-preserving operation guarantees.
     *
     * <p>The distinction matters because a generator whose {@code getDefaultShapes} preserves rank
     * must not declare {@link #DTYPE_ONLY}: the two paths would then disagree about the same
     * operation, and the fed answer would be strictly weaker than the computed one on exactly the
     * values the feed exists to serve.
     */
    RANK_PRESERVING,

    /** Each operand member forwards unchanged (the operation preserves its input's type). */
    PASS_THROUGH,

    /**
     * Each operand member's shape passes through the generator's OWN per-input-shape rule, carried
     * on the feed as a {@link ShapeTransform}, while the dtype forwards: the operation transforms
     * its input's shape by a rule the generator can state as a function of that shape alone, its
     * other arguments having been resolved from the points-to substrate when the feed was declared
     * (wala/ML#905). This is the kind for a generator whose {@code getDefaultShapes} is such a rule
     * over the input's substrate shape: declaring the same rule here applies it to the input's
     * DATAFLOW state too, the state a sidecar annotation or a producer the substrate cannot see
     * lives in, so one operation cannot get two answers depending on which path typed its input.
     * The fixed kinds above cannot carry a rule, which is how a {@code tf.slice} that keeps a
     * fully-taken axis in its substrate arm degraded that axis in its fed arm.
     */
    TRANSFORM,

    /** The two operands' member shapes broadcast pairwise (element-wise semantics). */
    BROADCAST,

    /**
     * The two operands' member shapes compose as a matrix product: {@code (..., m, k)} and {@code
     * (..., k, n)} yield {@code (..., m, n)}. Unlike {@link #BROADCAST} this is order-sensitive, so
     * the composition reads the operands in their declared order (wala/ML#877), after swapping the
     * last two axes of each operand the call's flags transpose (wala/ML#1164).
     */
    MATMUL
  }

  /**
   * A generator's per-input-shape rule, carried on a {@link TypeFeedKind#TRANSFORM} feed
   * (wala/ML#905): the output shapes for one input shape, or {@code null} when the rule cannot type
   * that input (the fed member then keeps its dtype with an unknown shape). A rule may yield
   * several outputs when its other arguments resolved to several candidates.
   */
  @FunctionalInterface
  public interface ShapeTransform {
    /**
     * Applies the rule to one input shape.
     *
     * @param input The input's dimensions, never {@code null}.
     * @return The output shapes, or {@code null} when the rule cannot type this input.
     */
    Set<List<Dimension<?>>> apply(List<Dimension<?>> input);
  }

  /**
   * A generator's per-operand-dtype rule, carried on a {@link TypeFeedKind#DTYPE_ONLY} feed
   * (wala/ML#1008): the result's dtype for one operand dtype, for an operation that maps its
   * operand's dtype rather than preserving it, such as a NumPy promotion against an argument whose
   * dtype the generator did read, or an average of integers in {@code float64}.
   */
  @FunctionalInterface
  public interface DTypeTransform {
    /**
     * Applies the rule to one operand dtype.
     *
     * @param input The operand's dtype.
     * @return The result's dtype.
     */
    DType apply(DType input);
  }

  /**
   * A type-feed declaration (wala/ML#736, wala/ML#682): how the result composes from its operands
   * and where the operands live.
   *
   * @param kind The composition kind.
   * @param operands The operand pointer keys, in operand order; {@link TypeFeedKind#BROADCAST}
   *     requires exactly two.
   * @param transform The generator's own shape rule for {@link TypeFeedKind#TRANSFORM}, and {@code
   *     null} for every other kind (wala/ML#905).
   * @param dtypeTransform The generator's own dtype rule for a {@link TypeFeedKind#DTYPE_ONLY} feed
   *     whose operation maps its operand's dtype, and {@code null} for one that preserves it and
   *     for every other kind (wala/ML#1008).
   * @param matmulReadings The possible readings of a {@link TypeFeedKind#MATMUL} call's operand
   *     flags, which the composition reads as the generator does, {@link MatMulReading#PLAIN} alone
   *     for a call setting no flag, and {@code null} for every other kind (wala/ML#1164). A {@link
   *     TypeFeedKind#MATMUL} feed declared without readings composes the plain reading.
   * @param agreement The operands that agree with the result on every axis but one, whose dataflow
   *     states may then fill the seed's unsized axes (wala/ML#1382), or {@code null} where the
   *     generator declares none.
   */
  public record TypeFeed(
      TypeFeedKind kind,
      List<PointerKey> operands,
      ShapeTransform transform,
      DTypeTransform dtypeTransform,
      Set<MatMulReading> matmulReadings,
      Agreement agreement) {

    /**
     * The operands of an operation that agree with its result on every axis but one, as the
     * elements of a concatenation do on every axis but the concatenated one (wala/ML#1382). In any
     * one execution, each of these operands has the result's extent on each other axis, so the
     * result's possible extents there are those all of the operands allow.
     *
     * @param axis The axis on which the operands and the result may differ, negative counting from
     *     the last.
     * @param operands The agreeing operands' pointer keys, each one value of the operation's input.
     * @param dtype Whether the operands also have the result's dtype, as {@code tf.concat}'s must,
     *     where NumPy's concatenation promotes them instead.
     */
    public record Agreement(int axis, List<PointerKey> operands, boolean dtype) {}

    public TypeFeed {
      if ((kind == TypeFeedKind.TRANSFORM) != (transform != null))
        throw new IllegalArgumentException(
            "A shape transform is carried by exactly the TRANSFORM kind: " + kind + ".");
      if (dtypeTransform != null && kind != TypeFeedKind.DTYPE_ONLY)
        throw new IllegalArgumentException(
            "A dtype transform is carried by the DTYPE_ONLY kind only: " + kind + ".");
      if (matmulReadings != null && kind != TypeFeedKind.MATMUL)
        throw new IllegalArgumentException(
            "Operand flag readings are carried by the MATMUL kind only: " + kind + ".");
    }

    /**
     * A feed carrying at most a shape rule and a dtype rule.
     *
     * @param kind The composition kind.
     * @param operands The operand pointer keys, in operand order.
     * @param transform The shape rule for {@link TypeFeedKind#TRANSFORM}, else {@code null}.
     * @param dtypeTransform The dtype rule for {@link TypeFeedKind#DTYPE_ONLY}, else {@code null}.
     */
    public TypeFeed(
        TypeFeedKind kind,
        List<PointerKey> operands,
        ShapeTransform transform,
        DTypeTransform dtypeTransform) {
      this(kind, operands, transform, dtypeTransform, null);
    }

    /**
     * A {@link TypeFeedKind#MATMUL} feed whose composition reads the operand flags as the generator
     * does (wala/ML#1164).
     *
     * @param operands The operand pointer keys, {@code a} then {@code b}.
     * @param matmulReadings The possible readings of the call's operand flags, never empty.
     */
    public TypeFeed(List<PointerKey> operands, Set<MatMulReading> matmulReadings) {
      this(TypeFeedKind.MATMUL, operands, null, null, matmulReadings);
    }

    /**
     * A feed carrying at most a shape rule.
     *
     * @param kind The composition kind.
     * @param operands The operand pointer keys, in operand order.
     * @param transform The shape rule for {@link TypeFeedKind#TRANSFORM}, else {@code null}.
     */
    public TypeFeed(TypeFeedKind kind, List<PointerKey> operands, ShapeTransform transform) {
      this(kind, operands, transform, null);
    }

    /**
     * A {@link TypeFeedKind#DTYPE_ONLY} feed whose fed dtypes map through a rule (wala/ML#1008).
     *
     * @param operands The operand pointer keys, in operand order.
     * @param dtypeTransform The dtype rule.
     */
    public TypeFeed(List<PointerKey> operands, DTypeTransform dtypeTransform) {
      this(TypeFeedKind.DTYPE_ONLY, operands, null, dtypeTransform);
    }

    /**
     * A feed of a fixed kind, carrying no rule.
     *
     * @param kind The composition kind, never {@link TypeFeedKind#TRANSFORM}.
     * @param operands The operand pointer keys, in operand order.
     */
    public TypeFeed(TypeFeedKind kind, List<PointerKey> operands) {
      this(kind, operands, null, null);
    }

    /**
     * A feed declaring no agreeing operands.
     *
     * @param kind The composition kind.
     * @param operands The operand pointer keys, in operand order.
     * @param transform The shape rule for {@link TypeFeedKind#TRANSFORM}, else {@code null}.
     * @param dtypeTransform The dtype rule for {@link TypeFeedKind#DTYPE_ONLY}, else {@code null}.
     * @param matmulReadings The operand flag readings for {@link TypeFeedKind#MATMUL}, else {@code
     *     null}.
     */
    public TypeFeed(
        TypeFeedKind kind,
        List<PointerKey> operands,
        ShapeTransform transform,
        DTypeTransform dtypeTransform,
        Set<MatMulReading> matmulReadings) {
      this(kind, operands, transform, dtypeTransform, matmulReadings, null);
    }

    /**
     * This feed, declaring agreeing operands (wala/ML#1382).
     *
     * @param agreement The agreeing operands.
     * @return The feed.
     */
    public TypeFeed withAgreement(Agreement agreement) {
      return new TypeFeed(
          this.kind,
          this.operands,
          this.transform,
          this.dtypeTransform,
          this.matmulReadings,
          agreement);
    }
  }

  /**
   * Declares the type feed that can replace this generator's unresolved seed. An unknown-shape seed
   * cannot be improved by later evidence, although the operands' types often exist in {@code
   * TensorTypeAnalysis} dataflow state that PTS-based resolution cannot see (wala/ML#736,
   * wala/ML#682; the wala/ML#661/wala/ML#570 substrate); the engine replaces such a seed with a
   * synthetic dataflow edge from each declared operand, composing the result per the feed's kind,
   * so the unresolved seed member is never born. Overridden by generators whose result type is
   * determined by their operands; the default declares none.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The type feed, or {@code null} when this generator declares none or its operands cannot
   *     be located.
   */
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    return null;
  }

  /**
   * Adds the container-element pointer keys of {@code argument}'s list/tuple allocations to {@code
   * operands}: the append-contents key and the cataloged integer-subscript keys. A container-valued
   * argument's own variable carries no dataflow state — the element state lives in the container's
   * field keys — so a type feed over the argument must include them for element evidence to feed
   * (wala/ML#772, wala/ML#796).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param argument The argument's pointer key.
   * @param operands The operand list to extend.
   */
  protected void addContainerElementOperands(
      PropagationCallGraphBuilder builder, PointerKey argument, List<PointerKey> operands) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    for (InstanceKey ik : excludeClientOnlyKeys(pa.getPointsToSet(argument))) {
      // A member with no allocation site, as the exception a bare `except` catches, is no list or
      // tuple, and a type feed is declared outside the resolver, which would catch a throw
      // (wala/ML#1357).
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin == null) continue;
      TypeReference reference = asin.concreteType().getReference();
      if (!reference.equals(list) && !reference.equals(tuple)) continue;
      FieldReference contents =
          FieldReference.findOrCreate(
              Root,
              findOrCreateAsciiAtom(
                  PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD),
              Root);
      IField contentsField = builder.getClassHierarchy().resolveField(contents);
      if (contentsField != null)
        operands.add(builder.getPointerKeyForInstanceField(asin, contentsField));
      OrdinalSet<InstanceKey> catalogPTS =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      for (InstanceKey catalogIK : catalogPTS) {
        if (!(catalogIK instanceof ConstantKey)) continue;
        Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
        if (fieldIndex == null) continue;
        FieldReference subscript =
            FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
        IField subscriptField = builder.getClassHierarchy().resolveField(subscript);
        if (subscriptField != null)
          operands.add(builder.getPointerKeyForInstanceField(asin, subscriptField));
      }
    }
  }

  protected PythonInvokeInstruction getInvokeInstruction() {
    if (this.source == null) {
      return null;
    }
    if (this.getSource().getPointerKey() instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) this.getSource().getPointerKey();
      if (lpk.getNode().equals(this.getNode())) {
        int vn = lpk.getValueNumber();
        if (vn > 0) {
          SSAInstruction def = this.getNode().getDU().getDef(vn);
          if (def instanceof PythonInvokeInstruction) {
            return (PythonInvokeInstruction) def;
          }
        }
      }
    }
    return null;
  }

  protected SSABinaryOpInstruction getBinaryOpInstruction() {
    if (this.source == null) {
      return null;
    }
    if (this.getSource().getPointerKey() instanceof LocalPointerKey) {
      LocalPointerKey lpk = (LocalPointerKey) this.getSource().getPointerKey();
      if (lpk.getNode().equals(this.getNode())) {
        int vn = lpk.getValueNumber();
        if (vn > 0) {
          SSAInstruction def = this.getNode().getDU().getDef(vn);
          if (def instanceof SSABinaryOpInstruction) {
            return (SSABinaryOpInstruction) def;
          }
        }
      }
    }
    return null;
  }

  /**
   * Returns the points-to set of the argument at the specified position or with the specified name.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument in the function call.
   * @param paramName The name of the argument in the function call.
   * @return The points-to set of the argument at the specified position or with the specified name.
   */
  protected OrdinalSet<InstanceKey> getArgumentPointsToSet(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    // A composing layer generator reads its configuration off the instance the fold supplies, not
    // off a receiver argument: the layer has no call site, so the ordinary resolution would walk
    // the model call's frame and hand back the MODEL where the layer is meant (wala/ML#832).
    if (this.composedArguments != null
        && (paramPos == LAYER_SELF_ARGUMENT_POSITION || paramPos == RECEIVER_PARAMETER_POSITION))
      return this.composedArguments.receiver();

    // The value a binding rebinds reads as the bound component (wala/ML#1071): an operation in a
    // comprehension's derivation, `tf.identity(v)`, that reads its argument's points-to set would
    // otherwise read `v` joined over every key, where a dataset element's dict is a mirrored dict
    // whose values all point somewhere (wala/ML#1190).
    if (this.valueBinding != null && overDatasetElement(builder, this.valueBinding)) {
      int valueNumber = this.argumentValueNumberIfAny(builder, paramPos, paramName);
      boolean bound = valueNumber > 0 && this.valueBinding.binds(this.getNode(), valueNumber);
      // A generator anchored on a summary's node, which the derivation reaches by delegating to the
      // summary's allocation, has no value in the bound node: the bound value is then the argument
      // a call in that node passes the summary.
      if (!bound) bound = this.passesBoundValue(builder, paramPos);
      if (bound) {
        OrdinalSet<InstanceKey> component = boundComponentPointsToSet(builder, this.valueBinding);
        if (component != null && !component.isEmpty()) {
          // Read the bound value's own queries, which answer the component's types, so the
          // derivation's convergence check sees this consumer read it through the binding.
          CGNode node = this.valueBinding.node();
          this.getShapeResult(builder, node, this.valueBinding.valueNumber(), false);
          this.getDTypes(builder, node, this.valueBinding.valueNumber());
          return component;
        }
      }
    }

    return getArgumentPointsToSet(builder, this.getNode(), paramPos, paramName);
  }

  /** The {@code list} and {@code tuple} builtins, whose calls copy their argument's elements. */
  private static final Set<TypeReference> COPYING_BUILTINS =
      Set.of(
          TypeReference.findOrCreate(PythonTypes.pythonLoader, "Lwala/builtin/list"),
          TypeReference.findOrCreate(PythonTypes.pythonLoader, "Lwala/builtin/tuple"));

  /**
   * The elements of an argument that copies, by {@code list} or {@code tuple}, the value this
   * generator's binding rebinds (wala/ML#1486): the elements of the bound component, every one its
   * catalog holds. The copy is one allocation for every value the bound one stands for, so its own
   * elements are those of each joined; the component's are the ones the binding selects. Their
   * number is no more known than the copy's, which keeps its elements in its order-free contents.
   *
   * <p>The argument's and the bound value's own queries are read too, so the derivation's
   * convergence check sees this consumer read them through the binding.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The position of the argument.
   * @param paramName The name of the argument.
   * @return The component's elements, or {@code null} when no binding is in force, the argument is
   *     no such copy, or the component holds no element.
   */
  protected OrdinalSet<InstanceKey> boundCopiedElements(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    ValueBinding binding = this.valueBinding;
    CGNode node = this.getNode();
    if (binding == null || node == null) return null;
    int copy = this.copiedArgument(builder, paramPos, paramName);
    node = binding.node();
    if (copy <= 0
        || node.getDU() == null
        || !(node.getDU().getDef(copy) instanceof SSAAbstractInvokeInstruction call)
        || call.getNumberOfUses() != 2
        || !binding.binds(node, call.getUse(1))) return null;
    boolean copies = false;
    for (CGNode target : builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
      if (!COPYING_BUILTINS.contains(target.getMethod().getDeclaringClass().getReference()))
        return null;
      copies = true;
    }
    if (!copies) return null;
    OrdinalSet<InstanceKey> component = boundComponentPointsToSet(builder, binding);
    if (component == null) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    AstPointerKeyFactory keys = (AstPointerKeyFactory) builder.getPointerKeyFactory();
    OrdinalSet<InstanceKey> elements = OrdinalSet.empty();
    for (InstanceKey container : component) {
      AllocationSiteInNode asin = getAllocationSiteInNode(container);
      if (asin == null) return null;
      for (InstanceKey name : pa.getPointsToSet(keys.getPointerKeyForObjectCatalog(asin))) {
        if (!(name instanceof ConstantKey<?> constant)) continue;
        IField field =
            builder
                .getClassHierarchy()
                .resolveField(
                    FieldReference.findOrCreate(
                        Root,
                        Atom.findOrCreateAsciiAtom(String.valueOf(constant.getValue())),
                        Root));
        if (field == null) continue;
        PointerKey pk = builder.getPointerKeyForInstanceField(asin, field);
        if (pk == null) continue;
        OrdinalSet<InstanceKey> held = excludeClientOnlyKeys(pa.getPointsToSet(pk));
        if (held != null) elements = OrdinalSet.unify(elements, held);
      }
    }
    if (elements.isEmpty()) return null;
    this.getShapeResult(builder, node, copy, false);
    this.getDTypes(builder, node, copy);
    this.getShapeResult(builder, node, call.getUse(1), false);
    this.getDTypes(builder, node, call.getUse(1));
    return elements;
  }

  /**
   * The value number, in the bound node, of the argument at a position or with a name. A generator
   * anchored on the bound node reads its own argument. One anchored on a summary's node, which the
   * derivation reaches by delegating to the summary's allocation, has no value in the bound node:
   * the argument is then the one the calls in that node pass the summary, when they all pass the
   * same.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The position of the argument.
   * @param paramName The name of the argument.
   * @return The value number, or {@code -1} when there is none, or several.
   */
  private int copiedArgument(PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    CGNode boundNode = this.valueBinding.node();
    CGNode node = this.getNode();
    if (boundNode.equals(node)) return this.argumentValueNumberIfAny(builder, paramPos, paramName);
    if (paramPos < 0 || boundNode.getIR() == null) return -1;
    int ret = -1;
    CallGraph cg = builder.getCallGraph();
    for (CallSiteReference site : Iterator2Iterable.make(cg.getPossibleSites(boundNode, node)))
      for (SSAAbstractInvokeInstruction call : boundNode.getIR().getCalls(site)) {
        int argument = callerArgumentValueNumber(call, paramPos);
        if (argument <= 0 || (ret > 0 && ret != argument)) return -1;
        ret = argument;
      }
    return ret;
  }

  /**
   * Whether a call in the bound node to this generator's node passes the bound value at a position.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument, {@code self} excluded.
   * @return {@code true} iff such a call passes the bound value there.
   */
  private boolean passesBoundValue(PropagationCallGraphBuilder builder, int paramPos) {
    CGNode boundNode = this.valueBinding.node();
    CGNode node = this.getNode();
    if (node == null || paramPos < 0 || boundNode.equals(node) || boundNode.getIR() == null)
      return false;
    CallGraph cg = builder.getCallGraph();
    for (CallSiteReference site : Iterator2Iterable.make(cg.getPossibleSites(boundNode, node)))
      for (SSAAbstractInvokeInstruction call : boundNode.getIR().getCalls(site)) {
        int argument = callerArgumentValueNumber(call, paramPos);
        if (argument > 0 && this.valueBinding.binds(boundNode, argument)) return true;
      }
    return false;
  }

  /**
   * The value number of the argument at a position or with a name, in this generator's node.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument in the function call.
   * @param paramName The name of the argument in the function call.
   * @return The value number, or {@code -1} when the argument has none, such as a receiver this
   *     generator's call does not pass.
   */
  protected int argumentValueNumberIfAny(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    try {
      return this.getArgumentValueNumber(builder, paramPos, paramName, false);
    } catch (IllegalStateException e) {
      return -1;
    }
  }

  /**
   * Resolves shapes for the argument at the given parameter position by walking the call-graph
   * edges to find each caller's invocation site, then delegating to {@link
   * #getShapes(PropagationCallGraphBuilder, CGNode, int)} with the caller's value number. This is a
   * fallback path used when {@link #getArgumentPointsToSet(PropagationCallGraphBuilder, int,
   * String)} returns an empty set because the argument's points-to set is empty — commonly the case
   * when the argument is the result of a Python binary op on tensors, for which WALA does not
   * allocate a trackable target. The caller-side recursion into {@link #getShapes(
   * PropagationCallGraphBuilder, CGNode, int)} picks up the {@link ElementWiseOperation} (or
   * similar) generator via {@link TensorGeneratorFactory}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The 0-based index of the positional parameter (excluding {@code self} for
   *     instance methods).
   * @param paramName The name of the keyword parameter, or {@code null}.
   * @return The union of shapes resolved from each caller, or {@code null} if no caller could be
   *     resolved.
   */
  protected Set<List<Dimension<?>>> getArgumentShapesViaCallers(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    Set<List<Dimension<?>>> combined = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) continue;
      final int finalArgVn = argVn;
      final CGNode finalCaller = caller;
      try {
        // Exact mode (wala/ML#716): the caller walk feeds generator output computations, so the
        // per-context argument shape must be the complete set of possibilities.
        Set<List<Dimension<?>>> argShapes = this.getShapes(builder, caller, argVn, true);
        LOGGER.fine(
            () -> "getArgumentShapesViaCallers: argVn=" + finalArgVn + " shapes=" + argShapes);
        if (argShapes != null && !argShapes.isEmpty()) {
          if (combined == null) combined = HashSetFactory.make();
          combined.addAll(argShapes);
        }
      } catch (IllegalArgumentException e) {
        LOGGER.log(
            Level.FINE,
            "getArgumentShapesViaCallers: IAE for argVn="
                + finalArgVn
                + " in caller="
                + finalCaller,
            e);
      }
    }
    return combined;
  }

  /**
   * Record-carrying counterpart of {@link #getArgumentShapesViaCallers(PropagationCallGraphBuilder,
   * int, String)} (wala/ML#718): an unresolvable caller marks the union's unknown remainder and the
   * resolvable callers' members still stand.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The 0-based index of the positional parameter (excluding {@code self} for
   *     instance methods).
   * @param paramName The name of the keyword parameter, or {@code null}.
   * @return The resolution result; ⊤ when no caller resolves at all.
   */
  protected ShapeResult getArgumentShapeResultViaCallers(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    boolean callerUnknown = false;
    Set<List<Dimension<?>>> combined = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) continue;
      final int finalArgVn = argVn;
      final CGNode finalCaller = caller;
      try {
        // The caller walk feeds generator output computations, so the per-context argument shape
        // must be the complete set of possibilities (wala/ML#716); a partially resolvable caller
        // keeps its members with the remainder marked (wala/ML#718).
        ShapeResult argShapes = this.getShapeResult(builder, caller, argVn, true);
        if (argShapes.hasUnknown()) callerUnknown = true;
        if (!argShapes.members().isEmpty()) {
          if (combined == null) combined = HashSetFactory.make();
          combined.addAll(argShapes.members());
        }
      } catch (IllegalArgumentException e) {
        LOGGER.log(
            Level.FINE,
            "getArgumentShapeResultViaCallers: IAE for argVn="
                + finalArgVn
                + " in caller="
                + finalCaller,
            e);
      }
    }
    return combined == null ? ShapeResult.unknown() : new ShapeResult(combined, callerUnknown);
  }

  /**
   * Returns whether the given node is a synthetic instance-method trampoline for a method of the
   * given name (e.g. the {@code build} or {@code call} trampoline of a Keras layer).
   *
   * @param node The {@link CGNode} to test.
   * @param methodName The trampolined method's Python-level name.
   * @return {@code true} iff {@code node} is a trampoline whose target method has the given name.
   */
  protected static boolean isTrampolineFor(CGNode node, String methodName) {
    return isTrampolineNode(node)
        && node.getMethod()
            .getDeclaringClass()
            .getReference()
            .getName()
            .toString()
            .endsWith("/" + methodName);
  }

  /**
   * Returns whether the given node is a synthetic method-dispatch trampoline, whatever method it
   * forwards to.
   *
   * @param node The {@link CGNode} to test.
   * @return {@code true} iff {@code node} is a trampoline.
   */
  protected static boolean isTrampolineNode(CGNode node) {
    return node.getMethod().getName().toString().startsWith("trampoline");
  }

  /**
   * Returns every calling invocation of the given node, whatever the reachability of its site: the
   * structural companion of {@link #getCallerInvokes}, for predicates that ask what a value IS
   * rather than what it resolves to (wala/ML#1020). The filtered enumerator decides each site's
   * reachability by folding the caller's guards, and a {@code len} guard's fold asks the structural
   * predicate about its operand, which for a parameter asks for the callers: through the filtered
   * enumerator that is a cycle (measured as a stack overflow on a transformer stack), and it is not
   * the predicate's question.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph to consult.
   * @param node The callee {@link CGNode}.
   * @return The (caller, invoke) pairs whose invocations can dispatch to the given node.
   */
  protected static List<Pair<CGNode, SSAAbstractInvokeInstruction>> getAllCallerInvokes(
      PropagationCallGraphBuilder builder, CGNode node) {
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> ret = new ArrayList<>();
    CallGraph callGraph = builder.getCallGraph();
    for (Iterator<CGNode> it = callGraph.getPredNodes(node); it.hasNext(); ) {
      CGNode caller = it.next();
      if (caller.getIR() == null) continue;
      for (Iterator<CallSiteReference> sites = callGraph.getPossibleSites(caller, node);
          sites.hasNext(); )
        for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next()))
          ret.add(Pair.make(caller, call));
    }
    return ret;
  }

  /**
   * The blocks of a caller its decided guards leave reachable, for {@link #getCallerInvokes}. While
   * an analysis resolves for the builder, the caller's guards are folded with no bindings and every
   * branch decided, so the blocks depend on the caller alone unless a fold read a query the
   * fixpoint may still revise, or declined on re-entering itself. Every callee of the caller asks
   * for the same blocks, and a whole-project analysis spent most of an hour folding the same
   * callers again for every argument read (wala/ML#863). So the blocks are memoized per builder
   * when no fold read a query or re-entered, and no fold was in progress on the thread when they
   * were asked for.
   *
   * @param builder The builder.
   * @param caller The caller.
   * @param targets The blocks whose reachability is asked after the analysis, or {@code null}.
   * @return The reachable blocks.
   */
  private static Set<ISSABasicBlock> callerReachableBlocks(
      PropagationCallGraphBuilder builder, CGNode caller, Set<ISSABasicBlock> targets) {
    Map<CGNode, Set<ISSABasicBlock>> memo =
        targets == null
                && WorklistTypeResolver.active(builder) != null
                && PHI_FOLD_ON_STACK.get().isEmpty()
                && RANK_FOLDS_IN_PROGRESS.get().isEmpty()
                && RANK_FOLDS_REENTERED.get().isEmpty()
            ? callerFolds(builder)
            : null;
    if (memo != null) {
      Set<ISSABasicBlock> memoized = memo.get(caller);
      if (memoized != null) return memoized;
    }
    long reads = WorklistTypeResolver.readsOnThread();
    long reentries = FOLD_REENTRIES.get()[0];
    Set<ISSABasicBlock> ret =
        computeReachableBlocksUnderBindings(builder, caller, Collections.emptyMap(), targets);
    synchronized (CALLER_FOLD_COUNTS) {
      CALLER_FOLD_COUNTS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    if (memo != null
        && WorklistTypeResolver.readsOnThread() == reads
        && FOLD_REENTRIES.get()[0] == reentries) memo.putIfAbsent(caller, ret);
    return ret;
  }

  /**
   * Per builder, the reachable blocks of each caller whose fold read no query ({@link
   * #callerReachableBlocks}). The keys hold the builder's nodes, which keep the weak key reachable,
   * so {@link #clearCaches} removes the entry.
   */
  private static final Map<PropagationCallGraphBuilder, Map<CGNode, Set<ISSABasicBlock>>>
      CALLER_FOLDS = new WeakHashMap<>();

  /**
   * The memoized caller folds of a builder.
   *
   * @param builder The builder.
   * @return Its folds.
   */
  private static Map<CGNode, Set<ISSABasicBlock>> callerFolds(PropagationCallGraphBuilder builder) {
    synchronized (CALLER_FOLDS) {
      return CALLER_FOLDS.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
  }

  /**
   * Whether a caller's fold is memoized for a builder, for tests of what is memoized.
   *
   * @param builder The builder.
   * @param caller The caller.
   * @return {@code true} iff it is.
   */
  static boolean hasCallerFold(PropagationCallGraphBuilder builder, CGNode caller) {
    synchronized (CALLER_FOLDS) {
      Map<CGNode, Set<ISSABasicBlock>> folds = CALLER_FOLDS.get(builder);
      return folds != null && folds.containsKey(caller);
    }
  }

  /**
   * Whether a builder has memoized caller folds, for tests of their release.
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasCallerFolds(PropagationCallGraphBuilder builder) {
    synchronized (CALLER_FOLDS) {
      return CALLER_FOLDS.containsKey(builder);
    }
  }

  /**
   * How many caller folds were computed per builder, for tests that a caller is folded once. The
   * counts hold nothing of the builder, so its entry expires with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> CALLER_FOLD_COUNTS =
      new WeakHashMap<>();

  /**
   * How many caller folds were computed for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long callerFoldCount(PropagationCallGraphBuilder builder) {
    synchronized (CALLER_FOLD_COUNTS) {
      AtomicLong count = CALLER_FOLD_COUNTS.get(builder);
      return count == null ? 0 : count.get();
    }
  }

  /**
   * Returns the calling invocations of the given node: for each call-graph predecessor, the invoke
   * instructions at the sites that can dispatch to it. Derived from call-graph edges rather than a
   * {@code CALL_STRING} lookup, so it works for any {@link com.ibm.wala.ipa.callgraph.Context}
   * shape — the receiver-keyed contexts of <a
   * href="https://github.com/wala/ML/issues/679">wala/ML#679</a> carry no call string.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph to consult.
   * @param node The callee {@link CGNode}.
   * @return The (caller, invoke) pairs whose invocations can dispatch to the given node.
   */
  protected static List<Pair<CGNode, SSAAbstractInvokeInstruction>> getCallerInvokes(
      PropagationCallGraphBuilder builder, CGNode node) {
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> ret = new ArrayList<>();
    CallGraph callGraph = builder.getCallGraph();
    Map<CGNode, Set<ISSABasicBlock>> reachableByCaller = HashMapFactory.make();
    for (Iterator<CGNode> it = callGraph.getPredNodes(node); it.hasNext(); ) {
      CGNode caller = it.next();
      if (caller.getIR() == null) continue;
      // A call site in a block the caller's decided guards prove unreachable never runs, so its
      // arguments must not contribute to the callee's parameter reads (wala/ML#763): the shared
      // helper called only from a folded-dead arm otherwise unions every dead site's values.
      // After the analysis, only the branches that can reach the sites are decided, as the others
      // cannot prune them, and a guard after a site on the site's own result made the read of its
      // argument re-enter itself, which a read after the analysis cannot keep (wala/ML#1186).
      // Under the resolver every branch is still decided, as its reads register the dependency
      // edges cycle detection relies on.
      List<SSAAbstractInvokeInstruction> calls = new ArrayList<>();
      for (Iterator<CallSiteReference> sites = callGraph.getPossibleSites(caller, node);
          sites.hasNext(); ) calls.addAll(Arrays.asList(caller.getIR().getCalls(sites.next())));
      Set<ISSABasicBlock> targets = null;
      if (afterAnalysisShortcuts && WorklistTypeResolver.active(builder) == null) {
        targets = HashSetFactory.make();
        for (SSAAbstractInvokeInstruction call : calls)
          if (call.iIndex() >= 0) {
            ISSABasicBlock block =
                caller.getIR().getControlFlowGraph().getBlockForInstruction(call.iIndex());
            if (block != null) targets.add(block);
          }
      }
      Set<ISSABasicBlock> sitesTargets = targets;
      Set<ISSABasicBlock> reachable =
          reachableByCaller.computeIfAbsent(
              caller, c -> callerReachableBlocks(builder, c, sitesTargets));
      for (SSAAbstractInvokeInstruction call : calls) {
        if (call.iIndex() >= 0) {
          ISSABasicBlock block =
              caller.getIR().getControlFlowGraph().getBlockForInstruction(call.iIndex());
          if (block != null && !reachable.contains(block)) continue;
        }
        ret.add(Pair.make(caller, call));
      }
    }
    return ret;
  }

  /**
   * Recovers an allocator's shape when its shape argument is another tensor's {@code .shape} (e.g.
   * {@code tf.ones(x.shape)}). Such an argument is a {@link PythonPropertyRead} of member {@code
   * "shape"} whose points-to set is empty, so ordinary shape resolution falls through to {@link
   * #getDefaultShapes}; this resolves the shape of the underlying tensor instead of dropping to ⊤.
   * Walks the call-graph callers (the allocation's synthetic node has no argument IR of its own) to
   * find the call site and the shape argument's value number, mirroring {@link
   * #getArgumentShapesViaCallers}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The 0-based positional index of the shape parameter (excluding {@code self}).
   * @param paramName The shape parameter's keyword name, or {@code null}.
   * @return The union of the source tensors' shapes, or {@code null} if no {@code .shape} argument
   *     is found or none resolves.
   */
  protected Set<List<Dimension<?>>> getShapeFromShapeAttributeArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    Set<List<Dimension<?>>> combined = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) continue;
      SSAInstruction def = caller.getDU().getDef(argVn);
      // The argument `t.shape`, or `t.get_shape()`, which returns the same shape (wala/ML#1280).
      int tensorVn = staticShapeReadReceiver(builder, caller, def);
      if (tensorVn <= 0) {
        if (def instanceof SSAAbstractInvokeInstruction call
            && call.getNumberOfUses() > 1
            && callsOnly(builder, caller, call, TensorFlowTypes.INT_SHAPE.getDeclaringClass()))
          // `tf.keras.backend.int_shape(t)` is `t`'s static shape as a tuple, read as `t.shape` is.
          tensorVn = call.getUse(1);
        else continue;
      }
      try {
        Set<List<Dimension<?>>> tensorShapes = this.getShapes(builder, caller, tensorVn);
        if (tensorShapes != null && !tensorShapes.isEmpty()) {
          if (combined == null) combined = HashSetFactory.make();
          combined.addAll(tensorShapes);
        }
      } catch (IllegalArgumentException e) {
        // The source tensor's shape couldn't be resolved; fall through to ⊤.
        LOGGER.log(
            Level.FINE,
            "getShapeFromShapeAttributeArgument: could not resolve .shape source tensorVn="
                + tensorVn
                + " in caller="
                + caller,
            e);
      }
    }
    return combined;
  }

  /**
   * Resolves a shape argument that is a <em>shape vector</em>: a Python value derived from a
   * tensor's shape through the {@code t.shape} / {@code t.shape.as_list()} / {@code
   * t.shape.as_list()[a:b]} idioms (<a
   * href="https://github.com/wala/ML/issues/703">wala/ML#703</a>). Such values have an empty
   * points-to set (the {@code shape} member and {@code as_list} are unmodeled), so ordinary shape
   * resolution can't see them; this recovers the source tensor's shape by def-use walking and
   * applies any slice with constant bounds.
   *
   * <p>Tries the generator's own invoke first (caller-side sources); for synthetic/manual nodes it
   * walks the call-graph callers, mirroring {@link #getShapeFromShapeAttributeArgument}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The 0-based positional index of the shape parameter (excluding {@code self}).
   * @param paramName The shape parameter's keyword name, or {@code null}.
   * @return The union of the recovered (sub-)shapes, or {@code null} if the argument isn't a
   *     resolvable shape vector.
   */
  protected Set<List<Dimension<?>>> getShapesFromShapeVectorArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    return this.getShapeResultFromShapeVectorArgument(builder, paramPos, paramName).toLegacy();
  }

  /**
   * Record-carrying core of {@link #getShapesFromShapeVectorArgument(PropagationCallGraphBuilder,
   * int, String)} (wala/ML#718): a partially resolvable shape vector keeps its members with the
   * remainder marked.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The 0-based positional index of the shape parameter (excluding {@code self}).
   * @param paramName The shape parameter's keyword name, or {@code null}.
   * @return The resolution result.
   */
  protected ShapeResult getShapeResultFromShapeVectorArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      int argVn = -1;
      if (paramName != null) argVn = call.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
        int numPosParams = call.getNumberOfUses() - 1 - numKeywords;
        if (paramPos < numPosParams) argVn = call.getUse(paramPos + 1);
      }
      if (argVn > 0) return this.getShapeResultOfShapeVector(builder, this.getNode(), argVn);
      return ShapeResult.unknown();
    }

    // Synthetic/manual node: walk the call-graph callers to find the argument's value number.
    boolean callerUnknown = false;
    boolean callerInterim = false;
    Set<List<Dimension<?>>> combined = null;
    List<Pair<CGNode, SSAAbstractInvokeInstruction>> callerInvokes =
        getCallerInvokes(builder, this.getNode());
    LOGGER.fine(
        () ->
            "getShapeResultFromShapeVectorArgument: caller walk for "
                + describe(this.getNode())
                + " found "
                + callerInvokes.size()
                + " caller invoke(s).");
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke : callerInvokes) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) continue;
      ShapeResult shapes = this.getShapeResultOfShapeVector(builder, caller, argVn);
      if (shapes.hasUnknown()) callerUnknown = true;
      // A caller's argument reading as the engine's interim ⊥ is still converging; it does not
      // make the union unknown, which the join would keep (wala/ML#1020).
      if (isInterimBottom(builder, shapes)) callerInterim = true;
      if (!shapes.members().isEmpty()) {
        if (combined == null) combined = HashSetFactory.make();
        combined.addAll(shapes.members());
      }
    }
    if (combined == null)
      return callerInterim && !callerUnknown ? ShapeResult.bottom() : ShapeResult.unknown();
    return new ShapeResult(combined, callerUnknown);
  }

  /**
   * Def-use walker behind {@link #getShapesFromShapeVectorArgument}: resolves a value number to the
   * tensor (sub-)shape it denotes. Recognizes, recursively:
   *
   * <ul>
   *   <li>{@code t.shape} — a {@link PythonPropertyRead} of member {@code "shape"}; resolves the
   *       source tensor's shapes via {@link #getShapes(PropagationCallGraphBuilder, CGNode, int)}.
   *   <li>{@code v.as_list()} — an invoke whose function object is a property read of member {@code
   *       "as_list"}; recurses on the receiver.
   *   <li>{@code v[a:b]} — an invoke of the {@code slice} builtin with constant (or {@code None})
   *       bounds and a unit step; recurses on the receiver and takes the corresponding sub-list of
   *       each shape, with Python negative-index semantics.
   *   <li>{@code helper(...)} — an invoke of a user function (the BERT/ALBERT {@code
   *       get_shape_list} pattern); recurses on each resolvable callee's returned values and unions
   *       (wala/ML#706).
   *   <li>a parameter — maps back to the corresponding argument at each caller's invoke and
   *       continues in the caller's frame, unioning the callers (wala/ML#706).
   *   <li>{@code a + b} — the concatenation of two shape vectors, either operand possibly a literal
   *       list of resolvable elements (wala/ML#708).
   * </ul>
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @return The union of the denoted (sub-)shapes, or {@code null} (⊤) when the def-use chain
   *     doesn't match a recognized shape-vector form, a slice bound isn't a compile-time constant
   *     (the sub-list's rank is then unknown), or the source tensor's shape doesn't resolve.
   */
  protected Set<List<Dimension<?>>> getShapesOfShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    return this.getShapeResultOfShapeVector(builder, node, vn).toLegacy();
  }

  /**
   * Record-carrying variant of {@link #getShapesOfShapeVector(PropagationCallGraphBuilder, CGNode,
   * int)} (wala/ML#718): a partially resolvable source tensor keeps its resolvable members walking
   * through the recognized forms while the unknown remainder rides along.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @return The resolution result.
   */
  protected ShapeResult getShapeResultOfShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    return this.walkShapeVector(builder, node, vn, HashSetFactory.make());
  }

  /**
   * Dispatches one step of the shape-vector walk. Under the engine, each step is a {@code (node,
   * vn)}-keyed query, so the walk's reads record dependency edges and its recursive chains converge
   * as engine cycles instead of breaking at the {@code visited} guard with an order-dependent
   * unknown; the wala/ML#758 census measured the guarded walk as the largest engine-invisible
   * transfer population (all 70 zero-edge marked keys of the wala/ML#753 witness). On the
   * null-engine recursive path the {@code visited} guard keeps bounding the recursion as before.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @param visited The nodes already on the walk, consulted only on the null-engine path.
   * @return The resolution result.
   */
  private ShapeResult walkShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<CGNode> visited) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    // See memoizedShapeResult on the null-engine (outside-an-analysis) fallback.
    if (engine == null) return this.getShapeResultOfShapeVector(builder, node, vn, visited);
    Object key = this.boundKey(HashedPair.of("shape-vector", Pair.make(node, vn)));
    java.util.function.Supplier<Object> transfer =
        () -> this.getShapeResultOfShapeVector(builder, node, vn, HashSetFactory.make());
    return (ShapeResult)
        (engine.isEvaluating()
            ? engine.read(key, transfer, true)
            : engine.demand(key, transfer, true));
  }

  /**
   * Distinct ranks among a resolution's members. Two or more signals a rank-heterogeneous parameter
   * — the only shape an infeasible φ arm retained in the points-to union can produce, and the gate
   * that keeps the caller walk off the hot path for ordinary single-rank reads (wala/ML#900).
   *
   * @param result The resolution whose members are counted.
   * @return The number of distinct ranks among the ranked members.
   */
  protected static int distinctRankCount(ShapeResult result) {
    Set<Integer> ranks = HashSetFactory.make();
    for (List<Dimension<?>> member : result.members()) if (member != null) ranks.add(member.size());
    return ranks.size();
  }

  /**
   * The {@code (node, value)} parameters whose shape is currently being resolved through callers,
   * per thread. {@link #getShapeResult} threads no visited set, so a caller-argument hop can
   * re-enter this resolution for the same parameter through it; a parameter-threaded guard would
   * not see that re-entry, but this stack-scoped set does. The analysis solve is single-threaded,
   * so the thread-local isolates one solve's stack (wala/ML#900).
   */
  private static final ThreadLocal<Set<Pair<CGNode, Integer>>> PARAMETER_CALLER_STACK =
      ThreadLocal.withInitial(HashSetFactory::make);

  /**
   * Returns whether this thread has any generator guard frame open: the phi, rank and parameter
   * frames here and the per-generator frames of {@link CreatorJoin}, {@link SliceBuiltinOperation},
   * {@link ElementWiseOperation}, {@link NpTranspose} and {@link DenseCall}. A transfer may read
   * them, and each read that decides what the transfer does is counted ({@link #guardDecisions}),
   * so the settlement pass keeps the record of a recomputation made inside one only when the count
   * did not move.
   *
   * @return {@code true} iff some guard is in progress on this thread.
   */
  static boolean guardsInProgress() {
    return !PHI_FOLD_ON_STACK.get().isEmpty()
        || !RANK_FOLDS_IN_PROGRESS.get().isEmpty()
        || !RANK_FOLDS_REENTERED.get().isEmpty()
        || !PARAMETER_CALLER_STACK.get().isEmpty()
        || CreatorJoin.guardInProgress()
        || SliceBuiltinOperation.guardInProgress()
        || ElementWiseOperation.guardInProgress()
        || NpTranspose.guardInProgress()
        || DenseCall.guardInProgress();
  }

  /**
   * Runs an action with a generator guard in progress on this thread, for the tests of what the
   * settlement pass does inside one.
   *
   * @param action The action.
   * @return The action's result.
   */
  static <T> T underGuardForTest(java.util.function.Supplier<T> action) {
    Pair<CGNode, Integer> frame = Pair.make(null, 0);
    Set<Pair<CGNode, Integer>> stack = PARAMETER_CALLER_STACK.get();
    stack.add(frame);
    try {
      return action.get();
    } finally {
      stack.remove(frame);
    }
  }

  /**
   * Resolves an attribute read as the union, over the attribute's writes on the read's receiver
   * instances, of the stored values read in their writing frames (wala/ML#1021). The field's
   * points-to set unions every allocation ever stored under the field, including those a dead
   * return arm delivered; the writing frame's value read applies the arm-feasibility gates (a
   * layer-call result descends into its callees' feasible returns, a phi reads its arms). The
   * writers are every property write, in any node, whose object may be one of the read's receiver
   * instances and whose member is this attribute: through {@code self}, through another parameter,
   * through a local alias or at script scope alike, since the field's set does not distinguish them
   * and a writer left out of the union would be a member dropped.
   *
   * <p>Returns {@code null}, leaving the caller on the points-to union, when the walk is incomplete
   * for good: no write found, a write on a possible receiver whose member is not a string constant
   * (it may write this attribute), or a stored value with an unknown remainder or reading as no
   * tensor. Returns ⊥ when a stored value reads as the engine's interim ⊥: the union is not yet
   * determinable and the caller defers, as the other gates do. The structural part, which writes
   * exist, is indexed once per builder.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the read.
   * @param read The attribute read.
   * @param exact Whether the stored values are read exactly.
   * @return The writers' union, ⊥ while a writer converges, or {@code null} when the walk is
   *     incomplete for good.
   */
  private ShapeResult shapeResultOfStoredAttributeViaWriters(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read, boolean exact) {
    SymbolTable st = node.getIR().getSymbolTable();
    String attributeName = st.getStringValue(read.getMemberRef());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> receivers =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef())));
    if (receivers == null || receivers.isEmpty()) return null;
    Set<InstanceKey> receiverKeys = HashSetFactory.make();
    for (InstanceKey ik : receivers) receiverKeys.add(ik);
    List<Pair<CGNode, Integer>> writers = attributeWriters(builder, receiverKeys, attributeName);
    if (writers == null || writers.isEmpty()) return null;
    Set<List<Dimension<?>>> combined = HashSetFactory.make();
    boolean interim = false;
    for (Pair<CGNode, Integer> writer : writers) {
      ShapeResult stored;
      try {
        stored = this.getShapeResult(builder, writer.fst, writer.snd, exact);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (isInterimBottom(builder, stored)) {
        interim = true;
        continue;
      }
      if (stored.isBottom() || stored.hasUnknown() || stored.members().isEmpty()) return null;
      combined.addAll(stored.members());
    }
    return interim ? ShapeResult.bottom() : ShapeResult.of(combined);
  }

  /**
   * The constant index a property read selects, as {@code t[0]} or a destructuring target does.
   *
   * @param node The {@link CGNode} containing the read.
   * @param read The property read.
   * @return The member's integer constant, or {@code null} when the member is no integer constant.
   */
  private static Long constantIndexMember(CGNode node, PythonPropertyRead read) {
    SymbolTable st = node.getIR().getSymbolTable();
    int member = read.getMemberRef();
    if (member <= 0 || !st.isConstant(member)) return null;
    return integralValue(st.getConstantValue(member));
  }

  /**
   * The value of an integer constant, which the front end boxes as an {@link Integer} when the
   * translator mints it, as a destructuring target's index, and as a {@link Long} when the program
   * writes it, as {@code t[0]}.
   *
   * @param value A constant value.
   * @return The value as a {@code long}, or {@code null} when it is no {@link Integer} or {@link
   *     Long}.
   */
  private static Long integralValue(Object value) {
    return value instanceof Integer || value instanceof Long ? ((Number) value).longValue() : null;
  }

  /**
   * Resolves a constant-index read of a tuple as the union, over the tuple literals that may have
   * built the receiver, of the element each literal stores at that index, read in the literal's
   * frame (wala/ML#1153). The element's field points-to set unions every allocation the literal's
   * operand ever held, including those a dead arm delivered; the literal's frame applies the
   * arm-feasibility gates, as {@link #shapeResultOfStoredAttributeViaWriters} does for an
   * attribute. A tuple is immutable, so the literal's own writes are all its elements.
   *
   * <p>Returns {@code null}, leaving the caller on the points-to union, when the walk is incomplete
   * for good: a receiver that is not a tuple allocated by a literal in program code (a summary's
   * tuple, or one an operator builds, holds elements no literal write shows), a literal writing a
   * non-constant member or no element at the index, or an element with an unknown remainder or
   * reading as no tensor. Returns ⊥ when an element reads as the engine's interim ⊥, so the caller
   * defers, as the other gates do.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR contains the read.
   * @param read The constant-index read.
   * @param exact Whether the elements are read exactly.
   * @return The literals' union, ⊥ while an element converges, or {@code null} when the walk is
   *     incomplete for good.
   */
  private ShapeResult shapeResultOfTupleElementViaLiteral(
      PropagationCallGraphBuilder builder, CGNode node, PythonPropertyRead read, boolean exact) {
    Long index = constantIndexMember(node, read);
    if (index == null) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> receivers =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef())));
    if (receivers == null || receivers.isEmpty()) return null;
    Set<List<Dimension<?>>> combined = HashSetFactory.make();
    boolean interim = false;
    for (InstanceKey receiver : receivers) {
      AllocationSiteInNode site = getAllocationSiteInNode(receiver);
      if (site == null || !site.concreteType().getReference().equals(tuple)) return null;
      CGNode literalNode = site.getNode();
      if (literalNode.getMethod().isWalaSynthetic()
          || literalNode.getIR() == null
          || literalNode.getDU() == null) return null;
      // A tuple an operation builds, such as `(a,) + (b,)` (wala/ML#960), is allocated at a site
      // that is no `new` of this IR, and has no display to read.
      SSANewInstruction allocation = newInstructionOrNull(literalNode.getIR(), site.getSite());
      if (allocation == null) return null;
      SymbolTable st = literalNode.getIR().getSymbolTable();
      int stored = -1;
      for (Iterator<SSAInstruction> uses = literalNode.getDU().getUses(allocation.getDef());
          uses.hasNext(); ) {
        if (!(uses.next() instanceof PythonPropertyWrite write)
            || write.getObjectRef() != allocation.getDef()) continue;
        int member = write.getMemberRef();
        // A non-constant member may write the element.
        if (member <= 0 || !st.isConstant(member)) return null;
        if (index.equals(integralValue(st.getConstantValue(member)))) {
          if (stored > 0) return null;
          stored = write.getValue();
        }
      }
      if (stored <= 0) return null;
      ShapeResult element;
      try {
        element = this.getShapeResult(builder, literalNode, stored, exact);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (isInterimBottom(builder, element)) {
        interim = true;
        continue;
      }
      if (element.isBottom() || element.hasUnknown() || element.members().isEmpty()) return null;
      combined.addAll(element.members());
    }
    return interim ? ShapeResult.bottom() : ShapeResult.of(combined);
  }

  /**
   * A property write: the writing node, its object's value number, the stored value's and the
   * member's.
   */
  private record PropertyWriteSite(CGNode node, int object, int value, int member) {}

  /**
   * Every property write in the final call graph, those with a string-constant member by attribute
   * name and those without one apart (wala/ML#1021); one scan per builder.
   */
  private record PropertyWriteIndex(
      Map<String, List<PropertyWriteSite>> byAttribute,
      List<PropertyWriteSite> nonConstantMember) {}

  private static final Map<PropagationCallGraphBuilder, PropertyWriteIndex> PROPERTY_WRITE_INDEX =
      Collections.synchronizedMap(new WeakHashMap<>());

  private static PropertyWriteIndex propertyWriteIndex(PropagationCallGraphBuilder builder) {
    return PROPERTY_WRITE_INDEX.computeIfAbsent(
        builder,
        b -> {
          Map<String, List<PropertyWriteSite>> byAttribute = new HashMap<>();
          List<PropertyWriteSite> nonConstantMember = new ArrayList<>();
          for (CGNode candidate : b.getCallGraph()) {
            IR ir = candidate.getIR();
            if (ir == null) continue;
            SymbolTable st = ir.getSymbolTable();
            for (SSAInstruction inst : ir.getInstructions()) {
              if (!(inst instanceof PythonPropertyWrite write)) continue;
              PropertyWriteSite site =
                  new PropertyWriteSite(
                      candidate, write.getObjectRef(), write.getValue(), write.getMemberRef());
              String member = constantMemberName(st, write.getMemberRef());
              if (member == null) nonConstantMember.add(site);
              else if (write.getValue() > 0)
                byAttribute.computeIfAbsent(member, k -> new ArrayList<>()).add(site);
            }
          }
          return new PropertyWriteIndex(byAttribute, nonConstantMember);
        });
  }

  /**
   * Memo of {@link #attributeWriters} per builder: a {@code null} value records a declined key (a
   * possible receiver is written through a non-constant member).
   */
  private static final Map<
          PropagationCallGraphBuilder,
          Map<Pair<Set<InstanceKey>, String>, List<Pair<CGNode, Integer>>>>
      ATTRIBUTE_WRITERS_CACHE = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The writes of the attribute on the given instances, as {@code (node, value)} pairs: every
   * property write whose object may be one of the instances and whose member is the attribute,
   * whatever the object's value number (wala/ML#1021). Declines with {@code null} when a write on a
   * possible receiver has a member that is not a string constant, since it may write this
   * attribute.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph is scanned.
   * @param receivers The instances the read's object may be.
   * @param attributeName The attribute.
   * @return The writes, possibly empty, or {@code null} when the set is not determinable.
   */
  static List<Pair<CGNode, Integer>> attributeWriters(
      PropagationCallGraphBuilder builder, Set<InstanceKey> receivers, String attributeName) {
    Map<Pair<Set<InstanceKey>, String>, List<Pair<CGNode, Integer>>> cache =
        ATTRIBUTE_WRITERS_CACHE.computeIfAbsent(
            builder, b -> Collections.synchronizedMap(new HashMap<>()));
    Pair<Set<InstanceKey>, String> key = Pair.make(receivers, attributeName);
    if (cache.containsKey(key)) return cache.get(key);
    PropertyWriteIndex index = propertyWriteIndex(builder);
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    List<Pair<CGNode, Integer>> writers = new ArrayList<>();
    for (PropertyWriteSite site : index.nonConstantMember())
      if (mayPointTo(pa, site.node(), site.object(), receivers)) {
        writers = null;
        break;
      }
    if (writers != null)
      for (PropertyWriteSite site :
          index.byAttribute().getOrDefault(attributeName, Collections.emptyList()))
        if (mayPointTo(pa, site.node(), site.object(), receivers))
          writers.add(Pair.make(site.node(), site.value()));
    cache.put(key, writers);
    return writers;
  }

  /** A field write: an instruction putting a value into a named field of an object. */
  private record FieldPutSite(CGNode node, int object, int value, TypeReference declaringClass) {}

  /** The field writes in the final call graph by field name, one scan per builder. */
  private static final Map<PropagationCallGraphBuilder, Map<String, List<FieldPutSite>>>
      FIELD_PUT_INDEX = Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The field writes of the attribute that the given instances' reads of it may see, as {@code
   * (node, value)} pairs: a write into the field of an object that may be one of the instances, and
   * a write into the field of the instances' class or a class it inherits from, as a class body's
   * assignment is, which an instance reads unless it shadows it. Property writes are {@link
   * #attributeWriters}'.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph is scanned.
   * @param receivers The instances the read's object may be.
   * @param attributeName The attribute.
   * @return The writes, possibly empty.
   */
  static List<Pair<CGNode, Integer>> fieldWriters(
      PropagationCallGraphBuilder builder, Set<InstanceKey> receivers, String attributeName) {
    Map<String, List<FieldPutSite>> index =
        FIELD_PUT_INDEX.computeIfAbsent(
            builder,
            b -> {
              Map<String, List<FieldPutSite>> byName = new HashMap<>();
              for (CGNode candidate : b.getCallGraph()) {
                IR ir = candidate.getIR();
                if (ir == null) continue;
                for (SSAInstruction inst : ir.getInstructions())
                  if (inst instanceof SSAPutInstruction put && !put.isStatic())
                    byName
                        .computeIfAbsent(
                            put.getDeclaredField().getName().toString(), k -> new ArrayList<>())
                        .add(
                            new FieldPutSite(
                                candidate,
                                put.getRef(),
                                put.getVal(),
                                put.getDeclaredField().getDeclaringClass()));
              }
              return byName;
            });
    // A Python instance is allocated as an object in its class's constructor, so its class is the
    // constructor's declaring class as well as its own type. The walk stops below `object` and the
    // root, which declare the fields of every module, import and instance alike: matching them
    // would take every write of the name in the program as this one's.
    Set<TypeReference> classes = HashSetFactory.make();
    for (InstanceKey receiver : receivers) {
      addProgramClasses(receiver.concreteType(), classes);
      AllocationSiteInNode site = getAllocationSiteInNode(receiver);
      if (site != null) addProgramClasses(site.getNode().getMethod().getDeclaringClass(), classes);
    }
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    List<Pair<CGNode, Integer>> writers = new ArrayList<>();
    for (FieldPutSite site : index.getOrDefault(attributeName, Collections.emptyList()))
      if (classes.contains(site.declaringClass())
          || mayPointTo(pa, site.node(), site.object(), receivers))
        writers.add(Pair.make(site.node(), site.value()));
    return writers;
  }

  /**
   * Adds a class and the classes it inherits from, stopping at {@code object} and the root.
   *
   * @param start The class.
   * @param classes The classes, which gains these.
   */
  private static void addProgramClasses(IClass start, Set<TypeReference> classes) {
    for (IClass c = start; c != null; c = c.getSuperclass()) {
      TypeName name = c.getReference().getName();
      if (name.equals(PythonTypes.object.getName()) || name.equals(PythonTypes.rootTypeName))
        return;
      classes.add(c.getReference());
    }
  }

  /**
   * Whether a local's points-to set meets the given instances.
   *
   * @param pa The pointer analysis.
   * @param node The local's node.
   * @param vn The local's value number.
   * @param keys The instances.
   * @return {@code true} iff some member of the local's points-to set is one of the instances.
   */
  private static boolean mayPointTo(
      PointerAnalysis<InstanceKey> pa, CGNode node, int vn, Set<InstanceKey> keys) {
    if (vn <= 0) return false;
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
    if (pts == null) return false;
    for (InstanceKey ik : pts) if (keys.contains(ik)) return true;
    return false;
  }

  /**
   * Resolves a tensor parameter's shape as the union over all callers of the shape of the actual
   * argument each passes (wala/ML#900). A parameter's runtime value is some caller's argument, so
   * the union over every caller covers every execution, and each argument's own resolution applies
   * φ feasibility — pruning the arms the raw points-to union retains as allocations. The result
   * therefore narrows the raw resolution soundly.
   *
   * <p>Returns {@code null}, leaving the caller on the raw points-to resolution, unless the caller
   * walk is complete: at least one caller; no predecessor whose IR or def-use is unavailable (an
   * uninspectable caller whose argument cannot be verified); every reachable call's argument
   * mappable to a positional value; and every argument fully resolved with no unknown remainder.
   * Any incompleteness would let the union under-approximate a caller's contribution, so the
   * fallback is always to change nothing. Recursive re-entry for the same parameter also returns
   * {@code null}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and shape
   *     resolution.
   * @param node The callee {@link CGNode} whose parameter is resolved.
   * @param paramVn The parameter value number.
   * @param exact Whether an unresolvable argument marks the unknown remainder.
   * @return The caller-union shape, or {@code null} when the walk is not soundly complete.
   */
  private ShapeResult shapeResultOfTensorParameterViaCallers(
      PropagationCallGraphBuilder builder, CGNode node, int paramVn, boolean exact) {
    int paramPos = parameterPosition(node, paramVn);
    if (paramPos < 0) return null; // Not a parameter.
    Pair<CGNode, Integer> key = Pair.make(node, paramVn);
    Set<Pair<CGNode, Integer>> stack = PARAMETER_CALLER_STACK.get();
    if (!stack.add(key)) {
      noteGuardDecision();
      return null; // Recursive re-entry for this parameter; keep raw.
    }
    try {
      // An uninspectable predecessor makes the enumeration incomplete: silently dropping it would
      // report an under-approximation as complete, the silent-skip class of wala/ML#900. The
      // completeness guards below (this one, the unmappable-argument bail, and the
      // unresolved-argument bail) are currently unexercised by the corpus — the rank-heterogeneity
      // gate at the call site does all the observed filtering — so their correctness rests on the
      // reasoning here rather than on execution: keep them, they are the protection if such a
      // caller
      // ever appears, but do not assume they are battle-tested.
      boolean anyPred = false;
      for (Iterator<CGNode> it = builder.getCallGraph().getPredNodes(node); it.hasNext(); ) {
        CGNode pred = it.next();
        anyPred = true;
        if (pred.getIR() == null || pred.getDU() == null) return null;
      }
      if (!anyPred) return null;
      Set<List<Dimension<?>>> combined = HashSetFactory.make();
      boolean any = false;
      for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
          getCallerInvokes(builder, node)) {
        int argVn = callerArgumentValueNumber(callerInvoke.snd, paramPos);
        if (argVn == AMBIGUOUS_ARGUMENT || argVn <= 0) return null; // Unmappable argument.
        // Reading each argument through getShapeResult is load-bearing for order-invariance: it is
        // an engine-keyed read that registers a dependency edge, so the worklist re-evaluates this
        // resolution once the argument converges and the post-fixpoint sweep makes the result a
        // function of the argument's canonical value (wala/ML#900). A refactor that bypassed
        // getShapeResult for speed would silently drop that protection.
        ShapeResult argResult = this.getShapeResult(builder, callerInvoke.fst, argVn, exact);
        if (argResult.isBottom() || argResult.hasUnknown() || argResult.members().isEmpty())
          return null; // A caller we cannot fully resolve; the union would under-approximate it.
        combined.addAll(argResult.members());
        any = true;
      }
      return any ? ShapeResult.of(combined) : null;
    } finally {
      stack.remove(key);
    }
  }

  /**
   * Core of {@link #getShapeResultOfShapeVector(PropagationCallGraphBuilder, CGNode, int)}
   * threading the set of nodes already on the walk — callees entered through helper returns and
   * callers entered through parameter arguments — guarding recursive chains (wala/ML#706).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to resolve.
   * @param visited The nodes already on the walk.
   * @return The resolution result; see the wrapper.
   */
  private ShapeResult getShapeResultOfShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<CGNode> visited) {
    if (vn <= 0 || node.getDU() == null || node.getIR() == null) return ShapeResult.unknown();
    SSAInstruction def = node.getDU().getDef(vn);
    SymbolTable st = node.getIR().getSymbolTable();

    // The `input_shape` parameter of a Keras `build` method denotes the shape of the layer-call
    // input, but the lazy-build machinery invokes `build` through the method's own trampoline
    // with `self` as the only argument (wala/ML#595), so the parameter never receives a shape in
    // the PA. Resolve it via the callers: the build body's caller is the build trampoline, whose
    // own caller is either the layer-call trampoline (the lazy-build pattern — its second
    // parameter is the layer call's first positional argument, the input tensor) or a real method
    // body issuing an explicit `x.build(shape)` call, whose argument is walked as a shape vector
    // (wala/ML#712).
    if (def == null
        && node.getMethod()
            .getDeclaringClass()
            .getReference()
            .getName()
            .toString()
            .endsWith("/" + KERAS_BUILD_METHOD_NAME)
        && node.getMethod().getNumberOfParameters() >= 3
        && vn == node.getIR().getParameter(2)) {
      LOGGER.fine(
          () ->
              "getShapesOfShapeVector: resolving the build input_shape parameter in "
                  + describe(node));
      boolean callerUnknown = false;
      Set<List<Dimension<?>>> combined = null;
      for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
          getCallerInvokes(builder, node)) {
        CGNode buildTrampoline = callerInvoke.fst;
        if (!isTrampolineFor(buildTrampoline, KERAS_BUILD_METHOD_NAME))
          return ShapeResult.unknown();
        for (Pair<CGNode, SSAAbstractInvokeInstruction> outerInvoke :
            getCallerInvokes(builder, buildTrampoline)) {
          CGNode outerCaller = outerInvoke.fst;
          SSAAbstractInvokeInstruction outerCall = outerInvoke.snd;
          ShapeResult shapes = ShapeResult.unknown();
          if (isTrampolineFor(outerCaller, CALLABLE_METHOD_NAME_FOR_KERAS_MODELS)
              && outerCaller.getIR() != null
              && outerCaller.getMethod().getNumberOfParameters() >= 2) {
            try {
              shapes =
                  this.getShapeResult(
                      builder, outerCaller, outerCaller.getIR().getParameter(1), true);
            } catch (IllegalArgumentException e) {
              LOGGER.log(
                  Level.FINE,
                  "getShapesOfShapeVector: could not resolve the layer-call input via caller="
                      + describe(outerCaller),
                  e);
            }
          } else if (outerCall.getNumberOfUses() >= 2 && visited.add(outerCaller))
            // An explicit `x.build(shape)` call: walk the actual argument.
            shapes = this.walkShapeVector(builder, outerCaller, outerCall.getUse(1), visited);
          // The parameter unions all callers; an unresolved caller marks the unknown remainder
          // and the resolvable callers' members still stand (wala/ML#718).
          if (shapes.hasUnknown() || shapes.isBottom()) callerUnknown = true;
          if (!shapes.members().isEmpty()) {
            if (combined == null) combined = HashSetFactory.make();
            combined.addAll(shapes.members());
          }
        }
      }
      return combined == null ? ShapeResult.unknown() : new ShapeResult(combined, callerUnknown);
    }

    // A shape-vector parameter (e.g. `orig_shape_list` of NLPGNN's `reshape_from_matrix`, fed
    // `get_shape_list(input_tensor)` by its callers): map the parameter back to the corresponding
    // argument at each caller's invoke and continue the walk in the caller's frame (wala/ML#706).
    // The parameter unions all callers; a caller whose argument cannot be mapped (keyword-passed
    // or defaulted) or walked marks the unknown remainder while the resolvable callers' members
    // still stand (wala/ML#718).
    if (def == null && !st.isConstant(vn)) {
      int paramPos = parameterPosition(node, vn);
      if (paramPos >= 0) {
        LOGGER.fine(
            () ->
                "getShapesOfShapeVector: resolving parameter vn "
                    + vn
                    + " of "
                    + describe(node)
                    + " via its callers.");
        boolean callerUnknown = false;
        boolean callerInterim = false;
        Set<List<Dimension<?>>> combined = null;
        for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
            getCallerInvokes(builder, node)) {
          CGNode caller = callerInvoke.fst;
          int argVn = -1;
          if (callerInvoke.snd instanceof PythonInvokeInstruction) {
            PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
            int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
            if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
          }
          if (argVn <= 0 || !visited.add(caller)) {
            callerUnknown = true; // Unmappable argument, or the walk is already in this caller.
            continue;
          }
          try {
            ShapeResult shapes = this.walkShapeVector(builder, caller, argVn, visited);
            // A caller's argument reading as the engine's interim ⊥ is still converging: it marks
            // nothing yet, since the join would keep the mark (wala/ML#1020).
            if (shapes.isBottom() && isInterimBottom(builder, shapes)) callerInterim = true;
            else if (shapes.hasUnknown() || shapes.isBottom()) callerUnknown = true;
            if (!shapes.members().isEmpty()) {
              if (combined == null) combined = HashSetFactory.make();
              combined.addAll(shapes.members());
            }
          } finally {
            visited.remove(caller);
          }
        }
        if (combined == null)
          return callerInterim && !callerUnknown ? ShapeResult.bottom() : ShapeResult.unknown();
        return new ShapeResult(combined, callerUnknown);
      }
    }

    // A tensor's static shape, read by its `shape` attribute or returned by its `get_shape()`
    // method (wala/ML#1280).
    int shapeReceiver = staticShapeReadReceiver(builder, node, def);
    if (def instanceof PythonPropertyRead || shapeReceiver > 0) {
      if (shapeReceiver > 0) {
        try {
          int objVn = shapeReceiver;
          // The walk's folds assert per-member facts (subscripts, slices, products), so the
          // source must be the complete set of possibilities; a partially resolvable source
          // keeps its members with the remainder marked (wala/ML#716, wala/ML#718).
          ShapeResult raw = this.getShapeResult(builder, node, objVn, true);
          // A tensor parameter's raw points-to union retains every arm of a caller's φ, including
          // an arm the governing branch makes infeasible, because the points-to substrate holds
          // the allocation the dataflow's feasibility never removes (wala/ML#900). When the raw
          // resolution is rank-heterogeneous — the only case an infeasible arm can produce —
          // resolve
          // the parameter through the actual argument each caller passes instead, which routes
          // through the caller-frame φ resolution that feasibility can prune. The heterogeneity
          // gate
          // keeps the caller union off the hot path for ordinary single-rank reads; the walk falls
          // back to the raw resolution whenever it is not complete enough to be sound.
          if (node.getDU().getDef(objVn) == null && distinctRankCount(raw) >= 2) {
            ShapeResult viaCallers =
                this.shapeResultOfTensorParameterViaCallers(builder, node, objVn, true);
            if (viaCallers != null) return viaCallers;
          }
          return raw;
        } catch (IllegalArgumentException e) {
          LOGGER.log(
              Level.FINE,
              "getShapesOfShapeVector: could not resolve .shape source in node=" + node,
              e);
          return ShapeResult.unknown();
        }
      }
      return ShapeResult.unknown();
    }

    if (def instanceof PythonInvokeInstruction) {
      PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
      if (invoke.getNumberOfUses() < 1) return ShapeResult.unknown();
      SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));

      // tf.shape(x): a shape vector by construction — element i is the runtime size of x's axis
      // i — so the vector's members are exactly x's shapes, classified per axis on both sides of
      // the wala/ML#721 criterion: a `None` axis contributes its DynamicDim (the dynamic
      // evidence wala/ML#722's over-capture ignored), a statically known axis its constant
      // (TensorFlow itself constant-folds tf.shape over static axes), an unresolved axis its
      // UnresolvedDim.
      if (dispatchesToTfShape(builder, node, invoke) && invoke.getNumberOfUses() >= 2) {
        try {
          return this.getShapeResult(builder, node, invoke.getUse(1), true);
        } catch (IllegalArgumentException e) {
          LOGGER.log(
              Level.FINE,
              "getShapesOfShapeVector: could not resolve the tf.shape input in node=" + node,
              e);
          return ShapeResult.unknown();
        }
      }

      // v.as_list(): peel the call and recurse on the receiver of the property read.
      if (funcDef instanceof PythonPropertyRead) {
        PythonPropertyRead funcRead = (PythonPropertyRead) funcDef;
        int memberVn = funcRead.getMemberRef();
        if (st.isStringConstant(memberVn) && "as_list".equals(st.getStringValue(memberVn)))
          return this.walkShapeVector(builder, node, funcRead.getObjectRef(), visited);
        return ShapeResult.unknown();
      }

      // v[a:b]: a slice-builtin invoke of the form slice(receiver, lower, upper, step).
      if (dispatchesToSliceBuiltin(builder, node, invoke) && invoke.getNumberOfUses() >= 2) {
        ShapeResult base = this.walkShapeVector(builder, node, invoke.getUse(1), visited);
        if (base.members().isEmpty())
          return isInterimBottom(builder, base) ? ShapeResult.bottom() : ShapeResult.unknown();

        // A nested slice object as a bound means a multi-dim subscript; a shape vector is 1-D, so
        // that form isn't a shape-list slice.
        for (int u = 2; u < invoke.getNumberOfUses(); u++)
          if (isSliceObjectDef(node, invoke.getUse(u))) return ShapeResult.unknown();

        // A bound whose points-to set holds several constants (e.g. a φ of 1 and 2) enumerates
        // its candidates, and the result unions the slicings under each: the type lattice carries
        // sets of shapes, so the union is both sound and more precise than the ⊤ the ambiguity
        // previously forced (wala/ML#710). Bounds mixing constants with non-constants keep the ⊤
        // fallback, as does a combination blowup past the cap.
        List<Integer> lowers = sliceBoundCandidates(builder, node, st, invoke, 2);
        List<Integer> uppers = sliceBoundCandidates(builder, node, st, invoke, 3);
        List<Integer> steps = sliceBoundCandidates(builder, node, st, invoke, 4);
        if (lowers == null || uppers == null || steps == null)
          return ShapeResult.unknown(); // Non-constant bound: the sub-list's rank is unknown.
        int combinations = lowers.size() * uppers.size() * steps.size();
        if (combinations > SLICE_CANDIDATE_COMBINATION_CAP) {
          LOGGER.fine(
              () ->
                  "Ambiguous slice bounds exceed the candidate cap ("
                      + combinations
                      + " combinations); reporting an unknown shape.");
          return ShapeResult.unknown();
        }

        // Slice per member and candidate combination with Python's adjusted-indices semantics
        // (wala/ML#709); the base's unknown remainder rides through (wala/ML#718). Only the
        // invalid zero step keeps the ⊤ fallback.
        Set<List<Dimension<?>>> sliced = HashSetFactory.make();
        for (Integer lower : lowers)
          for (Integer upper : uppers)
            for (Integer step : steps) {
              int stride = step == null ? 1 : step;
              if (stride == 0) return ShapeResult.unknown();
              for (List<Dimension<?>> dims : base.members())
                sliced.add(sliceDims(dims, lower, upper, stride));
            }
        return new ShapeResult(sliced, base.hasUnknown());
      }

      // A call to a user helper (the BERT/ALBERT get_shape_list pattern): follow each callee's
      // returned value. The callee's parameters carry the caller's arguments in their points-to
      // sets (the PA is interprocedural), so the .shape base case resolves across the boundary
      // without an explicit parameter-to-argument mapping (wala/ML#706).
      return this.shapeResultOfCalleeReturns(builder, node, invoke, visited);
    }

    // a + b: the concatenation of two shape vectors, e.g. `batch_dims + outer_dims`
    // (wala/ML#708). Either operand may also be a literal list of resolvable elements
    // (`batch_dims + [inner_dim]`). Either operand's unknown remainder rides through the
    // member cross-product (wala/ML#718).
    if (def instanceof SSABinaryOpInstruction
        && ((SSABinaryOpInstruction) def).getOperator() == IBinaryOpInstruction.Operator.ADD) {
      ShapeResult left =
          this.shapeResultOfShapeVectorOrLiteralList(builder, node, def.getUse(0), visited);
      LOGGER.fine(
          () ->
              "Shape-vector concat in "
                  + describe(node)
                  + ": left operand vn "
                  + def.getUse(0)
                  + " resolved "
                  + left.members().size()
                  + " member(s).");
      // An operand reading as the engine's interim ⊥ defers rather than freezing an unknown
      // under the join (wala/ML#1020).
      if (left.members().isEmpty())
        return isInterimBottom(builder, left) ? ShapeResult.bottom() : ShapeResult.unknown();
      ShapeResult right =
          this.shapeResultOfShapeVectorOrLiteralList(builder, node, def.getUse(1), visited);
      LOGGER.fine(
          () ->
              "Shape-vector concat in "
                  + describe(node)
                  + ": right operand vn "
                  + def.getUse(1)
                  + " resolved "
                  + right.members().size()
                  + " member(s).");
      if (right.members().isEmpty())
        return isInterimBottom(builder, right) ? ShapeResult.bottom() : ShapeResult.unknown();
      Set<List<Dimension<?>>> concatenated = HashSetFactory.make();
      for (List<Dimension<?>> l : left.members())
        for (List<Dimension<?>> r : right.members()) {
          List<Dimension<?>> joined = new ArrayList<>(l);
          joined.addAll(r);
          concatenated.add(joined);
        }
      return new ShapeResult(concatenated, left.hasUnknown() || right.hasUnknown());
    }
    return ShapeResult.unknown();
  }

  /**
   * Resolves a concatenation operand: a shape vector per {@link #getShapesOfShapeVector}, or a
   * literal list construction whose integer-indexed elements each resolve to a constant (including
   * the {@code np.prod} fold) or {@code None} (wala/ML#708).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The operand's value number.
   * @param visited The callee nodes already on the walk.
   * @return The operand's (sub-)shapes, or {@code null} (⊤) when it resolves as neither form.
   */
  private Set<List<Dimension<?>>> shapesOfShapeVectorOrLiteralList(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<CGNode> visited) {
    return this.shapeResultOfShapeVectorOrLiteralList(builder, node, vn, visited).toLegacy();
  }

  /**
   * Record-carrying core of {@link #shapesOfShapeVectorOrLiteralList(PropagationCallGraphBuilder,
   * CGNode, int, Set)} (wala/ML#718): a partially resolvable shape-vector operand keeps its members
   * with the remainder marked; the literal-list form resolves fully or not at all.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The operand's value number.
   * @param visited The callee nodes already on the walk.
   * @return The resolution result.
   */
  private ShapeResult shapeResultOfShapeVectorOrLiteralList(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<CGNode> visited) {
    ShapeResult shapes = this.walkShapeVector(builder, node, vn, visited);
    if (!shapes.members().isEmpty()) return shapes;
    // The walk answers ⊥ only for a still-converging operand under the engine (an unrecognized
    // form is ⊤), and an unknown taken from it would freeze under the join (wala/ML#1020).
    if (isInterimBottom(builder, shapes)) return shapes;

    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof SSANewInstruction)) return ShapeResult.unknown();
    TypeReference allocated = ((SSANewInstruction) def).getNewSite().getDeclaredType();
    if (!allocated.equals(list) && !allocated.equals(tuple)) return ShapeResult.unknown();

    SymbolTable st = node.getIR().getSymbolTable();
    TreeMap<Integer, Set<Dimension<?>>> byIndex = new TreeMap<>();
    Map<Integer, Integer> vnByIndex = HashMapFactory.make();
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(vn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      int objRef;
      int writtenVal;
      int memberVn;
      if (use instanceof PythonPropertyWrite) {
        PythonPropertyWrite w = (PythonPropertyWrite) use;
        objRef = w.getObjectRef();
        writtenVal = w.getValue();
        memberVn = w.getMemberRef();
      } else if (use instanceof SSAPutInstruction && !((SSAPutInstruction) use).isStatic()) {
        SSAPutInstruction w = (SSAPutInstruction) use;
        if (w.getRef() != vn) continue; // A write to some other object.
        writtenVal = w.getVal();
        try {
          int fieldIndex = Integer.parseInt(w.getDeclaredField().getName().toString());
          byIndex.put(fieldIndex, elementDims(builder, node, st, writtenVal));
          vnByIndex.put(fieldIndex, writtenVal);
        } catch (NumberFormatException e) {
          // Not an index write.
        }
        continue;
      } else continue;
      if (objRef != vn) continue;
      Integer index = null;
      if (st.isNumberConstant(memberVn))
        index = ((Number) st.getConstantValue(memberVn)).intValue();
      else if (st.isStringConstant(memberVn)) {
        try {
          index = Integer.parseInt(st.getStringValue(memberVn));
        } catch (NumberFormatException e) {
          // Not an index write.
        }
      }
      if (index == null) continue;
      byIndex.put(index, elementDims(builder, node, st, writtenVal));
      vnByIndex.put(index, writtenVal);
    }
    if (byIndex.isEmpty() || byIndex.containsValue(null)) {
      // An element that subscripts a shape vector reading as the engine's interim ⊥ (the width of
      // a still-converging layer output in a layer loop) is unresolved, not unresolvable: an
      // unknown answered here would freeze under the join, so defer (wala/ML#1020).
      for (Map.Entry<Integer, Set<Dimension<?>>> entry : byIndex.entrySet())
        if (entry.getValue() == null
            && this.subscriptsInterimShapeVector(builder, node, st, vnByIndex.get(entry.getKey())))
          return ShapeResult.bottom();
      final TreeMap<Integer, Set<Dimension<?>>> resolved = byIndex;
      LOGGER.fine(
          () ->
              "Literal-list walk for vn "
                  + vn
                  + " in "
                  + describe(node)
                  + " failed; unresolved element indices: "
                  + resolved.entrySet().stream()
                      .filter(e -> e.getValue() == null)
                      .map(Map.Entry::getKey)
                      .collect(Collectors.toList())
                  + " of "
                  + resolved.keySet()
                  + ".");
      return ShapeResult.unknown();
    }
    // The indices must be contiguous from 0 or the element order can't be reconstructed.
    if (byIndex.firstKey() != 0 || byIndex.lastKey() != byIndex.size() - 1)
      return ShapeResult.unknown();

    // Cross-product the per-position options (a multi-member source shape contributes several,
    // wala/ML#717); a blowup degrades to ⊤ rather than an unbounded union.
    List<List<Dimension<?>>> composed = new ArrayList<>();
    composed.add(new ArrayList<>());
    for (Set<Dimension<?>> options : byIndex.values()) {
      List<List<Dimension<?>>> next = new ArrayList<>(composed.size() * options.size());
      for (List<Dimension<?>> prefix : composed)
        for (Dimension<?> option : options) {
          List<Dimension<?>> extended = new ArrayList<>(prefix);
          extended.add(option);
          next.add(extended);
        }
      if (next.size() > 16) return ShapeResult.unknown();
      composed = next;
    }
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    ret.addAll(composed);
    return ShapeResult.of(ret);
  }

  /**
   * Resolves one literal-list element to a dimension: a constant integer becomes a {@link
   * NumericDim}, {@code None} becomes {@link DynamicDim}, and an {@code np.prod} over a resolvable
   * shape vector folds (wala/ML#708).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The element's value number.
   * @return The element's dimension, or {@code null} when it doesn't resolve.
   */
  private Dimension<?> elementDim(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    Dimension<?> prod = this.prodOfShapeVectorDim(builder, node, st, vn);
    if (prod != null) return prod;
    Dimension<?> subscript = this.resolveShapeVectorElementDim(builder, node, st, vn);
    if (subscript != null) return subscript;
    Dimension<?> arithmetic = this.resolveArithmeticOverSubscriptDim(builder, node, st, vn);
    if (arithmetic != null) return arithmetic;
    Dimension<?> attribute = this.resolveStoredAttributeDim(builder, node, vn);
    if (attribute != null) return attribute;
    Integer constant = constantIntValueOrSentinel(builder, node, st, vn);
    if (constant == null) return DynamicDim.INSTANCE; // None: the dynamic-dim marker.
    if (Objects.equals(constant, UNRESOLVED_BOUND)) return null;
    return new NumericDim(constant);
  }

  /**
   * Whether a literal-list element is a constant-indexed subscript of a shape vector whose walk
   * reads as the engine's interim ⊥ (wala/ML#1020); see {@link #isInterimBottom}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The element's value number, or {@code null} when unrecorded.
   * @return {@code true} iff the element has that form and its vector is interim.
   */
  private boolean subscriptsInterimShapeVector(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, Integer vn) {
    if (vn == null || vn <= 0) return false;
    if (!(node.getDU().getDef(vn) instanceof PythonPropertyRead read)) return false;
    if (subscriptIndexOrNull(builder, node, st, read.getMemberRef()) == null) return false;
    return isInterimBottom(
        builder, this.getShapeResultOfShapeVector(builder, node, read.getObjectRef()));
  }

  /**
   * Multi-member counterpart of {@link #elementDim}: when the element's source shape vector is a φ
   * of several shapes (e.g. the rank-conditional {@code tf.expand_dims} guard of NLPGNN's {@code
   * WDEmbedding.call}), returns one dimension option per member instead of bailing on the
   * ambiguity; the literal-list composition cross-products the options (wala/ML#717). Mixed
   * pairings the cross-product introduces are a sound over-approximation.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The element's value number.
   * @return The element's dimension options, or {@code null} when it doesn't resolve.
   */
  private Set<Dimension<?>> elementDims(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    Set<Dimension<?>> subscripts = this.resolveShapeVectorElementDims(builder, node, st, vn);
    if (subscripts != null) return subscripts;
    Set<Dimension<?>> arithmetic = this.resolveArithmeticOverSubscriptDims(builder, node, st, vn);
    if (arithmetic != null) return arithmetic;
    Set<Dimension<?>> products = this.prodOfShapeVectorDims(builder, node, st, vn);
    if (products != null) return products;
    Dimension<?> single = this.elementDim(builder, node, st, vn);
    if (single != null) return Collections.singleton(single);
    // A stored attribute the chase cannot resolve (a projection sized from a configuration value
    // times three) is one axis of a fixed size the analysis cannot compute: an {@link
    // UnresolvedDim} under the wala/ML#721 criterion (see isAttributeSizedElement for why not
    // Dynamic), not evidence against the list's rank. Declining it emptied the whole target and
    // lost the rank (wala/ML#986).
    return isAttributeSizedElement(node, st, vn)
        ? Collections.singleton(UnresolvedDim.INSTANCE)
        : null;
  }

  /**
   * Whether a shape-list element is a read of a stored attribute off the enclosing code body's
   * first parameter (a method's {@code self}, as in {@code self.filter_size}; for a plain function,
   * its first argument, as in {@code cfg.size}), so its value is an integer size the analysis may
   * not be able to compute but whose axis exists (wala/ML#986). Arithmetic over such reads is
   * answered by the resolvers that run before this one.
   *
   * <p>Such an element reads as {@link UnresolvedDim}, not {@link DynamicDim}: it is a fixed
   * runtime integer the analysis could not compute (a configuration value, unfoldable arithmetic),
   * the wala/ML#721 criterion's own examples of Unresolved. A {@code None}-valued attribute, which
   * would be Dynamic, cannot occur here: this resolver serves the shape vectors of {@code
   * tf.reshape} targets and {@code tf.concat} operands, where {@code None} is not a legal element
   * and the call would not run.
   *
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The element's value number.
   * @return {@code true} iff the element has that form.
   */
  private static boolean isAttributeSizedElement(CGNode node, SymbolTable st, int vn) {
    if (vn <= 0 || node.getIR() == null || node.getDU() == null) return false;
    // A subscript's member is an Integer constant, so a string constant names an attribute.
    return node.getDU().getDef(vn) instanceof PythonPropertyRead read
        && st.isStringConstant(read.getMemberRef())
        && node.getMethod().getNumberOfParameters() >= 2
        && read.getObjectRef() == node.getIR().getParameter(1);
  }

  /**
   * Multi-member counterpart of {@link #resolveShapeVectorElementDim}: resolves the subscript per
   * source-shape member, skipping members the index cannot address (those cannot be the runtime
   * shape, since the subscript would fail on them).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate subscript result.
   * @return The denoted dimension options, or {@code null} when the value isn't a constant-indexed
   *     subscript of a resolvable shape vector with fewer than two members addressable.
   */
  private Set<Dimension<?>> resolveShapeVectorElementDims(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0) return null;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof PythonPropertyRead)) return null;
    PythonPropertyRead read = (PythonPropertyRead) def;
    Integer index = subscriptIndexOrNull(builder, node, st, read.getMemberRef());
    if (index == null) return null;

    Set<List<Dimension<?>>> shapes =
        this.getShapesOfShapeVector(builder, node, read.getObjectRef());
    if (shapes == null || shapes.size() < 2) return null; // The singleton path covers size 1.
    Set<Dimension<?>> options = HashSetFactory.make();
    for (List<Dimension<?>> dims : shapes) {
      int k = index < 0 ? dims.size() + index : index;
      if (k < 0 || k >= dims.size()) continue;
      options.add(dims.get(k));
    }
    return options.isEmpty() ? null : options;
  }

  /**
   * Multi-member counterpart of {@link #resolveArithmeticOverSubscriptDim}: folds the binary op
   * over the cross-product of the operands' options, so a subscript over a multi-member source
   * yields one result option per member.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number of the candidate expression result.
   * @return The folded dimension options, or {@code null} when the expression doesn't resolve as a
   *     multi-option fold (the singleton path covers the unambiguous case).
   */
  private Set<Dimension<?>> resolveArithmeticOverSubscriptDims(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0 || node.getDU() == null) return null;
    int peeled = peelIntBuiltin(builder, node, vn);
    boolean truncated = peeled != vn;
    SSAInstruction def = node.getDU().getDef(peeled);
    if (!(def instanceof SSABinaryOpInstruction)) return null;
    SSABinaryOpInstruction binOp = (SSABinaryOpInstruction) def;

    Set<Integer> lefts = this.scalarOperandOptionsOrNull(builder, node, st, binOp.getUse(0));
    Set<Integer> rights = this.scalarOperandOptionsOrNull(builder, node, st, binOp.getUse(1));
    if (lefts == null || rights == null) {
      // Mirror of the singleton path's degradation (wala/ML#717): dimension arithmetic with an
      // unresolvable co-operand is one scalar dimension of unknown fixed value (wala/ML#721).
      if ((lefts == null) != (rights == null)
          && this.derivesFromShapeVector(
              builder, node, st, lefts == null ? binOp.getUse(1) : binOp.getUse(0)))
        return Collections.singleton(UnresolvedDim.INSTANCE);
      return null;
    }
    if (lefts.size() < 2 && rights.size() < 2) return null; // The singleton path covers this.

    Set<Dimension<?>> options = HashSetFactory.make();
    for (int left : lefts)
      for (int right : rights) {
        if (binOp.getOperator() == IBinaryOpInstruction.Operator.DIV
            && !truncated
            && (right == 0 || left % right != 0)) {
          options.add(UnresolvedDim.INSTANCE); // Non-exact bare float division: fixed value.
          continue;
        }
        Integer value = TensorType.applyIntBinOp(binOp.getOperator(), left, right);
        options.add(value == null ? UnresolvedDim.INSTANCE : new NumericDim(value));
      }
    return options.isEmpty() ? null : options;
  }

  /**
   * Multi-member counterpart of {@link #scalarOperandOrNull}: the operand's possible integer
   * values, one per source-shape member for a subscript operand.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The operand's value number.
   * @return The operand's integer options, or {@code null} when it doesn't resolve or a member is
   *     non-numeric (the set could not cover every runtime possibility).
   */
  private Set<Integer> scalarOperandOptionsOrNull(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    Integer single = this.scalarOperandOrNull(builder, node, st, vn);
    if (single != null) return Collections.singleton(single);

    int peeled = peelIntBuiltin(builder, node, vn);
    Set<Dimension<?>> dims = this.resolveShapeVectorElementDims(builder, node, st, peeled);
    if (dims == null) return null;
    Set<Integer> options = HashSetFactory.make();
    for (Dimension<?> dim : dims) {
      if (!(dim instanceof NumericDim)) return null; // A non-numeric member: not enumerable.
      options.add(((NumericDim) dim).value());
    }
    return options.isEmpty() ? null : options;
  }

  /**
   * Resolves a subscript's member reference to a constant index, accepting a numeric constant, an
   * integer-parsable string constant, or a resolvable expression.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for PA lookup.
   * @param node The {@link CGNode} whose IR defines the member reference.
   * @param st The node's symbol table.
   * @param memberVn The member reference's value number.
   * @return The index, or {@code null} when it doesn't resolve.
   */
  private static Integer subscriptIndexOrNull(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int memberVn) {
    if (st.isStringConstant(memberVn)) {
      // A name that is no int is an attribute read, not a subscript.
      return parseIntOrNull(st.getStringValue(memberVn));
    }
    Integer index = constantIntValueOrSentinel(builder, node, st, memberVn);
    return index == null || Objects.equals(index, UNRESOLVED_BOUND) ? null : index;
  }

  /**
   * Returns whether the invoke dispatches to the {@code slice} builtin, either syntactically (its
   * function object is a {@link PythonTypes#SLICE_BUILTIN} allocation) or via the call graph. The
   * latter covers slices inside nested functions, where the builtin's function object is a lexical
   * read rather than a local allocation (wala/ML#708).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction to test.
   * @return {@code true} iff the invoke dispatches to the slice builtin.
   */
  private static boolean dispatchesToSliceBuiltin(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke) {
    SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
    if (funcDef instanceof SSANewInstruction
        && ((SSANewInstruction) funcDef)
            .getNewSite()
            .getDeclaredType()
            .equals(PythonTypes.SLICE_BUILTIN)) return true;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return false;
    for (CGNode target : targets)
      if (!target.getMethod().getDeclaringClass().getReference().equals(PythonTypes.SLICE_BUILTIN))
        return false;
    return true;
  }

  /**
   * Returns whether the invoke dispatches to {@code tf.shape} via the call graph (wala/ML#722).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction to test.
   * @return {@code true} iff every resolved target is {@code tf.shape}'s synthetic method.
   */
  private static boolean dispatchesToTfShape(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return false;
    for (CGNode target : targets)
      if (!target
          .getMethod()
          .getDeclaringClass()
          .getReference()
          .equals(TensorFlowTypes.SHAPE_OF.getDeclaringClass())) return false;
    return true;
  }

  /**
   * Takes the {@code [lower:upper:step]} slice of the given dimension list under Python's
   * adjusted-indices semantics: absent bounds default by the step's sign, negative bounds count
   * from the end, out-of-range bounds clamp, and a negative step reverses (wala/ML#709).
   *
   * @param dims The dimensions to slice.
   * @param lower The lower bound, or {@code null} when absent.
   * @param upper The upper bound, or {@code null} when absent.
   * @param step The non-zero step.
   * @return The sliced dimensions.
   */
  private static List<Dimension<?>> sliceDims(
      List<Dimension<?>> dims, Integer lower, Integer upper, int step) {
    int n = dims.size();
    int start;
    if (lower == null) start = step > 0 ? 0 : n - 1;
    else {
      start = lower < 0 ? lower + n : lower;
      if (start < 0) start = step > 0 ? 0 : -1;
      if (start >= n) start = step > 0 ? n : n - 1;
    }
    int stop;
    if (upper == null) stop = step > 0 ? n : -1;
    else {
      stop = upper < 0 ? upper + n : upper;
      if (stop < 0) stop = step > 0 ? 0 : -1;
      if (stop >= n) stop = step > 0 ? n : n - 1;
    }
    List<Dimension<?>> taken = new ArrayList<>();
    if (step > 0) for (int i = start; i < stop; i += step) taken.add(dims.get(i));
    else for (int i = start; i > stop; i += step) taken.add(dims.get(i));
    return taken;
  }

  /**
   * Follows an invoke into each callee the call graph resolves for it and walks every returned
   * value's def-use chain via {@link #getShapesOfShapeVector}, unioning the results (wala/ML#706).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction to follow.
   * @param visited The callee nodes already on the walk, guarding recursive helpers.
   * @return The resolution result: ⊤ when there are no resolvable targets or a return resolves to
   *     nothing at all; a partially resolvable return keeps its members with the remainder marked
   *     (wala/ML#718).
   */
  private ShapeResult shapeResultOfCalleeReturns(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonInvokeInstruction invoke,
      Set<CGNode> visited) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return ShapeResult.unknown();

    boolean hasUnknown = false;
    Set<List<Dimension<?>>> combined = HashSetFactory.make();
    for (CGNode callee : targets) {
      if (callee.getIR() == null || callee.getDU() == null) return ShapeResult.unknown();
      if (!visited.add(callee)) return ShapeResult.unknown(); // Recursive helper: unmodeled.
      try {
        // Returns in blocks this call site's constant bindings prove unreachable are skipped,
        // like the tensor-value twin's (wala/ML#746).
        Map<Integer, Object> bindings =
            computeCallSiteConstantBindings(builder, node, invoke, callee);
        int declinesBefore = interimGuardDeclines();
        Set<ISSABasicBlock> reachable =
            computeReachableBlocksUnderBindings(builder, callee, bindings);
        // See the tensor-value twin: a still-converging guard defers the union (wala/ML#1020).
        if (interimGuardDeclines() != declinesBefore) return ShapeResult.bottom();
        boolean sawReturn = false;
        for (ISSABasicBlock block : callee.getIR().getControlFlowGraph()) {
          if (!reachable.contains(block)) continue;
          for (SSAInstruction instruction : block) {
            if (!(instruction instanceof SSAReturnInstruction)) continue;
            SSAReturnInstruction ret = (SSAReturnInstruction) instruction;
            // A bare `return` means the helper can produce no value (None) on some path, so the
            // call's result isn't a resolvable shape vector.
            if (ret.getResult() < 0) return ShapeResult.unknown();
            sawReturn = true;
            ShapeResult shapes = this.walkShapeVector(builder, callee, ret.getResult(), visited);
            // Every return must resolve; an unresolvable remainder is marked rather than
            // collapsing the resolvable members (wala/ML#718).
            if (shapes.members().isEmpty())
              return isInterimBottom(builder, shapes)
                  ? ShapeResult.bottom()
                  : ShapeResult.unknown();
            if (shapes.hasUnknown()) hasUnknown = true;
            combined.addAll(shapes.members());
          }
        }
        if (!sawReturn) return ShapeResult.unknown();
      } finally {
        visited.remove(callee);
      }
    }
    return combined.isEmpty() ? ShapeResult.unknown() : new ShapeResult(combined, hasUnknown);
  }

  /**
   * Tensor-value twin of {@link #shapeResultOfCalleeReturns}: follows an invoke into each callee
   * the call graph resolves for it and reads every returned value's shape via {@link
   * #getShapeResult(PropagationCallGraphBuilder, CGNode, int, boolean)}, unioning the results
   * (wala/ML#718). Unlike the shape-vector walk, whose folds assert per-member facts and must
   * resolve every return, a tensor-value read is partial-friendly: an unresolvable return (or a
   * bare {@code return}, whose {@code None} is not a tensor) marks the unknown remainder while the
   * resolvable returns' members stand.
   *
   * <p>Recursion through cyclic call chains is bounded by the worklist engine, which answers a
   * re-entered {@code (node, vn)} read with its current state and converges the cycle.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction whose result is being read.
   * @param exact Whether the read is exact (see {@link #getShapeResult(PropagationCallGraphBuilder,
   *     CGNode, int, boolean)}).
   * @return The union of the callees' return-value shapes; ⊤ when nothing resolves.
   */
  private ShapeResult shapeResultOfCalleeReturnValues(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction invoke,
      boolean exact) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return ShapeResult.unknown();

    boolean hasUnknown = false;
    Set<List<Dimension<?>>> combined = HashSetFactory.make();
    for (CGNode callee : targets) {
      if (callee.getIR() == null || callee.getDU() == null) return ShapeResult.unknown();
      // A return whose block this call site's constant bindings prove unreachable contributes
      // nothing: the site's guard constants decide the arm, so the other arms' returns are
      // runtime-infeasible here (wala/ML#746).
      Map<Integer, Object> bindings =
          computeCallSiteConstantBindings(builder, node, invoke, callee);
      int declinesBefore = interimGuardDeclines();
      Set<ISSABasicBlock> reachable =
          computeReachableBlocksUnderBindings(builder, callee, bindings);
      // A guard still converging leaves its arms' feasibility undecided for this evaluation; the
      // union over the returns is not yet determinable, and answering it would let the join keep
      // a return the guard will prune (wala/ML#1020).
      if (interimGuardDeclines() != declinesBefore) {
        LOGGER.fine(
            () -> "Deferring the returns of " + describe(callee) + " on a still-converging guard.");
        return ShapeResult.bottom();
      }
      boolean sawReturn = false;
      for (ISSABasicBlock block : callee.getIR().getControlFlowGraph()) {
        if (!reachable.contains(block)) {
          LOGGER.fine(
              () ->
                  "Skipping the returns of unreachable block "
                      + block.getNumber()
                      + " of "
                      + describe(callee)
                      + " (wala/ML#746).");
          continue;
        }
        for (SSAInstruction instruction : block) {
          if (!(instruction instanceof SSAReturnInstruction)) continue;
          SSAReturnInstruction ret = (SSAReturnInstruction) instruction;
          sawReturn = true;
          if (ret.getResult() < 0) {
            hasUnknown = true;
            continue;
          }
          ShapeResult shapes;
          try {
            shapes = this.getShapeResult(builder, callee, ret.getResult(), exact);
          } catch (IllegalArgumentException e) {
            LOGGER.log(
                Level.FINE,
                e,
                () ->
                    "shapeResultOfCalleeReturnValues: IAE reading a return of " + describe(callee));
            hasUnknown = true;
            continue;
          }
          // A return reading as the engine's interim ⊥ is still converging, so the union over the
          // returns is not yet determinable: it defers, as the shape-vector twin's does, instead
          // of marking an unknown the join would keep or standing as the other returns alone,
          // which a reader would take for the complete set (wala/ML#1021). A wrapper whose one
          // return is a deferred call result is the common case: a layer-call trampoline.
          if (isInterimBottom(builder, shapes)) {
            LOGGER.fine(
                () ->
                    "Deferring the returns of "
                        + describe(callee)
                        + " on the converging return vn "
                        + ret.getResult()
                        + ".");
            return ShapeResult.bottom();
          }
          if (shapes.hasUnknown() || shapes.isBottom()) hasUnknown = true;
          final ShapeResult read = shapes;
          LOGGER.fine(
              () ->
                  "Return vn "
                      + ret.getResult()
                      + " of "
                      + describe(callee)
                      + " reads "
                      + read
                      + ".");
          combined.addAll(shapes.members());
        }
      }
      if (!sawReturn) hasUnknown = true;
    }
    return combined.isEmpty() ? ShapeResult.unknown() : new ShapeResult(combined, hasUnknown);
  }

  /**
   * Returns whether this generator's shape argument is structurally a shape vector (see {@link
   * #isShapeVectorChain}), regardless of whether the provenance walk can resolve it. Consumers use
   * this to distinguish "the shape is determined by a shape vector we couldn't resolve" (output is
   * ⊤) from "no shape information at all" (an input-derived fallback may apply). Mirrors {@link
   * #getShapesFromShapeVectorArgument}'s direct-invoke and caller-walk arms.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph lookup.
   * @param paramPos The 0-based positional index of the shape parameter (excluding {@code self}).
   * @param paramName The shape parameter's keyword name, or {@code null}.
   * @return {@code true} iff the shape argument's def-use chain matches a shape-vector form.
   */
  protected boolean isShapeVectorArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      int argVn = -1;
      if (paramName != null) argVn = call.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
        int numPosParams = call.getNumberOfUses() - 1 - numKeywords;
        if (paramPos < numPosParams) argVn = call.getUse(paramPos + 1);
      }
      return argVn > 0 && isShapeVectorChain(builder, this.getNode(), argVn);
    }
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn > 0 && isShapeVectorChain(builder, caller, argVn)) return true;
    }
    return false;
  }

  /**
   * Structural companion of {@link #getShapesOfShapeVector}: returns whether the value's def-use
   * chain has the shape of a shape vector ({@code t.shape}, {@code v.as_list()}, or a {@code slice}
   * of one), without resolving any shapes or bounds. Used to decide whether a shape operand should
   * be left to the generator-side provenance walk rather than pinned (wala/ML#703).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves helper calls
   *     (wala/ML#706).
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to test.
   * @return {@code true} iff the def-use chain matches a shape-vector form.
   */
  public static boolean isShapeVectorChain(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    return isShapeVectorChain(builder, node, vn, HashSetFactory.make());
  }

  /**
   * Core of {@link #isShapeVectorChain(PropagationCallGraphBuilder, CGNode, int)} threading the set
   * of nodes already on the walk — callees entered through helper returns and callers entered
   * through parameter arguments — guarding recursive chains (wala/ML#706).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves helper calls.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to test.
   * @param visited The nodes already on the walk.
   * @return {@code true} iff the def-use chain matches a shape-vector form.
   */
  private static boolean isShapeVectorChain(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<CGNode> visited) {
    if (vn <= 0 || node.getDU() == null || node.getIR() == null) return false;
    SSAInstruction def = node.getDU().getDef(vn);
    SymbolTable st = node.getIR().getSymbolTable();

    // A read of a tensor's `shape`, or a call of its `get_shape()` (wala/ML#1280).
    if (staticShapeReadReceiver(builder, node, def) > 0) return true;
    if (def instanceof PythonPropertyRead) return false;

    // A parameter chains iff some caller's corresponding argument chains (wala/ML#706); the
    // resolve-side walk unions the callers and marks the unmappable ones as the unknown
    // remainder. The callers are enumerated unfiltered: a structural question does not depend on
    // a site's reachability, and the filtered enumerator's guard folds ask this predicate back
    // (wala/ML#1020). Because SOME caller suffices, another caller may pass a plain tensor or a
    // list; a `len` fold over such a parameter is sound only because the vector reader declines on
    // that caller's argument (an unknown read declines the fold), which the len-operand pins
    // measure: a reader that resolved a tensor or a list as a vector would break the fold here.
    if (def == null && !st.isConstant(vn)) {
      int paramPos = parameterPosition(node, vn);
      if (paramPos >= 0)
        for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
            getAllCallerInvokes(builder, node)) {
          CGNode caller = callerInvoke.fst;
          if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
          PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
          int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
          if (paramPos >= numPosParams) continue;
          int argVn = pyCall.getUse(paramPos + 1);
          if (argVn <= 0 || !visited.add(caller)) continue;
          try {
            if (isShapeVectorChain(builder, caller, argVn, visited)) return true;
          } finally {
            visited.remove(caller);
          }
        }
      return false;
    }

    if (def instanceof PythonInvokeInstruction) {
      PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
      if (invoke.getNumberOfUses() < 1) return false;
      // tf.shape(x) is a shape vector by construction (the walk's wala/ML#722 arm); its callee is
      // itself a property read, `shape` on the module, so it is decided before the `as_list` arm.
      if (dispatchesToTfShape(builder, node, invoke) && invoke.getNumberOfUses() >= 2) return true;
      SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
      if (funcDef instanceof PythonPropertyRead) {
        int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
        return st.isStringConstant(memberVn)
            && "as_list".equals(st.getStringValue(memberVn))
            && isShapeVectorChain(
                builder, node, ((PythonPropertyRead) funcDef).getObjectRef(), visited);
      }
      if (dispatchesToSliceBuiltin(builder, node, invoke) && invoke.getNumberOfUses() >= 2)
        return isShapeVectorChain(builder, node, invoke.getUse(1), visited);
      // A call to a user helper: the chain is a shape vector iff every callee's every returned
      // value is (wala/ML#706).
      Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
      if (targets == null || targets.isEmpty()) return false;
      for (CGNode callee : targets) {
        if (callee.getIR() == null || callee.getDU() == null) return false;
        if (!visited.add(callee)) return false; // Recursive helper: unmodeled.
        try {
          boolean sawReturn = false;
          for (Iterator<SSAInstruction> it = callee.getIR().iterateAllInstructions();
              it.hasNext(); ) {
            SSAInstruction instruction = it.next();
            if (!(instruction instanceof SSAReturnInstruction)) continue;
            SSAReturnInstruction ret = (SSAReturnInstruction) instruction;
            // A bare `return` means the helper can produce None on some path, so the call isn't
            // a shape-vector chain.
            if (ret.getResult() < 0) return false;
            sawReturn = true;
            if (!isShapeVectorChain(builder, callee, ret.getResult(), visited)) return false;
          }
          if (!sawReturn) return false;
        } finally {
          visited.remove(callee);
        }
      }
      return true;
    }

    // a + b: a concatenation is a shape-vector chain iff each operand is one or is a literal
    // list construction (wala/ML#708).
    if (def instanceof SSABinaryOpInstruction
        && ((SSABinaryOpInstruction) def).getOperator() == IBinaryOpInstruction.Operator.ADD) {
      boolean leftChain = isShapeVectorChain(builder, node, def.getUse(0), visited);
      boolean rightChain = isShapeVectorChain(builder, node, def.getUse(1), visited);
      if (!leftChain && !rightChain) return false;
      for (int u = 0; u < 2; u++) {
        if (u == 0 ? leftChain : rightChain) continue;
        SSAInstruction operandDef = node.getDU().getDef(def.getUse(u));
        if (!(operandDef instanceof SSANewInstruction)) return false;
        TypeReference allocated = ((SSANewInstruction) operandDef).getNewSite().getDeclaredType();
        if (!allocated.equals(list) && !allocated.equals(tuple)) return false;
      }
      return true;
    }
    return false;
  }

  /**
   * Callee declaring-class name fragments of the content-dependent loaders wala/ML#370 enumerates:
   * their result's shape is whatever was on disk or in the input, so no static reasoning recovers
   * it. Matched as substrings of the invoke target's declaring-class name (wala/ML#735).
   */
  private static final String[] CONTENT_DEPENDENT_LOADER_FRAGMENTS = {
    "numpy/load",
    "numpy/loadtxt",
    "numpy/genfromtxt",
    "numpy/fromfile",
    "read_csv",
    "read_parquet",
    "read_json",
    "read_pickle",
    "read_table",
    "io/read_file",
    "io/decode",
    "read_file",
    "parse_tensor",
    "pickle/load",
    "json/load",
    "loads"
  };

  /**
   * The triage clause for an unresolved-allocator-shape diagnostic, phrased by cause (wala/ML#735):
   * a wala/ML#370 annotation suggestion only for a content-dependent shape, a precision-gap note
   * for a statically-recoverable one, and a neutral undetermined clause otherwise.
   *
   * @param cause The classified reason the shape argument did not resolve.
   * @return The human-readable triage clause.
   */
  protected static String shapeAnnotationTriageMessage(ShapeUnresolutionCause cause) {
    switch (cause) {
      case CONTENT_DEPENDENT:
        return "Content-dependent source; candidate for a wala/ML#370 shape annotation.";
      case RECOVERABLE_GAP:
        return "Statically recoverable but currently missed; an analyzer precision gap, not a"
            + " wala/ML#370 annotation candidate.";
      default:
        return "Cause undetermined; not classified as a wala/ML#370 annotation candidate.";
    }
  }

  /**
   * Classifies why this allocator's shape argument did not resolve, to triage the wala/ML#370
   * annotation worklist (wala/ML#735). The "candidate for a wala/ML#370 shape annotation"
   * suggestion is honest only when the shape roots in a genuinely opaque source; a shape whose
   * value is present in the program but currently missed is a precision gap, not an annotation
   * request.
   *
   * <p>The shape argument reaches an allocator's ⊤ floor only with an empty points-to set and after
   * the {@code .shape}-recovery path failed, so the argument is a runtime-computed value (a shape
   * vector, a loader result, an unmodeled call). This peels a shape-vector argument to its root
   * tensor and classifies that root: a root that dispatches to a modeled generator is a {@link
   * ShapeUnresolutionCause#RECOVERABLE_GAP} (an internal op whose shape the analyzer missed), a
   * root produced by a content-dependent loader or an unmodeled user function is {@link
   * ShapeUnresolutionCause#CONTENT_DEPENDENT}, and anything else is {@link
   * ShapeUnresolutionCause#UNDETERMINED}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param shapeParamPos The positional index of the shape parameter.
   * @param shapeParamName The keyword name of the shape parameter, or {@code null}.
   * @return The classified cause; never {@code null}.
   */
  protected ShapeUnresolutionCause classifyUnresolvedShapeArgument(
      PropagationCallGraphBuilder builder, int shapeParamPos, String shapeParamName) {
    // Source-anchored with a direct invoke (a binary-op or caller-site source): the shape argument
    // is in this frame.
    PythonInvokeInstruction call = this.getInvokeInstruction();
    if (call != null && this.getNode().getIR() != null && this.getNode().getDU() != null) {
      int argVn;
      try {
        argVn = this.getArgumentValueNumber(builder, shapeParamPos, shapeParamName, true);
      } catch (IllegalStateException e) {
        argVn = -1;
      }
      if (argVn > 0) return this.classifyShapeArgumentInFrame(builder, this.getNode(), argVn);
      return ShapeUnresolutionCause.UNDETERMINED;
    }

    // Manual / synthetic-do() anchor (the common allocator case, e.g. the `tf.zeros.do()` result):
    // the shape argument is written at each caller's call site, not in the synthetic node's frame,
    // so classify it per caller and keep the strongest finding (wala/ML#735; the manual-anchor
    // argument path mirrors wala/ML#718's caller-aware resolution).
    ShapeUnresolutionCause best = ShapeUnresolutionCause.UNDETERMINED;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)
          || caller.getIR() == null
          || caller.getDU() == null) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (shapeParamName != null) argVn = pyCall.getUse(shapeParamName);
      if (argVn == -1 && shapeParamPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (shapeParamPos < numPosParams) argVn = pyCall.getUse(shapeParamPos + 1);
      }
      if (argVn <= 0) continue;
      best = strongerCause(best, this.classifyShapeArgumentInFrame(builder, caller, argVn));
      if (best == ShapeUnresolutionCause.CONTENT_DEPENDENT) break;
    }
    return best;
  }

  /**
   * Classifies a shape argument resolved to {@code argVn} in {@code node}'s frame (wala/ML#735):
   * peels a shape-vector argument to its root tensor and classifies that root.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The {@link CGNode} whose IR defines {@code argVn}.
   * @param argVn The shape-argument value number.
   * @return The classified cause.
   */
  private ShapeUnresolutionCause classifyShapeArgumentInFrame(
      PropagationCallGraphBuilder builder, CGNode node, int argVn) {
    if (argVn <= 0 || node.getIR() == null || node.getDU() == null)
      return ShapeUnresolutionCause.UNDETERMINED;
    int rootVn = this.peelShapeVectorRoot(builder, node, argVn, HashSetFactory.make());
    return this.classifyRootValue(builder, node, rootVn);
  }

  /**
   * Returns the stronger of two classifications under the dominance order {@link
   * ShapeUnresolutionCause#CONTENT_DEPENDENT} &gt; {@link ShapeUnresolutionCause#RECOVERABLE_GAP}
   * &gt; {@link ShapeUnresolutionCause#UNDETERMINED} (wala/ML#735): a content-dependent finding at
   * any caller makes the source a genuine wala/ML#370 candidate.
   *
   * @param a One cause.
   * @param b The other cause.
   * @return The dominant cause.
   */
  private static ShapeUnresolutionCause strongerCause(
      ShapeUnresolutionCause a, ShapeUnresolutionCause b) {
    if (a == ShapeUnresolutionCause.CONTENT_DEPENDENT
        || b == ShapeUnresolutionCause.CONTENT_DEPENDENT)
      return ShapeUnresolutionCause.CONTENT_DEPENDENT;
    if (a == ShapeUnresolutionCause.RECOVERABLE_GAP || b == ShapeUnresolutionCause.RECOVERABLE_GAP)
      return ShapeUnresolutionCause.RECOVERABLE_GAP;
    return ShapeUnresolutionCause.UNDETERMINED;
  }

  /**
   * Peels a shape-vector argument ({@code t.shape}, {@code t.shape.as_list()}, a slice of one) to
   * the value number of its root tensor {@code t}, so the classification reasons about the tensor
   * whose shape the vector reports rather than the vector itself (wala/ML#735). Returns {@code vn}
   * unchanged when it is not a shape-vector chain.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The shape-argument value number.
   * @param visited The value numbers already peeled, guarding cyclic def-use chains.
   * @return The root tensor's value number, or {@code vn} when it is not a shape vector.
   */
  private int peelShapeVectorRoot(
      PropagationCallGraphBuilder builder, CGNode node, int vn, Set<Integer> visited) {
    if (vn <= 0 || !visited.add(vn) || node.getDU() == null || node.getIR() == null) return vn;
    SSAInstruction def = node.getDU().getDef(vn);
    SymbolTable st = node.getIR().getSymbolTable();
    // A read of a tensor's `shape`, or a call of its `get_shape()` (wala/ML#1280).
    int shapeReceiver = staticShapeReadReceiver(builder, node, def);
    if (shapeReceiver > 0) return this.peelShapeVectorRoot(builder, node, shapeReceiver, visited);
    if (def instanceof PythonPropertyRead) return vn;
    if (def instanceof PythonInvokeInstruction) {
      PythonInvokeInstruction invoke = (PythonInvokeInstruction) def;
      if (invoke.getNumberOfUses() < 1) return vn;
      SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
      if (funcDef instanceof PythonPropertyRead) {
        int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
        if (st.isStringConstant(memberVn) && "as_list".equals(st.getStringValue(memberVn)))
          return this.peelShapeVectorRoot(
              builder, node, ((PythonPropertyRead) funcDef).getObjectRef(), visited);
      }
      if (dispatchesToSliceBuiltin(builder, node, invoke) && invoke.getNumberOfUses() >= 2)
        return this.peelShapeVectorRoot(builder, node, invoke.getUse(1), visited);
      if (dispatchesToTfShape(builder, node, invoke) && invoke.getNumberOfUses() >= 2)
        return this.peelShapeVectorRoot(builder, node, invoke.getUse(1), visited);
    }
    return vn;
  }

  /**
   * Classifies a shape argument's root value as content-dependent, a recoverable gap, or
   * undetermined (wala/ML#735).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The {@link CGNode} whose IR defines {@code rootVn}.
   * @param rootVn The root value number.
   * @return The classified cause.
   */
  private ShapeUnresolutionCause classifyRootValue(
      PropagationCallGraphBuilder builder, CGNode node, int rootVn) {
    if (rootVn <= 0) return ShapeUnresolutionCause.UNDETERMINED;
    SSAInstruction def = node.getDU().getDef(rootVn);

    // A recognized content-dependent loader: the shape is whatever was on disk / in the input.
    if (def instanceof SSAAbstractInvokeInstruction
        && this.dispatchesToContentDependentLoader(
            builder, node, (SSAAbstractInvokeInstruction) def))
      return ShapeUnresolutionCause.CONTENT_DEPENDENT;

    // A root that dispatches to a modeled generator is an internal computation whose shape the
    // analyzer missed: a precision gap, recoverable in principle from the op's semantics.
    if (this.rootDispatchesToModeledGenerator(builder, node, rootVn))
      return ShapeUnresolutionCause.RECOVERABLE_GAP;

    // An unmodeled user-function return (a script function that resolved to no generator) is the
    // other wala/ML#370 category: the analyzer has no contract for its shape.
    if (def instanceof SSAAbstractInvokeInstruction
        && this.dispatchesToUnmodeledUserFunction(
            builder, node, (SSAAbstractInvokeInstruction) def))
      return ShapeUnresolutionCause.CONTENT_DEPENDENT;

    return ShapeUnresolutionCause.UNDETERMINED;
  }

  /**
   * Returns whether every resolved target of the invoke is one of the content-dependent loaders
   * wala/ML#370 enumerates (wala/ML#735).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction to test.
   * @return {@code true} iff a resolved target is a recognized content-dependent loader.
   */
  private boolean dispatchesToContentDependentLoader(
      PropagationCallGraphBuilder builder, CGNode node, SSAAbstractInvokeInstruction invoke) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets != null)
      for (CGNode target : targets) {
        String name = target.getMethod().getDeclaringClass().getReference().getName().toString();
        for (String fragment : CONTENT_DEPENDENT_LOADER_FRAGMENTS)
          if (name.contains(fragment)) return true;
      }
    // A content-dependent loader is often entirely unmodeled, so the call graph resolves no
    // target and the declaring-class check above sees nothing. Fall back to the invoked
    // function's member name (`np.loadtxt`, `pd.read_csv`, `tf.io.read_file`): a property read
    // whose member matches a recognized loader (wala/ML#735).
    if (invoke instanceof PythonInvokeInstruction && node.getDU() != null && node.getIR() != null) {
      SSAInstruction funcDef = node.getDU().getDef(invoke.getUse(0));
      if (funcDef instanceof PythonPropertyRead) {
        SymbolTable st = node.getIR().getSymbolTable();
        int memberVn = ((PythonPropertyRead) funcDef).getMemberRef();
        if (st.isStringConstant(memberVn)
            && isContentDependentLoaderMember(st.getStringValue(memberVn))) return true;
      }
    }
    return false;
  }

  /**
   * Whether the given invoked-function member name is one of the content-dependent loaders
   * wala/ML#370 enumerates (wala/ML#735). Kept specific so a benign member (e.g. {@code
   * model.load_weights}) does not match: the bare {@code load}/{@code loads} names are the {@code
   * numpy}/{@code pickle}/{@code json} loaders.
   *
   * @param member The member name read off the call's receiver.
   * @return {@code true} for a recognized loader member.
   */
  private static boolean isContentDependentLoaderMember(String member) {
    switch (member) {
      case "load":
      case "loads":
      case "loadtxt":
      case "genfromtxt":
      case "fromfile":
      case "read_csv":
      case "read_parquet":
      case "read_json":
      case "read_pickle":
      case "read_table":
      case "read_file":
      case "decode_csv":
      case "decode_image":
      case "decode_jpeg":
      case "decode_png":
      case "parse_tensor":
        return true;
      default:
        return false;
    }
  }

  /**
   * Returns whether the root value dispatches to a modeled {@link TensorGenerator} &mdash; i.e. it
   * is produced by an op the analyzer models, so its shape is recoverable in principle even when
   * the current analysis missed it (wala/ML#735).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The {@link CGNode} whose IR defines {@code rootVn}.
   * @param rootVn The root value number.
   * @return {@code true} iff the root's points-to producer resolves to a generator.
   */
  private boolean rootDispatchesToModeledGenerator(
      PropagationCallGraphBuilder builder, CGNode node, int rootVn) {
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, rootVn);
    if (builder.getPropagationSystem().isImplicit(pk)) return false;
    PointsToSetVariable var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
    if (var == null) return false;
    try {
      TensorGenerator generator = TensorGeneratorFactory.getGenerator(var, builder);
      return generator != null && !this.isSameOperation(generator);
    } catch (IllegalArgumentException e) {
      return false;
    }
  }

  /**
   * Returns whether every resolved target of the invoke is an unmodeled user-defined function: a
   * script-level function (not a synthetic op summary) that dispatched to no generator, the
   * wala/ML#370 "unmodeled user-function return" category (wala/ML#735).
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @param node The calling {@link CGNode}.
   * @param invoke The invoke instruction to test.
   * @return {@code true} iff a resolved target is an unmodeled script function.
   */
  private boolean dispatchesToUnmodeledUserFunction(
      PropagationCallGraphBuilder builder, CGNode node, SSAAbstractInvokeInstruction invoke) {
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets == null || targets.isEmpty()) return false;
    boolean sawScriptFunction = false;
    for (CGNode target : targets) {
      String name = target.getMethod().getDeclaringClass().getReference().getName().toString();
      // A synthetic op summary (`Ltensorflow/...`, `Lnumpy/...`) is modeled, not a user function;
      // its unresolved shape is a modeling gap the loader/generator arms already ruled on.
      if (name.startsWith("Lscript ") || name.contains("/script ")) sawScriptFunction = true;
      else return false;
    }
    return sawScriptFunction;
  }

  /**
   * Sentinel returned by {@link #sliceBoundOrNull} for a bound that is present but not a
   * compile-time constant. Compared by value ({@link Objects#equals}), so a genuine {@link
   * Integer#MIN_VALUE} bound in user code conservatively degrades to ⊤ along with actually
   * unresolved bounds.
   */
  protected static final Integer UNRESOLVED_BOUND = Integer.MIN_VALUE;

  /**
   * Cap on enumerated slice-bound combinations (wala/ML#710): past it, an ambiguous slicing reports
   * ⊤ rather than unioning, bounding blowup. The realistic ambiguity is a φ of two constants on one
   * bound.
   */
  private static final int SLICE_CANDIDATE_COMBINATION_CAP = 8;

  /**
   * Resolves a slice bound to its candidate constant values (wala/ML#710). The single-constant fast
   * path yields a singleton (a {@code null} element denotes the Python default); an unresolved
   * bound whose points-to set holds only constants enumerates them, including a propagated {@code
   * None} alongside numeric candidates, capped at {@link #SLICE_CANDIDATE_COMBINATION_CAP} distinct
   * values.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR contains the invoke.
   * @param st The node's symbol table.
   * @param invoke The slice-builtin invoke.
   * @param useIndex The use index of the bound ({@code 2}=lower, {@code 3}=upper, {@code 4}=step).
   * @return The candidate values, or {@code null} when the bound does not resolve to constants with
   *     exact {@code int} projections.
   */
  private static List<Integer> sliceBoundCandidates(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SymbolTable st,
      PythonInvokeInstruction invoke,
      int useIndex) {
    Integer single = sliceBoundOrNull(builder, node, st, invoke, useIndex);
    if (!Objects.equals(single, UNRESOLVED_BOUND)) return Collections.singletonList(single);

    PointerKey pk =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, invoke.getUse(useIndex));
    if (pk == null || builder.getPropagationSystem().isImplicit(pk)) return null;
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    if (pts == null || pts.isEmpty()) return null;
    Set<Integer> candidates = new LinkedHashSet<>();
    for (InstanceKey ik : pts) {
      if (!(ik instanceof ConstantKey)) return null;
      Object value = ((ConstantKey<?>) ik).getValue();
      Integer candidate;
      if (value == null) candidate = null; // Propagated None: the Python default.
      else if (value instanceof Number) {
        candidate = intProjectionOrNull((Number) value);
        if (candidate == null) return null;
      } else return null;
      candidates.add(candidate);
      if (candidates.size() > SLICE_CANDIDATE_COMBINATION_CAP) return null;
    }
    return new ArrayList<>(candidates);
  }

  /**
   * Projects a constant {@link Number} onto an {@code int} exactly. A value outside the {@code int}
   * range or with a fractional part has no exact projection; truncating it would assert a bound or
   * index the runtime value violates.
   *
   * @param value The constant numeric value to project.
   * @return The exact {@code int} projection, or {@code null} when none exists.
   */
  private static Integer intProjectionOrNull(Number value) {
    double doubleValue = value.doubleValue();
    long longValue = value.longValue();
    if (doubleValue != longValue || longValue != (int) longValue) return null;
    return (int) longValue;
  }

  /**
   * {@link #intProjectionOrNull(Number)}, or under {@code int(x)} the truncation of a float.
   *
   * @param value The number.
   * @param truncate Whether a float truncates toward zero, as {@code int} does.
   * @return The integer, or {@code null} when there is none.
   */
  private static Integer intProjectionOrNull(Number value, boolean truncate) {
    return truncate && value instanceof Double real
        ? intTruncationOrNull(real)
        : intProjectionOrNull(value);
  }

  /**
   * The value of {@code int(x)} for a float {@code x}, which Python truncates toward zero: {@code
   * int(-1365.33)} is -1365, not the floor -1366.
   *
   * @param value The float.
   * @return The truncation, or {@code null} when {@code value} is not finite or its truncation is
   *     not an {@code int}.
   */
  private static Integer intTruncationOrNull(double value) {
    if (!Double.isFinite(value)) return null;
    long truncation = (long) value; // Java's cast truncates toward zero, as Python's `int` does.
    return truncation == (int) truncation ? (int) truncation : null;
  }

  /**
   * Resolves a slice bound at the given use index to a constant integer, {@code null} for an
   * absent/{@code None} bound, or {@link #UNRESOLVED_BOUND} when the bound exists but isn't a
   * compile-time constant. Reads the symbol table first (literal bounds), then a single {@code
   * ConstantKey} in the bound's points-to set (propagated constants).
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR contains the invoke.
   * @param st The node's symbol table.
   * @param invoke The slice-builtin invoke.
   * @param useIndex The use index of the bound ({@code 2}=lower, {@code 3}=upper, {@code 4}=step).
   * @return The constant bound, {@code null} for {@code None}/absent, or {@link #UNRESOLVED_BOUND}.
   */
  private static Integer sliceBoundOrNull(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SymbolTable st,
      PythonInvokeInstruction invoke,
      int useIndex) {
    if (useIndex >= invoke.getNumberOfUses()) return null; // Absent: Python default.
    return constantIntValueOrSentinel(builder, node, st, invoke.getUse(useIndex));
  }

  /**
   * Resolves a value number to a constant integer, {@code null} for {@code None}, or {@link
   * #UNRESOLVED_BOUND}. Reads the symbol table first (literals), then constant-folds a unary
   * negation of a resolvable operand ({@code -k} for a constant {@code k}, the {@code
   * shape[-num_inner_dims:]} idiom — the PA does not fold arithmetic, so the negated value itself
   * has an empty points-to set), then falls back to a single {@code ConstantKey} in the value's
   * points-to set (propagated constants).
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param st The node's symbol table.
   * @param vn The value number to resolve.
   * @return The constant value, {@code null} for {@code None}, or {@link #UNRESOLVED_BOUND}.
   */
  private static Integer constantIntValueOrSentinel(
      PropagationCallGraphBuilder builder, CGNode node, SymbolTable st, int vn) {
    if (vn <= 0) return null;
    if (st.isNullConstant(vn)) return null; // Explicit None.
    if (st.isNumberConstant(vn)) {
      Integer projection = intProjectionOrNull((Number) st.getConstantValue(vn));
      return projection == null ? UNRESOLVED_BOUND : projection;
    }

    // Constant-fold a unary minus of a resolvable operand.
    SSAInstruction def = node.getDU() != null ? node.getDU().getDef(vn) : null;
    if (def instanceof SSAUnaryOpInstruction
        && CAstUnaryOp.MINUS.equals(((SSAUnaryOpInstruction) def).getOpcode())) {
      Integer operand = constantIntValueOrSentinel(builder, node, st, def.getUse(0));
      if (operand == null || Objects.equals(operand, UNRESOLVED_BOUND)) return UNRESOLVED_BOUND;
      return -operand;
    }

    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (pk == null) return UNRESOLVED_BOUND;
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    Integer found = null;
    boolean sawNone = false;
    for (InstanceKey ik : pts) {
      if (!(ik instanceof ConstantKey)) return UNRESOLVED_BOUND;
      Object value = ((ConstantKey<?>) ik).getValue();
      if (value == null) { // Propagated None.
        sawNone = true;
        continue;
      }
      if (!(value instanceof Number)) return UNRESOLVED_BOUND;
      Integer intValue = intProjectionOrNull((Number) value);
      if (intValue == null) return UNRESOLVED_BOUND; // No exact int projection.
      if (found != null && !found.equals(intValue)) return UNRESOLVED_BOUND; // Ambiguous.
      found = intValue;
    }
    // A points-to set holding both None and a numeric constant is ambiguous; collapsing it to
    // either would assert a bound the other execution violates.
    if (sawNone) return found == null ? null : UNRESOLVED_BOUND;
    return found == null ? UNRESOLVED_BOUND : found;
  }

  /**
   * Returns whether the given value number is defined by a {@code slice(...)} object construction
   * (an invoke whose function object is a {@link PythonTypes#SLICE_BUILTIN} allocation).
   *
   * @param node The {@link CGNode} whose IR defines {@code vn}.
   * @param vn The value number to test.
   * @return {@code true} iff {@code vn} is defined by a slice-object construction.
   */
  private static boolean isSliceObjectDef(CGNode node, int vn) {
    if (vn <= 0) return false;
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof SSAAbstractInvokeInstruction)) return false;
    SSAAbstractInvokeInstruction inv = (SSAAbstractInvokeInstruction) def;
    if (inv.getNumberOfUses() < 1) return false;
    SSAInstruction funcDef = node.getDU().getDef(inv.getUse(0));
    return funcDef instanceof SSANewInstruction
        && ((SSANewInstruction) funcDef)
            .getNewSite()
            .getDeclaredType()
            .equals(PythonTypes.SLICE_BUILTIN);
  }

  /**
   * Dtype twin of {@link #getShapeFromShapeAttributeArgument(PropagationCallGraphBuilder, int,
   * String)}: recovers an allocator's dtype when its dtype argument is another tensor's {@code
   * .dtype} (e.g. {@code tf.ones((2, 1), dtype=y.dtype)}). Such an argument is a {@link
   * PythonPropertyRead} of member {@code "dtype"} whose points-to set is empty, so ordinary dtype
   * resolution falls through to {@link #getDefaultDTypes}; this resolves the dtype of the
   * underlying tensor instead of taking the allocator's default (<a
   * href="https://github.com/wala/ML/issues/686">wala/ML#686</a>).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param paramPos The 0-based positional index of the dtype parameter (excluding {@code self}).
   * @param paramName The dtype parameter's keyword name, or {@code null}.
   * @return The union of the source tensors' dtypes, or {@code null} if no {@code .dtype} argument
   *     is found or none resolves.
   */
  protected Set<DType> getDTypeFromDTypeAttributeArgument(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    Set<DType> combined = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      Set<DType> dTypes =
          this.getDTypeFromDTypeAttributeArgument(
              builder,
              callerInvoke.fst,
              (PythonInvokeInstruction) callerInvoke.snd,
              paramPos,
              paramName);
      if (dTypes != null && !dTypes.isEmpty()) {
        if (combined == null) combined = EnumSet.noneOf(DType.class);
        combined.addAll(dTypes);
      }
    }
    return combined;
  }

  /**
   * The dtypes {@link #getDTypeFromDTypeAttributeArgument(PropagationCallGraphBuilder, int,
   * String)} recovers from one call: those of the tensor whose {@code .dtype} the call passes as
   * its dtype argument.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param caller The node whose IR holds {@code pyCall}.
   * @param pyCall The call.
   * @param paramPos The 0-based positional index of the dtype parameter (excluding {@code self}).
   * @param paramName The dtype parameter's keyword name, or {@code null}.
   * @return The tensor's dtypes, or {@code null} if the call's dtype argument is no {@code .dtype}
   *     read or the tensor's dtypes do not resolve.
   */
  protected Set<DType> getDTypeFromDTypeAttributeArgument(
      PropagationCallGraphBuilder builder,
      CGNode caller,
      PythonInvokeInstruction pyCall,
      int paramPos,
      String paramName) {
    int argVn = -1;
    if (paramName != null) argVn = pyCall.getUse(paramName);
    if (argVn == -1 && paramPos >= 0) {
      int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
      if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
    }
    if (argVn <= 0) return null;
    SSAInstruction def = caller.getDU().getDef(argVn);
    if (!(def instanceof PythonPropertyRead)) return null;
    PythonPropertyRead propRead = (PythonPropertyRead) def;
    SymbolTable st = caller.getIR().getSymbolTable();
    int memberVn = propRead.getMemberRef();
    if (!st.isStringConstant(memberVn) || !"dtype".equals(st.getStringValue(memberVn))) return null;
    int tensorVn = propRead.getObjectRef();
    try {
      return this.getDTypes(builder, caller, tensorVn);
    } catch (IllegalArgumentException e) {
      // The source tensor's dtype couldn't be resolved; fall through to the default.
      LOGGER.log(
          Level.FINE,
          "getDTypeFromDTypeAttributeArgument: could not resolve .dtype source tensorVn="
              + tensorVn
              + " in caller="
              + caller,
          e);
      return null;
    }
  }

  /**
   * Dtype counterpart of {@link #getArgumentShapesViaCallers(PropagationCallGraphBuilder, int,
   * String)}. See that method for the rationale; the behaviour is the same but returns a set of
   * {@link DType}s resolved via {@link #getDTypes(PropagationCallGraphBuilder, CGNode, int)}.
   */
  protected Set<DType> getArgumentDTypesViaCallers(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    Set<DType> combined = null;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      CGNode caller = callerInvoke.fst;
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction)) continue;
      PythonInvokeInstruction pyCall = (PythonInvokeInstruction) callerInvoke.snd;
      int argVn = -1;
      if (paramName != null) argVn = pyCall.getUse(paramName);
      if (argVn == -1 && paramPos >= 0) {
        int numPosParams = pyCall.getNumberOfPositionalParameters() - 1;
        if (paramPos < numPosParams) argVn = pyCall.getUse(paramPos + 1);
      }
      if (argVn <= 0) continue;
      try {
        Set<DType> argDTypes = this.getDTypes(builder, caller, argVn);
        if (argDTypes != null && !argDTypes.isEmpty()) {
          if (combined == null) combined = EnumSet.noneOf(DType.class);
          combined.addAll(argDTypes);
        }
      } catch (IllegalArgumentException e) {
        LOGGER.log(Level.FINE, "Could not get dtypes for caller argument: " + argVn, e);
      }
    }
    return combined;
  }

  /**
   * Retrieves the points-to set for a specific argument of the function call represented by this
   * generator (or specifically for the given node).
   *
   * <p>This method employs a multi-staged strategy to resolve arguments:
   *
   * <ol>
   *   <li><b>Direct Invoke Instruction:</b> If the invoke instruction is directly available (via
   *       {@link #getInvokeInstruction()}), it resolves the argument using the parameter name (for
   *       keyword arguments) or position.
   *   <li><b>Direct Binary Op Instruction:</b> If the instruction is a binary operation (via {@link
   *       #getBinaryOpInstruction()}), it resolves the argument using the position (0 for left, 1
   *       for right).
   *   <li><b>`read_data` Wrapper Handling:</b> If the node corresponds to a `read_data` method
   *       (common in TensorFlow synthetic models), it delegates the resolution to the preceding
   *       `do` method, which is the actual entry point for the operation logic.
   *   <li><b>Caller Analysis:</b> It walks the call-graph edges to the calling invocations to
   *       identify the specific caller of the node. It then inspects the call sites in that caller
   *       to find the {@link PythonInvokeInstruction} that targets this node. This is crucial for
   *       distinguishing between different calls to the same operation in a context-sensitive
   *       manner.
   *   <li><b>Callee Parameter Fallback:</b> If the argument cannot be resolved from the caller
   *       (e.g., due to analysis imprecision or manual node creation), it attempts to resolve it
   *       directly from the parameter value numbers within the callee node itself.
   * </ol>
   *
   * @param builder the propagation call graph builder
   * @param node the call graph node representing the function execution
   * @param paramPos the 0-based index of the positional parameter (excluding 'self' for instance
   *     methods)
   * @param paramName the name of the keyword parameter
   * @return the points-to set of the argument, or {@link OrdinalSet#empty()} if not found
   */
  protected OrdinalSet<InstanceKey> getArgumentPointsToSet(
      PropagationCallGraphBuilder builder, CGNode node, int paramPos, String paramName) {
    // Strategy 1: Direct Invoke Instruction
    // If we have direct access to the PythonInvokeInstruction, use it. This is the most direct and
    // reliable method
    // when the generator is instantiated with a source that directly points to the result of an
    // invoke.
    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      int argValNum = -1;

      // Try to resolve by name (keyword argument) first.
      if (paramName != null) {
        argValNum = call.getUse(paramName);
      }

      // If not found by name, try by position.
      if (argValNum == -1) {
        if (paramPos == RECEIVER_PARAMETER_POSITION) {
          argValNum = getReceiverValueNumber(node, call);
        } else if (paramPos >= 0) {
          // Adjust position to account for keyword arguments which are stored at the end of the use
          // list.
          int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
          // Total uses minus the function object itself (index 0) and the keyword args.
          int numPosParams = call.getNumberOfUses() - 1 - numKeywords;

          if (paramPos < numPosParams) {
            // Positional arguments start at index 1 (index 0 is the function object).
            argValNum = call.getUse(paramPos + 1);
          }
        }
      }

      if (argValNum > 0) {
        PointerKey argPk =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, argValNum);
        OrdinalSet<InstanceKey> argPts =
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(argPk));
        if (argPts != null && !argPts.isEmpty()) {
          return argPts;
        }
      }
      return OrdinalSet.empty();
    }

    // Strategy 1.5: Direct Binary Op Instruction
    SSABinaryOpInstruction binOp = getBinaryOpInstruction();
    if (binOp != null) {
      int argValNum = -1;
      if (paramPos >= 0 && paramPos < binOp.getNumberOfUses()) {
        argValNum = binOp.getUse(paramPos);
      }
      if (argValNum > 0) {
        PointerKey argPk =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, argValNum);
        return excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(argPk));
      }
      return OrdinalSet.empty();
    }

    // Strategy 2: `read_data` Wrapper Handling
    // Synthetic TensorFlow models often use a `read_data` helper method. If we are analyzing such a
    // node,
    // we need to step back to the caller (usually the `do` method of the operation) to find the
    // actual arguments.
    if (node.getMethod().getName().toString().equals(TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME)) {
      OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
      Iterator<CGNode> preds = builder.getCallGraph().getPredNodes(node);
      while (preds.hasNext()) {
        CGNode pred = preds.next();
        if (pred.getMethod().getName().toString().equals(DO_METHOD_NAME)) {
          ret = OrdinalSet.unify(ret, getArgumentPointsToSet(builder, pred, paramPos, paramName));
        }
      }
      return ret;
    }

    // What the callers other than a starred one pass, when a starred caller was skipped; the
    // callee's own parameter then answers, joined with them (wala/ML#1322).
    OrdinalSet<InstanceKey> besideStarred = null;

    // Strategy 3: Caller Analysis
    // Walk the call-graph edges to the invocations dispatching to this node, then look up the
    // arguments passed at those call sites in each caller's IR.
    {
      OrdinalSet<InstanceKey> combinedPts = OrdinalSet.empty();
      boolean found = false;
      boolean callAnalyzed = false;

      for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
          getCallerInvokes(builder, node)) {
        CGNode caller = callerInvoke.fst;
        SSAAbstractInvokeInstruction callInstr = callerInvoke.snd;
        // A starred argument at or before the parameter's slot spreads a sequence over the
        // parameters, so the slot's use is the sequence or a later argument, never the
        // parameter's value (wala/ML#1322, as for wala/ML#751). The callee's own parameter, which
        // the pointer analysis binds through the unpack, answers for it, joined with what the
        // other callers pass.
        if (callInstr instanceof PythonInvokeInstruction starredCall
            && spreadsOverParameter(starredCall, paramName, paramPos)) {
          LOGGER.fine(
              () ->
                  "getArgumentPointsToSet: caller "
                      + describe(caller)
                      + " spreads a starred argument over pos="
                      + paramPos
                      + "; reading the callee's parameter.");
          besideStarred = OrdinalSet.empty();
          continue;
        }
        // Only a Python invoke carries the positional/keyword structure this analysis reads; a
        // synthetic summary `<call>` (a plain SSA invoke) binds its arguments straight onto the
        // callee frame, so it must fall through to the callee-parameter fallback below rather
        // than counting as an analyzed-but-argless caller (wala/ML#799).
        if (callInstr instanceof PythonInvokeInstruction) callAnalyzed = true;

        if (callInstr instanceof PythonInvokeInstruction) {
          PythonInvokeInstruction pyCallInstr = (PythonInvokeInstruction) callInstr;
          int argValNum = -1;

          // Try to resolve by name (keyword argument).
          if (paramName != null) {
            argValNum = pyCallInstr.getUse(paramName);
          }

          // Try to resolve by position.
          if (argValNum == -1) {
            if (paramPos == RECEIVER_PARAMETER_POSITION) {
              argValNum = getReceiverValueNumber(caller, pyCallInstr);
            } else if (paramPos >= 0) {
              int numPosParams =
                  pyCallInstr.getNumberOfPositionalParameters() - 1; // Exclude function.
              if (paramPos < numPosParams) {
                argValNum =
                    pyCallInstr.getUse(paramPos + 1); // Positional arguments start at index 1.
              }
            }
          }

          if (argValNum > 0) {
            PointerKey argPk =
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(caller, argValNum);
            OrdinalSet<InstanceKey> argPts =
                excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(argPk));
            if (argPts != null && !argPts.isEmpty()) {
              combinedPts = OrdinalSet.unify(combinedPts, argPts);
              found = true;
            }
          }
          final int finalArgValNum = argValNum;
          LOGGER.fine(
              () ->
                  "getArgumentPointsToSet: caller "
                      + describe(caller)
                      + " instr "
                      + pyCallInstr
                      + " argValNum="
                      + finalArgValNum);
        } else {
          LOGGER.fine(
              () ->
                  "getArgumentPointsToSet: caller "
                      + describe(caller)
                      + " has non-Python invoke "
                      + callInstr
                      + "; skipped.");
        }
      }

      if (besideStarred != null) besideStarred = combinedPts;
      else if (found) {
        return combinedPts;
      }
      // If we analyzed the call but couldn't find the argument, it likely wasn't provided.
      else if (callAnalyzed) {
        LOGGER.fine(
            () ->
                "getArgumentPointsToSet: caller analysis of "
                    + describe(node)
                    + " found no argument at pos="
                    + paramPos
                    + " name="
                    + paramName
                    + "; returning empty.");
        return OrdinalSet.empty();
      }
    }

    // Strategy 4: Callee Parameter Fallback
    // If we couldn't resolve the argument from the caller, we look at the parameter value numbers
    // within the callee (the `node` itself). This assumes the argument was successfully passed
    // and mapped to a local variable in the callee.
    int valNum = this.getArgumentValueNumber(node, paramPos);
    if (valNum > 0) {
      PointerKey pk =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, valNum);
      OrdinalSet<InstanceKey> pts =
          excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
      if (pts != null && !pts.isEmpty()) {
        return besideStarred == null ? pts : OrdinalSet.unify(besideStarred, pts);
      }
    }

    return besideStarred == null ? OrdinalSet.empty() : besideStarred;
  }

  /**
   * Decides whether a starred argument of a call spreads over a parameter: one sits at or before
   * the parameter's slot, and no keyword argument names the parameter (wala/ML#1322). The slot's
   * use is then the spread sequence or a later argument, never the parameter's value.
   *
   * @param call The call.
   * @param paramName The parameter's name, or {@code null} when it is read by position only.
   * @param paramPos The parameter's 0-based position, {@code self} excluded.
   * @return Whether a starred argument spreads over the parameter.
   */
  private static boolean spreadsOverParameter(
      PythonInvokeInstruction call, String paramName, int paramPos) {
    if (paramPos < 0) return false;
    if (paramName != null && call.getUse(paramName) != -1) return false;
    int firstStarred = call.firstStarredPosition();
    return firstStarred > 0 && paramPos + 1 >= firstStarred;
  }

  private int getArgumentValueNumber(CGNode node, int parameterPosition) {
    if (parameterPosition == RECEIVER_PARAMETER_POSITION) return node.getIR().getParameter(0);
    if (parameterPosition < 0) return UNDEFINED_PARAMETER_POSITION; // No such argument.

    int index = node.getMethod().isStatic() ? parameterPosition : parameterPosition + 1;

    if (index >= node.getIR().getNumberOfParameters()) return UNDEFINED_PARAMETER_POSITION;

    return node.getIR().getParameter(index);
  }

  /**
   * Returns the value number for the argument at the specified position or with the specified name.
   *
   * <p><strong>Frame contract (wala/ML#760):</strong> the returned value number is always in {@link
   * #getNode()}'s frame, whichever anchoring resolved it — a source anchoring reads the defining
   * invoke or binary operation in the source's node, and a manual anchoring falls back to the
   * synthetic method's own parameter. A consumer must resolve it against {@code getNode()}'s IR and
   * nothing else; pairing a value number from one frame with another frame's IR silently resolves
   * garbage (the wala/ML#718 {@code ElementWiseOperation} trap class).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument in the function call.
   * @param paramName The name of the argument in the function call.
   * @param optional Whether the argument is optional.
   * @return The value number for the argument at the specified position or with the specified name
   *     or -1 if the argument is optional and not present; always in {@link #getNode()}'s frame.
   * @throws IllegalStateException If the argument is mandatory and not present.
   */
  protected int getArgumentValueNumber(
      PropagationCallGraphBuilder builder, int paramPos, String paramName, boolean optional) {
    PythonInvokeInstruction call = getInvokeInstruction();
    if (this.getNode()
        .getMethod()
        .getName()
        .toString()
        .equals(TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME)) {
      // For read_data nodes, we don't have explicit arguments in the IR.
      // Returning MAX_VALUE acts as a sentinel to bypass the "missing argument" check below
      // and allows getDTypes/getShapes to proceed to getArgumentPointsToSet,
      // which correctly delegates argument resolution to the caller (do).
      return Integer.MAX_VALUE;
    }

    if (call != null) {
      int argValNum = -1;

      if (paramName != null) {
        argValNum = call.getUse(paramName);
      }

      if (argValNum == -1 && paramPos >= 0) {
        int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
        int numPosParams =
            call.getNumberOfUses() - 1 - numKeywords; // Exclude function and keywords.

        if (paramPos < numPosParams) {
          argValNum = call.getUse(paramPos + 1); // Positional arguments start at index 1.
        }
      }

      if (argValNum != -1) return argValNum;

      if (optional) return -1;
      else
        throw new IllegalStateException(
            "Cannot determine value number for parameter at position "
                + paramPos
                + (paramName == null ? "" : " or name " + paramName)
                + " of "
                + this.getSignature());
    }

    SSABinaryOpInstruction binOp = getBinaryOpInstruction();
    if (binOp != null) {
      if (paramPos >= 0 && paramPos < binOp.getNumberOfUses()) {
        return binOp.getUse(paramPos);
      }
      if (optional) return -1;
      throw new IllegalStateException(
          "Cannot determine value number for binary op parameter at position " + paramPos);
    } else {
      // Fallback for manual nodes (no invoke instruction).
      // We assume the arguments are available as parameters in the method body.
      if (paramPos >= 0) {
        return this.getArgumentValueNumber(this.getNode(), paramPos);
      }
    }

    Set<Integer> numArgs = this.getNumberOfPossiblePositionalArguments(builder);

    boolean keywordPresent =
        (paramName != null && this.isKeywordArgumentPresent(builder, paramName));
    boolean positionalPresent = numArgs.stream().anyMatch(n -> n > paramPos);

    if (!positionalPresent && !keywordPresent)
      if (optional) return -1;
      else
        throw new IllegalStateException(
            "Cannot determine value number for parameter at position "
                + paramPos
                + (paramName == null ? "" : " or name " + paramName)
                + " of "
                + this.getSignature());

    return this.getArgumentValueNumber(paramPos);
  }

  /**
   * Returns whether the keyword argument with the specified name is present in the function call.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramName The name of the keyword argument.
   * @return {@code true} if the keyword argument is present, {@code false} otherwise.
   */
  protected boolean isKeywordArgumentPresent(
      PropagationCallGraphBuilder builder, String paramName) {
    // 1. Try to resolve the call directly from the definition of the value.
    // This works if we are analyzing the code where the function was called (the caller).
    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      return call.getKeywords().contains(paramName);
    }

    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (callerInvoke.snd instanceof PythonInvokeInstruction) {
        PythonInvokeInstruction pyCallInstr = (PythonInvokeInstruction) callerInvoke.snd;
        if (pyCallInstr.getKeywords().contains(paramName)) {
          return true;
        }
      }
    }
    return false;
  }

  /**
   * Returns the value number for the argument at the specified position.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument in the function call.
   * @param optional Whether the argument is optional.
   * @return The value number for the argument at the specified position or -1 if the argument is
   *     optional and not present.
   * @throws IllegalStateException If the argument is mandatory and not present.
   */
  protected int getArgumentValueNumber(
      PropagationCallGraphBuilder builder, int paramPos, boolean optional) {
    return this.getArgumentValueNumber(builder, paramPos, null, optional);
  }

  /**
   * Returns the value number for the argument at the specified position.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param paramPos The position of the argument in the function call.
   * @return The value number for the argument at the specified position.
   * @throws IllegalStateException If the argument is mandatory and not present.
   */
  protected int getArgumentValueNumber(PropagationCallGraphBuilder builder, int paramPos) {
    return this.getArgumentValueNumber(builder, paramPos, false);
  }

  /**
   * Returns the set of possible numbers of positional arguments passed to the range function at the
   * call.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return A set of integers representing the possible number of positional arguments.
   */
  protected Set<Integer> getNumberOfPossiblePositionalArguments(
      PropagationCallGraphBuilder builder) {
    Set<Integer> ret = HashSetFactory.make();

    PythonInvokeInstruction call = getInvokeInstruction();
    if (call != null) {
      int numKeywords = call.getKeywords() != null ? call.getKeywords().size() : 0;
      ret.add(call.getNumberOfUses() - 1 - numKeywords);
      return ret;
    }

    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      SSAAbstractInvokeInstruction callInstr = callerInvoke.snd;
      LOGGER.finest(() -> "Call instruction: " + callInstr + ".");

      if (callInstr instanceof PythonInvokeInstruction) {
        PythonInvokeInstruction pyCallInstr = (PythonInvokeInstruction) callInstr;
        int numKeywords = pyCallInstr.getKeywords() != null ? pyCallInstr.getKeywords().size() : 0;
        int numberOfPositionalParameters =
            pyCallInstr.getNumberOfUses() - 1 - numKeywords; // Exclude the function name and
        // keywords.

        ret.add(numberOfPositionalParameters);
      }
    }

    return ret;
  }

  /**
   * Returns the possible double values for the given value number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param caller The {@link CGNode} calling the function.
   * @param vn The value number of the argument.
   * @return A set of possible double values, or {@code null} if the argument's points-to set
   *     contains a non-constant key (the value is not statically resolvable, wala/ML#669).
   */
  protected static Set<Double> getPossibleDoubleValues(
      PropagationCallGraphBuilder builder, CGNode caller, int vn) {
    Set<Double> vals = HashSetFactory.make();
    if (vn == -1) return vals;

    // 1. Try symbol table (for literal constants)
    if (caller.getIR().getSymbolTable().isConstant(vn)) {
      Object val = caller.getIR().getSymbolTable().getConstantValue(vn);
      if (val instanceof Number) {
        vals.add(((Number) val).doubleValue());
      }
    }

    // 2. Try points-to analysis
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, vn);
    Set<Double> fromPts =
        getPossibleDoubleValues(
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk)));
    // A non-constant key means the value is not statically resolvable (wala/ML#669); a partial
    // result would falsely claim exhaustiveness.
    if (fromPts == null) return null;
    vals.addAll(fromPts);

    return vals;
  }

  /**
   * Returns the possible double values for the given points-to set.
   *
   * @param pts The points-to set of the argument.
   * @return A set of possible double values, without any non-numeric constant, or {@code null} if
   *     the points-to set contains a non-constant key (the value is not statically resolvable,
   *     wala/ML#669).
   */
  protected static Set<Double> getPossibleDoubleValues(OrdinalSet<InstanceKey> pts) {
    Set<Object> constants = getConstantValues(pts, true);
    if (constants == null) return null;

    Set<Double> ret = HashSetFactory.make();

    for (Object val : constants) {
      if (val instanceof Number) {
        ret.add(((Number) val).doubleValue());
      } else if (val == null) {
        ret.add(null);
      }
      // Any other constant (a bool, a string) adds no value: every caller reads a range bound, and
      // a range rejects a non-numeric bound at run time. A bound left with no value at all takes
      // its caller's default reading (a range's start 0, step 1, or unresolved length).
    }

    return ret;
  }

  /**
   * Whether the given type is the {@code __call__} of a Keras layer whose output carries the
   * input's shape and dtype unchanged (wala/ML#840).
   *
   * @param type The candidate declaring type.
   * @return {@code true} iff it is one of the shape-preserving layer calls.
   */
  private static boolean isShapePreservingLayerCallType(TypeReference type) {
    for (MethodReference call : TensorFlowTypes.SHAPE_PRESERVING_LAYER_CALLS)
      if (type.equals(call.getDeclaringClass())) return true;
    return false;
  }

  /**
   * Whether the given type is the {@code __call__} of a 2-D window-pooling Keras layer
   * (wala/ML#840).
   *
   * @param type The candidate declaring type.
   * @return {@code true} iff it is one of the 2-D pooling layer calls.
   */
  private static boolean isPooling2DLayerCallType(TypeReference type) {
    for (MethodReference call : TensorFlowTypes.POOLING_2D_LAYER_CALLS)
      if (type.equals(call.getDeclaringClass())) return true;
    return false;
  }

  /**
   * Whether the given type is the {@code __call__} of a recurrent Keras layer (wala/ML#840). {@code
   * Bidirectional} is not among them: it dispatches separately, since its parameters live on the
   * wrapped layer.
   *
   * @param type The candidate declaring type.
   * @return {@code true} iff it is one of the recurrent layer calls.
   */
  private static boolean isRecurrentLayerCallType(TypeReference type) {
    for (MethodReference call : TensorFlowTypes.RECURRENT_LAYER_CALLS)
      if (type.equals(call.getDeclaringClass())) return true;
    return false;
  }

  /**
   * Returns the points-to set of the given instance's field, named as the model file's constructor
   * summaries store their arguments.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis is queried.
   * @param instance The allocation site of the instance carrying the field.
   * @param fieldName The field's name.
   * @return The field's points-to set, or {@code null} when the field does not resolve.
   */
  protected static OrdinalSet<InstanceKey> getInstanceFieldPointsToSet(
      PropagationCallGraphBuilder builder, AllocationSiteInNode instance, String fieldName) {
    FieldReference fieldRef =
        FieldReference.findOrCreate(
            instance.concreteType().getReference(), findOrCreateAsciiAtom(fieldName), Root);
    IField field = builder.getClassHierarchy().resolveField(fieldRef);
    if (field == null) return null;
    PointerKey fieldPK = builder.getPointerKeyForInstanceField(instance, field);
    return excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(fieldPK));
  }

  /**
   * Returns the possible boolean values for the given points-to set.
   *
   * <p>Only a boolean constant resolves. Anything else, {@code None} and a truthy number included,
   * makes the value unresolvable rather than falsy: a caller reading this is deciding whether a
   * flag is definitely set, and a guess in either direction is worse than an admission of
   * ignorance. Python's truthiness rule is deliberately not applied, since no caller needs it and
   * an unexercised conversion is a liability rather than generality.
   *
   * @param pointsToSet The points-to set of the value.
   * @return The possible boolean values, or {@code null} when the value is not statically
   *     resolvable. An unsupplied argument yields an empty set, not {@code null}.
   */
  protected static Set<Boolean> getPossibleBooleanValues(OrdinalSet<InstanceKey> pointsToSet) {
    Set<Object> constants = getConstantValues(pointsToSet, true);
    if (constants == null) return null;

    Set<Boolean> ret = HashSetFactory.make();

    for (Object val : constants) {
      if (!(val instanceof Boolean)) return null;
      ret.add((Boolean) val);
    }

    return ret;
  }

  /**
   * Returns the possible long values for the given points-to set. If the value is `None`, then a
   * null value will be contained within the returned set.
   *
   * @param pointsToSet The points-to set of the value.
   * @return A set of possible long values, or {@code null} if the points-to set contains a
   *     non-constant key (the value is not statically resolvable, wala/ML#669). If the value is
   *     `None`, then a null value will be contained within the returned set.
   */
  protected static Set<Long> getPossibleLongValues(OrdinalSet<InstanceKey> pointsToSet) {
    Set<Object> constants = getConstantValues(pointsToSet, true);
    if (constants == null) return null;

    Set<Long> ret = HashSetFactory.make();

    for (Object val : constants) {
      if (val instanceof Number) {
        ret.add(((Number) val).longValue());
      } else if (val == null) {
        ret.add(null);
      } else {
        throw new IllegalStateException("Expected a number but found: " + val.getClass() + ".");
      }
    }

    return ret;
  }

  /**
   * Whether a points-to set holds a key standing for a value the analysis does not see ({@link
   * PythonSSAPropagationCallGraphBuilder#isUnknownValue}), so that its constants are not all the
   * values it may take (wala/ML#1339). A reader that skips non-constant keys asks this first.
   *
   * @param pts The points-to set, or {@code null}.
   * @return {@code true} iff it holds such a key.
   */
  protected static boolean holdsUnknownValue(OrdinalSet<InstanceKey> pts) {
    if (pts != null)
      for (InstanceKey key : pts)
        if (PythonSSAPropagationCallGraphBuilder.isUnknownValue(key)) return true;
    return false;
  }

  /**
   * Returns a set of constant values derived from the given points-to set.
   *
   * @param pts The points-to set to analyze.
   * @param requireConstants If true, a non-constant key makes the whole set non-static: {@code
   *     null} is returned instead of the partial constants. If false, non-constant keys are
   *     skipped.
   * @return A set of constant values (which may contain nulls), or {@code null} if {@code
   *     requireConstants} is true and a non-constant key is found (the value is not statically
   *     resolvable). Previously this case threw {@link IllegalStateException}, which aborted the
   *     whole analysis when WALA 1.8.0 supplied a {@code ScopeMappingInstanceKey} (<a
   *     href="https://github.com/wala/ML/issues/669">wala/ML#669</a>).
   */
  protected static Set<Object> getConstantValues(
      OrdinalSet<InstanceKey> pts, boolean requireConstants) {
    Set<Object> ret = HashSetFactory.make();

    if (pts != null) {
      for (InstanceKey ik : pts) {
        if (ik instanceof ConstantKey) {
          ret.add(((ConstantKey<?>) ik).getValue());
        } else if (requireConstants) {
          LOGGER.fine(
              () ->
                  "Non-constant key: "
                      + ik.getClass()
                      + " in points-to set; the value is not statically resolvable (wala/ML#669).");
          return null;
        }
      }
    }

    return ret;
  }

  /**
   * Creates a manual TensorGenerator for a specific allocation site within a synthetic method.
   *
   * <p>This overload dispatches on the concrete type of the allocation rather than on the declaring
   * class of the containing method. It is needed when a single synthetic {@code do()} body
   * allocates multiple objects of distinct types — e.g., {@code load_data/do()} allocates both
   * {@code x_train} and {@code y_train} with different shapes.
   *
   * @param node The {@link CGNode} containing the allocation.
   * @param allocation The {@link AllocationSiteInNode} of the allocated object.
   * @param builder The {@link PropagationCallGraphBuilder} for the analysis.
   * @return A {@link TensorGenerator} for the allocation, or {@code null} if the type is not
   *     recognized.
   */
  protected static TensorGenerator createManualGenerator(
      CGNode node, AllocationSiteInNode allocation, PropagationCallGraphBuilder builder) {
    // A tensor `Layer.__call__` converts its input to (wala/ML#1428), allocated by no operation.
    if (allocation instanceof CallInputKey input && input.isLeaf())
      return new KerasCallInput(input);
    // A tensor at a position of a function's returned list (wala/ML#1436), allocated by no
    // operation.
    if (allocation instanceof FunctionResultKey slot && !slot.isList())
      return new FunctionResultSlot(slot);

    TypeReference allocationType = allocation.concreteType().getReference();
    LOGGER.fine("createManualGenerator checking allocation type: " + allocationType.getName());

    // A dataset allocated by `map.do()` carries the mapped element on ITS OWN `element` field,
    // so its generator must anchor on the allocation instance (the wala/ML#649 form). The
    // node-based dispatch this overload falls through to has only the node, and its map arm
    // therefore degrades to ⊤; without either arm the DATA_PACKAGE_PREFIX catch-all inherited
    // from `map.do`'s own receiver, typing the mapped element from the callback's INPUT rather
    // than its return (wala/ML#848).
    if (sanitize(allocation.getNode().getMethod().getDeclaringClass().getReference())
        .equals(TensorFlowTypes.DATASET_MAP_TYPE))
      return new DatasetMapGenerator(allocation.getNode(), allocation);

    TypeReference sanitized = sanitize(allocationType);
    // A dataset element the iterator's `__next__` allocates, and its components (wala/ML#1010): a
    // value read whose points-to member is an allocation in a synthetic node resolves it here, so a
    // layer applied to the loop variable, or to an unpacked component, reads the element's type
    // from the dataset the allocation's `dataset` field holds, a component by its index into the
    // element's structure when the dataset yields tuples. A `next` result read as a value is typed
    // in the factory's `next` branch instead, where the reading node's iterated value is known.
    if (sanitized.equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)) {
      List<TensorGenerator> datasets =
          DatasetIteratorElementGenerator.datasetsOf(java.util.List.of(allocation), builder);
      // An element allocated for datasets whose elements are all mirrored stands for nothing
      // (wala/ML#1190).
      return datasets.isEmpty() ? null : new DatasetIteratorElementGenerator(node, datasets);
    }
    int component = TensorFlowTypes.datasetElementComponentIndex(sanitized);
    if (component >= 0) {
      List<TensorGenerator> datasets =
          DatasetIteratorElementGenerator.datasetsOf(java.util.List.of(allocation), builder);
      for (TensorGenerator dataset : datasets)
        if (dataset instanceof TupleElementProvider tep && tep.yieldsTuple(builder)) {
          LOGGER.fine(
              () ->
                  "Dataset element component "
                      + component
                      + " of "
                      + allocation
                      + " read by index into "
                      + dataset
                      + ".");
          return new DatasetTupleElementGenerator(node, tep, component);
        }
      LOGGER.fine(
          () ->
              "Dataset element component "
                  + component
                  + " of "
                  + allocation
                  + " is not a tuple component of "
                  + datasets
                  + "; read as a tensor subscript.");
      return null; // An index into a single-tensor element is a tensor subscript, read as one.
    }
    // The data a Keras `fit`, `evaluate` or `predict` summary packs for the model's step, and an
    // `unpack_x_y_sample_weight` result: tuples whose components the step reads by constant index,
    // typed from the slots' own values (wala/ML#997).
    if (FitDataGenerator.describes(sanitized)) return new FitDataGenerator(node, allocation);

    if (sanitized.equals(TensorFlowTypes.MNIST_X_TRAIN)) {
      return new MnistInputData(node, MnistInputData.X_TRAIN_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.MNIST_Y_TRAIN)) {
      return new MnistInputData(node, MnistInputData.Y_TRAIN_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.MNIST_X_TEST)) {
      return new MnistInputData(node, MnistInputData.X_TEST_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.MNIST_Y_TEST)) {
      return new MnistInputData(node, MnistInputData.Y_TEST_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.CIFAR10_X_TRAIN)) {
      return new Cifar10InputData(node, Cifar10InputData.X_TRAIN_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.CIFAR10_Y_TRAIN)) {
      return new Cifar10InputData(node, Cifar10InputData.Y_TRAIN_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.CIFAR10_X_TEST)) {
      return new Cifar10InputData(node, Cifar10InputData.X_TEST_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.CIFAR10_Y_TEST)) {
      return new Cifar10InputData(node, Cifar10InputData.Y_TEST_SHAPE);
    } else if (sanitized.equals(TensorFlowTypes.DIRECTORY_ITERATOR_IMAGES_TYPE)) {
      // A position of the `(x, y)` batch tuple `flow_from_directory`'s summary materializes; the
      // node-based dispatch below would resolve the whole-batch union instead (wala/ML#830).
      return batchTupleElementGenerator(builder, node, FlowFromDirectoryGenerator.IMAGES_INDEX);
    } else if (sanitized.equals(TensorFlowTypes.DIRECTORY_ITERATOR_LABELS_TYPE)) {
      return batchTupleElementGenerator(builder, node, FlowFromDirectoryGenerator.LABELS_INDEX);
    }

    return createManualGenerator(node, builder);
  }

  /**
   * Creates the generator for a position of the {@code (x, y)} batch tuple {@code
   * flow_from_directory}'s summary materializes (wala/ML#830, wala/ML#834): a {@link
   * DatasetTupleElementGenerator} projecting the given position out of a {@link
   * FlowFromDirectoryGenerator} anchored per {@link #batchElementProviderAnchor}. This overload
   * serves the manual (node-based) dispatch table.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the anchor.
   * @param helperNode The element helper's {@code do()} node.
   * @param index The tuple position to project.
   * @return The composed generator.
   */
  static DatasetTupleElementGenerator batchTupleElementGenerator(
      PropagationCallGraphBuilder builder, CGNode helperNode, int index) {
    return new DatasetTupleElementGenerator(
        helperNode,
        new FlowFromDirectoryGenerator(batchElementProviderAnchor(builder, helperNode)),
        index);
  }

  /**
   * Creates the generator for a position of the {@code (x, y)} batch tuple {@code
   * flow_from_directory}'s summary materializes (wala/ML#830, wala/ML#834), anchored on a source.
   * This overload serves the source-based dispatch table; the provider still anchors through the
   * marker allocation's helper node per {@link #batchElementProviderAnchor}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the anchor.
   * @param source The {@link PointsToSetVariable} holding the marker allocation.
   * @param helperNode The element helper's {@code do()} node, recovered from the marker allocation.
   * @param index The tuple position to project.
   * @return The composed generator.
   */
  static DatasetTupleElementGenerator batchTupleElementGenerator(
      PropagationCallGraphBuilder builder,
      PointsToSetVariable source,
      CGNode helperNode,
      int index) {
    return new DatasetTupleElementGenerator(
        source,
        new FlowFromDirectoryGenerator(batchElementProviderAnchor(builder, helperNode)),
        index);
  }

  /**
   * Resolves the anchor for a batch-element position's provider: the element helper's unique
   * calling `flow_from_directory.do` node, whose frame holds the shape-bearing arguments
   * (wala/ML#834). The helper's own synthetic parameters are unreliable for argument resolution
   * (the empty-parameter-slot phenomenon the caller-walk fallbacks exist for), so a provider
   * anchored there resolves the API defaults instead of the call's literals; the caller frame
   * resolves them the same way the reader-route provider does. Callers are deduplicated by node and
   * filtered to `flow_from_directory`'s class, since {@code getCallerInvokes} counts (caller, site)
   * pairs and a context-collapsed helper node can be called from several places; the helper node
   * itself is the fallback when no unique caller survives, and its frame stays positionally valid
   * because the helper's parameter layout mirrors the parent's (the summary's layout-mirroring
   * contract). A node that is not an element helper's is returned unchanged.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the caller.
   * @param node The element helper's {@code do()} node.
   * @return The provider anchor.
   */
  static CGNode batchElementProviderAnchor(PropagationCallGraphBuilder builder, CGNode node) {
    TypeReference declaring = sanitize(node.getMethod().getDeclaringClass().getReference());
    if (!declaring.equals(TensorFlowTypes.DIRECTORY_ITERATOR_IMAGES_TYPE)
        && !declaring.equals(TensorFlowTypes.DIRECTORY_ITERATOR_LABELS_TYPE)) return node;

    Set<CGNode> parents = HashSetFactory.make();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller : getCallerInvokes(builder, node))
      if (sanitize(caller.fst.getMethod().getDeclaringClass().getReference())
          .equals(TensorFlowTypes.IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE))
        parents.add(caller.fst);

    return parents.size() == 1 ? parents.iterator().next() : node;
  }

  /**
   * Creates a manual TensorGenerator for synthetic operations where standard points-to analysis
   * fails (e.g. UnimplementedError due to implicit pointer keys for allocations in synthetic do()
   * methods).
   */
  protected static TensorGenerator createManualGenerator(
      CGNode node, PropagationCallGraphBuilder builder) {
    TypeReference declared = node.getMethod().getDeclaringClass().getReference();
    LOGGER.fine(() -> "createManualGenerator checking type: " + declared.getName());

    // sanitize the type name by removing the artificial suffix that is added for synthetic
    // classes to facilitate trampoline generation.
    TypeReference type = TensorFlowTypes.layerCallAsDunderCall(sanitize(declared));

    LOGGER.fine(() -> "createManualGenerator checking sanitized type: " + type.getName());

    return createManualGenerator(node, type, builder);
  }

  /**
   * Dispatches a manual generator for an operation named by a type OTHER than the anchoring node's
   * own declaring class.
   *
   * <p>The two coincide for producer delegation, where the node IS the operation's allocating
   * synthetic. They come apart for a {@code Sequential} composition (<a
   * href="https://github.com/wala/ML/issues/832">wala/ML#832</a>), where a layer in the model's
   * list has no call node carrying its own place in the chain: the fold names the layer's {@code
   * __call__} type explicitly and anchors it at the model call being composed, so the layer's own
   * transform runs without a call site to hang it on.
   *
   * <p>Separating the type from the node keeps that fold on the SAME dispatch table as every other
   * anchoring rather than opening a second one keyed on layer classes. A second table would drift
   * from this one exactly as the source and manual tables did before wala/ML#760 unified them.
   *
   * @param node The node to anchor the generator at.
   * @param type The sanitized type naming the operation to dispatch.
   * @param builder The propagation call graph builder.
   * @return The generator, or {@code null} when no arm matches the type.
   */
  protected static TensorGenerator createManualGenerator(
      CGNode node, TypeReference type, PropagationCallGraphBuilder builder) {
    Map<Pair<CGNode, TypeReference>, Optional<TensorGenerator>> memo =
        WorklistTypeResolver.active(builder) != null ? manualGenerators(builder) : null;
    Pair<CGNode, TypeReference> key = Pair.make(node, type);
    if (memo != null) {
      Optional<TensorGenerator> memoized = memo.get(key);
      if (memoized != null) return memoized.map(TensorGenerator::copy).orElse(null);
    }
    TensorGenerator ret = dispatchManualGenerator(node, type, builder);
    synchronized (MANUAL_DISPATCH_COUNTS) {
      MANUAL_DISPATCH_COUNTS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    if (memo == null) return ret;
    Optional<TensorGenerator> raced =
        memo.putIfAbsent(key, Optional.ofNullable(ret == null ? null : ret.copy()));
    return raced == null ? ret : raced.map(TensorGenerator::copy).orElse(null);
  }

  /**
   * Per builder, the manual generators dispatched for each (node, type) while an analysis resolves
   * for it ({@link #createManualGenerator(CGNode, TypeReference, PropagationCallGraphBuilder)}), an
   * empty {@link Optional} where no arm matched. The dispatch reads only the type and the node: no
   * pointer analysis, call graph or resolver read decides the arm, so it depends on the key alone.
   * A dataset's size read dispatches every upstream dataset's generator again at each step of its
   * recursion, and a whole-project analysis spent much of an hour in those dispatches
   * (wala/ML#1271). The generators are never handed out themselves: a caller gets a copy, as a
   * replayed dispatch's caller does, since callers bind onto the generator they are given and a
   * dataset generator compares its receiver by identity. The keys hold the builder's nodes, which
   * keep the weak key reachable, so {@link #clearCaches} removes the entry.
   */
  private static final Map<
          PropagationCallGraphBuilder, Map<Pair<CGNode, TypeReference>, Optional<TensorGenerator>>>
      MANUAL_GENERATORS = new WeakHashMap<>();

  /**
   * The memoized manual generators of a builder.
   *
   * @param builder The builder.
   * @return Its generators.
   */
  private static Map<Pair<CGNode, TypeReference>, Optional<TensorGenerator>> manualGenerators(
      PropagationCallGraphBuilder builder) {
    synchronized (MANUAL_GENERATORS) {
      return MANUAL_GENERATORS.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
  }

  /**
   * Whether a builder has memoized manual generators, for tests of their release.
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasManualGenerators(PropagationCallGraphBuilder builder) {
    synchronized (MANUAL_GENERATORS) {
      return MANUAL_GENERATORS.containsKey(builder);
    }
  }

  /**
   * How many manual generators were dispatched per builder, for tests that a (node, type) is
   * dispatched once. The counts hold nothing of the builder, so its entry expires with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> MANUAL_DISPATCH_COUNTS =
      new WeakHashMap<>();

  /**
   * How many manual generators were dispatched for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long manualDispatchCount(PropagationCallGraphBuilder builder) {
    synchronized (MANUAL_DISPATCH_COUNTS) {
      AtomicLong count = MANUAL_DISPATCH_COUNTS.get(builder);
      return count == null ? 0 : count.get();
    }
  }

  /**
   * The summaries that write one fresh piece into every index of the list they return, by their
   * classes, mapped to the type the piece is allocated as (wala/ML#1437). Each class also has a
   * manual generator below that describes one piece, so the piece is typed in the summary's own
   * node and the dataflow carries it out through the list's fields wherever the list goes, as into
   * a dataset's element, where no subscript of the call's result is there to read it. KEEP IN
   * TANDEM with {@link #dispatchManualGenerator}'s arms for these classes.
   */
  private static final Map<TypeReference, TypeReference> LIST_PIECE_SUMMARIES =
      Map.of(
          TensorFlowTypes.SPLIT.getDeclaringClass(), TensorFlowTypes.TENSOR_TYPE,
          TensorFlowTypes.UNSTACK.getDeclaringClass(), TensorFlowTypes.TENSOR_TYPE);

  /**
   * Whether a pointer key is an index field of the list a summary returns that holds only the piece
   * it writes there ({@link #LIST_PIECE_SUMMARIES}). The summary allocates both with implicit
   * pointer keys, so the field is the first variable of the dataflow that holds the piece.
   *
   * @param builder The propagation call graph builder.
   * @param key The pointer key.
   * @return {@code true} iff the key is such a field.
   */
  static boolean isListPieceField(PropagationCallGraphBuilder builder, PointerKey key) {
    if (!(key instanceof InstanceFieldKey field)
        || !(field.getInstanceKey() instanceof AllocationSiteInNode list)) return false;
    TypeReference piece =
        LIST_PIECE_SUMMARIES.get(
            sanitize(list.getNode().getMethod().getDeclaringClass().getReference()));
    if (piece == null || !field.getField().getName().toString().matches("\\d+")) return false;
    OrdinalSet<InstanceKey> held = builder.getPointerAnalysis().getPointsToSet(field);
    if (held == null || held.isEmpty()) return false;
    for (InstanceKey ik : held)
      if (!(ik instanceof AllocationSiteInNode site)
          || !site.getNode().equals(list.getNode())
          || !site.getSite().getDeclaredType().equals(piece)) return false;
    return true;
  }

  /**
   * The tensor an index field of a function's returned list holds (wala/ML#1436): the list {@code
   * tf.py_function} or {@code tf.numpy_function} returns for a list or tuple {@code Tout}, whose
   * positions the builder fills with tensors of their own. As for a summary's piece ({@link
   * #isListPieceField}), the field is the first variable of the dataflow that holds the tensor. A
   * value the program stores into the list is held there too, another function's tensor or one from
   * another position of this list included, and reaches the field's readers by its own store, so it
   * does not stop the field holding the list's own tensor for that position: the one its call made
   * for its result types, at the field's index, or at {@code -2} for a field of contents
   * (wala/ML#1451).
   *
   * @param builder The propagation call graph builder.
   * @param key The pointer key.
   * @return The tensor's key, or {@code null} when the key is no such field or holds no single
   *     tensor of the list's own for that position.
   */
  static FunctionResultKey functionResultSlot(PropagationCallGraphBuilder builder, PointerKey key) {
    if (!(key instanceof InstanceFieldKey field)
        || !(field.getInstanceKey() instanceof FunctionResultKey list)
        || !list.isList()) return null;
    String name = field.getField().getName().toString();
    int position = -2;
    if (!name.isEmpty() && name.chars().allMatch(Character::isDigit))
      try {
        position = Integer.parseInt(name);
      } catch (NumberFormatException e) {
        return null; // An index past an int's range names no position the list has.
      }
    FunctionResultKey ret = null;
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(field))
      if (!(ik instanceof FunctionResultKey slot)
          || slot.isList()
          || !slot.getNode().equals(list.getNode())
          || !slot.getResultTypes().equals(list.getResultTypes())
          || slot.getPosition() != position) continue;
      else if (ret != null && !ret.equals(slot)) return null;
      else ret = slot;
    return ret;
  }

  /**
   * Dispatches a manual generator for a node and a type, unmemoized ({@link
   * #createManualGenerator(CGNode, TypeReference, PropagationCallGraphBuilder)}).
   *
   * @param node The anchoring node.
   * @param type The operation's type.
   * @param builder The propagation call graph builder.
   * @return The generator, or {@code null} when no arm matches the type.
   */
  private static TensorGenerator dispatchManualGenerator(
      CGNode node, TypeReference type, PropagationCallGraphBuilder builder) {
    TensorGenerator shared =
        TensorGeneratorFactory.dispatchShared(new GeneratorAnchor.NodeAnchor(node, type, builder));
    if (shared != null) return shared;

    if (type.equals(TensorFlowTypes.SPLIT.getDeclaringClass())) {
      return new Split(node);
    } else if (type.equals(TensorFlowTypes.UNSTACK.getDeclaringClass())) {
      return new Unstack(node);
    } else if (type.equals(TensorFlowTypes.MAP_FN_ELEMENT.getDeclaringClass())) {
      return new MapFnElement(node);
    } else if (type.equals(TensorFlowTypes.ONES.getDeclaringClass())) {
      return new Ones(node);
    } else if (type.equals(TensorFlowTypes.ZEROS.getDeclaringClass())) {
      return new Zeros(node);
    } else if (type.equals(NumpyTypes.ONES.getDeclaringClass())) {
      return new NpOnes(node);
    } else if (type.equals(NumpyTypes.CONCATENATE.getDeclaringClass())) {
      return new NpConcatenate(node);
    } else if (type.equals(NumpyTypes.VSTACK.getDeclaringClass())) {
      return new NpVstack(node);
    } else if (type.equals(NumpyTypes.HSTACK.getDeclaringClass())) {
      return new NpHstack(node);
    } else if (type.equals(NumpyTypes.ZEROS.getDeclaringClass())) {
      return new NpZeros(node);
    } else if (type.equals(NumpyTypes.FULL.getDeclaringClass())) {
      return new NpFull(node);
    } else if (type.equals(NumpyTypes.FULL_LIKE.getDeclaringClass())) {
      return new NpFullLike(node);
    } else if (type.equals(NumpyTypes.NDARRAY_CONSTRUCTOR.getDeclaringClass())) {
      // The `np.ndarray(shape, dtype, ...)` constructor shares the `zeros` typing contract
      // (wala/ML#775).
      return new NpZeros(node);
    } else if (type.equals(NumpyTypes.EYE.getDeclaringClass())) {
      return new NpEye(node);
    } else if (type.equals(NumpyTypes.UNIQUE_VALUES.getDeclaringClass())) {
      return new NpUniqueValues(node);
    } else if (type.equals(NumpyTypes.UNIQUE_INDICES.getDeclaringClass())) {
      return new NpUniqueIndices(node);
    } else if (type.equals(NumpyTypes.WHERE.getDeclaringClass())) {
      return new NpWhere(node);
    } else if (type.equals(NumpyTypes.WHERE_INDICES.getDeclaringClass())) {
      return new NpWhereIndices(node);
    } else if (type.equals(NumpyTypes.TOLIST.getDeclaringClass())) {
      // Producer delegation for `tolist_result` allocations: dtype and shape recover from the
      // receiver (wala/ML#796).
      return new TolistOperation(node);
    } else if (type.equals(NumpyTypes.RESHAPE.getDeclaringClass())) {
      // Producer delegation for the `ndarray` the function form of `reshape` allocates
      // (wala/ML#1009), as for the method form below.
      return new NpReshape(node);
    } else if (type.equals(NumpyTypes.RESHAPE_METHOD.getDeclaringClass())) {
      // Producer delegation for the `ndarray` the method form of `reshape` allocates: a value that
      // reaches it through a points-to read, not as the call's result, resolved nothing
      // (wala/ML#1009).
      return new NdarrayReshape(node);
    } else if (type.equals(NumpyTypes.ASTYPE.getDeclaringClass())) {
      // Producer delegation for the `ndarray` this operation allocates: without the arm, a
      // consumer reading a narrowed array reached the allocation and resolved nothing, unioning a
      // ⊤-shaped member beside the exact one. Both the shape and the dtype recover through the
      // caller-aware walk, the receiver by the receiver position and the dtype by its declared
      // parameter (wala/ML#849).
      return new AstypeOperation(node);
    } else if (type.equals(ScipyTypes.SPARSE_MATRIX_DOT.getDeclaringClass())) {
      return new SparseMatrixDot(node);
    } else if (type.equals(ScipyTypes.SPARSE_MATRIX_TODENSE.getDeclaringClass())) {
      return new SparseDensify(node);
    } else if (type.equals(TensorFlowTypes.EYE.getDeclaringClass())) {
      return new Eye(node);
    } else if (type.equals(TensorFlowTypes.UNIFORM.getDeclaringClass())) {
      return new Uniform(node);
    } else if (type.equals(TensorFlowTypes.NORMAL.getDeclaringClass())) {
      return new Normal(node);
    } else if (type.equals(TensorFlowTypes.TRUNCATED_NORMAL.getDeclaringClass())) {
      return new TruncatedNormal(node);
    } else if (type.equals(TensorFlowTypes.GAMMA.getDeclaringClass())) {
      return new Gamma(node);
    } else if (type.equals(TensorFlowTypes.POISSON.getDeclaringClass())) {
      return new Poisson(node);
    } else if (type.equals(TensorFlowTypes.VARIABLE.getDeclaringClass())) {
      return new Variable(node);
    } else if (type.equals(TensorFlowTypes.ADD_WEIGHT.getDeclaringClass())
        || type.equals(TensorFlowTypes.MODEL_ADD_WEIGHT.getDeclaringClass())) {
      return new AddWeight(node);
    } else if (type.equals(TensorFlowTypes.DATASET_FROM_TENSOR_SLICES_TYPE)
        || type.getName().toString().equals("Ltensorflow/data/from_tensor_slices")) {
      return new DatasetFromTensorSlicesGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_FROM_TENSORS_TYPE)
        || type.getName().toString().equals("Ltensorflow/data/from_tensors")) {
      return new DatasetFromTensorsGenerator(node);
    } else if (type.equals(DATASET_CHOOSE_FROM_DATASETS_TYPE)) {
      return new DatasetChooseFromDatasetsGenerator(node);
    } else if (type.equals(DATASET_SAMPLE_FROM_DATASETS_TYPE)) {
      return new DatasetSampleFromDatasetsGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_FROM_GENERATOR_TYPE)) {
      return new DatasetFromGeneratorGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_ZIP_TYPE)) {
      return new DatasetZipGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_RANGE_TYPE)) {
      return new DatasetRangeGenerator(node);
    } else if (type.equals(TensorFlowTypes.TEXT_LINE_DATASET_TYPE)) {
      return new TextLineDatasetGenerator(node);
    } else if (type.equals(TensorFlowTypes.TFRECORD_DATASET_TYPE)) {
      return new TFRecordDatasetGenerator(node);
    } else if (type.equals(TensorFlowTypes.TFDS_DATASET_TYPE)) {
      return new TfdsDatasetGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_LIST_FILES_TYPE)
        || type.equals(TensorFlowTypes.LIST_FILES_DATASET_TYPE)) {
      // The allocating class for a `list_files` result is the function class
      // `Ltensorflow/data/Dataset/list_files`, not the distinct allocation class the summary
      // makes; the node-based dispatch keys on the former (wala/ML#802).
      return new ListFilesDatasetGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_RANDOM_TYPE)) {
      return new DatasetRandomGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_BATCH_TYPE)) {
      return new DatasetBatchGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_PADDED_BATCH_TYPE)) {
      // Without this arm, a padded-batch-allocated dataset falls to the DATA_PACKAGE_PREFIX
      // catch-all below: a plain pass-through DatasetGenerator that inherits from
      // padded_batch.do's own receiver, so a downstream pass-through stage (repeat/prefetch)
      // resolves the chain to the pre-batch element and the batch transform never applies
      // (wala/ML#759).
      return new DatasetPaddedBatchGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_FLAT_MAP_TYPE)
        || type.equals(TensorFlowTypes.DATASET_INTERLEAVE_TYPE)
        || type.equals(TensorFlowTypes.DATASET_GROUP_BY_WINDOW_TYPE)) {
      // The twin of the source arm: the catch-all below would follow the receiver, whose element
      // is the function's argument, not this dataset's (wala/ML#1214).
      return new DatasetFlatMapGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_CONCATENATE_TYPE)) {
      // The concatenation twin of the source arm: the catch-all below would follow the receiver
      // alone, dropping the concatenated dataset's element (wala/ML#1215).
      return new DatasetConcatenateGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_MAP_TYPE)) {
      // The map twin of the padded-batch arm above: the DATA_PACKAGE_PREFIX catch-all would
      // inherit from map.do's own receiver, typing the mapped element from the callback's INPUT
      // rather than its return (wala/ML#848). This node-only form has no allocation instance to
      // read the `element` field off, so it degrades to ⊤ where the field is needed; the
      // allocation-bearing overload above constructs the wala/ML#649 instance-anchored form.
      return new DatasetMapGenerator(node);
    } else if (type.equals(TensorFlowTypes.IMAGE_DATA_GENERATOR_FLOW_FROM_DIRECTORY_TYPE)) {
      return new FlowFromDirectoryGenerator(node);
    } else if (type.equals(TensorFlowTypes.MNIST_X_TRAIN)) {
      return new MnistInputData(node, MnistInputData.X_TRAIN_SHAPE);
    } else if (type.equals(TensorFlowTypes.MNIST_Y_TRAIN)) {
      return new MnistInputData(node, MnistInputData.Y_TRAIN_SHAPE);
    } else if (type.equals(TensorFlowTypes.MNIST_X_TEST)) {
      return new MnistInputData(node, MnistInputData.X_TEST_SHAPE);
    } else if (type.equals(TensorFlowTypes.MNIST_Y_TEST)) {
      return new MnistInputData(node, MnistInputData.Y_TEST_SHAPE);
    } else if (type.equals(TensorFlowTypes.CIFAR10_X_TRAIN)) {
      return new Cifar10InputData(node, Cifar10InputData.X_TRAIN_SHAPE);
    } else if (type.equals(TensorFlowTypes.CIFAR10_Y_TRAIN)) {
      return new Cifar10InputData(node, Cifar10InputData.Y_TRAIN_SHAPE);
    } else if (type.equals(TensorFlowTypes.CIFAR10_X_TEST)) {
      return new Cifar10InputData(node, Cifar10InputData.X_TEST_SHAPE);
    } else if (type.equals(TensorFlowTypes.CIFAR10_Y_TEST)) {
      return new Cifar10InputData(node, Cifar10InputData.Y_TEST_SHAPE);
    } else if (type.equals(TensorFlowTypes.MAP_ARGUMENT_TYPE)) {
      // The receiver dataset joined with a fresh `dict`, the argument `map` passes its function:
      // neither allocation is a tensor, and a key the function reads is seeded on the `dict`'s
      // field instead (wala/ML#1088).
      return null;
    } else if (TensorFlowTypes.datasetWindowMakerComponent(type) != null) {
      // A window, which its maker allocates and returns, holds the part of the receiver's element
      // its maker names (wala/ML#1201).
      return new DatasetWindowGenerator(node, TensorFlowTypes.datasetWindowMakerComponent(type));
    } else if (type.equals(TensorFlowTypes.DATASET_SCAN_TYPE)) {
      // The scan twin of the map arm above: the DATA_PACKAGE_PREFIX catch-all would inherit from
      // scan.do's own receiver, typing the element from the scan function's input rather than its
      // return (wala/ML#1214).
      return new DatasetScanGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_SKIP_TYPE)) {
      return new DatasetSkipGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_SHARD_TYPE)) {
      return new DatasetShardGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_TAKE_TYPE)) {
      return new DatasetTakeGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_FILTER_TYPE)) {
      // The twin of the source arm: the catch-all below would count the receiver's elements
      // (wala/ML#1237).
      return new DatasetFilterGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_UNBATCH_TYPE)) {
      return new DatasetUnbatchGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_BUCKET_BY_SEQUENCE_LENGTH_TYPE)) {
      return new DatasetBucketBySequenceLengthGenerator(node);
    } else if (type.equals(TensorFlowTypes.DATASET_GROUP_WINDOW_TYPE)) {
      // The twin of the source arm: the catch-all below would count the receiver's elements
      // (wala/ML#1214).
      return new DatasetGroupWindowGenerator(node);
    } else if (type.getName().toString().startsWith(TensorFlowTypes.DATA_PACKAGE_PREFIX)) {
      return new DatasetGenerator(node);
    } else if (type.equals(TensorFlowTypes.MATMUL.getDeclaringClass())) {
      return new MatMul(node);
    } else if (type.equals(TensorFlowTypes.TRANSPOSE.getDeclaringClass())) {
      return new Transpose(node);
    } else if (type.equals(TensorFlowTypes.EINSUM.getDeclaringClass())) {
      return new Einsum(node);
    } else if (type.equals(TensorFlowTypes.RESHAPE.getDeclaringClass())) {
      return new Reshape(node);
    } else if (type.equals(TensorFlowTypes.PAD.getDeclaringClass())) {
      return new Pad(node);
    } else if (type.equals(TensorFlowTypes.ENSURE_SHAPE.getDeclaringClass())) {
      return new EnsureShape(node);
    } else if (type.equals(TensorFlowTypes.SQUEEZE.getDeclaringClass())) {
      return new Squeeze(node);
    } else if (type.equals(TensorFlowTypes.RNN_STEP.getDeclaringClass())) {
      return new RnnStep(node);
    } else if (type.equals(TensorFlowTypes.RNN_SEQUENCE.getDeclaringClass())) {
      return new RnnSequence(node);
    } else if (type.equals(TensorFlowTypes.RNN_CELL_STEP.getDeclaringClass())) {
      // Registered in tandem with the factory's arm.
      return new DenseCall(node);
    } else if (type.equals(TensorFlowTypes.REVERSE_SEQUENCE.getDeclaringClass())) {
      return new ReverseSequence(node);
    } else if (type.equals(TensorFlowTypes.CONCAT.getDeclaringClass())) {
      return new Concat(node);
    } else if (type.equals(TensorFlowTypes.FILL.getDeclaringClass())) {
      return new Fill(node);
    } else if (type.equals(TensorFlowTypes.SCATTER_ND.getDeclaringClass())) {
      return new ScatterNd(node);
    } else if (type.equals(TensorFlowTypes.ONE_HOT.getDeclaringClass())) {
      return new OneHot(node);
    } else if (type.equals(TensorFlowTypes.CONVERT_TO_TENSOR.getDeclaringClass())) {
      return new ConvertToTensor(node);
    } else if (type.equals(TensorFlowTypes.RANGE.getDeclaringClass())) {
      return new Range(node);
    } else if (type.equals(NumpyTypes.ARRAY.getDeclaringClass())
        || type.equals(NumpyTypes.COPY.getDeclaringClass())) {
      return new NpArray(node);
    } else if (type.equals(TensorFlowTypes.SIGMOID.getDeclaringClass())) {
      return new Sigmoid(node);
    } else if (type.equals(TensorFlowTypes.SOFTMAX.getDeclaringClass())) {
      return new Softmax(node);
    } else if (type.equals(TensorFlowTypes.SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass())
        || type.equals(
            TensorFlowTypes.SPARSE_SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.getDeclaringClass())) {
      return new SoftmaxCrossEntropy(node);
    } else if (type.equals(TensorFlowTypes.CAST.getDeclaringClass())) {
      return new Cast(node);
    } else if (type.equals(TensorFlowTypes.NUMPY_FUNCTION.getDeclaringClass())) {
      return new NumpyFunction(node);
    } else if (type.equals(TensorFlowTypes.PY_FUNCTION.getDeclaringClass())) {
      return new PyFunction(node);
    } else if (type.equals(TensorFlowTypes.READ_FILE.getDeclaringClass())) {
      return new ReadFile(node);
    } else if (type.equals(TensorFlowTypes.DECODE_JPEG.getDeclaringClass())) {
      return new DecodeJpeg(node);
    } else if (type.equals(TensorFlowTypes.RELU.getDeclaringClass())) {
      return new Relu(node);
    } else if (type.equals(TensorFlowTypes.REPEAT.getDeclaringClass())) {
      return new Repeat(node);
    } else if (type.equals(TensorFlowTypes.EXPAND_DIMS.getDeclaringClass())) {
      return new ExpandDims(node);
    } else if (type.equals(TensorFlowTypes.CLIP_BY_VALUE.getDeclaringClass())) {
      return new ClipByValue(node);
    } else if (type.equals(TensorFlowTypes.RSQRT.getDeclaringClass())) {
      // The elementwise-math family below closes wala/ML#739's dispatch-table gap for producer
      // delegation: each op was factory-dispatchable but unregistered here, so a generic Tensor
      // allocation from its synthetic body dead-ended the walk (the vendored LayerNormalization's
      // rsqrt/square chain is the witness).
      return new Rsqrt(node);
    } else if (type.equals(TensorFlowTypes.SQUARE.getDeclaringClass())) {
      return new Square(node);
    } else if (type.equals(TensorFlowTypes.ABS.getDeclaringClass())) {
      return new Abs(node);
    } else if (type.equals(TensorFlowTypes.SQRT.getDeclaringClass())) {
      return new Sqrt(node);
    } else if (type.equals(TensorFlowTypes.SIN.getDeclaringClass())) {
      return new Sin(node);
    } else if (type.equals(TensorFlowTypes.COS.getDeclaringClass())) {
      return new Cos(node);
    } else if (type.equals(TensorFlowTypes.EXP.getDeclaringClass())) {
      return new Exp(node);
    } else if (type.equals(TensorFlowTypes.TILE.getDeclaringClass())) {
      return new Tile(node);
    } else if (type.equals(TensorFlowTypes.EMBEDDING_LOOKUP.getDeclaringClass())) {
      return new EmbeddingLookup(node);
    } else if (type.equals(CONSTANT.getDeclaringClass())) {
      return new TensorGenerator(node) {
        @Override
        public String toString() {
          return "Manual Constant Generator";
        }

        @Override
        protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
          // If dtype is not provided, infer from the value (arg 0).
          return this.getDTypes(builder, this.getArgumentValueNumber(0));
        }

        @Override
        protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
          // If the shape argument is not provided, we infer the shape from the value (arg 0).
          return this.getShapes(builder, this.getArgumentValueNumber(0));
        }

        @Override
        protected int getShapeParameterPosition() {
          return UNDEFINED_PARAMETER_POSITION;
        }

        @Override
        protected String getShapeParameterName() {
          return "shape";
        }

        @Override
        protected int getDTypeParameterPosition() {
          return 1;
        }

        @Override
        protected String getDTypeParameterName() {
          return "dtype";
        }
      };
    } else if (type.equals(PythonTypes.SLICE_BUILTIN)) {
      return new SliceBuiltinOperation(node);
    } else if (TENSOR_ARRAY_READS.contains(type)) {
      // Producer delegation for the tensor a `tf.TensorArray` read allocates.
      return new TensorArrayRead(node);
    } else if (LOOKUP_TABLE_READS.contains(type)) {
      // Producer delegation for the tensor a `tf.lookup` table's `lookup` allocates (wala/ML#1361).
      return new LookupTableRead(node);
    } else if (type.equals(PLACEHOLDER.getDeclaringClass())) {
      return new Placeholder(node);
    } else if (type.equals(TensorFlowTypes.CONV2D_CALL.getDeclaringClass())) {
      return new Conv2DCall(node);
    } else if (type.equals(TensorFlowTypes.KERAS_APPLICATION_CALL.getDeclaringClass())) {
      // Registered in tandem with the factory's arm (wala/ML#896).
      return new KerasApplicationCall(node);
    } else if (type.equals(TensorFlowTypes.CONV1D_CALL.getDeclaringClass())) {
      // Registered in tandem with the factory's arm (wala/ML#840).
      return new Conv1DCall(node);
    } else if (type.equals(TensorFlowTypes.DENSE_CALL.getDeclaringClass())) {
      return new DenseCall(node);
    } else if (type.equals(
        TensorFlowTypes.SPARSE_CATEGORICAL_CROSSENTROPY_CALL.getDeclaringClass())) {
      // Registered in tandem with the factory's arm (wala/ML#951).
      return new SparseCategoricalCrossentropyCall(node);
    } else if (type.equals(TensorFlowTypes.GLOBAL_AVERAGE_POOLING_1D_CALL.getDeclaringClass())) {
      return new GlobalAveragePooling1DCall(node);
    } else if (isShapePreservingLayerCallType(type)) {
      // Registered in tandem with the factory's arm: an op present in one dispatch table but not
      // the other works at seeding time yet dead-ends producer delegation (wala/ML#840).
      return new ShapePreservingLayerCall(node);
    } else if (isPooling2DLayerCallType(type)) {
      // Registered in tandem with the factory's arm, like the shape-preserving group above
      // (wala/ML#840).
      return new Pooling2DCall(node);
    } else if (type.equals(TensorFlowTypes.CONV2D_TRANSPOSE_CALL.getDeclaringClass())) {
      // Registered in tandem with the factory's arm, like the pooling group above (wala/ML#840).
      return new Conv2DTransposeCall(node);
    } else if (type.equals(TensorFlowTypes.ZERO_PADDING_2D_CALL.getDeclaringClass())) {
      // Registered in tandem with the factory's arm, like the pooling group above (wala/ML#840).
      return new ZeroPadding2DCall(node);
    } else if (type.equals(TensorFlowTypes.GLOBAL_MAX_POOLING_1D_CALL.getDeclaringClass())) {
      return new GlobalMaxPoolingCall(node, GlobalMaxPoolingCall.INPUT_RANK_1D);
    } else if (type.equals(TensorFlowTypes.GLOBAL_MAX_POOLING_2D_CALL.getDeclaringClass())) {
      return new GlobalMaxPoolingCall(node, GlobalMaxPoolingCall.INPUT_RANK_2D);
    } else if (isRecurrentLayerCallType(type)) {
      return new RecurrentLayerCall(node);
    } else if (type.equals(TensorFlowTypes.BIDIRECTIONAL_LAYER_CALL.getDeclaringClass())) {
      return new BidirectionalCall(node);
    } else if (type.equals(TensorFlowTypes.CONCATENATE_LAYER_CALL.getDeclaringClass())) {
      return new ConcatenateCall(node);
    } else if (type.equals(TensorFlowTypes.KERAS_CONCATENATE.getDeclaringClass())) {
      return new KerasConcatenate(node);
    } else if (type.equals(TensorFlowTypes.EMBEDDING_WEIGHT.getDeclaringClass())) {
      // The `embeddings` weight a subclass's `super().__init__(...)` allocates.
      return new EmbeddingWeight(node);
    } else if (type.equals(TensorFlowTypes.EMBEDDING_LAYER_CALL.getDeclaringClass())) {
      return new EmbeddingCall(node);
    } else if (type.equals(TensorFlowTypes.MODEL_CALL.getDeclaringClass())) {
      return new ModelCall(node);
    } else if (type.equals(TensorFlowTypes.MODEL.getDeclaringClass())) {
      return new Model(node);
    } else if (type.equals(TensorFlowTypes.INPUT.getDeclaringClass())) {
      return new Input(node);
    } else if (type.equals(TensorFlowTypes.VAR_LEN_FEATURE.getDeclaringClass())) {
      // The SparseTensor a `tf.io.VarLenFeature` parses to is allocated in `VarLenFeature.do()`.
      // When
      // it reaches a consumer (e.g. `tf.sparse.to_dense`) through a feature dict, the points-to
      // walk
      // lands here on the allocation site rather than the `tf.io.VarLenFeature` call, so dispatch
      // the
      // generator that reads the feature's `dtype` and emits the contract shape. wala/ML#646.
      return new VarLenFeature(node);
    } else if (type.equals(TensorFlowTypes.FIXED_LEN_FEATURE.getDeclaringClass())) {
      // The dense tensor a `tf.io.FixedLenFeature` parses to is allocated in
      // `FixedLenFeature.do()`.
      // When it reaches a consumer through a feature dict (e.g. a `parse_single_example` result
      // subscripted by feature name), the points-to walk lands here on the allocation site rather
      // than the `tf.io.FixedLenFeature` call, so dispatch the generator that reads the feature's
      // `dims` (shape) and `type` (dtype). wala/ML#655.
      return new FixedLenFeature(node);
    }
    // Unregistered type: the manual-walker dispatch table doesn't know about this op, so the
    // caller will treat the null return as "no contribution" and silently lose precision on
    // anything reached through this node. The factory-side dispatch
    // (`TensorGeneratorFactory.getGeneratorBody`) may still cover this type — the two tables
    // aren't yet unified (wala/ML#469); audit both when this fires for an op we expect to model.
    // Logged at WARNING (deduplicated per type, see `WARNED_UNREGISTERED_MANUAL_TYPES`) per
    // wala/ML#468 to make the silent-skip audible without flooding logs when the same op is hit
    // many times within one analysis.
    final TypeReference unregisteredType = type;
    if (WARNED_UNREGISTERED_MANUAL_TYPES.add(unregisteredType.getName().toString())) {
      LOGGER.warning(
          () ->
              "createManualGenerator: no manual generator registered for type "
                  + unregisteredType.getName()
                  + " (first occurrence; further calls for this type are silent). Treating as"
                  + " no contribution; this is likely a wala/ML#468 / wala/ML#469 gap in the"
                  + " manual-walker dispatch table. Add a case here if this op should be"
                  + " modeled in manual-walker contexts.");
    } else {
      LOGGER.fine(
          () ->
              "createManualGenerator: no manual generator registered for type "
                  + unregisteredType.getName()
                  + " (already warned).");
    }
    return null;
  }

  /**
   * De-duplication set for the wala/ML#468 unregistered-type WARNING in {@link
   * #createManualGenerator(CGNode, PropagationCallGraphBuilder)}. Without dedup the WARNING fires
   * per call site, which on the existing test suite produces ~1500 lines per analysis run —
   * drowning the signal. Tracking already-warned type names keeps each new gap visible exactly once
   * per JVM lifetime.
   *
   * <p>Intentionally JVM-scoped (not cleared by {@link #clearCaches}): the goal is to surface each
   * gap once per JVM run, not once per analysis. Re-warning per test still floods logs because the
   * same op gets hit by many tests.
   */
  private static final Set<String> WARNED_UNREGISTERED_MANUAL_TYPES =
      Collections.synchronizedSet(new HashSet<>());
}
