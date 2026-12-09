package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.util.Util.findDefinition;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;

/**
 * A generator for tensors created by {@code tf.data.Dataset} transformations.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class DatasetGenerator extends TensorGenerator implements TupleElementProvider {

  /**
   * The receiver this view is fixed to ({@link #overReceiver}), or {@code null} to resolve it from
   * the call.
   */
  private TensorGenerator receiver;

  protected DatasetGenerator(PointsToSetVariable source) {
    super(source);
  }

  protected DatasetGenerator(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: {@link #overReceiver} replaces only the copy's receiver.
   */
  @Override
  protected DatasetGenerator clone() throws CloneNotSupportedException {
    return (DatasetGenerator) super.clone();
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
   * By default, dataset transformations inherit the element shapes of the dataset they are called
   * on (the receiver). This method looks up the receiver dataset and infers shapes from it.
   *
   * @param builder the propagation call graph builder used for the analysis
   * @return a set of possible element shapes, or an empty set if unknown
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    // A view fixed to one receiver reads that receiver's element alone (wala/ML#1207).
    if (this.receiver != null) {
      Set<List<Dimension<?>>> shapes = memoizedShapeResult(builder, this.receiver).toLegacy();
      return shapes == null || shapes.isEmpty() ? null : shapes;
    }
    // For dataset transformations, default to shapes of the input dataset (the receiver).
    // The receiver is 'self' (arg0 in IR).
    OrdinalSet<InstanceKey> receiverPTS = this.receiverPointsToSet(builder);
    if (receiverPTS != null && !receiverPTS.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, receiverPTS);
      // An API-produced dataset receiver's elements are tensors by construction, so an empty
      // resolution here means the upstream element shape did not resolve, not that the elements
      // are non-tensors. The default-mode delegation walk flattens an all-unknown union to ⊥ (the
      // wala/ML#718 resolvable-subset contract keeps the unknown remainder only in exact mode),
      // which without this floor kills the whole transformation chain at its first unresolved
      // hop: ⊥ shapes compose with any resolved dtype to no types at all (wala/ML#776). The
      // modeled-producer gate keeps a receiver with no synthetic-`do` allocation (e.g. the
      // import-block `Dataset` singleton reached by the illegal direct construction in
      // `tf2_test_dataset3.py`) at ⊥.
      if ((shapes == null || shapes.isEmpty()) && hasModeledProducer(receiverPTS)) return null;
      return shapes;
    }
    return null;
  }

  /**
   * Returns whether any member of the given points-to set is allocated in a synthetic {@code do}
   * method, i.e., was produced by a modeled dataset API rather than reached some other way (such as
   * the import-block class singleton).
   *
   * @param pointsToSet The receiver's points-to set.
   * @return {@code true} iff some member's allocation node is a {@code do} method.
   */
  private static boolean hasModeledProducer(OrdinalSet<InstanceKey> pointsToSet) {
    for (InstanceKey ik : pointsToSet) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin != null && asin.getNode().getMethod().getName().toString().equals(DO_METHOD_NAME)) {
        return true;
      }
    }
    return false;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // A view fixed to one receiver reads that receiver's element alone (wala/ML#1207).
    if (this.receiver != null) {
      Set<DType> dTypes = memoizedDTypes(builder, this.receiver);
      return dTypes == null || dTypes.isEmpty() ? EnumSet.of(DType.UNKNOWN) : dTypes;
    }
    // For dataset transformations, default to dtypes of the input dataset (the receiver).
    OrdinalSet<InstanceKey> receiverPTS = this.receiverPointsToSet(builder);
    if (receiverPTS != null && !receiverPTS.isEmpty()) {
      Set<DType> dTypes = this.getDTypesOfValue(builder, receiverPTS);
      // The dtype counterpart of the shape floor above: ⊥ on one axis must pair with ⊥ on the
      // other, so an unresolved element dtype degrades to UNKNOWN (⊤) rather than emptying the
      // set, under the same modeled-producer gate (wala/ML#776).
      if ((dTypes == null || dTypes.isEmpty()) && hasModeledProducer(receiverPTS))
        return EnumSet.of(DType.UNKNOWN);
      return dTypes == null ? EnumSet.of(DType.UNKNOWN) : dTypes;
    }
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A transformation whose element follows its receiver's yields only tuples where every
   *     receiver does; any other transformation is not known to.
   */
  @Override
  public boolean yieldsOnlyTuples(PropagationCallGraphBuilder builder) {
    if (!this.elementFollowsReceiver()) return false;
    // Every dataset the receiver may be, or the one a view is fixed to: the first that resolves,
    // which `receivers` falls back to, says nothing of the others.
    List<TensorGenerator> receivers = this.getReceiverGenerators(builder);
    if (receivers == null) {
      TensorGenerator fixed = this.getFixedReceiver();
      if (fixed == null) return false;
      receivers = List.of(fixed);
    }
    if (receivers.isEmpty()) return false;
    for (TensorGenerator receiver : receivers)
      if (!(receiver instanceof TupleElementProvider tep && tep.yieldsOnlyTuples(builder)))
        return false;
    return true;
  }

  @Override
  public boolean yieldsTuple(PropagationCallGraphBuilder builder) {
    List<TensorGenerator> receivers = this.receivers(builder);
    if (receivers.isEmpty()) return false;
    for (TensorGenerator receiver : receivers)
      if (!(receiver instanceof TupleElementProvider tep && tep.yieldsTuple(builder))) return false;
    return true;
  }

  /**
   * The receivers this transformation's element follows: the one this view is fixed to, every
   * dataset the receiver may be ({@link #getReceiverGenerators}), or, when those do not all
   * resolve, the first that does.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The receivers' generators, empty when none resolves.
   */
  private List<TensorGenerator> receivers(PropagationCallGraphBuilder builder) {
    List<TensorGenerator> receivers = this.getReceiverGenerators(builder);
    if (receivers != null && !receivers.isEmpty()) return receivers;
    TensorGenerator receiver = this.getReceiverGenerator(builder);
    return receiver == null ? List.of() : List.of(receiver);
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForIndex(PropagationCallGraphBuilder builder, int index) {
    TensorGenerator receiver = getReceiverGenerator(builder);
    if (receiver instanceof TupleElementProvider tep) {
      return tep.getShapesForIndex(builder, index);
    }
    return this.getShapes(builder);
  }

  @Override
  public Set<DType> getDTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    TensorGenerator receiver = getReceiverGenerator(builder);
    if (receiver instanceof TupleElementProvider tep) {
      return tep.getDTypesForIndex(builder, index);
    }
    return this.getDTypes(builder);
  }

  @Override
  public boolean resolvesPath(PropagationCallGraphBuilder builder, List<Object> path) {
    TensorGenerator receiver = getReceiverGenerator(builder);
    return receiver instanceof TupleElementProvider tep && tep.resolvesPath(builder, path);
  }

  @Override
  public boolean isStructureAt(PropagationCallGraphBuilder builder, List<Object> path) {
    // A receiver that may be several datasets has a structure at the path only where each of them
    // does; where they disagree, the component is either, which a reader of its parts marks.
    List<TensorGenerator> receivers = this.receivers(builder);
    if (receivers.isEmpty()) return false;
    for (TensorGenerator receiver : receivers)
      if (!(receiver instanceof TupleElementProvider tep && tep.isStructureAt(builder, path)))
        return false;
    return true;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A receiver that may be several datasets declares a length at the path only where each
   *     of them declares the same one; where they disagree, or one declares none, the component may
   *     be either, so none is declared.
   */
  @Override
  public OptionalInt declaredArity(PropagationCallGraphBuilder builder, List<Object> path) {
    List<TensorGenerator> receivers = this.receivers(builder);
    if (receivers.isEmpty()) return OptionalInt.empty();
    int ret = -1;
    for (TensorGenerator receiver : receivers) {
      if (!(receiver instanceof TupleElementProvider tep)) return OptionalInt.empty();
      OptionalInt arity = tep.declaredArity(builder, path);
      if (arity.isEmpty() || (ret >= 0 && ret != arity.getAsInt())) return OptionalInt.empty();
      ret = arity.getAsInt();
    }
    return OptionalInt.of(ret);
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForPath(
      PropagationCallGraphBuilder builder, List<Object> path) {
    TensorGenerator receiver = getReceiverGenerator(builder);
    if (receiver instanceof TupleElementProvider tep) return tep.getShapesForPath(builder, path);
    return this.getShapes(builder);
  }

  @Override
  public Set<DType> getDTypesForPath(PropagationCallGraphBuilder builder, List<Object> path) {
    TensorGenerator receiver = getReceiverGenerator(builder);
    if (receiver instanceof TupleElementProvider tep) return tep.getDTypesForPath(builder, path);
    return this.getDTypes(builder);
  }

  @Override
  public Set<TensorType> getTensorTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    Set<List<Dimension<?>>> shapes = this.getShapesForIndex(builder, index);
    Set<DType> dTypes = this.getDTypesForIndex(builder, index);

    Set<TensorType> ret = HashSetFactory.make();

    // Null shapes signal "unknown per-index shape" (⊤). Emit one ⊤-shaped TensorType per dtype
    // rather than falling through to the aggregate {@code getTensorTypes}, which would silently
    // leak sibling fields' shapes. See wala/ML#396.
    if (shapes == null) {
      for (DType dtype : dTypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), null));
      return ret;
    }

    for (List<Dimension<?>> dimensionList : shapes)
      for (DType dtype : dTypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), dimensionList));

    return ret;
  }

  /**
   * Resolves the receiver (the dataset this one is derived from) to a {@link TensorGenerator}: the
   * receiver this view is fixed to ({@link #overReceiver}), if any, and otherwise the first member
   * of the receiver's points-to set that resolves; {@link #getReceiverGenerators} resolves them
   * all.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The generator for the receiver dataset, or {@code null} if it cannot be resolved.
   */
  public TensorGenerator getReceiverGenerator(PropagationCallGraphBuilder builder) {
    if (this.receiver != null) return this.receiver;
    OrdinalSet<InstanceKey> receiverPTS = this.receiverPointsToSet(builder);
    if (receiverPTS != null && !receiverPTS.isEmpty()) {
      for (InstanceKey valueIK : receiverPTS) {
        TensorGenerator generator = receiverGenerator(builder, valueIK);
        if (generator != null) return generator;
      }
    }
    return null;
  }

  /**
   * Resolves every dataset the receiver may be to its {@link TensorGenerator}, where {@link
   * #getReceiverGenerator} resolves the first: a transformation applied to {@code a if flag else b}
   * has a receiver that is either dataset, and its element is the join of the two (wala/ML#1009).
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The receivers' generators, without duplicates, or {@code null} when this view is fixed
   *     to one receiver, the receiver has no member, or a member does not resolve.
   */
  public List<TensorGenerator> getReceiverGenerators(PropagationCallGraphBuilder builder) {
    if (this.receiver != null) return null;
    OrdinalSet<InstanceKey> receiverPTS = this.receiverPointsToSet(builder);
    if (receiverPTS == null || receiverPTS.isEmpty()) return null;
    List<TensorGenerator> ret = new ArrayList<>();
    for (InstanceKey valueIK : receiverPTS) {
      TensorGenerator generator = receiverGenerator(builder, valueIK);
      if (generator == null) return null;
      if (!ret.contains(generator)) ret.add(generator);
    }
    return ret;
  }

  /**
   * Whether this transformation's element is its receiver's element, transformed per component
   * through {@link #getReceiverGenerator}, so that it applies to each dataset the receiver may be
   * on its own ({@link #overReceiver}). A pass-through transformation ({@code shuffle}, {@code
   * prefetch}, {@code repeat}, ...) and a batch are; a transformation building its own element
   * ({@code map}, {@code zip}, {@code enumerate}) or a source is not.
   *
   * @return {@code true} iff the element follows the receiver's.
   */
  public boolean elementFollowsReceiver() {
    return this.getClass() == DatasetGenerator.class;
  }

  /**
   * Whether this transformation passes its receiver through: its element is its receiver's,
   * unchanged, and it never ends a receiver that never ends, so the walks above a dataset ({@link
   * #upstreamIsInfinite}, {@link #upstreamRepeat}) and the factory's unwrapping of a subscripted
   * element look through it. A plain pass-through ({@code shuffle}, {@code prefetch}, {@code
   * repeat}, ...) does, and so does a {@code filter}, though how many elements it keeps is not
   * counted (wala/ML#1237).
   *
   * @return {@code true} iff the transformation passes its receiver through.
   */
  public boolean passesReceiverThrough() {
    return this.getClass() == DatasetGenerator.class;
  }

  /** How deep {@link #spread} follows a chain of transformations. */
  static final int SPREAD_DEPTH = 16;

  /**
   * One dataset spread over its receivers: each transformation whose element follows a receiver
   * that may be several datasets applied to each of them on its own ({@link #overReceiver}),
   * through a chain of such transformations, so that {@code (a if flag else b).shuffle(4).batch(2)}
   * is the batch of the shuffle of {@code a} and that of {@code b}.
   *
   * @param builder The propagation call graph builder.
   * @param generator The dataset's generator.
   * @param path The transformations the chain has passed through to reach the given one.
   * @return The datasets, the given one alone when it is not spread, or {@code null} when the chain
   *     reaches a transformation again or is deeper than {@link #SPREAD_DEPTH}.
   */
  static List<TensorGenerator> spread(
      PropagationCallGraphBuilder builder, TensorGenerator generator, List<TensorGenerator> path) {
    if (!(generator instanceof DatasetGenerator dg && dg.elementFollowsReceiver()))
      return List.of(generator);
    if (path.contains(generator) || path.size() >= SPREAD_DEPTH) return null;
    List<TensorGenerator> receivers = dg.getReceiverGenerators(builder);
    if (receivers == null || receivers.isEmpty()) return List.of(generator);
    path.add(generator);
    List<TensorGenerator> spreadReceivers = new ArrayList<>();
    for (TensorGenerator receiver : receivers) {
      List<TensorGenerator> parts = spread(builder, receiver, path);
      if (parts == null) return null; // Abandons the whole spread, so the path is not reused.
      for (TensorGenerator part : parts)
        if (!spreadReceivers.contains(part)) spreadReceivers.add(part);
    }
    path.remove(path.size() - 1);
    if (spreadReceivers.size() <= 1) return List.of(generator);
    List<TensorGenerator> ret = new ArrayList<>();
    for (TensorGenerator receiver : spreadReceivers) ret.add(dg.overReceiver(receiver));
    return ret;
  }

  /**
   * This transformation applied to the given receiver alone, one of {@link #getReceiverGenerators}.
   *
   * @param receiver The receiver's generator.
   * @return A view of this generator whose receiver is the given one.
   */
  public DatasetGenerator overReceiver(TensorGenerator receiver) {
    DatasetGenerator ret = (DatasetGenerator) this.copy();
    ret.receiver = receiver;
    VIEWS.get()[0]++;
    return ret;
  }

  /** How many views the current thread has made ({@link #overReceiver}). */
  private static final ThreadLocal<long[]> VIEWS = ThreadLocal.withInitial(() -> new long[1]);

  /**
   * How many views the current thread has made ({@link #overReceiver}). A view's queries are keyed
   * by its receiver's identity ({@link #operationDiscriminator}), so a computation that made one
   * read queries no later computation reads again.
   *
   * @return The count.
   */
  static long viewsOnThread() {
    return VIEWS.get()[0];
  }

  /**
   * The receiver this view is fixed to ({@link #overReceiver}).
   *
   * @return The receiver's generator, or {@code null} when this is no view.
   */
  protected TensorGenerator getFixedReceiver() {
    return this.receiver;
  }

  /**
   * The generator of a receiver allocation.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @param valueIK A member of the receiver's points-to set.
   * @return The generator, or {@code null} if the member is not an allocation or does not resolve
   *     to one.
   */
  static TensorGenerator receiverGenerator(
      PropagationCallGraphBuilder builder, InstanceKey valueIK) {
    AllocationSiteInNode asin;
    try {
      asin = getAllocationSiteInNode(valueIK);
    } catch (IllegalArgumentException e) {
      // A key that is not an allocation, such as a client-only static shape key, has no generator.
      return null;
    }
    if (asin == null) return null;
    // A mapped-dataset receiver is allocated in `map.do()` as a generic `Dataset`, so the default
    // dispatch below would resolve it to a plain `DatasetGenerator` that inherits from `map.do()`'s
    // own receiver (the upstream base), dropping `map_func`'s return. Resolve it to a
    // `DatasetMapGenerator` reading the `element` field off this receiver instance so the mapped
    // type survives a downstream pass-through transform. wala/ML#649.
    if (asin.getNode()
        .getMethod()
        .getDeclaringClass()
        .getReference()
        .equals(TensorFlowTypes.DATASET_MAP_TYPE)) {
      return new DatasetMapGenerator(asin.getNode(), asin);
    }
    // A dataset is allocated in a library summary or in a program subclass's synthetic
    // constructor, whose allocating locals have implicit pointer keys, so its generator is the
    // allocating node's own. The builder's own allocations in program nodes, such as the fresh
    // keys at an operator or a list operation's result, never have a dataset type; an allocator
    // that gives one a dataset type must revisit this.
    return createManualGenerator(asin.getNode(), builder);
  }

  /**
   * The points-to set of the dataset this one is derived from: the receiver of the summary that
   * made it.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The receiver's points-to set, or {@code null} when it does not resolve.
   */
  protected OrdinalSet<InstanceKey> receiverPointsToSet(PropagationCallGraphBuilder builder) {
    return this.getArgumentPointsToSet(builder, RECEIVER_PARAMETER_POSITION, SELF);
  }

  @Override
  public boolean equals(Object obj) {
    return super.equals(obj) && this.receiver == ((DatasetGenerator) obj).receiver;
  }

  @Override
  public int hashCode() {
    return 31 * super.hashCode() + System.identityHashCode(this.receiver);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A view fixed to one receiver ({@link #overReceiver}) is keyed on that receiver, by
   *     identity as {@link #equals} compares it, so views over different receivers, and the view
   *     and its unfixed original, never share a memoized result. Today every memoized read of a
   *     view reads the union of its receivers and so agrees across them; the key keeps that true
   *     once a whole-element read honors the fixed receiver.
   */
  @Override
  protected Object operationDiscriminator() {
    return this.receiver == null
        ? super.operationDiscriminator()
        : new FixedReceiver(this.receiver);
  }

  /**
   * The receiver a view is fixed to, compared by identity.
   *
   * @param receiver The receiver.
   */
  private record FixedReceiver(TensorGenerator receiver) {
    @Override
    public boolean equals(Object obj) {
      return obj instanceof FixedReceiver other && this.receiver == other.receiver;
    }

    @Override
    public int hashCode() {
      return System.identityHashCode(this.receiver);
    }
  }

  /**
   * The key of a dataset's sizes among the resolver's tracked computations.
   *
   * @param dataset The dataset generator's evaluation key, with its binding.
   */
  private record DatasetSizesKey(Object dataset) {}

  /**
   * The sizes of this dataset, as {@link #getDatasetSizes} computes them, for a read from another
   * generator or from this one's own shapes. Each dataset asks its receivers' generators for their
   * sizes, so computed at every read a chain of transformations is walked once per path through its
   * receivers' instances, a number that multiplies at every transformation whose receiver holds
   * more than one (wala/ML#1272). While an analysis resolves for the builder, the sizes are instead
   * computed once for as long as the queries the computation read keep their values ({@link
   * WorklistTypeResolver#tracked}).
   *
   * <p>The sizes are computed at the read when no analysis resolves; for a view fixed to one
   * receiver ({@link #overReceiver}), which is keyed by the receiver's identity, so nothing would
   * ask for its sizes again; and when this generator reads a composed call's arguments, since the
   * computation may then answer for the frame it is asked in.
   *
   * <p>A read made while a generator guard is in progress on the thread ({@link
   * #guardsInProgress}), such as one from a function that branches on a rank, reads and keeps the
   * sizes as any other does. Computed at every such read, they were again computed once per path
   * (wala/ML#1299). A guard's decision is what can make a computation answer for the frame it is
   * asked in, so a computation begun inside a guard is kept only when no guard decided what it did
   * ({@link #answeredForAnyFrame}). A computation that did not answer for itself alone ({@link
   * #answeredForItself}) is not kept either.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The possible dataset sizes, in a set of the caller's own; empty if unknown.
   */
  final Set<Long> readDatasetSizes(PropagationCallGraphBuilder builder) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null || this.receiver != null || this.getComposedArguments() != null)
      return this.computeDatasetSizes(builder);
    BooleanSupplier storable = answeredForAnyFrame();
    @SuppressWarnings("unchecked")
    Set<Long> sizes =
        (Set<Long>)
            engine.tracked(
                new DatasetSizesKey(this.boundKey(evaluationKey(this))),
                () -> {
                  Set<Long> computed = this.computeDatasetSizes(builder);
                  return computed == null
                      ? null
                      : Collections.unmodifiableSet(HashSetFactory.make(computed));
                },
                storable);
    return sizes == null ? null : HashSetFactory.make(sizes);
  }

  /**
   * Computes this dataset's sizes for {@link #readDatasetSizes}, counting the computation.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return The sizes {@link #getDatasetSizes} gives.
   */
  private Set<Long> computeDatasetSizes(PropagationCallGraphBuilder builder) {
    synchronized (SIZE_COMPUTATIONS) {
      SIZE_COMPUTATIONS.computeIfAbsent(builder, b -> new AtomicLong()).incrementAndGet();
    }
    return this.getDatasetSizes(builder);
  }

  /**
   * How many times a dataset's sizes were computed for a read per builder, for tests that a chain
   * of datasets is not walked once per path through it. The counts hold nothing of the builder, so
   * its entry expires with it.
   */
  private static final Map<PropagationCallGraphBuilder, AtomicLong> SIZE_COMPUTATIONS =
      new WeakHashMap<>();

  /**
   * How many times a dataset's sizes were computed for a read of them for a builder.
   *
   * @param builder The builder.
   * @return The count.
   */
  static long sizeComputations(PropagationCallGraphBuilder builder) {
    synchronized (SIZE_COMPUTATIONS) {
      AtomicLong count = SIZE_COMPUTATIONS.get(builder);
      return count == null ? 0 : count.get();
    }
  }

  /**
   * Retrieves the sizes (number of elements) of the dataset represented by this generator. By
   * default, it recursively queries the receiver (the dataset this one is derived from).
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return A set of possible dataset sizes, or an empty set if unknown.
   */
  public Set<Long> getDatasetSizes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> receiverPTS = this.receiverPointsToSet(builder);
    if (receiverPTS != null && !receiverPTS.isEmpty()) {
      Set<Long> ret = HashSetFactory.make();
      for (InstanceKey valueIK : receiverPTS) {
        if (getAllocationSiteInNode(valueIK) != null) {
          AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
          int vn = findDefinition(asin.getNode(), asin);
          if (vn > 0) {
            PointerKey pk =
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(asin.getNode(), vn);
            PointsToSetVariable var = null;
            if (!builder.getPropagationSystem().isImplicit(pk)) {
              var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
            }
            TensorGenerator generator = null;
            if (var != null) {
              generator = TensorGeneratorFactory.getGenerator(var, builder);
            } else {
              generator = createManualGenerator(asin.getNode(), builder);
            }

            if (generator instanceof DatasetGenerator
                && !generator.getClass().equals(this.getClass())) {
              ret.addAll(((DatasetGenerator) generator).readDatasetSizes(builder));
            }
          }
        }
      }
      return ret;
    }
    return Collections.emptySet();
  }

  /**
   * Returns {@code true} iff the upstream dataset chain is guaranteed to be infinite &mdash; i.e.,
   * the nearest finite-ness-affecting ancestor is {@code .repeat()} rather than {@code .take(N)} or
   * a finite source.
   *
   * <p>Walks upstream via {@link #getReceiverGenerator}, only following the transformations that
   * pass their receiver through ({@link #passesReceiverThrough}: the plain pass-through layer the
   * factory creates for shuffle/map/repeat/prefetch/etc., see {@code TensorGeneratorFactory}'s
   * dispatch for {@link TensorFlowTypes#DATASET_REPEAT_TYPE} and friends, and {@code filter}). Each
   * visited generator's invoke instruction is inspected by resolving the call's callees and
   * checking the declaring class of each callee. The walk terminates at:
   *
   * <ul>
   *   <li>The first {@link TensorFlowTypes#DATASET_REPEAT_TYPE} callee &rarr; returns {@code true}
   *       (upstream is infinite; partial batches impossible downstream).
   *   <li>The first {@link TensorFlowTypes#DATASET_TAKE_TYPE} callee &rarr; returns {@code false}
   *       (take bounds an infinite stream to finite; partial batches possible).
   *   <li>A specific subclass of {@link DatasetGenerator} (e.g., {@link
   *       DatasetFromTensorSlicesGenerator}, {@link DatasetBatchGenerator}) or a {@code null}
   *       receiver &rarr; returns {@code false} (finite source; partial batches possible).
   * </ul>
   *
   * <p>Used by {@link DatasetBatchGenerator} to suppress spurious partial-batch shape siblings when
   * the upstream chain can't produce partial batches at runtime (e.g., {@code
   * from_tensor_slices(...).repeat().shuffle().batch(256)} &mdash; Python runtime only ever yields
   * the full batch shape; see verification in the plan).
   *
   * @param builder The propagation call graph builder used for call-graph and PA lookups.
   * @return {@code true} iff the nearest finite-ness-affecting upstream op is {@code .repeat()}.
   */
  protected boolean upstreamIsInfinite(PropagationCallGraphBuilder builder) {
    TensorGenerator up = this.getReceiverGenerator(builder);
    while (up instanceof DatasetGenerator dg && dg.passesReceiverThrough()) {
      TypeReference declaring = upstreamOpClass(dg, builder);
      if (declaring != null) {
        if (declaring.equals(TensorFlowTypes.DATASET_REPEAT_TYPE)) return true;
        if (declaring.equals(TensorFlowTypes.DATASET_TAKE_TYPE)) return false;
      }
      up = dg.getReceiverGenerator(builder);
    }
    return false;
  }

  /** How the nearest {@code repeat} above a dataset repeats; see {@link #upstreamRepeat}. */
  enum UpstreamRepeat {
    /** No {@code repeat} is above the dataset, through plain pass-throughs. */
    NONE,
    /** A {@code repeat} whose count is omitted, {@code None} or {@code -1}: it never ends. */
    ENDLESS,
    /** A {@code repeat} with any other count, or one that does not resolve. */
    COUNTED
  }

  /** The position of {@code repeat}'s {@code count} argument, excluding the receiver. */
  private static final int REPEAT_COUNT_PARAMETER_POSITION = 0;

  /** The keyword name of {@code repeat}'s {@code count} argument. */
  private static final String REPEAT_COUNT_PARAMETER_NAME = "count";

  /**
   * The nearest {@code repeat} above this dataset, walking the pass-throughs as {@link
   * #upstreamIsInfinite} does, and whether it repeats without end (wala/ML#1216). Unlike that walk,
   * this one reads the {@code repeat}'s count, since a {@code repeat} with a count ends.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return {@link UpstreamRepeat#NONE} when the walk meets no {@code repeat}, else how it repeats.
   */
  UpstreamRepeat upstreamRepeat(PropagationCallGraphBuilder builder) {
    TensorGenerator up = this.getReceiverGenerator(builder);
    while (up instanceof DatasetGenerator dg && dg.passesReceiverThrough()) {
      TypeReference declaring = upstreamOpClass(dg, builder);
      if (declaring != null && declaring.equals(TensorFlowTypes.DATASET_REPEAT_TYPE))
        return dg.repeatsWithoutEnd(builder) ? UpstreamRepeat.ENDLESS : UpstreamRepeat.COUNTED;
      up = dg.getReceiverGenerator(builder);
    }
    return UpstreamRepeat.NONE;
  }

  /**
   * Whether this {@code repeat} repeats without end: its count is omitted, or every value it may be
   * is {@code None} or {@code -1}.
   *
   * @param builder The propagation call graph builder used for analysis.
   * @return {@code true} iff so; {@code false} for any other count, or one that does not resolve.
   */
  private boolean repeatsWithoutEnd(PropagationCallGraphBuilder builder) {
    if (Boolean.FALSE.equals(
        this.isArgumentSyntacticallySupplied(
            builder, REPEAT_COUNT_PARAMETER_POSITION, REPEAT_COUNT_PARAMETER_NAME))) return true;
    OrdinalSet<InstanceKey> counts =
        this.getArgumentPointsToSet(
            builder, REPEAT_COUNT_PARAMETER_POSITION, REPEAT_COUNT_PARAMETER_NAME);
    if (counts == null || counts.isEmpty()) return false;
    for (InstanceKey count : counts) {
      if (!(count instanceof ConstantKey<?> constant)) return false;
      Object value = constant.getValue();
      if (value != null && !(value instanceof Number n && n.longValue() == -1)) return false;
    }
    return true;
  }

  /**
   * Identifies the dataset operation this generator represents. Prefers the invoke instruction's
   * callee declaring class when the generator has a points-to source; falls back to the generator's
   * CG node's method-declaring class for manual (node-only) generators produced by {@link
   * DatasetGenerator#getReceiverGenerator} when the upstream PK was implicit and {@code
   * createManualGenerator} was used.
   *
   * @param dg The upstream generator to identify.
   * @param builder The propagation call graph builder.
   * @return The {@link TypeReference} of the dataset op (e.g., {@code Ltensorflow/data/repeat}), or
   *     {@code null} if neither path yields one.
   */
  private static TypeReference upstreamOpClass(
      DatasetGenerator dg, PropagationCallGraphBuilder builder) {
    PythonInvokeInstruction invoke = dg.getInvokeInstruction();
    if (invoke != null) {
      for (CGNode callee :
          builder.getCallGraph().getPossibleTargets(dg.getNode(), invoke.getCallSite())) {
        TypeReference declaring = callee.getMethod().getReference().getDeclaringClass();
        // Return the first callee's declaring class; dispatch is typically unique for these ops.
        return declaring;
      }
    }
    // Fall back to the node's method declaring class. For manual generators produced from a
    // synthetic method's allocation site (e.g., `tensorflow.data.repeat.do`), the node's method
    // IS the op.
    CGNode node = dg.getNode();
    if (node != null) {
      return node.getMethod().getDeclaringClass().getReference();
    }
    return null;
  }
}
