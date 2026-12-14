package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.DictComprehensionComponent.Comprehension;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction.IterationSource;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.ContainerMutations;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A constant-index read of a list a comprehension builds (<a
 * href="https://github.com/wala/ML/issues/1486">wala/ML#1486</a>), as {@code a, b = [f(c) for c in
 * s]} reads it.
 *
 * <p>The front end lowers the comprehension's element to a function of the loop variable, which a
 * trampoline calls once per element of {@code s}, so the function's parameter is the join of every
 * element and the value it returns is derived from all of them. The list holds that value with no
 * position. A read at index {@code k} therefore re-derives the returned value with the parameter
 * bound to {@code s[k]} alone, as {@link DictComprehensionComponent} re-derives a dict
 * comprehension's value per key: an explicit {@link TensorGenerator.ValueBinding}, carried in every
 * memo key the derivation issues.
 *
 * <p>The re-derivation applies only where {@code s[k]} is the element the comprehension computes
 * the list's element {@code k} from: the comprehension has one {@code for} and no {@code if}, the
 * list is read only at constant indices, and every object {@code s} may be is a list or a tuple
 * holding its element at {@code k} alone, one the program does not change afterwards. It also falls
 * back where the parameter reaches the returned value through a merge or the heap. One more
 * condition is decided once the resolution converges, as for a dict comprehension: every generator
 * of the derivation consuming a value computed from the parameter read it through the binding. A
 * read that falls back, or whose derivation fails that check, reads what the read's ordinary
 * resolution reads, every element of the list.
 */
public class ListComprehensionElement extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(ListComprehensionElement.class.getName());

  /** The index read. */
  private final int index;

  /** The comprehension's element functions, each with its binding for the index. */
  private final List<Pair<Comprehension, ValueBinding>> bindings;

  /** The generator of the read's ordinary resolution, or {@code null} when it has none. */
  private final TensorGenerator fallback;

  /**
   * A recognized constant-index read of a comprehension-built list: the index and, for each of the
   * comprehension's element functions, its binding for the index.
   *
   * @param index The index read.
   * @param bindings The element functions with their bindings.
   */
  record Read(int index, List<Pair<Comprehension, ValueBinding>> bindings) {}

  /**
   * Constructs the generator of a recognized read.
   *
   * @param source The read's {@link PointsToSetVariable}.
   * @param read The recognized read.
   * @param fallback The generator of the read's ordinary resolution, or {@code null}.
   */
  ListComprehensionElement(PointsToSetVariable source, Read read, TensorGenerator fallback) {
    super(source);
    this.index = read.index();
    this.bindings = read.bindings();
    this.fallback = fallback;
  }

  /**
   * Constructs the generator a bound re-derivation runs in, anchored on the element function's
   * node.
   *
   * @param node The element function's node.
   * @param binding The binding.
   */
  private ListComprehensionElement(CGNode node, ValueBinding binding) {
    super(node);
    this.index = -1;
    this.bindings = List.of();
    this.fallback = null;
    this.bindValue(binding);
  }

  /**
   * Recognizes a constant-index read of a comprehension-built list, or returns {@code null} when
   * the read is not one, or falls back. Outside an analysis run there is no resolver to validate
   * the re-derivation at convergence (wala/ML#753), so the read falls back there too.
   *
   * @param node The node holding the read.
   * @param read The read.
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return The recognized read, or {@code null}.
   */
  static Read recognizeRead(
      CGNode node, PythonPropertyRead read, PropagationCallGraphBuilder builder) {
    if (WorklistTypeResolver.active(builder) == null
        || !(builder instanceof PythonSSAPropagationCallGraphBuilder pythonBuilder)) return null;
    IR ir = node.getIR();
    DefUse du = node.getDU();
    if (ir == null || du == null) return null;
    SymbolTable st = ir.getSymbolTable();
    Integer index = constantIndex(st, read.getMemberRef());
    if (index == null) return null;

    // The list, straight from the comprehension, with one iterable and no filter.
    int list = read.getObjectRef();
    if (!(du.getDef(list) instanceof PythonInvokeInstruction comprehension)
        || comprehension.getIterationSource() != IterationSource.COMPREHENSION
        || comprehension.getNumberOfPositionalParameters() != 3
        || !comprehension.getKeywords().isEmpty()
        || !(du.getDef(comprehension.getUse(1)) instanceof SSANewInstruction allocation)
        || !allocation.getNewSite().getDeclaredType().equals(PythonTypes.list)) return null;
    // A list read otherwise, or passed on, may be changed where its positions move.
    for (Iterator<SSAInstruction> uses = du.getUses(list); uses.hasNext(); )
      if (!(uses.next() instanceof PythonPropertyRead use)
          || use.getObjectRef() != list
          || constantIndex(st, use.getMemberRef()) == null) return null;

    int iterable = comprehension.getUse(2);
    if (!holdsElementAlone(pythonBuilder, node, iterable, index)) return null;

    List<Pair<Comprehension, ValueBinding>> bindings = new ArrayList<>();
    for (CGNode function : elementFunctions(builder, node, comprehension)) {
      Comprehension element = recognizeElement(builder, function);
      if (element == null) return null;
      ValueBinding binding =
          new ValueBinding(
              function, element.value(), node, iterable, List.of(new VerifiedPosition(index)));
      if (!DictComprehensionComponent.componentResolves(builder, binding)) return null;
      bindings.add(Pair.make(element, binding));
    }
    if (bindings.isEmpty()) return null;
    LOGGER.fine(() -> "Comprehension element " + index + " binds " + bindings + ".");
    return new Read(index, bindings);
  }

  /**
   * The non-negative integer a value number is a constant of, if any.
   *
   * @param st The symbol table.
   * @param valueNumber The value number.
   * @return The integer, or {@code null}.
   */
  private static Integer constantIndex(SymbolTable st, int valueNumber) {
    if (!st.isConstant(valueNumber)) return null;
    Object constant = st.getConstantValue(valueNumber);
    if (!(constant instanceof Integer || constant instanceof Long)) return null;
    long index = ((Number) constant).longValue();
    return index >= 0 && index <= Integer.MAX_VALUE ? (int) index : null;
  }

  /**
   * Whether every object an iterable may be is a list or a tuple holding its element at an index
   * alone: in the numbered field there, without order-free contents that a subscript at the index
   * would also read, and, for a list, one the program does not change afterwards.
   *
   * @param builder The builder.
   * @param node The node defining the iterable.
   * @param iterable The iterable.
   * @param index The index.
   * @return {@code true} iff the iterable's element at the index is its numbered field there.
   */
  private static boolean holdsElementAlone(
      PythonSSAPropagationCallGraphBuilder builder, CGNode node, int iterable, int index) {
    PointerKey key =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, iterable);
    OrdinalSet<InstanceKey> objects =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key));
    if (objects == null || objects.isEmpty()) return false;
    ContainerMutations mutations = ContainerMutations.of(builder);
    for (InstanceKey object : objects) {
      AllocationSiteInNode asin = getAllocationSiteInNode(object);
      if (asin == null) return false;
      TypeReference type = asin.concreteType().getReference();
      if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return false;
      if (type.equals(PythonTypes.list)
          && (mutations.isAppended(builder, object)
              || mutations.mayRepositionUnappended(builder, object)
              || mutations.mayHoldUnrecordedElement(builder, object))) return false;
      if (!builder.holdsExactPosition(object, index) && holdsContents(builder, asin)) return false;
    }
    return true;
  }

  /**
   * Whether a list or tuple holds anything in its order-free contents.
   *
   * @param builder The builder.
   * @param container The list or tuple.
   * @return {@code true} iff either contents field points somewhere.
   */
  private static boolean holdsContents(
      PropagationCallGraphBuilder builder, AllocationSiteInNode container) {
    for (String name :
        List.of(
            PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD,
            PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD)) {
      IField field = rootField(builder, name);
      if (field == null) continue;
      PointerKey pk = builder.getPointerKeyForInstanceField(container, field);
      if (pk == null) continue;
      OrdinalSet<InstanceKey> contents =
          excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
      if (contents != null && !contents.isEmpty()) return true;
    }
    return false;
  }

  /**
   * The root field of a name.
   *
   * @param builder The builder.
   * @param name The field's name.
   * @return The field, or {@code null} when the class hierarchy resolves none.
   */
  private static IField rootField(PropagationCallGraphBuilder builder, String name) {
    return builder
        .getClassHierarchy()
        .resolveField(
            FieldReference.findOrCreate(
                PythonTypes.Root, Atom.findOrCreateAsciiAtom(name), PythonTypes.Root));
  }

  /**
   * The element functions a comprehension calls in its node's context: the nodes of the code bodies
   * its function value may be that the trampolines its call reaches call. A function's other nodes,
   * for other contexts of the enclosing function, compute other contexts' elements.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param node The node holding the comprehension.
   * @param comprehension The comprehension's call.
   * @return The functions' nodes; empty when the function value is no code body or none is reached.
   */
  private static List<CGNode> elementFunctions(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction comprehension) {
    PointerKey key =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, comprehension.getUse(0));
    OrdinalSet<InstanceKey> functions =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key));
    List<CGNode> ret = new ArrayList<>();
    if (functions == null) return ret;
    Set<MethodReference> bodies = new HashSet<>();
    for (InstanceKey object : functions) {
      IClass type = object.concreteType();
      IMethod body = type == null ? null : type.getMethod(AstMethodReference.fnSelector);
      if (body == null) return List.of();
      bodies.add(body.getReference());
    }
    CallGraph cg = builder.getCallGraph();
    for (CGNode trampoline : cg.getPossibleTargets(node, comprehension.getCallSite()))
      for (Iterator<CGNode> callees = cg.getSuccNodes(trampoline); callees.hasNext(); ) {
        CGNode callee = callees.next();
        if (bodies.contains(callee.getMethod().getReference()) && !ret.contains(callee))
          ret.add(callee);
      }
    return ret;
  }

  /**
   * Recognizes an element function: its loop variable, its first parameter, reaches the one value
   * it returns through no merge and no heap write.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param function The element function's node.
   * @return The element function as a {@link Comprehension}, its value the parameter and its
   *     written value the returned one, or {@code null}.
   */
  private static Comprehension recognizeElement(
      PropagationCallGraphBuilder builder, CGNode function) {
    IR ir = function.getIR();
    DefUse du = function.getDU();
    if (ir == null || du == null || ir.getNumberOfParameters() < 2) return null;
    // The function object is the first parameter; the loop variable is the next.
    int parameter = ir.getParameter(1);
    // A `None` the function returns, as its implicit return does, holds no element of a tensor.
    SymbolTable st = ir.getSymbolTable();
    int returned = -1;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction instanceof SSAReturnInstruction ret
          && ret.getNumberOfUses() > 0
          && !st.isNullConstant(ret.getUse(0))) {
        if (returned >= 0) return null;
        returned = ret.getUse(0);
      }
    if (returned < 0) return null;
    Set<Integer> dependents = DictComprehensionComponent.dependents(du, parameter);
    if (DictComprehensionComponent.reachesThroughMerge(du, returned, dependents)
        || DictComprehensionComponent.storesIntoHeap(builder, function, du, dependents, null))
      return null;
    return new Comprehension(function, -1, parameter, returned, -1, dependents);
  }

  /**
   * Whether every binding this read relies on applied, so its reading is its re-derivation's: an
   * analysis is running, and its resolver declined none of them. A read whose binding was declined
   * reads its fallback, which the engine does not pin, so the read's ordinary dataflow stands, per
   * calling context as before.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return {@code true} iff every binding applied.
   */
  boolean appliesBindings(PropagationCallGraphBuilder builder) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null) return false;
    for (Pair<Comprehension, ValueBinding> pair : this.bindings)
      if (engine.isBindingDeclined(pair.snd)) return false;
    return true;
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: its fields are set at construction and never changed.
   */
  @Override
  protected ListComprehensionElement clone() throws CloneNotSupportedException {
    return (ListComprehensionElement) super.clone();
  }

  @Override
  protected Object operationDiscriminator() {
    return this.index;
  }

  @Override
  protected ShapeResult getShapeResult(PropagationCallGraphBuilder builder) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null) return this.fallbackShapeResult(builder);
    ShapeResult ret = ShapeResult.bottom();
    for (Pair<Comprehension, ValueBinding> pair : this.bindings) {
      Comprehension element = pair.fst;
      ValueBinding binding = pair.snd;
      this.registerCheck(engine, element, binding, "shape-eval");
      if (engine.isBindingDeclined(binding)) return this.fallbackShapeResult(builder);
      ListComprehensionElement bound = new ListComprehensionElement(element.node(), binding);
      ret = ret.union(bound.getShapeResult(builder, element.node(), element.stored(), false));
    }
    return ret;
  }

  /**
   * The shapes of the read's ordinary resolution: every element of the list.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return The shapes, or unknown when the read has no ordinary generator.
   */
  private ShapeResult fallbackShapeResult(PropagationCallGraphBuilder builder) {
    return this.fallback == null
        ? ShapeResult.unknown()
        : memoizedShapeResult(builder, this.fallback);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return this.getShapeResult(builder).toLegacy();
  }

  /**
   * {@inheritDoc}
   *
   * <p>A read has no dtype argument, so its dtypes are its re-derivation's alone.
   */
  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    return this.getDefaultDTypes(builder);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
    if (engine == null) return this.fallbackDTypes(builder);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (Pair<Comprehension, ValueBinding> pair : this.bindings) {
      Comprehension element = pair.fst;
      ValueBinding binding = pair.snd;
      this.registerCheck(engine, element, binding, "dtype-eval");
      if (engine.isBindingDeclined(binding)) return this.fallbackDTypes(builder);
      ListComprehensionElement bound = new ListComprehensionElement(element.node(), binding);
      Set<DType> dtypes = bound.getDTypes(builder, element.node(), element.stored());
      if (dtypes == null) return EnumSet.of(DType.UNKNOWN);
      ret.addAll(dtypes);
    }
    return ret;
  }

  /**
   * The dtypes of the read's ordinary resolution: every element of the list.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @return The dtypes, or {@link DType#UNKNOWN} when the read has no ordinary generator.
   */
  private Set<DType> fallbackDTypes(PropagationCallGraphBuilder builder) {
    return this.fallback == null
        ? EnumSet.of(DType.UNKNOWN)
        : memoizedDTypes(builder, this.fallback);
  }

  /**
   * Registers the convergence check of a binding this read's evaluation relies on, as {@link
   * DictComprehensionComponent} does.
   *
   * @param engine The active resolver.
   * @param element The element function.
   * @param binding The binding.
   * @param tag The evaluation's memo tag, naming the root query to re-evaluate on a decline.
   */
  private void registerCheck(
      WorklistTypeResolver engine, Comprehension element, ValueBinding binding, String tag) {
    engine.registerBindingCheck(
        binding,
        resolver -> DictComprehensionComponent.appliesBinding(resolver, element, binding),
        Pair.make(tag, evaluationKey(this)));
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
