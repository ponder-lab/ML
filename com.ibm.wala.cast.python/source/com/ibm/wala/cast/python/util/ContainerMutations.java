package com.ibm.wala.cast.python.util;

import static com.ibm.wala.cast.python.types.PythonTypes.dict;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.set;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstGlobalWrite;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.loader.PythonLoader.PythonClass;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.IntSet;
import com.ibm.wala.util.intset.IntSetUtil;
import com.ibm.wala.util.intset.MutableIntSet;
import com.ibm.wala.util.intset.OrdinalSet;
import java.io.BufferedReader;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Collectors;

/**
 * What the program may do to containers that the analysis does not record among their elements: the
 * lists whose positioned elements may not be their run-time ones, and the lists, dicts and sets
 * that may hold an element under a key the analysis does not record. Read off the whole call graph
 * and the program functions it does not reach; see {@link #of}. A client's container model reads it
 * to decide whether a list's recorded positions are its run-time ones.
 *
 * @param lists The instance keys, by their index in the pointer analysis's instance key mapping, of
 *     the lists whose positioned elements it may so change.
 * @param allLists Whether it may so change any list's at all.
 * @param unappended The instance keys, by the same index, of the lists whose positioned elements it
 *     may so change other than by a call of {@code append} on the list, which the analysis records
 *     in the list's appended contents as it solves.
 * @param allUnappended Whether it may so change any list's at all other than by such a call.
 * @param appended The instance keys, by the same index, of the lists a call of {@code append} is
 *     made on, whatever it appends: an appended value whose points-to set is empty adds nothing to
 *     the list's appended contents, but the list grew (wala/ML#1404).
 * @param unrepresentedAppended The instance keys, by the same index, of the lists a call of {@code
 *     append} is made on with a value whose points-to set is empty, such as an unmodeled call's
 *     result, which adds nothing to the list's appended contents: those contents are then not all
 *     of the list's appended elements (wala/ML#1323).
 * @param open The instance keys, by the same index, of the lists, dicts and sets it may add an
 *     element to under a key the analysis does not record.
 * @param allOpen Whether it may so add an element to any list, dict or set at all.
 * @param allDictsAndSetsOpen Whether it may so add an element to any dict or set at all, by a
 *     method no list has (wala/ML#1328).
 */
public record ContainerMutations(
    IntSet lists,
    boolean allLists,
    IntSet unappended,
    boolean allUnappended,
    IntSet appended,
    IntSet unrepresentedAppended,
    IntSet open,
    boolean allOpen,
    boolean allDictsAndSetsOpen) {

  private static final Logger LOGGER = Logger.getLogger(ContainerMutations.class.getName());

  /**
   * The list methods that may change a list's length or the order of its elements, whose effect the
   * analysis does not record among the list's positioned elements. {@code append} is among them:
   * the analysis records an appended element under its own channel, but not that the length grew.
   */
  private static final Set<String> REPOSITIONING_LIST_METHODS =
      Set.of(
          "append",
          "extend",
          "insert",
          "pop",
          "remove",
          "clear",
          "sort",
          "reverse",
          "__setitem__",
          "__delitem__",
          "__iadd__",
          "__imul__");

  /** The type name of the builtin a {@code del} statement is lowered to a call of. */
  private static final String DELETE_BUILTIN = "Lwala/builtin/__delete__";

  /** The type name of the builtin a slice, {@code l[i:j]}, is lowered to a call of. */
  private static final String SLICE_BUILTIN = "Lwala/builtin/slice";

  /**
   * The names of the builtins through which a program may store an attribute by a name it computes:
   * {@code setattr}, and {@code vars}, whose result is the object's attribute dict.
   */
  private static final Set<String> DYNAMIC_ATTRIBUTE_FUNCTIONS = Set.of("setattr", "vars");

  /**
   * The members whose read lets a program store an attribute by a name it computes: an object's
   * attribute dict and the attribute store itself, as {@code object.__setattr__} reads it.
   */
  private static final Set<String> DYNAMIC_ATTRIBUTE_MEMBERS = Set.of("__dict__", "__setattr__");

  /** The name a slice's lowering reads the slice builtin by. */
  private static final String SLICE_NAME = "slice";

  /** The name a {@code del} statement's lowering reads the deletion builtin by. */
  private static final String DELETE_NAME = "__delete__";

  /** The builtins whose call builds a fresh container (wala/ML#1182). */
  private static final Set<String> CONTAINER_BUILTINS = Set.of("list", "dict", "set");

  /**
   * The name of {@code collections.defaultdict}, whose call with a {@link #CONTAINER_BUILTINS}
   * factory builds a dict whose every missing key gets a container the factory builds
   * (wala/ML#1523).
   */
  private static final String DEFAULT_DICT_NAME = "defaultdict";

  /**
   * The builtins a body may pass a container it builds to without the call storing anything in it:
   * {@code iter}, as a {@code for} loop over it is lowered, and {@code len} (wala/ML#1523). The
   * loop's element gets read the container too, which {@link #holdsOnlyBuiltHere} accepts.
   */
  private static final Set<String> NON_STORING_BUILTINS = Set.of("iter", "len");

  /**
   * The methods that may add an element to a list, dict or set without the analysis recording it
   * among the container's element keys, a set's {@code add} among them. A list's {@code append} is
   * not: the analysis records an appended element under its own channel.
   */
  private static final Set<String> ADDING_METHODS =
      Set.of(
          "extend",
          "insert",
          "__setitem__",
          "__iadd__",
          "__imul__",
          "add",
          "update",
          "setdefault",
          "__ior__");

  /**
   * The adding methods ({@link #ADDING_METHODS}) that only a dict or a set has: a call of one
   * cannot change a list, whatever its receiver is (wala/ML#1328).
   */
  private static final Set<String> DICT_OR_SET_METHODS =
      Set.of("add", "update", "setdefault", "__ior__");

  /** What a mutation may do to a container. */
  private enum Mutation {
    /** It may change a list's length or the order of its elements. */
    REPOSITION,

    /**
     * It may also add an element to a list, dict or set under a key the analysis does not record.
     */
    ADD,

    /**
     * It may add an element to a dict or set under a key the analysis does not record, by a method
     * no list has ({@link #DICT_OR_SET_METHODS}), and so changes no list.
     */
    ADD_TO_DICT_OR_SET;

    /**
     * Whether it may change a list.
     *
     * @return {@code true} iff it may change a list.
     */
    boolean changesLists() {
      return this != ADD_TO_DICT_OR_SET;
    }

    /**
     * Whether it may add an element the analysis does not record.
     *
     * @return {@code true} iff it may add one.
     */
    boolean adds() {
      return this != REPOSITION;
    }
  }

  /** The mutations {@link #of} is collecting. */
  private static final class Marks {

    /** See {@link #lists}. */
    final MutableIntSet lists = IntSetUtil.make();

    /** See {@link #open}. */
    final MutableIntSet open = IntSetUtil.make();

    /** See {@link #allLists}. */
    boolean allLists;

    /** See {@link #unappended}. */
    final MutableIntSet unappended = IntSetUtil.make();

    /** See {@link #allUnappended}. */
    boolean allUnappended;

    /** See {@link #appended}. */
    final MutableIntSet appended = IntSetUtil.make();

    /** See {@link #unrepresentedAppended}. */
    final MutableIntSet unrepresentedAppended = IntSetUtil.make();

    /** See {@link #allOpen}. */
    boolean allOpen;

    /** See {@link #allDictsAndSetsOpen}. */
    boolean allDictsAndSetsOpen;

    /**
     * Marks the containers a local may point to.
     *
     * @param pa The pointer analysis.
     * @param node The local's node.
     * @param vn The local.
     * @param mutation What the mutation may do.
     */
    void mark(PointerAnalysis<InstanceKey> pa, CGNode node, int vn, Mutation mutation) {
      for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)))
        mark(pa, ik, mutation);
    }

    /**
     * Marks a container.
     *
     * @param pa The pointer analysis.
     * @param ik The container.
     * @param mutation What the mutation may do.
     */
    void mark(PointerAnalysis<InstanceKey> pa, InstanceKey ik, Mutation mutation) {
      TypeReference type = ik.concreteType().getReference();
      int index = pa.getInstanceKeyMapping().getMappedIndex(ik);
      if (type.equals(list)) {
        if (!mutation.changesLists()) return;
        this.lists.add(index);
        this.unappended.add(index);
      }
      if (mutation.adds() && isMutable(type)) this.open.add(index);
    }

    /**
     * Marks the lists a local may point to for a call of {@code append} on it, which the analysis
     * records in the list's appended contents as it solves, so they are not {@link #unappended}.
     *
     * @param pa The pointer analysis.
     * @param node The local's node.
     * @param vn The local.
     * @param unrepresented Whether a call of {@code append} on it appends a value whose points-to
     *     set is empty.
     */
    void markAppended(PointerAnalysis<InstanceKey> pa, CGNode node, int vn, boolean unrepresented) {
      for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)))
        if (ik.concreteType().getReference().equals(list)) {
          int index = pa.getInstanceKeyMapping().getMappedIndex(ik);
          this.lists.add(index);
          this.appended.add(index);
          if (unrepresented) this.unrepresentedAppended.add(index);
        }
    }

    /**
     * Marks what a value names for a store under a member the analysis cannot name, when the same
     * body also stores that value in the object's append contents: a list or set then holds no
     * element the analysis does not see, so only a list's positions are lost, while a dict's keys
     * still are (wala/ML#1178).
     *
     * @param pa The pointer analysis.
     * @param node The node of the store.
     * @param vn The object's value number.
     */
    void markMirrored(PointerAnalysis<InstanceKey> pa, CGNode node, int vn) {
      for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))) {
        TypeReference type = ik.concreteType().getReference();
        int index = pa.getInstanceKeyMapping().getMappedIndex(ik);
        if (type.equals(list)) {
          this.lists.add(index);
          this.unappended.add(index);
        }
        if (type.equals(dict)) this.open.add(index);
      }
    }

    /**
     * Marks every container the mutation may change.
     *
     * @param mutation What the mutation may do.
     */
    void markAll(Mutation mutation) {
      if (mutation.changesLists()) {
        this.allLists = true;
        this.allUnappended = true;
        if (mutation.adds()) this.allOpen = true;
      } else this.allDictsAndSetsOpen = true;
    }
  }

  /**
   * Whether a type is a container the program can add an element to: a list, dict or set.
   *
   * @param type The type.
   * @return {@code true} iff it is such a container.
   */
  public static boolean isMutable(TypeReference type) {
    return type.equals(list) || type.equals(dict) || type.equals(set);
  }

  /**
   * Per builder, its {@link ContainerMutations}. They hold indices, not keys, so the cache pins
   * nothing the builder does not.
   */
  private static final Map<PropagationCallGraphBuilder, ContainerMutations> MUTATIONS =
      new WeakHashMap<>();

  /**
   * What the program may do to lists that the analysis does not record among their positioned
   * elements, so that their recorded positions need not be their run-time ones. Over every node of
   * the call graph, a list is so mutated when it is:
   *
   * <ul>
   *   <li>the receiver of a read of a repositioning method ({@link #REPOSITIONING_LIST_METHODS}),
   *       or an argument of a call of such a read, as in {@code list.append(l, x)};
   *   <li>the object of a store at a member that is not a constant index or name, such as {@code
   *       l[i] = x}, or a slice assignment, {@code l[i:j] = m}, whose member is a slice object
   *       (wala/ML#1130). When the same body also stores the value in the object's append contents,
   *       as a comprehension's body does, the store adds no element the analysis does not see, so
   *       it opens only a dict;
   *   <li>the object of a call of the slice builtin that is no slice read ({@link #isSliceRead}), a
   *       subscript by a tuple, {@code x[i, j:k]}, which no list takes;
   *   <li>the left operand of a {@code +}, {@code *} or {@code |}, which {@code l += m}, {@code l
   *       *= n} and {@code s |= t} lower to and which mutate a list or set in place. The
   *       non-augmented forms build a new container, so this also takes their left operand, which
   *       only loses positions;
   *   <li>an argument of a call in program code that resolves to no target, such as one of {@code
   *       heapq.heappush}, {@code operator.iadd} or {@code getattr}, which the front end imports
   *       rather than summarizes, and so of the method {@code getattr(l, "append")} returns, unless
   *       the callee is a method read off a list, which the repositioning methods govern, or a
   *       function read off a module or object of a library registered as resizing no list ({@link
   *       PythonSSAPropagationCallGraphBuilder#setNonResizingLibraries}). A library function a
   *       summary models resolves to its summary, which takes precedence.
   * </ul>
   *
   * A program function the call graph does not reach may still run, as a callback a library summary
   * does not call, such as a {@code key} of {@code sorted} or a function {@code map} applies. In
   * such a body, the receiver of a repositioning read is a list so mutated when it is a variable of
   * an enclosing frame or a global, read off what that variable is written. A receiver the body
   * builds itself is none the analysis has, and a function read off a module of a library
   * registered as resizing no list ({@link
   * PythonSSAPropagationCallGraphBuilder#setNonResizingLibraries}) mutates nothing (wala/ML#1182).
   * Any other receiver there may be any list, and so is every list.
   *
   * <p>The front end drops the target of a {@code del} statement, so a subscript {@code del}
   * anywhere, in a reached node or such a body, may mutate any list.
   *
   * <p>Computed once per builder, once its call graph is built.
   *
   * @param builder The builder.
   * @return The mutations.
   */
  public static ContainerMutations of(PropagationCallGraphBuilder builder) {
    synchronized (MUTATIONS) {
      ContainerMutations cached = MUTATIONS.get(builder);
      if (cached != null) return cached;
    }
    ContainerMutations ret =
        compute(
            builder,
            builder instanceof PythonSSAPropagationCallGraphBuilder python
                ? python.getNonResizingLibraries()
                : Set.of());
    remember(builder, ret);
    return ret;
  }

  /**
   * Records the mutations of a builder whose call graph is built, so {@link #of} answers with them
   * rather than scanning again.
   *
   * @param builder The builder.
   * @param mutations Its mutations, computed once its call graph was built.
   */
  public static void remember(PropagationCallGraphBuilder builder, ContainerMutations mutations) {
    synchronized (MUTATIONS) {
      MUTATIONS.put(builder, mutations);
    }
  }

  /**
   * Whether the program may change a list's positioned elements unrecorded other than by a call of
   * {@code append} on it, which the analysis records in the list's appended contents as it solves;
   * see {@link #of}.
   *
   * @param builder The builder whose pointer analysis maps the list to its index.
   * @param list A list's instance key.
   * @return {@code true} iff its positioned elements and appended contents need not be its run-time
   *     elements.
   */
  public boolean mayRepositionUnappended(PropagationCallGraphBuilder builder, InstanceKey list) {
    return allUnappended
        || unappended.contains(
            builder.getPointerAnalysis().getInstanceKeyMapping().getMappedIndex(list));
  }

  /**
   * Whether a call of {@code append} is made on a list, whatever it appends; see {@link #of}.
   *
   * @param builder The builder whose pointer analysis maps the list to its index.
   * @param list A list's instance key.
   * @return {@code true} iff an {@code append} call's receiver may be the list.
   */
  public boolean isAppended(PropagationCallGraphBuilder builder, InstanceKey list) {
    return appended.contains(
        builder.getPointerAnalysis().getInstanceKeyMapping().getMappedIndex(list));
  }

  /**
   * Whether a call of {@code append} on a list appends a value whose points-to set is empty, so the
   * list's appended contents are not all of its appended elements; see {@link #of}.
   *
   * @param builder The builder whose pointer analysis maps the list to its index.
   * @param list A list's instance key.
   * @return {@code true} iff such an append's receiver may be the list.
   */
  public boolean hasUnrepresentedAppend(PropagationCallGraphBuilder builder, InstanceKey list) {
    return unrepresentedAppended.contains(
        builder.getPointerAnalysis().getInstanceKeyMapping().getMappedIndex(list));
  }

  /**
   * Whether a list may hold an element that its recorded elements, positioned or order-free, do
   * not: a call of {@code append} on it appends a value whose points-to set is empty ({@link
   * #hasUnrepresentedAppend}), or the program may add one by a means the analysis does not record,
   * such as {@code extend}, {@code insert} or an unresolved call it is passed to ({@link #open}).
   * Either way, what is read off its elements is a subset of what it holds (wala/ML#1323). A
   * container the program cannot add an element to, such as a tuple, holds no such element, even
   * where the program may add one to any list, dict or set ({@link #allOpen}) (wala/ML#1510).
   *
   * @param builder The builder whose pointer analysis maps the list to its index.
   * @param list A container's instance key.
   * @return {@code true} iff the container may hold such an element.
   */
  public boolean mayHoldUnrecordedElement(PropagationCallGraphBuilder builder, InstanceKey list) {
    if (!isMutable(list.concreteType().getReference())) return false;
    int index = builder.getPointerAnalysis().getInstanceKeyMapping().getMappedIndex(list);
    return allOpen || open.contains(index) || unrepresentedAppended.contains(index);
  }

  /**
   * Computes the mutations {@link #of} describes from the pointer analysis and the call graph as
   * they stand, without recording them: the builder computes them between solves, while the
   * analysis may still grow (wala/ML#1250).
   *
   * @param builder The builder.
   * @param libraries The type names of the modules of the libraries whose functions resize no list
   *     passed to them unless a summary says otherwise.
   * @return The mutations.
   */
  public static ContainerMutations compute(
      PropagationCallGraphBuilder builder, Set<String> libraries) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Marks marks = new Marks();
    Set<IMethod> reached = new HashSet<>();
    for (CGNode node : builder.getCallGraph()) {
      reached.add(node.getMethod());
      IR ir = node.getIR();
      if (ir == null) continue;
      SymbolTable symtab = ir.getSymbolTable();
      DefUse du = node.getDU();
      boolean program =
          node.getMethod() instanceof AstMethod && !node.getMethod().isWalaSynthetic();
      // An instruction in an arm a guard rules out does not run, and the pointer analysis added
      // nothing for it, so a call there resolves to no target without being unmodeled
      // (wala/ML#1256).
      BitSet deferred =
          builder instanceof PythonSSAPropagationCallGraphBuilder python
              ? python.deferredInstructions(node)
              : new BitSet();
      for (SSAInstruction instruction : ir.getInstructions()) {
        if (instruction != null && deferred.get(instruction.iIndex())) continue;
        if (instruction instanceof AstPropertyRead read
            && (isRepositioning(symtab, read.getMemberRef())
                || isAdding(symtab, read.getMemberRef())))
          if (isAppendCall(symtab, du, read))
            marks.markAppended(
                pa, node, read.getObjectRef(), appendsUnrepresented(pa, node, symtab, du, read));
          else marks.mark(pa, node, read.getObjectRef(), mutation(symtab, read.getMemberRef()));
        else if (instruction instanceof AstPropertyWrite write
            && !symtab.isConstant(write.getMemberRef())) {
          // `d[k] = t` or `l[i] = t` with a key the analysis may not name, unless the body also
          // stores the value in the append contents, as a comprehension's body does (wala/ML#1178).
          if (storesInAppendContents(ir, symtab, write))
            marks.markMirrored(pa, node, write.getObjectRef());
          else marks.mark(pa, node, write.getObjectRef(), Mutation.ADD);
        } else if (instruction instanceof SSABinaryOpInstruction binary
            && (binary.getOperator() == IBinaryOpInstruction.Operator.ADD
                || binary.getOperator() == IBinaryOpInstruction.Operator.MUL
                || binary.getOperator() == IBinaryOpInstruction.Operator.OR))
          // `l += m`, `l *= n` and `s |= t` mutate the left operand in place.
          marks.mark(pa, node, binary.getUse(0), Mutation.ADD);
        else if (instruction instanceof SSAAbstractInvokeInstruction invoke) {
          Set<CGNode> targets =
              builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
          SSAInstruction callee = invoke.getNumberOfUses() > 0 ? du.getDef(invoke.getUse(0)) : null;
          if (calls(targets, DELETE_BUILTIN)) {
            if (invoke.getNumberOfUses() > 2) {
              if (!deletesByName(symtab, invoke))
                // A container the analysis does not see, such as one an unmodeled call returns, may
                // be any list.
                if (pa.getPointsToSet(
                        pa.getHeapModel().getPointerKeyForLocal(node, invoke.getUse(1)))
                    .isEmpty()) marks.markAll(Mutation.REPOSITION);
                else marks.mark(pa, node, invoke.getUse(1), Mutation.REPOSITION);
            } else if (deletesSubscript(node.getMethod(), invoke))
              marks.markAll(Mutation.REPOSITION);
          } else if (calls(targets, SLICE_BUILTIN)) {
            // A slice read, `l[i:j]`, is a call of the slice builtin on the list, and leaves the
            // list as it is (wala/ML#1250). A slice assignment is a store (wala/ML#1130).
            if (invoke.getNumberOfUses() > 1 && !isSliceRead(invoke))
              marks.mark(pa, node, invoke.getUse(1), Mutation.ADD);
          } else if (callee instanceof AstPropertyRead method
              && isRepositioning(symtab, method.getMemberRef())
              && !isBoundToLists(pa, node, method.getObjectRef())) {
            // `list.append(l, x)`: the list is an argument, not the receiver. A method bound to a
            // list, `l.append(x)`, changes its receiver alone, which its read marks (wala/ML#1486).
            for (int i = 1; i < invoke.getNumberOfUses(); i++)
              marks.mark(pa, node, invoke.getUse(i), Mutation.ADD);
          } else if (program && targets.isEmpty() && !isNonResizing(pa, node, callee, libraries))
            for (int i = 1; i < invoke.getNumberOfUses(); i++)
              marks.mark(pa, node, invoke.getUse(i), Mutation.ADD);
        }
      }
    }
    scanUnreachedBodies(builder, libraries, reached, marks);
    return new ContainerMutations(
        marks.lists,
        marks.allLists,
        marks.unappended,
        marks.allUnappended,
        marks.appended,
        marks.unrepresentedAppended,
        marks.open,
        marks.allOpen,
        marks.allDictsAndSetsOpen);
  }

  /**
   * Whether a read of a member is of {@code append}, and every use of what it reads calls it, as
   * {@code l.append(x)} does: the call the builder models by storing its argument in the list's
   * appended contents. Any other use, such as passing the method on, may call it where the builder
   * does not see it.
   *
   * @param symtab The symbol table of the read's method.
   * @param du The def-use of the read's method.
   * @param read The read.
   * @return {@code true} iff the read is of {@code append} and only called.
   */
  private static boolean isAppendCall(SymbolTable symtab, DefUse du, AstPropertyRead read) {
    int member = read.getMemberRef();
    if (!symtab.isStringConstant(member) || !"append".equals(symtab.getStringValue(member)))
      return false;
    if (du.getNumberOfUses(read.getDef()) == 0) return false;
    for (Iterator<SSAInstruction> uses = du.getUses(read.getDef()); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof SSAAbstractInvokeInstruction invoke)
          || invoke.getNumberOfUses() == 0
          || invoke.getUse(0) != read.getDef()) return false;
      for (int i = 1; i < invoke.getNumberOfUses(); i++)
        if (invoke.getUse(i) == read.getDef()) return false;
    }
    return true;
  }

  /**
   * Whether a call of {@code append} that a read of the method makes, as {@link #isAppendCall}
   * finds it, appends a value whose points-to set is empty, which the builder cannot store in the
   * list's appended contents. A constant is represented.
   *
   * @param pa The pointer analysis.
   * @param node The read's node.
   * @param symtab The symbol table of the read's method.
   * @param du The def-use of the read's method.
   * @param read The read of {@code append}.
   * @return {@code true} iff some call appends such a value, or passes none.
   */
  private static boolean appendsUnrepresented(
      PointerAnalysis<InstanceKey> pa,
      CGNode node,
      SymbolTable symtab,
      DefUse du,
      AstPropertyRead read) {
    for (Iterator<SSAInstruction> uses = du.getUses(read.getDef()); uses.hasNext(); ) {
      SSAAbstractInvokeInstruction invoke = (SSAAbstractInvokeInstruction) uses.next();
      if (invoke.getNumberOfUses() < 2) return true;
      int value = invoke.getUse(1);
      if (symtab.isConstant(value)) continue;
      if (pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, value)).isEmpty())
        return true;
    }
    return false;
  }

  /**
   * Whether a call of the slice builtin reads a slice of a list, {@code l[i:j:k]}, which leaves the
   * list as it is: the call passes the list and its three bounds, absent ones as {@code None}. A
   * subscript by a tuple, {@code x[i, j:k]}, which no list takes, passes a value per element of the
   * tuple, and may be taken for a mutation (wala/ML#1250). A slice assignment, {@code l[i:j] = m},
   * is a store, not a call (wala/ML#1130).
   *
   * @param invoke A call of the slice builtin.
   * @return {@code true} iff it is a read of a slice of a list.
   */
  private static boolean isSliceRead(SSAAbstractInvokeInstruction invoke) {
    return invoke.getNumberOfUses() == 5;
  }

  /**
   * Scans the program functions the call graph does not reach; see {@link #of}.
   *
   * @param builder The builder.
   * @param libraries The type names of the modules of the libraries whose functions resize no list.
   * @param reached The methods of the call graph's nodes.
   * @param marks The mutations, which this adds to.
   */
  private static void scanUnreachedBodies(
      PropagationCallGraphBuilder builder,
      Set<String> libraries,
      Set<IMethod> reached,
      Marks marks) {
    Program program = new Program(builder, reached);
    for (IClass cls : builder.getClassHierarchy()) {
      Collection<? extends IMethod> methods = cls.getDeclaredMethods();
      if (methods == null) continue;
      for (IMethod method : methods) {
        if (!(method instanceof AstMethod) || method.isWalaSynthetic() || reached.contains(method))
          continue;
        IR ir;
        try {
          ir = builder.getAnalysisCache().getIR(method);
        } catch (RuntimeException e) {
          LOGGER.log(Level.FINE, e, () -> "Cannot read the IR of unreached " + method + ".");
          marks.markAll(Mutation.ADD);
          return;
        }
        if (ir == null) continue;
        SymbolTable symtab = ir.getSymbolTable();
        DefUse du = builder.getAnalysisCache().getDefUse(ir);
        for (SSAInstruction instruction : ir.getInstructions()) {
          if (instruction instanceof SSAAbstractInvokeInstruction invoke
              && invoke.getNumberOfUses() > 0
              && readsName(du.getDef(invoke.getUse(0)), DELETE_NAME)) {
            if (invoke.getNumberOfUses() > 2) {
              if (!deletesByName(symtab, invoke)
                  && !isBuiltHere(program, symtab, du, du.getDef(invoke.getUse(1))))
                markReceiver(
                    program, method, symtab, du, invoke.getUse(1), marks, Mutation.REPOSITION);
            } else if (deletesSubscript(method, invoke)) marks.markAll(Mutation.REPOSITION);
          }
          if (!(instruction instanceof AstPropertyRead read)
              || !(isRepositioning(symtab, read.getMemberRef())
                  || isAdding(symtab, read.getMemberRef()))) continue;
          Mutation mutation = mutation(symtab, read.getMemberRef());
          SSAInstruction receiver = du.getDef(read.getObjectRef());
          // A container the body builds itself is none the analysis allocates, and a function of
          // a library registered as resizing no list resizes none (wala/ML#1182).
          if (isBuiltHere(program, symtab, du, receiver)
              || isNonResizingLibraryFunction(
                  builder,
                  libraries,
                  program.writes,
                  symtab,
                  du,
                  receiver,
                  symtab.getStringValue(read.getMemberRef()))) continue;
          markReceiver(program, method, symtab, du, read.getObjectRef(), marks, mutation);
        }
      }
    }
  }

  /**
   * Marks the containers a receiver in a body the call graph does not reach may be: those written
   * to the variable it reads, those stored under the attribute it reads, none when it is a
   * parameter of a function nothing names, or every one otherwise (wala/ML#1255).
   *
   * @param program What the scan reads about the program.
   * @param method The body's method.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param vn The receiver.
   * @param marks The mutations, which this adds to.
   * @param mutation What the mutation may do.
   */
  private static void markReceiver(
      Program program,
      IMethod method,
      SymbolTable symtab,
      DefUse du,
      int vn,
      Marks marks,
      Mutation mutation) {
    markReceiver(program, method, symtab, du, vn, marks, mutation, new HashSet<>());
  }

  /**
   * Marks the containers a receiver in a body the call graph does not reach may be; see {@link
   * #markReceiver(Program, IMethod, SymbolTable, DefUse, int, Marks, boolean)}.
   *
   * @param program What the scan reads about the program.
   * @param method The body's method.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param vn The receiver.
   * @param marks The mutations, which this adds to.
   * @param mutation What the mutation may do.
   * @param fields The field names already marked for this receiver, so a store of one field into
   *     another ends.
   */
  private static void markReceiver(
      Program program,
      IMethod method,
      SymbolTable symtab,
      DefUse du,
      int vn,
      Marks marks,
      Mutation mutation,
      Set<String> fields) {
    PropagationCallGraphBuilder builder = program.builder;
    SSAInstruction receiver = du.getDef(vn);
    if (receiver instanceof AstLexicalRead lexical) {
      for (Access access : lexical.getAccesses())
        if (access.valueNumber() == vn)
          markLexicalWrites(
              builder, access.variableName(), access.variableDefiner(), marks, mutation);
    } else if (receiver instanceof AstGlobalRead global)
      markGlobalWrites(builder, global.getGlobalName(), marks, mutation);
    else if (receiver instanceof AstPropertyRead read
        && symtab.isStringConstant(read.getMemberRef())
        && program.readsPlainAttribute(
            method, du, read, symtab.getStringValue(read.getMemberRef()))) {
      // `self.f` may be only a container stored under a field named `f` on an object `self` may
      // be: one the analysis stores, or one a body the call graph does not reach stores. Any other
      // value there may have a method of that name that changes a container it is passed. A value
      // stored under `f` on an object of an unrelated class is none of these (wala/ML#1268).
      String field = symtab.getStringValue(read.getMemberRef());
      if (!fields.add(field)) return;
      IClass owner = program.selfClass(method, du, read.getObjectRef());
      Set<InstanceKey> values = program.fieldValues(field, owner);
      for (InstanceKey value : values)
        if (!isMutable(value.concreteType().getReference())
            && !value.concreteType().getName().toString().startsWith("Lscript ")) {
          marks.markAll(mutation);
          return;
        }
      for (InstanceKey value : values) marks.mark(builder.getPointerAnalysis(), value, mutation);
      for (Store store : program.unreachedStores(field, owner))
        if (!isBuiltHere(program, store.symtab(), store.du(), store.du().getDef(store.value())))
          markReceiver(
              program,
              store.method(),
              store.symtab(),
              store.du(),
              store.value(),
              marks,
              mutation,
              fields);
    } else if (receiver == null && symtab.isParameter(vn) && program.isUnnamedFunction(method)) {
      // A function nothing names is called only from outside the program, with none of its lists.
    }
    // A parameter, or a value the body computes: it may be any container.
    else marks.markAll(mutation);
  }

  /**
   * A store of a value under a field name, {@code o.f = v}, in a body the call graph does not
   * reach.
   *
   * @param method The body's method.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param object The object stored on.
   * @param value The stored value.
   */
  private record Store(IMethod method, SymbolTable symtab, DefUse du, int object, int value) {}

  /**
   * What the scan of the bodies the call graph does not reach reads about the whole program, each
   * part read once, when a receiver first needs it.
   */
  private static final class Program {

    /** The names of the methods through which Python customizes an attribute's lookup or store. */
    private static final Set<String> ATTRIBUTE_HOOKS =
        Set.of("__getattr__", "__getattribute__", "__setattr__");

    /** The builder. */
    final PropagationCallGraphBuilder builder;

    /** The methods of the call graph's nodes. */
    final Set<IMethod> reached;

    /**
     * The values a variable is written, by its name and definer, which the receiver checks read for
     * many reads of the same builtin or module: each is a scan of the whole call graph.
     */
    final Map<List<String>, Set<InstanceKey>> writes = new HashMap<>();

    /** The values the analysis stores under each field name, or {@code null} until read. */
    private Map<String, Set<InstanceKey>> fields;

    /**
     * The values the analysis stores under each field name, by the object it stores them on, or
     * {@code null} until read.
     */
    private Map<String, Map<InstanceKey, Set<InstanceKey>>> holders;

    /** The program's classes that define an attribute hook, or {@code null} until read. */
    private Set<IClass> hooked;

    /** Each class's ancestors along its declared bases, itself among them, as read. */
    private final Map<IClass, Set<IClass>> ancestors = new HashMap<>();

    /** Whether each method's class may take an attribute from an unresolved base, as read. */
    private final Map<IClass, Boolean> unresolvedOwners = new HashMap<>();

    /** The stores under each field name in unreached bodies, or {@code null} until read. */
    private Map<String, List<Store>> stores;

    /**
     * The names the program's bodies read, as variables, globals or string constants, or {@code
     * null} until read; it holds {@code null} itself when a body cannot be read.
     */
    private Set<String> names;

    /** The last segments of the program's own classes' names, or {@code null} until read. */
    private Set<String> functions;

    /**
     * Whether a body may store an attribute under a name it computes, through {@code setattr},
     * {@code vars}, an object's {@code __dict__} or a read of {@code __setattr__}, as {@code
     * object.__setattr__(o, name, v)} is.
     */
    private boolean dynamicAttributes;

    Program(PropagationCallGraphBuilder builder, Set<IMethod> reached) {
      this.builder = builder;
      this.reached = reached;
    }

    /**
     * The values the analysis stores under a field name on an object a method's {@code self} may be
     * (wala/ML#1268): an object whose class is the method's class or related to it, as a subclass
     * or a base, whose class body may store the field, or an object whose class the analysis does
     * not tell. An object whose class reaches a base the analysis does not resolve counts too: that
     * base may be the method's class, as an alias of it is ({@link #reachesUnresolvedBase}).
     *
     * <p>Only a method of a class a class statement declares is scoped. The first parameter of a
     * function nested in another function may be any object, so for one the values are read on
     * every object.
     *
     * @param field The field name.
     * @param owner The class or function the body is nested in.
     * @return The values.
     */
    Set<InstanceKey> fieldValues(String field, IClass owner) {
      readFields();
      Set<InstanceKey> ret = new HashSet<>();
      for (Map.Entry<InstanceKey, Set<InstanceKey>> holder :
          this.holders.getOrDefault(field, Map.of()).entrySet()) {
        IClass cls = holderClass(holder.getKey());
        if (!(owner instanceof PythonClass)
            || cls == null
            || ancestorsOf(cls).contains(owner)
            || ancestorsOf(owner).contains(cls)
            || reachesUnresolvedBase(cls)) ret.addAll(holder.getValue());
      }
      return ret;
    }

    /**
     * The class a class statement declares of an object a field is stored on: the object's own type
     * when that is such a class, as a class object's is, or, for an object whose own type is {@code
     * object}, as an instance's is, the class whose synthesized constructor allocates it.
     *
     * @param holder The object.
     * @return The class, or {@code null} when the analysis does not tell it.
     */
    private static IClass holderClass(InstanceKey holder) {
      IClass type = holder.concreteType();
      if (type instanceof PythonClass) return type;
      if (type != null
          && type.getReference().equals(PythonTypes.object)
          && holder instanceof AllocationSiteInNode allocation
          && allocation.getNode().getMethod().getDeclaringClass() instanceof PythonClass allocator)
        return allocator;
      return null;
    }

    /**
     * The stores under a field name in the bodies the call graph does not reach on an object a
     * method's {@code self} may be (wala/ML#1268): every store, unless both the method and the
     * storing body are methods of classes class statements declare and the store is on the storing
     * body's own {@code self}, which then must be an instance of a class both classes are ancestors
     * of, itself among them, or of a class reaching a base the analysis does not resolve, which may
     * be either ({@link #reachesUnresolvedBase}).
     *
     * @param field The field name.
     * @param owner The class or function the reading body is nested in.
     * @return The stores.
     */
    List<Store> unreachedStores(String field, IClass owner) {
      readBodies();
      List<Store> ret = new ArrayList<>();
      for (Store store : this.stores.getOrDefault(field, List.of())) {
        IClass storer = selfClass(store.method(), store.du(), store.object());
        if (!(owner instanceof PythonClass)
            || !(storer instanceof PythonClass)
            || mayShareInstance(storer, owner)
            || reachesUnresolvedBase(storer)) ret.add(store);
      }
      return ret;
    }

    /**
     * Whether an object may be an instance of two classes: one is an ancestor of the other, or a
     * class of the program has both among its ancestors.
     *
     * @param a A class.
     * @param b Another class.
     * @return {@code true} iff an object may be an instance of both.
     */
    private boolean mayShareInstance(IClass a, IClass b) {
      if (ancestorsOf(a).contains(b) || ancestorsOf(b).contains(a)) return true;
      for (IClass cls : this.builder.getClassHierarchy()) {
        Set<IClass> ancestors = ancestorsOf(cls);
        if (ancestors.contains(a) && ancestors.contains(b)) return true;
      }
      return false;
    }

    /**
     * Whether the program defines a method of a name, as a function of its own or under a field the
     * analysis stores, as {@code __radd__ = f} in a class body does.
     *
     * @param name The method's name.
     * @return {@code true} iff it may.
     */
    boolean defines(String name) {
      readBodies();
      readFields();
      return this.functions.contains(name) || this.fields.containsKey(name);
    }

    /**
     * Whether a body's read of an attribute of its {@code self} by name reads it where it is
     * stored: no body stores an attribute by a computed name, no class binds the name to a function
     * or a descriptor, as a {@code property} or a method does, and no class the object may be an
     * instance of, the method's class, customizes the lookup.
     *
     * @param method The body's method.
     * @param du The body's def-use.
     * @param read The read.
     * @param field The read's member.
     * @return {@code true} iff the read is plain.
     */
    boolean readsPlainAttribute(IMethod method, DefUse du, AstPropertyRead read, String field) {
      IClass owner = selfClass(method, du, read.getObjectRef());
      if (owner == null) return false;
      readBodies();
      if (this.dynamicAttributes || this.functions.contains(field) || defines("__get__"))
        return false;
      readFields();
      IClassHierarchy cha = this.builder.getClassHierarchy();
      for (IClass hook : this.hooked)
        if (cha.isSubclassOf(owner, hook) || cha.isSubclassOf(hook, owner)) return false;
      return !reachesUnresolvedBase(owner);
    }

    /**
     * Whether an object a method's {@code self} may be has a class with a base the analysis does
     * not resolve ({@link IPythonClass#getUnresolvedBaseNames()}): the method's class or one of its
     * ancestors, or a class below it or one of that class's ancestors. Such a base's initializer or
     * methods may store an attribute where the analysis sees no store, as {@code
     * types.SimpleNamespace}'s initializer stores its keywords. A base a summary class shell models
     * is trusted to model what it stores; a store it leaves out is a gap in that summary
     * (wala/ML#1255).
     *
     * @param owner The method's class.
     * @return {@code true} iff such a class may supply the object's attributes.
     */
    private boolean reachesUnresolvedBase(IClass owner) {
      Boolean cached = this.unresolvedOwners.get(owner);
      if (cached != null) return cached;
      boolean ret = hasUnresolvedAncestor(owner);
      for (IClass cls : this.builder.getClassHierarchy())
        if (!ret && cls != owner && ancestorsOf(cls).contains(owner))
          ret = hasUnresolvedAncestor(cls);
      this.unresolvedOwners.put(owner, ret);
      return ret;
    }

    /**
     * Whether a class or one of its ancestors declares a base the analysis does not resolve.
     *
     * @param cls The class.
     * @return {@code true} iff one does.
     */
    private boolean hasUnresolvedAncestor(IClass cls) {
      for (IClass ancestor : ancestorsOf(cls))
        if (ancestor instanceof IPythonClass python && !python.getUnresolvedBaseNames().isEmpty())
          return true;
      return false;
    }

    /**
     * A class and its ancestors along the bases it declares, every one of them, not only the single
     * superclass the class hierarchy records.
     *
     * @param cls The class.
     * @return The class and its ancestors.
     */
    private Set<IClass> ancestorsOf(IClass cls) {
      Set<IClass> ret = this.ancestors.get(cls);
      if (ret != null) return ret;
      ret = new HashSet<>();
      IClassHierarchy cha = this.builder.getClassHierarchy();
      Deque<IClass> work = new ArrayDeque<>(List.of(cls));
      while (!work.isEmpty()) {
        IClass current = work.pop();
        if (!ret.add(current) || !(current instanceof IPythonClass python)) continue;
        for (TypeName base : python.getBaseTypeNames()) {
          IClass resolved =
              cha.lookupClass(
                  TypeReference.findOrCreate(current.getClassLoader().getReference(), base));
          if (resolved != null) work.push(resolved);
        }
      }
      this.ancestors.put(cls, ret);
      return ret;
    }

    /**
     * The class whose method a body is, when a value is the body's {@code self}: its first
     * parameter after the function.
     *
     * @param method The body's method.
     * @param du The body's def-use.
     * @param vn The value.
     * @return The class, or {@code null}.
     */
    private IClass selfClass(IMethod method, DefUse du, int vn) {
      if (du.getDef(vn) != null || vn != 2) return null;
      String type = method.getDeclaringClass().getName().toString();
      int slash = type.lastIndexOf('/');
      if (slash < 0 || !type.startsWith("Lscript ")) return null;
      String owner = type.substring(0, slash);
      if (!owner.contains(".py/")) return null;
      return this.builder
          .getClassHierarchy()
          .lookupClass(
              TypeReference.findOrCreate(
                  method.getDeclaringClass().getClassLoader().getReference(), owner));
    }

    /**
     * Whether a method is a function a module defines at its top level that no body of the program
     * names: no body reads a variable or global by its name or holds its name as a string, as an
     * attribute read, an import, a decorator or {@code getattr} would. Such a function is called
     * only from outside the program.
     *
     * @param method The method.
     * @return {@code true} iff the method is such a function.
     */
    boolean isUnnamedFunction(IMethod method) {
      // A module-level function's class is named `Lscript <file>.py/<function>`; a method's or a
      // nested function's has a further segment.
      String type = method.getDeclaringClass().getName().toString();
      int file = type.lastIndexOf(".py/");
      if (!type.startsWith("Lscript ") || file < 0 || type.indexOf('/', file + 4) >= 0)
        return false;
      readBodies();
      return !this.names.contains(null) && !this.names.contains(type.substring(file + 4));
    }

    /**
     * Whether a function a body defines is used besides by its definition, which writes it to a
     * variable, a global, and its module's field of the function's name.
     *
     * @param du The body's def-use.
     * @param allocation The function's allocation.
     * @param name The function's name.
     * @return {@code true} iff it has such a use.
     */
    private static boolean isUsedBesidesDefined(
        DefUse du, SSANewInstruction allocation, String name) {
      for (Iterator<SSAInstruction> uses = du.getUses(allocation.getDef()); uses.hasNext(); ) {
        SSAInstruction use = uses.next();
        if (use instanceof AstLexicalWrite || use instanceof AstGlobalWrite) continue;
        if (use instanceof SSAPutInstruction put
            && put.getVal() == allocation.getDef()
            && name.equals(put.getDeclaredField().getName().toString())) continue;
        return true;
      }
      return false;
    }

    /** Reads the values the analysis stores under each field name, and the hooked classes. */
    private void readFields() {
      if (this.fields != null) return;
      this.fields = new HashMap<>();
      this.holders = new HashMap<>();
      this.hooked = new HashSet<>();
      IClassHierarchy cha = this.builder.getClassHierarchy();
      PointerAnalysis<InstanceKey> pa = this.builder.getPointerAnalysis();
      for (PointerKey key : pa.getPointerKeys())
        if (key instanceof InstanceFieldKey field) {
          String name = field.getField().getName().toString();
          // A hook a class body assigns, as `__setattr__ = dict.__setitem__` does.
          if (ATTRIBUTE_HOOKS.contains(name))
            this.hooked.add(field.getInstanceKey().concreteType());
          Set<InstanceKey> values = this.fields.computeIfAbsent(name, n -> new HashSet<>());
          Set<InstanceKey> held =
              this.holders
                  .computeIfAbsent(name, n -> new HashMap<>())
                  .computeIfAbsent(field.getInstanceKey(), h -> new HashSet<>());
          for (InstanceKey value : pa.getPointsToSet(key)) {
            values.add(value);
            held.add(value);
          }
        }
      // A hook a class defines as a method, whose function's class is named under the class's.
      for (IClass cls : cha) {
        String type = cls.getName().toString();
        int slash = type.lastIndexOf('/');
        if (!type.startsWith("Lscript ")
            || slash < 0
            || !ATTRIBUTE_HOOKS.contains(type.substring(slash + 1))) continue;
        IClass owner =
            cha.lookupClass(
                TypeReference.findOrCreate(
                    cls.getClassLoader().getReference(), type.substring(0, slash)));
        if (owner != null) this.hooked.add(owner);
      }
    }

    /**
     * Reads, from every body of the program, the names it reads and the last segments of the
     * program's classes' names, whether it may store an attribute by a computed name, and, from the
     * bodies the call graph does not reach, their stores under field names.
     */
    private void readBodies() {
      if (this.names != null) return;
      this.names = new HashSet<>();
      this.functions = new HashSet<>();
      this.stores = new HashMap<>();
      for (IClass cls : this.builder.getClassHierarchy()) {
        String type = cls.getName().toString();
        if (type.startsWith("Lscript ")) functions.add(type.substring(type.lastIndexOf('/') + 1));
        Collection<? extends IMethod> methods = cls.getDeclaredMethods();
        if (methods == null) continue;
        for (IMethod method : methods) {
          if (!(method instanceof AstMethod) || method.isWalaSynthetic()) continue;
          IR ir;
          try {
            ir = this.builder.getAnalysisCache().getIR(method);
          } catch (RuntimeException e) {
            LOGGER.log(Level.FINE, e, () -> "Cannot read the IR of " + method + ".");
            // A body that cannot be read may name any function and store any attribute.
            this.names.add(null);
            this.dynamicAttributes = true;
            continue;
          }
          if (ir == null) continue;
          SymbolTable symtab = ir.getSymbolTable();
          DefUse du = this.builder.getAnalysisCache().getDefUse(ir);
          for (int vn = 1; vn <= symtab.getMaxValueNumber(); vn++)
            if (symtab.isStringConstant(vn)) {
              String constant = symtab.getStringValue(vn);
              this.names.add(constant);
            }
          boolean unreached = !this.reached.contains(method);
          for (SSAInstruction instruction : ir.getInstructions())
            if (instruction instanceof SSANewInstruction allocation) {
              // A function passed on as it is defined, as a decorator's argument is, is named by
              // the use rather than read by its name.
              String function = allocation.getConcreteType().getName().toString();
              String name = function.substring(function.lastIndexOf('/') + 1);
              if (function.startsWith("Lscript ") && isUsedBesidesDefined(du, allocation, name))
                this.names.add(name);
            } else if (instruction instanceof AstGlobalRead global) {
              String name = getBareName(global.getGlobalName());
              this.names.add(name);
              if (DYNAMIC_ATTRIBUTE_FUNCTIONS.contains(name)) this.dynamicAttributes = true;
            } else if (instruction instanceof AstLexicalRead lexical) {
              for (Access access : lexical.getAccesses()) {
                this.names.add(access.variableName());
                if (DYNAMIC_ATTRIBUTE_FUNCTIONS.contains(access.variableName()))
                  this.dynamicAttributes = true;
              }
            } else if (instruction instanceof AstPropertyRead read
                && symtab.isStringConstant(read.getMemberRef())
                && DYNAMIC_ATTRIBUTE_MEMBERS.contains(symtab.getStringValue(read.getMemberRef()))) {
              // `object.__setattr__(o, name, v)` or `o.__dict__[name] = v`.
              this.dynamicAttributes = true;
            } else if (unreached
                && instruction instanceof AstPropertyWrite write
                && symtab.isStringConstant(write.getMemberRef()))
              this.stores
                  .computeIfAbsent(
                      symtab.getStringValue(write.getMemberRef()), n -> new ArrayList<>())
                  .add(new Store(method, symtab, du, write.getObjectRef(), write.getValue()));
        }
      }
    }
  }

  /**
   * Whether a receiver in a body the call graph does not reach is a container the body builds
   * itself: a display, such as {@code []} or {@code {}}, or a call of the {@code list}, {@code
   * dict} or {@code set} builtin, read by a name the call graph's nodes bind to no function of the
   * program's own. The analysis allocates no such container, so a mutation of it mutates none the
   * analysis has (wala/ML#1182). A rebinding of the name in a body the call graph does not reach is
   * not seen, which would take a {@code global} statement rebinding a builtin's name there.
   *
   * <p>A list the body computes from one it builds is built there too (wala/ML#1255): {@code a + b}
   * and {@code a * n} when {@code a} is, unless the program defines a reflected operator, which may
   * return any list, and then only when {@code b} is as well; the IR of {@code a += b} is the same,
   * and its result is {@code a}. A slice read, {@code a[i:j]}, is a new list, unless the program
   * defines {@code __getitem__}, which may return any, and then only when {@code a} is built there.
   *
   * <p>So is a {@code collections.defaultdict} whose factory is one of those builtins, and an
   * element read off a container the body builds empty ({@link #startsEmpty}) and fills only with
   * containers it builds ({@link #holdsOnlyBuiltHere}), as {@code lists[k]} is after {@code lists =
   * {k: [] for k in keys}} or {@code lists = defaultdict(list)} (wala/ML#1523).
   *
   * @param program What the scan reads about the program.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param receiver The instruction defining the receiver, or {@code null}.
   * @return {@code true} iff the body builds the receiver.
   */
  private static boolean isBuiltHere(
      Program program, SymbolTable symtab, DefUse du, SSAInstruction receiver) {
    return isBuiltHere(program, symtab, du, receiver, new HashSet<>());
  }

  /**
   * Whether a receiver in a body the call graph does not reach is a container the body builds
   * itself; see {@link #isBuiltHere(Program, SymbolTable, DefUse, SSAInstruction)}.
   *
   * @param program What the scan reads about the program.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param receiver The instruction defining the receiver, or {@code null}.
   * @param seen The element reads already asked about, so a store of one element of a container in
   *     another of its positions ends.
   * @return {@code true} iff the body builds the receiver.
   */
  private static boolean isBuiltHere(
      Program program,
      SymbolTable symtab,
      DefUse du,
      SSAInstruction receiver,
      Set<SSAInstruction> seen) {
    if (receiver instanceof SSANewInstruction) return true;
    if (receiver instanceof SSABinaryOpInstruction binary
        && (binary.getOperator() == IBinaryOpInstruction.Operator.ADD
            || binary.getOperator() == IBinaryOpInstruction.Operator.MUL)) {
      String reflected =
          binary.getOperator() == IBinaryOpInstruction.Operator.ADD ? "__radd__" : "__rmul__";
      return isBuiltHere(program, symtab, du, du.getDef(binary.getUse(0)), seen)
          && (!program.defines(reflected)
              || isBuiltHere(program, symtab, du, du.getDef(binary.getUse(1)), seen));
    }
    // An element of a container the body builds empty and fills only with containers it builds,
    // as `lists[k]` is after `lists = {k: [] for k in keys}`, is one of those (wala/ML#1523).
    if (receiver instanceof AstPropertyRead element)
      return seen.add(element)
          && startsEmpty(program, du, du.getDef(element.getObjectRef()))
          && holdsOnlyBuiltHere(program, symtab, du, element.getObjectRef(), seen);
    if (!(receiver instanceof SSAAbstractInvokeInstruction call) || call.getNumberOfUses() == 0)
      return false;
    SSAInstruction callee = du.getDef(call.getUse(0));
    if (isSliceRead(call) && readsName(callee, SLICE_NAME))
      return !program.defines("__getitem__")
          || isBuiltHere(program, symtab, du, du.getDef(call.getUse(1)), seen);
    return isContainerBuiltin(getBuiltinName(program, callee)) || isDefaultDict(program, du, call);
  }

  /**
   * Whether a call is {@code defaultdict(f)} with {@code f} one of the {@link #CONTAINER_BUILTINS},
   * which builds an empty dict and a container for each key it is asked for that it does not hold
   * (wala/ML#1523).
   *
   * @param program What the scan reads about the program.
   * @param du The body's def-use.
   * @param call The call.
   * @return {@code true} iff the call is such a {@code defaultdict}.
   */
  private static boolean isDefaultDict(
      Program program, DefUse du, SSAAbstractInvokeInstruction call) {
    return call.getNumberOfUses() == 2
        && DEFAULT_DICT_NAME.equals(getBuiltinName(program, du.getDef(call.getUse(0))))
        && isContainerBuiltin(getBuiltinName(program, du.getDef(call.getUse(1))));
  }

  /**
   * Whether a container a body builds starts empty, so that every element it holds arrives through
   * a use of the value that defines it, as {@link #holdsOnlyBuiltHere} reads them (wala/ML#1523): a
   * display or comprehension, whose elements are stores the body makes; a call of the {@code list},
   * {@code dict} or {@code set} builtin with no argument; or a {@code defaultdict} whose factory is
   * one of those builtins. A copy, {@code list(p)}, a sum, a repetition, a slice and an element
   * read start with elements that arrive through other values.
   *
   * @param program What the scan reads about the program.
   * @param du The body's def-use.
   * @param definition The instruction defining the container, or {@code null}.
   * @return {@code true} iff the container starts empty.
   */
  private static boolean startsEmpty(Program program, DefUse du, SSAInstruction definition) {
    if (definition instanceof SSANewInstruction) return true;
    if (!(definition instanceof SSAAbstractInvokeInstruction call)) return false;
    return (call.getNumberOfUses() == 1
            && isContainerBuiltin(getBuiltinName(program, du.getDef(call.getUse(0)))))
        || isDefaultDict(program, du, call);
  }

  /**
   * Whether a name is one of the {@link #CONTAINER_BUILTINS}.
   *
   * @param name The name, or {@code null}.
   * @return {@code true} iff it is such a builtin's name.
   */
  private static boolean isContainerBuiltin(String name) {
    return name != null && CONTAINER_BUILTINS.contains(name);
  }

  /**
   * Whether a name is one of the {@link #NON_STORING_BUILTINS}.
   *
   * @param name The name, or {@code null}.
   * @return {@code true} iff it is such a builtin's name.
   */
  private static boolean isNonStoringBuiltin(String name) {
    return name != null && NON_STORING_BUILTINS.contains(name);
  }

  /**
   * The name a body reads a module-level function by, when the call graph's nodes bind that name to
   * no function of the program's own: a global, or a lexical read of a module's variable. A module
   * may bind a builtin's name to a function of its own, which may return any container.
   *
   * @param program What the scan reads about the program.
   * @param callee The instruction defining the function, or {@code null}.
   * @return The name, or {@code null} when the function is no such read.
   */
  private static String getBuiltinName(Program program, SSAInstruction callee) {
    String name;
    if (callee instanceof AstGlobalRead global) name = getBareName(global.getGlobalName());
    else if (callee instanceof AstLexicalRead lexical
        && lexical.getAccessCount() == 1
        && isModule(lexical.getAccess(0).variableDefiner()))
      name = lexical.getAccess(0).variableName();
    else return null;
    for (InstanceKey value : getVariableWrites(program.builder, program.writes, name, null))
      if (value.concreteType().getName().toString().startsWith("Lscript ")) return null;
    return name;
  }

  /**
   * Whether every element a container a body builds may hold is a container the body builds too
   * (wala/ML#1523). It is when every use of the container is one that stores nothing in it but such
   * a container: a store under a key of a value the body builds, a read that is no method that may
   * resize it, its return, a {@code for} loop over it, and a call of a {@link
   * #NON_STORING_BUILTINS} builtin on it. Any other use, such as passing it to another function,
   * which may store any value in it, or storing it in another object, is not.
   *
   * @param program What the scan reads about the program.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param container The container's value number.
   * @param seen The element reads already asked about.
   * @return {@code true} iff the container holds only containers the body builds.
   */
  private static boolean holdsOnlyBuiltHere(
      Program program, SymbolTable symtab, DefUse du, int container, Set<SSAInstruction> seen) {
    for (Iterator<SSAInstruction> uses = du.getUses(container); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (use instanceof AstPropertyRead read && read.getObjectRef() == container) {
        if (isRepositioning(symtab, read.getMemberRef()) || isAdding(symtab, read.getMemberRef()))
          return false;
      } else if (use instanceof AstPropertyWrite write && write.getObjectRef() == container) {
        if (write.getValue() == container
            || write.getMemberRef() == container
            || !isBuiltHere(program, symtab, du, du.getDef(write.getValue()), seen)) return false;
      } else if (use instanceof SSAReturnInstruction) {
        // The body ends.
      } else if (use instanceof EachElementGetInstruction get && get.getUse(0) == container) {
        // A `for` loop's step over the container, which reads it.
      } else if (!(use instanceof SSAAbstractInvokeInstruction call
          && call.getNumberOfUses() == 2
          && call.getUse(1) == container
          && isNonStoringBuiltin(getBuiltinName(program, du.getDef(call.getUse(0)))))) return false;
    }
    return true;
  }

  /**
   * Whether a method read in a body the call graph does not reach is a library function that
   * resizes no container: its receiver is a chain of attribute reads, as {@code tf.keras.backend}
   * is, off a variable that every write in the call graph binds to the module of a library
   * registered as resizing no list ({@link
   * PythonSSAPropagationCallGraphBuilder#setNonResizingLibraries}), as {@code import tensorflow as
   * tf} does (wala/ML#1182). Only the module itself counts: an object of the library, such as a
   * {@code tf.Module}, may hold a program's list as an attribute, which a method may resize.
   *
   * @param builder The builder.
   * @param libraries The type names of the modules of the libraries whose functions resize no list.
   * @param writes The values variables are written, by name and definer, filled as read.
   * @param symtab The body's symbol table.
   * @param du The body's def-use.
   * @param receiver The instruction defining the receiver, or {@code null}.
   * @param method The method's name.
   * @return {@code true} iff the method is such a function.
   */
  private static boolean isNonResizingLibraryFunction(
      PropagationCallGraphBuilder builder,
      Set<String> libraries,
      Map<List<String>, Set<InstanceKey>> writes,
      SymbolTable symtab,
      DefUse du,
      SSAInstruction receiver,
      String method) {
    SSAInstruction current = receiver;
    Set<SSAInstruction> seen = new HashSet<>();
    while (current instanceof AstPropertyRead read && seen.add(current))
      current = du.getDef(read.getObjectRef());
    String variable;
    String definer;
    if (current instanceof AstGlobalRead global) {
      variable = getBareName(global.getGlobalName());
      definer = null;
    } else if (current instanceof AstLexicalRead lexical && lexical.getAccessCount() == 1) {
      variable = lexical.getAccess(0).variableName();
      definer = lexical.getAccess(0).variableDefiner();
    } else return false;
    Set<InstanceKey> modules = getVariableWrites(builder, writes, variable, definer);
    if (modules.isEmpty()) return false;
    for (InstanceKey module : modules)
      if (!libraries.contains(module.concreteType().getName().toString())) return false;
    return true;
  }

  /**
   * The values the call graph's nodes write a variable: a global, or a module's variable, which is
   * how a module-level assignment is lowered, matched by bare name as {@link #markGlobalWrites}
   * matches them; or, given its definer, a variable of that frame.
   *
   * @param builder The builder.
   * @param writes The values variables are written, by name and definer, filled as read.
   * @param name The variable's bare name.
   * @param definer The name of the method whose frame defines the variable, or {@code null} for a
   *     global.
   * @return The written values' instance keys.
   */
  private static Set<InstanceKey> getVariableWrites(
      PropagationCallGraphBuilder builder,
      Map<List<String>, Set<InstanceKey>> writes,
      String name,
      String definer) {
    List<String> key = Arrays.asList(name, definer);
    Set<InstanceKey> cached = writes.get(key);
    if (cached != null) return cached;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> ret = new HashSet<>();
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      for (SSAInstruction instruction : ir.getInstructions())
        if (definer == null
            && instruction instanceof AstGlobalWrite write
            && name.equals(getBareName(write.getGlobalName())))
          pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, write.getVal()))
              .forEach(ret::add);
        else if (instruction instanceof AstLexicalWrite write)
          for (Access access : write.getAccesses())
            if (name.equals(access.variableName())
                && (definer == null
                    ? isModule(access.variableDefiner())
                    : definer.equals(access.variableDefiner())))
              pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, access.valueNumber()))
                  .forEach(ret::add);
    }
    writes.put(key, ret);
    return ret;
  }

  /**
   * Adds the lists a variable of a frame is written, in every node of the frame's method.
   *
   * @param builder The builder.
   * @param name The variable's name.
   * @param definer The name of the method whose frame defines the variable.
   * @param marks The mutations, which this adds to.
   * @param mutation What the mutation may do.
   */
  private static void markLexicalWrites(
      PropagationCallGraphBuilder builder,
      String name,
      String definer,
      Marks marks,
      Mutation mutation) {
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      for (SSAInstruction instruction : ir.getInstructions())
        if (instruction instanceof AstLexicalWrite write)
          for (Access access : write.getAccesses())
            if (name.equals(access.variableName()) && definer.equals(access.variableDefiner()))
              marks.mark(builder.getPointerAnalysis(), node, access.valueNumber(), mutation);
    }
  }

  /**
   * Adds the lists a global is written, in every node: by a write of the global, or by a module's
   * write of its variable of that name, which is how a module-level assignment is lowered. The
   * global is matched by its bare name, so a same-named variable of another module counts as well,
   * which only loses positions.
   *
   * @param builder The builder.
   * @param name The global's name, as its read names it.
   * @param marks The mutations, which this adds to.
   * @param mutation What the mutation may do.
   */
  private static void markGlobalWrites(
      PropagationCallGraphBuilder builder, String name, Marks marks, Mutation mutation) {
    String bare = getBareName(name);
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      for (SSAInstruction instruction : ir.getInstructions())
        if (instruction instanceof AstGlobalWrite write) {
          if (bare.equals(getBareName(write.getGlobalName())))
            marks.mark(builder.getPointerAnalysis(), node, write.getVal(), mutation);
        } else if (instruction instanceof AstLexicalWrite write)
          for (Access access : write.getAccesses())
            if (bare.equals(access.variableName()) && isModule(access.variableDefiner()))
              marks.mark(builder.getPointerAnalysis(), node, access.valueNumber(), mutation);
    }
  }

  /**
   * The bare name of a global: what follows its last space or slash, as in {@code global H} or
   * {@code global script m.py/H}.
   *
   * @param name The global's name.
   * @return Its bare name.
   */
  private static String getBareName(String name) {
    if (name == null) return "";
    return name.substring(Math.max(name.lastIndexOf(' '), name.lastIndexOf('/')) + 1);
  }

  /**
   * Whether a frame's name is a module's: a script's, whose name ends in the file's, rather than a
   * function's within it.
   *
   * @param definer The frame's name.
   * @return {@code true} iff it names a module.
   */
  private static boolean isModule(String definer) {
    return definer != null && definer.startsWith("Lscript ") && definer.endsWith(".py");
  }

  /**
   * Whether an instruction reads a variable of a name: a global or a variable of an enclosing
   * frame.
   *
   * @param instruction The instruction, or {@code null}.
   * @param name The name.
   * @return {@code true} iff it reads that name.
   */
  private static boolean readsName(SSAInstruction instruction, String name) {
    if (instruction instanceof AstGlobalRead global)
      return global.getGlobalName() != null && global.getGlobalName().endsWith(name);
    if (instruction instanceof AstLexicalRead lexical)
      for (Access access : lexical.getAccesses())
        if (name.equals(access.variableName())) return true;
    if (instruction instanceof SSANewInstruction allocation)
      return allocation.getConcreteType().getName().toString().endsWith(name);
    return false;
  }

  /**
   * Whether a body stores the value of a store under a member the analysis cannot name also in the
   * same object's append contents ({@link
   * PythonSSAPropagationCallGraphBuilder#LIST_APPEND_CONTENTS_FIELD}), where the element readers
   * look. A comprehension's body stores each element so (wala/ML#1178).
   *
   * @param ir The body.
   * @param symtab Its symbol table.
   * @param write The store.
   * @return {@code true} iff the body has such a second store.
   */
  private static boolean storesInAppendContents(IR ir, SymbolTable symtab, AstPropertyWrite write) {
    for (SSAInstruction other : ir.getInstructions())
      if (other instanceof AstPropertyWrite store
          && store.getObjectRef() == write.getObjectRef()
          && store.getValue() == write.getValue()
          && symtab.isStringConstant(store.getMemberRef())
          && PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD.equals(
              symtab.getStringValue(store.getMemberRef()))) return true;
    return false;
  }

  /**
   * Whether a method's object is a list in every way the pointer analysis knows it, so the method
   * is bound to it and its call's arguments are the values it takes, not the list it changes.
   *
   * @param pa The pointer analysis.
   * @param node The node holding the method's read.
   * @param object The value number of the method's object.
   * @return {@code true} iff the object points somewhere, and only to lists.
   */
  private static boolean isBoundToLists(PointerAnalysis<InstanceKey> pa, CGNode node, int object) {
    OrdinalSet<InstanceKey> objects =
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, object));
    if (objects.isEmpty()) return false;
    for (InstanceKey key : objects)
      if (!key.concreteType().getReference().equals(PythonTypes.list)) return false;
    return true;
  }

  /**
   * Whether a member is the name of a repositioning method ({@link #REPOSITIONING_LIST_METHODS}).
   *
   * @param symtab The symbol table.
   * @param member The member's value number.
   * @return {@code true} iff it is such a name.
   */
  private static boolean isRepositioning(SymbolTable symtab, int member) {
    return symtab.isStringConstant(member)
        && REPOSITIONING_LIST_METHODS.contains(symtab.getStringValue(member));
  }

  /**
   * Whether a member is the name of a method that may add an element unrecorded ({@link
   * #ADDING_METHODS}).
   *
   * @param symtab The symbol table.
   * @param member The member's value number.
   * @return {@code true} iff it is such a name.
   */
  private static boolean isAdding(SymbolTable symtab, int member) {
    return symtab.isStringConstant(member)
        && ADDING_METHODS.contains(symtab.getStringValue(member));
  }

  /**
   * What a call of a repositioning ({@link #REPOSITIONING_LIST_METHODS}) or adding ({@link
   * #ADDING_METHODS}) method may do.
   *
   * @param symtab The symbol table.
   * @param member The member's value number, the name of such a method.
   * @return What it may do.
   */
  private static Mutation mutation(SymbolTable symtab, int member) {
    if (!isAdding(symtab, member)) return Mutation.REPOSITION;
    return DICT_OR_SET_METHODS.contains(symtab.getStringValue(member))
        ? Mutation.ADD_TO_DICT_OR_SET
        : Mutation.ADD;
  }

  /**
   * Whether an unresolved call's callee cannot resize a list passed to it: a method read off a
   * list, which the repositioning methods govern, or a function read off a module or object of a
   * library registered as resizing no list ({@link
   * PythonSSAPropagationCallGraphBuilder#setNonResizingLibraries}), directly or through attributes,
   * as {@code tf.strings.join} is read off {@code tf}. A library function a summary models resolves
   * to its summary, so this decides only for one no summary models.
   *
   * @param pa The pointer analysis.
   * @param node The calling node.
   * @param callee The instruction defining the callee, or {@code null}.
   * @param libraries The type names of the modules of the libraries whose functions resize no list.
   * @return {@code true} iff the callee cannot resize a list.
   */
  private static boolean isNonResizing(
      PointerAnalysis<InstanceKey> pa, CGNode node, SSAInstruction callee, Set<String> libraries) {
    // The owner may be an attribute of a module, `tf.strings`, which the analysis allocates as a
    // plain object or not at all: read up the chain of attribute reads for a library's allocation.
    DefUse du = node.getDU();
    Set<SSAInstruction> seen = new HashSet<>();
    for (SSAInstruction current = callee;
        current instanceof AstPropertyRead read && seen.add(current);
        current = du.getDef(read.getObjectRef()))
      for (InstanceKey owner :
          pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef()))) {
        if (current == callee && owner.concreteType().getReference().equals(list)) return true;
        String type = owner.concreteType().getName().toString();
        for (String library : libraries) if (type.startsWith(library)) return true;
      }
    return false;
  }

  /**
   * Whether a call of the deletion builtin deletes by a name: an attribute, {@code del o.a}, or a
   * string key, {@code del d["k"]}, neither of which resizes a list. The front end passes a
   * subscript's or attribute's {@code del} what it deletes from and the key or name (wala/ML#1239).
   *
   * @param symtab The symbol table of the call's method.
   * @param invoke A call of the deletion builtin passing what it deletes from and a key.
   * @return {@code true} iff the key is a string.
   */
  private static boolean deletesByName(SymbolTable symtab, SSAAbstractInvokeInstruction invoke) {
    return symtab.isStringConstant(invoke.getUse(2));
  }

  /**
   * Whether a call of the deletion builtin that passes no container is a subscript {@code del}, as
   * in {@code del l[0]}, read from the statement's source text, for a front end that drops the
   * target. A statement whose text cannot be read is taken to be one.
   *
   * @param method The method holding the call.
   * @param invoke The call.
   * @return {@code true} unless the statement's text is read and has no subscript.
   */
  private static boolean deletesSubscript(IMethod method, SSAAbstractInvokeInstruction invoke) {
    if (!(method instanceof AstMethod astMethod) || invoke.iIndex() < 0) return true;
    Position at = astMethod.getSourcePosition(invoke.iIndex());
    if (at == null || at.getFirstLine() <= 0) return true;
    try (BufferedReader reader = new BufferedReader(at.getReader())) {
      String text =
          reader
              .lines()
              .skip(at.getFirstLine() - 1)
              .limit(Math.max(1, at.getLastLine() - at.getFirstLine() + 1))
              .collect(Collectors.joining("\n"));
      return text.indexOf('[') >= 0;
    } catch (IOException | RuntimeException e) {
      LOGGER.log(Level.FINE, e, () -> "Cannot read the source of a del in " + method + ".");
      return true;
    }
  }

  /**
   * Whether a call's targets include a builtin.
   *
   * @param targets The call's targets.
   * @param builtin The builtin's type name, such as {@link #DELETE_BUILTIN}.
   * @return {@code true} iff a target is that builtin.
   */
  private static boolean calls(Set<CGNode> targets, String builtin) {
    for (CGNode target : targets)
      if (target.getMethod().getDeclaringClass().getName().toString().equals(builtin)) return true;
    return false;
  }
}
