package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ssa.IterationSites;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.util.ContainerMutations;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.graph.dominators.Dominators;
import com.ibm.wala.util.intset.IntIterator;
import com.ibm.wala.util.intset.IntSet;
import com.ibm.wala.util.intset.IntSetUtil;
import com.ibm.wala.util.intset.MutableIntSet;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.logging.Logger;

/**
 * The lists a program function builds as {@code []} and then fills a number of times the analysis
 * can count, such as a shape built for a broadcast (wala/ML#1245):
 *
 * <pre>
 * shape = []
 * for _ in range(num_dims - 2):
 *     shape.append(1)
 * shape.extend([seq_length, width])
 * </pre>
 *
 * An appended element has no position, so such a list has no length the analysis records
 * (wala/ML#1404). This finds the lists whose elements are nonetheless known in order: every element
 * comes from one call of {@code append} in the body of a {@code for} loop over {@code range(n)},
 * run once per iteration, or from one call of {@code extend} with a list or tuple display, run
 * once. Each such run is a {@link Segment}; the trip counts are folded by the reader, which knows
 * the shapes.
 *
 * <p>A list qualifies only if the program can do nothing else to it, which is shown in its
 * allocating node and over the whole pointer analysis:
 *
 * <ul>
 *   <li>Its allocating node is program code without exception handlers, and every use of the list
 *       there is a counted {@code append} or {@code extend} call, or a read that follows all of
 *       them: an argument of a call whose every target is a summary or other code that is not the
 *       program's, a subscript, an iteration, a unary operation or a truth test. A store of it, a
 *       phi, a return, a binary operator, any other method, or a call into program code
 *       disqualifies it.
 *   <li>Its positioned elements, operation contents and appended contents are those the counted
 *       calls add: no positioned element at all, since it is allocated as {@code []}, and appended
 *       contents the counted {@code append} calls' arguments cover.
 *   <li>No pointer key holds it but its own local and locals of nodes that are not program code
 *       ({@link AstMethod}), such as the summaries it is passed to. A program function's local, a
 *       heap field, a static or a returned value that held it could reach code that changes it,
 *       including code the call graph does not reach.
 *   <li>The program does not mutate every list ({@link ContainerMutations#allLists()}).
 * </ul>
 *
 * <p>Computed once per builder, for every list, once its call graph is built; see {@link
 * #clearCache}.
 */
final class LoopBuiltLists {

  private static final Logger LOGGER = Logger.getLogger(LoopBuiltLists.class.getName());

  /**
   * The most elements a loop-built list's read gives. A longer one is no shape TensorFlow takes,
   * and its read declines.
   */
  static final int MAX_LENGTH = 32;

  /** A run of a loop-built list's elements, in the order the program adds them. */
  sealed interface Segment permits Appended, Extended {}

  /**
   * The elements a loop appends: one call of {@code append} in the body of a {@code for} loop over
   * {@code range(bound)}, run once per iteration.
   *
   * @param bound The value number of the {@code range} call's argument, in the list's node.
   * @param value The value number of the appended value, in the list's node.
   */
  record Appended(int bound, int value) implements Segment {}

  /**
   * The elements a call of {@code extend} adds, run once, from a list or tuple display used nowhere
   * else.
   *
   * @param display The display's allocation.
   */
  record Extended(InstanceKey display) implements Segment {}

  /**
   * A loop-built list.
   *
   * @param node The node that allocates it, in whose frame the segments' value numbers are.
   * @param segments Its segments, in program order.
   */
  record LoopBuiltList(CGNode node, List<Segment> segments) {}

  /**
   * Per builder, its loop-built lists by their allocation. The values hold the builder's call-graph
   * nodes, which keep the weak key reachable, so {@link TensorGenerator#clearCaches} removes them.
   */
  private static final Map<PropagationCallGraphBuilder, Map<InstanceKey, LoopBuiltList>> LISTS =
      new WeakHashMap<>();

  private LoopBuiltLists() {}

  /**
   * The loop-built list a list allocation is, if it is one.
   *
   * @param builder The builder whose pointer analysis models the list.
   * @param list The list's allocation.
   * @return The loop-built list, or {@code null} when the list is not one.
   */
  static LoopBuiltList get(PropagationCallGraphBuilder builder, InstanceKey list) {
    Map<InstanceKey, LoopBuiltList> lists;
    synchronized (LISTS) {
      lists = LISTS.get(builder);
    }

    if (lists == null) {
      Map<InstanceKey, LoopBuiltList> computed = compute(builder);
      synchronized (LISTS) {
        lists = LISTS.computeIfAbsent(builder, b -> computed);
      }
    }
    return lists.get(list);
  }

  /**
   * Forgets a builder's loop-built lists.
   *
   * @param builder The builder.
   */
  static void clearCache(PropagationCallGraphBuilder builder) {
    synchronized (LISTS) {
      LISTS.remove(builder);
    }
  }

  /**
   * Finds every loop-built list of a builder.
   *
   * @param builder The builder.
   * @return The loop-built lists by their allocation.
   */
  private static Map<InstanceKey, LoopBuiltList> compute(PropagationCallGraphBuilder builder) {
    ContainerMutations mutations = ContainerMutations.of(builder);

    if (mutations.allLists() || mutations.allUnappended() || mutations.allOpen()) {
      LOGGER.fine("No list is loop-built: the program may change any list.");
      return Map.of();
    }
    Map<InstanceKey, LoopBuiltList> found = HashMapFactory.make();
    Map<InstanceKey, Integer> definitions = HashMapFactory.make();
    for (CGNode node : builder.getCallGraph()) {
      if (!(node.getMethod() instanceof AstMethod)) continue;
      IR ir = node.getIR();

      if (ir == null || node.getDU() == null) continue;
      Loops loops = null;
      for (SSAInstruction instruction : ir.getInstructions()) {
        if (!(instruction instanceof SSANewInstruction allocation)
            || !allocation.getConcreteType().equals(list)
            || !isAppendedLocally(ir, node.getDU(), allocation.getDef())) continue;

        if (loops == null) loops = new Loops(ir);

        if (loops.handlesExceptions) {
          LOGGER.fine(() -> "No list in " + node + " is loop-built: it handles exceptions.");
          break;
        }
        List<Segment> segments = segments(builder, node, allocation, loops);

        if (segments == null) continue;
        InstanceKey key =
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getInstanceKeyForAllocation(node, allocation.getNewSite());

        if (key == null || !holdsOnlyItsSegments(builder, node, key, segments)) {
          LOGGER.fine(() -> "List " + key + " is not loop-built: it holds other elements.");
          continue;
        }
        found.put(key, new LoopBuiltList(node, List.copyOf(segments)));
        definitions.put(key, allocation.getDef());
      }
    }

    if (!found.isEmpty()) removeEscaped(builder, found, definitions);
    LOGGER.fine(() -> "Loop-built lists: " + found + ".");
    return found;
  }

  /**
   * Whether a local is the receiver of a read of {@code append}: a quick filter before the loop
   * analysis.
   *
   * @param ir The IR.
   * @param du Its def-use.
   * @param vn The local.
   * @return {@code true} iff a use of it reads {@code append} off it.
   */
  private static boolean isAppendedLocally(IR ir, DefUse du, int vn) {
    SymbolTable symbolTable = ir.getSymbolTable();
    for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); )
      if (uses.next() instanceof AstPropertyRead read
          && read.getObjectRef() == vn
          && symbolTable.isStringConstant(read.getMemberRef())
          && "append".equals(symbolTable.getStringValue(read.getMemberRef()))) return true;
    return false;
  }

  /**
   * A counted call of {@code append} or {@code extend} on the list, or a read of it, at a point in
   * its node.
   *
   * @param block The block of the call or read.
   * @param index The instruction index of the call or read.
   */
  private record Point(ISSABasicBlock block, int index) {}

  /**
   * A run of the list's elements and where it happens.
   *
   * @param segment The run.
   * @param header For an append, the header of its loop; otherwise {@code null}.
   * @param call For an extend, the point of its call; otherwise {@code null}.
   */
  private record Event(Segment segment, ISSABasicBlock header, Point call) {

    /**
     * Where this run starts: its loop's header, or its call.
     *
     * @return The point.
     */
    Point start() {
      return header != null ? new Point(header, -1) : call;
    }
  }

  /**
   * The segments of a list allocated as {@code []} in a node, when it is loop-built there.
   *
   * @param builder The builder.
   * @param node The node.
   * @param allocation The list's allocation.
   * @param loops The node's loops.
   * @return The segments in program order, or {@code null} when the list is not loop-built.
   */
  private static List<Segment> segments(
      PropagationCallGraphBuilder builder, CGNode node, SSANewInstruction allocation, Loops loops) {
    IR ir = node.getIR();
    DefUse du = node.getDU();
    SymbolTable symbolTable = ir.getSymbolTable();
    SSACFG cfg = ir.getControlFlowGraph();
    int vn = allocation.getDef();
    ISSABasicBlock allocationBlock = cfg.getBlockForInstruction(allocation.iIndex());
    List<Event> events = new ArrayList<>();
    List<Point> reads = new ArrayList<>();
    Set<ISSABasicBlock> countedHeaders = HashSetFactory.make();
    IterationSites sites = null;

    for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      Point point = new Point(cfg.getBlockForInstruction(use.iIndex()), use.iIndex());

      if (use instanceof EachElementGetInstruction
          || use instanceof SSAUnaryOpInstruction
          || use instanceof SSAConditionalBranchInstruction) {
        reads.add(point);
        continue;
      }

      if (use instanceof PythonInvokeInstruction call) {
        if (!isSummaryArgument(builder, node, call, vn))
          return decline(node, vn, "is passed to program code or an unresolved call");
        reads.add(point);
        continue;
      }

      if (!(use instanceof AstPropertyRead read)
          || read.getObjectRef() != vn
          || read.getMemberRef() == vn) return decline(node, vn, "has the use " + use);
      int member = read.getMemberRef();

      if (!symbolTable.isStringConstant(member)) {
        // A subscript read, `l[i]`.
        reads.add(point);
        continue;
      }
      String name = symbolTable.getStringValue(member);

      if (!"append".equals(name) && !"extend".equals(name))
        return decline(node, vn, "has its member " + name + " read");
      PythonInvokeInstruction call = soleCallOf(du, read.getDef());

      if (call == null) return decline(node, vn, "has its " + name + " read used otherwise");
      int argument = call.getUse(1);

      if (argument == vn) return decline(node, vn, "is passed to its own " + name);
      Point callPoint = new Point(cfg.getBlockForInstruction(call.iIndex()), call.iIndex());

      if ("append".equals(name)) {
        ISSABasicBlock header = loops.countingLoop(callPoint.block(), allocationBlock);

        if (header == null || !countedHeaders.add(header))
          return decline(node, vn, "is appended outside a loop counting it once per iteration");

        if (sites == null) sites = new IterationSites(ir);
        int bound = rangeBound(builder, node, header, sites);

        if (bound < 0) return decline(node, vn, "is appended in a loop not over range(n)");
        events.add(new Event(new Appended(bound, argument), header, null));
      } else {
        SSANewInstruction display = displayOnlyExtending(cfg, du, argument, call);

        if (display == null || loops.inLoopWithout(callPoint.block(), allocationBlock))
          return decline(node, vn, "is extended by other than a display or more than once");
        InstanceKey displayKey =
            builder
                .getPointerAnalysis()
                .getHeapModel()
                .getInstanceKeyForAllocation(node, display.getNewSite());

        if (displayKey == null) return decline(node, vn, "is extended by a display with no key");
        events.add(new Event(new Extended(displayKey), null, callPoint));
      }
    }

    if (events.isEmpty()) return decline(node, vn, "has no counted run");

    // The runs happen one after another, and every read after all of them.
    int[] rank = new int[events.size()];
    for (int i = 0; i < events.size(); i++)
      for (int j = 0; j < events.size(); j++) {
        if (i == j) continue;
        boolean after = loops.isAfter(events.get(j), events.get(i).start());

        if (after == loops.isAfter(events.get(i), events.get(j).start()))
          return decline(node, vn, "has runs in no fixed order");

        if (after) rank[i]++;
      }
    for (Point read : reads)
      for (Event event : events)
        if (!loops.isAfter(event, read)) return decline(node, vn, "is read before a run ends");
    Segment[] ordered = new Segment[events.size()];
    for (int i = 0; i < events.size(); i++) {
      if (ordered[rank[i]] != null) return decline(node, vn, "has runs in no fixed order");
      ordered[rank[i]] = events.get(i).segment();
    }
    return List.of(ordered);
  }

  /**
   * Logs why a list is not loop-built.
   *
   * @param node The list's node.
   * @param vn The list's value number.
   * @param reason Why.
   * @return {@code null}.
   */
  private static List<Segment> decline(CGNode node, int vn, String reason) {
    LOGGER.fine(() -> "List v" + vn + " in " + node + " is not loop-built: it " + reason + ".");
    return null;
  }

  /**
   * Whether a call takes the list only as an argument, and no target of the call is program code
   * ({@link AstMethod}): every target is a summary or a builtin, which the analysis models in full.
   * The pointer-analysis check finds a program function a summary passes the list on to.
   *
   * @param builder The builder.
   * @param node The node of the call.
   * @param call The call.
   * @param vn The list's value number.
   * @return {@code true} iff it does.
   */
  private static boolean isSummaryArgument(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction call, int vn) {
    if (call.getUse(0) == vn) return false;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());

    if (targets.isEmpty()) return false;
    for (CGNode target : targets) if (target.getMethod() instanceof AstMethod) return false;
    return true;
  }

  /**
   * The call a bound method read is used by, when that is its only use, as the callee of a call
   * with one positional argument and no keyword or starred one.
   *
   * @param du The def-use.
   * @param method The bound method's value number.
   * @return The call, or {@code null}.
   */
  private static PythonInvokeInstruction soleCallOf(DefUse du, int method) {
    if (du.getNumberOfUses(method) != 1) return null;

    if (!(du.getUses(method).next() instanceof PythonInvokeInstruction call)
        || call.getUse(0) != method
        || call.getNumberOfPositionalParameters() != 2
        || call.getNumberOfKeywordParameters() != 0
        || call.getStarredPositions().length != 0
        || call.getUse(1) == method) return null;
    return call;
  }

  /**
   * The list or tuple display a call of {@code extend} adds, when it is used nowhere else: its
   * positioned elements are then the whole of what the call adds.
   *
   * @param cfg The control-flow graph.
   * @param du The def-use.
   * @param argument The call's argument.
   * @param call The call.
   * @return The display's allocation, or {@code null}.
   */
  private static SSANewInstruction displayOnlyExtending(
      SSACFG cfg, DefUse du, int argument, PythonInvokeInstruction call) {
    if (!(du.getDef(argument) instanceof SSANewInstruction display)
        || !(display.getConcreteType().equals(list) || display.getConcreteType().equals(tuple)))
      return null;
    ISSABasicBlock block = cfg.getBlockForInstruction(display.iIndex());
    for (Iterator<SSAInstruction> uses = du.getUses(argument); uses.hasNext(); ) {
      SSAInstruction use = uses.next();

      if (use == call) continue;

      // The display's own element stores, in its block.
      if (use instanceof AstPropertyWrite write
          && write.getObjectRef() == argument
          && write.getValue() != argument
          && cfg.getBlockForInstruction(write.iIndex()).equals(block)) continue;
      return null;
    }
    return display;
  }

  /**
   * The argument of the {@code range} call a counting loop iterates directly.
   *
   * @param builder The builder.
   * @param node The node.
   * @param header The loop's header.
   * @param sites The node's iteration sites.
   * @return The argument's value number, or {@code -1} when the loop does not iterate {@code
   *     range(n)} directly.
   */
  private static int rangeBound(
      PropagationCallGraphBuilder builder,
      CGNode node,
      ISSABasicBlock header,
      IterationSites sites) {
    EachElementGetInstruction step = null;
    for (SSAInstruction instruction : header)
      if (instruction instanceof EachElementGetInstruction get) {
        if (step != null) return -1;
        step = get;
      }

    if (step == null) return -1;
    int iterable = sites.getIterable(step);

    if (iterable <= 0 || step.getUse(0) != iterable) return -1;

    if (!(node.getDU().getDef(iterable) instanceof PythonInvokeInstruction range)
        || range.getNumberOfPositionalParameters() != 2
        || range.getNumberOfKeywordParameters() != 0
        || range.getStarredPositions().length != 0
        || !TensorGeneratorFactory.callsBuiltin(node, range, "range", builder)) return -1;
    return range.getUse(1);
  }

  /**
   * Whether a loop-built list's elements are those its segments add: it has no positioned element
   * and no operation contents, and its appended contents are covered by the appended values.
   *
   * @param builder The builder.
   * @param node The list's node.
   * @param key The list's allocation.
   * @param segments Its segments.
   * @return {@code true} iff they are.
   */
  private static boolean holdsOnlyItsSegments(
      PropagationCallGraphBuilder builder, CGNode node, InstanceKey key, List<Segment> segments) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    if (TensorGenerator.integerCatalogSize(
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(key))))
        != 0) return false;

    if (!contents(builder, key, PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD)
        .isEmpty()) return false;
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    for (InstanceKey element :
        contents(builder, key, PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD)) {
      boolean covered = false;
      for (Segment segment : segments) {
        if (!(segment instanceof Appended appended)) continue;
        int value = appended.value();

        if (symbolTable.isConstant(value)
            ? element instanceof ConstantKey<?> constant
                && Objects.equals(constant.getValue(), symbolTable.getConstantValue(value))
            : pointerAnalysis
                .getPointsToSet(pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, value))
                .contains(element)) {
          covered = true;
          break;
        }
      }

      if (!covered) return false;
    }
    return true;
  }

  /**
   * A list's contents under one of its order-free names.
   *
   * @param builder The builder.
   * @param key The list.
   * @param name The name.
   * @return The contents.
   */
  private static OrdinalSet<InstanceKey> contents(
      PropagationCallGraphBuilder builder, InstanceKey key, String name) {
    IField field =
        builder
            .getClassHierarchy()
            .resolveField(FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(name), Root));

    if (field == null) return OrdinalSet.empty();
    return builder
        .getPointerAnalysis()
        .getPointsToSet(builder.getPointerKeyForInstanceField(key, field));
  }

  /**
   * Removes the lists a pointer key other than their own local or a local of a node that is not
   * program code holds, in one pass over the pointer analysis. A key whose points-to set the system
   * computes from its definition, an allocation or a constant, holds only what that defines, so it
   * is skipped.
   *
   * @param builder The builder.
   * @param found The lists, by their allocation.
   * @param definitions Each list's value number in its node.
   */
  private static void removeEscaped(
      PropagationCallGraphBuilder builder,
      Map<InstanceKey, LoopBuiltList> found,
      Map<InstanceKey, Integer> definitions) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    MutableIntSet candidates = IntSetUtil.make();
    Map<Integer, InstanceKey> byIndex = HashMapFactory.make();
    for (InstanceKey key : found.keySet()) {
      int index = pointerAnalysis.getInstanceKeyMapping().getMappedIndex(key);

      if (index < 0) continue;
      candidates.add(index);
      byIndex.put(index, key);
    }

    if (candidates.isEmpty()) return;
    Set<InstanceKey> escaped = HashSetFactory.make();
    for (PointerKey pointerKey : pointerAnalysis.getPointerKeys()) {
      if (builder.getPropagationSystem().isImplicit(pointerKey)) continue;
      IntSet backing = pointerAnalysis.getPointsToSet(pointerKey).getBackingSet();

      if (backing == null || !backing.containsAny(candidates)) continue;
      for (IntIterator indices = backing.intersection(candidates).intIterator();
          indices.hasNext(); ) {
        InstanceKey key = byIndex.get(indices.next());

        if (pointerKey instanceof LocalPointerKey local
            && (!(local.getNode().getMethod() instanceof AstMethod)
                || (local.getNode().equals(found.get(key).node())
                    && local.getValueNumber() == definitions.get(key)))) continue;

        if (escaped.add(key))
          LOGGER.fine(() -> "Loop-built list " + key + " escapes through " + pointerKey + ".");
      }
    }
    found.keySet().removeAll(escaped);
  }

  /**
   * The natural loops of one IR, over its normal control flow. An exception edge leaves the frame
   * when the IR has no handler, so a loop's body runs in order; an IR with one is not analyzed.
   */
  private static final class Loops {

    /** The control-flow graph. */
    final SSACFG cfg;

    /** Whether the IR has an exception handler. */
    final boolean handlesExceptions;

    /** The dominators, or {@code null} when the IR handles exceptions. */
    final Dominators<ISSABasicBlock> dominators;

    /** Each loop's body, by its header. */
    final Map<ISSABasicBlock, Set<ISSABasicBlock>> bodies = HashMapFactory.make();

    /** Each loop's back-edge sources, by its header. */
    final Map<ISSABasicBlock, Set<ISSABasicBlock>> latches = HashMapFactory.make();

    /**
     * Finds the loops of an IR.
     *
     * @param ir The IR.
     */
    Loops(IR ir) {
      this.cfg = ir.getControlFlowGraph();
      boolean handles = false;
      for (ISSABasicBlock block : cfg) if (block.isCatchBlock()) handles = true;
      this.handlesExceptions = handles;

      if (handles) {
        this.dominators = null;
        return;
      }
      this.dominators = Dominators.make(cfg, cfg.entry());
      for (ISSABasicBlock block : cfg)
        for (ISSABasicBlock successor : cfg.getNormalSuccessors(block))
          if (dominates(successor, block))
            latches.computeIfAbsent(successor, h -> HashSetFactory.make()).add(block);
      for (Map.Entry<ISSABasicBlock, Set<ISSABasicBlock>> loop : latches.entrySet()) {
        ISSABasicBlock header = loop.getKey();
        Set<ISSABasicBlock> body = HashSetFactory.make();
        body.add(header);
        Deque<ISSABasicBlock> work = new ArrayDeque<>(loop.getValue());
        while (!work.isEmpty()) {
          ISSABasicBlock block = work.pop();

          if (!body.add(block)) continue;
          for (ISSABasicBlock predecessor : cfg.getNormalPredecessors(block))
            if (!body.contains(predecessor)) work.push(predecessor);
        }
        bodies.put(header, body);
      }
    }

    /**
     * Whether one block dominates another.
     *
     * @param dominator The first block.
     * @param block The second block.
     * @return {@code true} iff every path from the entry to the second block passes the first.
     */
    boolean dominates(ISSABasicBlock dominator, ISSABasicBlock block) {
      return dominators.isDominatedBy(block, dominator);
    }

    /**
     * The loop that counts an append in a block: the one loop containing the block but not the
     * list's allocation, which dominates it, left only through its header, with the block run once
     * per iteration. Every other loop containing the block also contains the allocation, so it
     * makes a new list each time.
     *
     * @param block The append's block.
     * @param allocation The list allocation's block.
     * @return The loop's header, or {@code null} when there is no such loop.
     */
    ISSABasicBlock countingLoop(ISSABasicBlock block, ISSABasicBlock allocation) {
      ISSABasicBlock counting = null;
      for (Map.Entry<ISSABasicBlock, Set<ISSABasicBlock>> loop : bodies.entrySet()) {
        Set<ISSABasicBlock> body = loop.getValue();

        if (!body.contains(block) || body.contains(allocation)) continue;

        if (counting != null) return null;
        counting = loop.getKey();
      }

      if (counting == null || !dominates(allocation, counting)) return null;
      Set<ISSABasicBlock> body = bodies.get(counting);
      // Left only through the header: no `break` or `return` in the body.
      for (ISSABasicBlock member : body)
        if (!member.equals(counting))
          for (ISSABasicBlock successor : cfg.getNormalSuccessors(member))
            if (!body.contains(successor)) return null;
      // Run once per iteration: no `continue` around it, and no branch.
      for (ISSABasicBlock latch : latches.get(counting)) if (!dominates(block, latch)) return null;
      return counting;
    }

    /**
     * Whether a block is in a loop that does not contain the list's allocation, so it may run more
     * than once per list.
     *
     * @param block The block.
     * @param allocation The list allocation's block.
     * @return {@code true} iff it is.
     */
    boolean inLoopWithout(ISSABasicBlock block, ISSABasicBlock allocation) {
      for (Set<ISSABasicBlock> body : bodies.values())
        if (body.contains(block) && !body.contains(allocation)) return true;
      return false;
    }

    /**
     * Whether a point runs only after a run of the list's elements is complete: after its loop has
     * exited, or after its call.
     *
     * @param event The run.
     * @param point The point; an index of {@code -1} is the start of its block.
     * @return {@code true} iff it does.
     */
    boolean isAfter(Event event, Point point) {
      if (event.header() != null)
        return dominates(event.header(), point.block())
            && !bodies.get(event.header()).contains(point.block());
      Point call = event.call();
      return point.block().equals(call.block())
          ? point.index() > call.index()
          : dominates(call.block(), point.block());
    }
  }
}
