package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.python.ipa.callgraph.PytesttEntrypoint;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.Entrypoint;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.logging.Logger;

/**
 * Where a program may run with TensorFlow's NumPy behavior enabled, under which a {@code tf.Tensor}
 * gains NumPy's methods, {@code astype} among them (<a
 * href="https://github.com/wala/ML/issues/1533">wala/ML#1533</a>).
 *
 * <p>The switch is per process: {@code enable_numpy_behavior} changes the {@code Tensor} class of
 * the interpreter that calls it, and no other. So the question is asked of each process the
 * analysis models, and a node may run with the switch on iff a process that turns it on reaches the
 * node. The processes come from the analysis's entrypoints: the pytest test functions form one
 * process, the pytest run, and every other entrypoint, a script's body, is a process of its own.
 *
 * <p>A process reaches what its entrypoints reach in the call graph and, since an import runs the
 * imported module's body, the bodies of the modules its code imports, transitively. The call graph
 * does not hold that second edge: an imported module's body is called only from the fake root, as
 * an entrypoint of its own, and the import is a read of the global that names the module's script.
 * A package import reads its {@code __init__}, whose body reads its submodules, so the whole
 * package joins the process; that over-approximates the submodules the program imports, which costs
 * only precision.
 *
 * <p>A process turns the switch on when its code reads an attribute named in {@link #ENABLERS}. The
 * test is by name, as {@link TensorGenerator}'s graph-mode test is, so it covers each spelling and
 * alias of the call, and a call the analysis does not model; a stray name costs only precision. A
 * process that imports a module by a name computed at run time may import an enabling module the
 * analysis cannot see, so such a process counts as enabling whenever any code of the program reads
 * an enabler.
 */
public final class NumpyBehavior {

  private static final Logger LOGGER = Logger.getLogger(NumpyBehavior.class.getName());

  /**
   * The names of the functions that turn NumPy behavior on: {@code
   * tensorflow.python.ops.numpy_ops.np_config.enable_numpy_behavior} and its public export, {@code
   * tf.experimental.numpy.experimental_enable_numpy_behavior}.
   */
  private static final Set<String> ENABLERS =
      Set.of("enable_numpy_behavior", "experimental_enable_numpy_behavior");

  /** The names of the functions that import a module by a name computed at run time. */
  private static final Set<String> DYNAMIC_IMPORTERS = Set.of("import_module", "__import__");

  /** The prefix of the global an import reads, which names the imported module's script. */
  private static final String SCRIPT_GLOBAL_PREFIX = "global script ";

  /** The prefix of a program script's type name. */
  private static final String SCRIPT_TYPE_PREFIX = "Lscript ";

  /** The suffix of a script's file name, which ends its body's type name. */
  private static final String PY_SUFFIX = ".py";

  /** The file name of a module pytest imports before the test modules of its directory. */
  private static final String CONFTEST = "conftest.py";

  /** Per builder, the answer for its program. */
  private static final Map<PropagationCallGraphBuilder, Answer> ANSWERS =
      Collections.synchronizedMap(new WeakHashMap<>());

  private NumpyBehavior() {}

  /**
   * The program's processes' reach, as far as NumPy behavior goes.
   *
   * @param enabled The nodes a process that may turn NumPy behavior on reaches.
   * @param reached The nodes some process reaches.
   * @param anyEnabler Whether any program code reads an enabler.
   */
  private record Answer(Set<CGNode> enabled, Set<CGNode> reached, boolean anyEnabler) {}

  /**
   * Whether a node may run with NumPy behavior enabled.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph holds the node.
   * @param node The node.
   * @return {@code true} iff a process that may turn NumPy behavior on reaches the node, or no
   *     process reaches it and the program may turn the behavior on somewhere.
   */
  public static boolean mayBeEnabled(PropagationCallGraphBuilder builder, CGNode node) {
    Answer answer = ANSWERS.computeIfAbsent(builder, NumpyBehavior::compute);
    return answer.enabled().contains(node)
        || (answer.anyEnabler() && !answer.reached().contains(node));
  }

  /**
   * Drops a builder's memoized answer. Its nodes keep the weak key reachable, so {@link
   * TensorGenerator#clearCaches} must call this.
   *
   * @param builder The builder.
   */
  static void clearCache(PropagationCallGraphBuilder builder) {
    ANSWERS.remove(builder);
  }

  private static Answer compute(PropagationCallGraphBuilder builder) {
    CallGraph cg = builder.getCallGraph();

    // The script bodies, by the type name an import's global read gives.
    Map<String, Set<CGNode>> bodies = HashMapFactory.make();
    for (CGNode node : cg) {
      String type = node.getMethod().getDeclaringClass().getName().toString();
      if (type.startsWith(SCRIPT_TYPE_PREFIX))
        bodies.computeIfAbsent(type, k -> HashSetFactory.make()).add(node);
    }

    boolean anyEnabler = false;
    for (CGNode node : cg)
      if (isProgramCode(node) && reads(node, ENABLERS)) {
        anyEnabler = true;
        break;
      }

    Set<CGNode> enabled = HashSetFactory.make();
    Set<CGNode> reached = HashSetFactory.make();
    if (anyEnabler)
      for (Collection<CGNode> roots : processes(builder, cg, bodies)) {
        Set<CGNode> reach = reach(cg, bodies, roots);
        reached.addAll(reach);
        boolean enabling = false;
        boolean dynamicImport = false;
        for (CGNode node : reach)
          if (isProgramCode(node)) {
            enabling |= reads(node, ENABLERS);
            dynamicImport |= reads(node, DYNAMIC_IMPORTERS);
          }
        if (enabling || dynamicImport) enabled.addAll(reach);
      }

    final boolean any = anyEnabler;
    LOGGER.fine(
        () ->
            "NumpyBehavior: anyEnabler="
                + any
                + ", enabled nodes="
                + enabled.size()
                + ", reached nodes="
                + reached.size()
                + ".");
    return new Answer(enabled, reached, anyEnabler);
  }

  /**
   * The roots of each process the analysis models. The pytest run is one process: its roots are the
   * nodes of the test functions, the bodies of the modules that declare them, which pytest imports
   * to collect them, and the bodies of the {@code conftest.py} files, which it imports first. Every
   * other entrypoint, a script's body, is a process of its own.
   *
   * @param builder The builder whose options hold the entrypoints.
   * @param cg The call graph.
   * @param bodies The script bodies, by type name.
   * @return The roots of each process.
   */
  private static List<Collection<CGNode>> processes(
      PropagationCallGraphBuilder builder, CallGraph cg, Map<String, Set<CGNode>> bodies) {
    List<Collection<CGNode>> processes = new ArrayList<>();
    Set<CGNode> pytest = HashSetFactory.make();
    for (Entrypoint entrypoint : builder.getOptions().getEntrypoints()) {
      Set<CGNode> nodes = cg.getNodes(entrypoint.getMethod().getReference());

      if (entrypoint instanceof PytesttEntrypoint) {
        pytest.addAll(nodes);
        String type = entrypoint.getMethod().getDeclaringClass().getName().toString();
        int end = type.indexOf(PY_SUFFIX);
        if (end > 0)
          pytest.addAll(bodies.getOrDefault(type.substring(0, end + PY_SUFFIX.length()), Set.of()));
      } else if (!nodes.isEmpty()) processes.add(nodes);
    }

    if (!pytest.isEmpty()) {
      bodies.forEach(
          (type, nodes) -> {
            if (type.endsWith("/" + CONFTEST) || type.equals(SCRIPT_TYPE_PREFIX + CONFTEST))
              pytest.addAll(nodes);
          });
      processes.add(pytest);
    }
    return processes;
  }

  /**
   * The nodes a process reaches from its roots: their callees, and the bodies of the modules their
   * code imports, transitively.
   *
   * @param cg The call graph.
   * @param bodies The script bodies, by type name.
   * @param roots The process's roots.
   * @return The nodes it reaches, its roots among them.
   */
  private static Set<CGNode> reach(
      CallGraph cg, Map<String, Set<CGNode>> bodies, Collection<CGNode> roots) {
    Set<CGNode> reach = HashSetFactory.make();
    Deque<CGNode> worklist = new ArrayDeque<>(roots);
    while (!worklist.isEmpty()) {
      CGNode node = worklist.pop();
      if (!reach.add(node)) continue;
      for (Iterator<CGNode> callees = cg.getSuccNodes(node); callees.hasNext(); )
        worklist.push(callees.next());
      IR ir = node.getIR();
      if (ir != null)
        for (SSAInstruction instruction : ir.getInstructions())
          if (instruction instanceof AstGlobalRead read
              && read.getGlobalName().startsWith(SCRIPT_GLOBAL_PREFIX))
            worklist.addAll(
                bodies.getOrDefault(
                    "L" + read.getGlobalName().substring("global ".length()), Set.of()));
    }
    return reach;
  }

  /**
   * Whether a node's code reads an attribute, or a global, of one of the given names.
   *
   * @param node The node.
   * @param names The names.
   * @return Whether it reads one.
   */
  private static boolean reads(CGNode node, Set<String> names) {
    IR ir = node.getIR();
    if (ir == null) return false;
    SymbolTable st = ir.getSymbolTable();
    for (SSAInstruction instruction : ir.getInstructions()) {
      String name = null;
      if (instruction instanceof SSAGetInstruction get)
        name = get.getDeclaredField().getName().toString();
      else if (instruction instanceof PythonPropertyRead read
          && st.isStringConstant(read.getMemberRef()))
        name = st.getStringValue(read.getMemberRef());
      else if (instruction instanceof AstGlobalRead read)
        name = read.getGlobalName().substring(read.getGlobalName().lastIndexOf(' ') + 1);
      if (name != null && names.contains(name)) return true;
    }
    return false;
  }

  /**
   * Whether a node is the analyzed program's code, rather than a library summary or a trampoline.
   *
   * @param node The node.
   * @return {@code true} iff its declaring class is a script's.
   */
  private static boolean isProgramCode(CGNode node) {
    return node.getMethod().getDeclaringClass().getName().toString().startsWith(SCRIPT_TYPE_PREFIX)
        && !node.getMethod().getSignature().contains(".trampoline");
  }
}
