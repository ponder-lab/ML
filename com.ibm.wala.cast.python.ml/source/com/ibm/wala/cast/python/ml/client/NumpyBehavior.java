package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PytesttEntrypoint;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IMethod;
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
import java.util.logging.Level;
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
 * an enabler, whether or not the call graph reaches that code.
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

  /**
   * The names of the functions that run a module, or other code, the analysis cannot resolve: those
   * importing a module by a name computed at run time ({@code importlib.import_module}, {@code
   * __import__}), those loading a module from a spec or a path ({@code exec_module}, {@code
   * load_module}, {@code imp.load_source}), those running one as a script ({@code runpy.run_path},
   * {@code runpy.run_module}), and {@code exec}.
   */
  private static final Set<String> DYNAMIC_IMPORTERS =
      Set.of(
          "import_module",
          "__import__",
          "exec_module",
          "load_module",
          "load_source",
          "run_path",
          "run_module",
          "exec");

  /** The prefix of the global an import reads, which names the imported module's script. */
  private static final String SCRIPT_GLOBAL_PREFIX = "global script ";

  /** The prefix of a program script's type name. */
  private static final String SCRIPT_TYPE_PREFIX = "Lscript ";

  /** The suffix of a script's file name, which ends its body's type name. */
  private static final String PY_SUFFIX = ".py";

  /** The suffix of a script's file name where a nested type's name continues past it. */
  private static final String PY_PATH_SUFFIX = PY_SUFFIX + "/";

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
   * What a node's code tells about NumPy behavior, read once per node.
   *
   * @param imports The type names of the scripts whose modules its code imports.
   * @param enabler Whether it is program code that reads an enabler.
   * @param dynamicImport Whether it is program code that reads a dynamic importer.
   */
  private record Facts(List<String> imports, boolean enabler, boolean dynamicImport) {}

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

    boolean anyEnabler = anyEnabler(builder);

    Set<CGNode> enabled = HashSetFactory.make();
    Set<CGNode> reached = HashSetFactory.make();

    if (anyEnabler) {
      Map<CGNode, Facts> facts = HashMapFactory.make();
      for (Collection<CGNode> roots : processes(builder, cg, bodies)) {
        Set<CGNode> reach = reach(cg, bodies, roots, facts);
        reached.addAll(reach);
        boolean enabling = false;
        for (CGNode node : reach) {
          Facts nodeFacts = facts(node, facts);
          enabling |= nodeFacts.enabler() || nodeFacts.dynamicImport();
        }
        if (enabling) enabled.addAll(reach);
      }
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
        int end = type.indexOf(PY_PATH_SUFFIX);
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
   * @param facts The facts of the nodes read so far, which this extends.
   * @return The nodes it reaches, its roots among them.
   */
  private static Set<CGNode> reach(
      CallGraph cg,
      Map<String, Set<CGNode>> bodies,
      Collection<CGNode> roots,
      Map<CGNode, Facts> facts) {
    Set<CGNode> reach = HashSetFactory.make();
    Deque<CGNode> worklist = new ArrayDeque<>(roots);
    while (!worklist.isEmpty()) {
      CGNode node = worklist.pop();
      if (!reach.add(node)) continue;
      for (Iterator<CGNode> callees = cg.getSuccNodes(node); callees.hasNext(); )
        worklist.push(callees.next());
      for (String imported : facts(node, facts).imports())
        worklist.addAll(bodies.getOrDefault(imported, Set.of()));
    }
    return reach;
  }

  /**
   * A node's facts, read from its IR the first time a process reaches it. Each process's walk reads
   * them again otherwise, which costs the processes times the program's whole IR when every script
   * is a process.
   *
   * @param node The node.
   * @param facts The facts of the nodes read so far, which this extends.
   * @return The node's facts.
   */
  private static Facts facts(CGNode node, Map<CGNode, Facts> facts) {
    return facts.computeIfAbsent(
        node,
        n -> {
          IR ir = n.getIR();
          if (ir == null) return new Facts(List.of(), false, false);
          List<String> imports = new ArrayList<>();
          for (SSAInstruction instruction : ir.getInstructions())
            if (instruction instanceof AstGlobalRead read
                && read.getGlobalName().startsWith(SCRIPT_GLOBAL_PREFIX))
              imports.add("L" + read.getGlobalName().substring("global ".length()));
          boolean program = isProgramCode(n.getMethod());
          return new Facts(
              imports, program && reads(ir, ENABLERS), program && reads(ir, DYNAMIC_IMPORTERS));
        });
  }

  /**
   * Whether any program code reads an enabler, whether or not the call graph reaches it. Code the
   * call graph does not reach can still run: a function of a module imported by a name computed at
   * run time, which the analysis cannot resolve, is exactly that code, and the processes that may
   * import it enable NumPy behavior only if this answers {@code true}.
   *
   * @param builder The builder whose class hierarchy holds the program.
   * @return {@code true} iff a method of a program script reads an enabler, or one's IR cannot be
   *     read.
   */
  private static boolean anyEnabler(PropagationCallGraphBuilder builder) {
    for (IClass type : builder.getClassHierarchy()) {
      Collection<? extends IMethod> methods = type.getDeclaredMethods();
      if (methods == null) continue;
      for (IMethod method : methods) {
        if (!(method instanceof AstMethod) || method.isWalaSynthetic() || !isProgramCode(method))
          continue;
        IR ir;
        try {
          ir = builder.getAnalysisCache().getIR(method);
        } catch (RuntimeException e) {
          LOGGER.log(Level.FINE, e, () -> "Cannot read the IR of " + method + ".");
          return true;
        }
        if (ir != null && reads(ir, ENABLERS)) return true;
      }
    }
    return false;
  }

  /**
   * Whether code reads an attribute, or a global, of one of the given names.
   *
   * @param ir The code's IR.
   * @param names The names.
   * @return Whether it reads one.
   */
  private static boolean reads(IR ir, Set<String> names) {
    SymbolTable st = ir.getSymbolTable();
    for (SSAInstruction instruction : ir.getInstructions()) {
      String name = null;
      // A global read is a field read whose field name carries a "global " prefix, so it is tested
      // first, for its bare name.
      if (instruction instanceof AstGlobalRead read)
        name = read.getGlobalName().substring(read.getGlobalName().lastIndexOf(' ') + 1);
      else if (instruction instanceof SSAGetInstruction get)
        name = get.getDeclaredField().getName().toString();
      else if (instruction instanceof PythonPropertyRead read
          && st.isStringConstant(read.getMemberRef()))
        name = st.getStringValue(read.getMemberRef());
      if (name != null && names.contains(name)) return true;
    }
    return false;
  }

  /**
   * Whether a method is the analyzed program's code, rather than a library summary or a trampoline.
   *
   * @param method The method.
   * @return {@code true} iff its declaring class is a script's.
   */
  private static boolean isProgramCode(IMethod method) {
    return method.getDeclaringClass().getName().toString().startsWith(SCRIPT_TYPE_PREFIX)
        && !method.getSignature().contains(".trampoline");
  }
}
