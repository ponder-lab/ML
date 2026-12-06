package com.ibm.wala.cast.python.ml.test;

import static java.util.Collections.emptyList;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.ipa.callgraph.CAstCallGraphUtil;
import com.ibm.wala.cast.lsp.AnalysisError;
import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis.ConvError;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis.ReshapeError;
import com.ibm.wala.cast.python.ml.analysis.TensorVariable;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.test.TestJythonCallGraphShape;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.SourceURLModule;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.CallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.SSAPropagationCallGraphBuilder;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.NullProgressMonitor;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.File;
import java.io.IOException;
import java.net.URI;
import java.net.URISyntaxException;
import java.util.Collections;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.StreamSupport;

public abstract class TestPythonMLCallGraphShape extends TestJythonCallGraphShape {

  @FunctionalInterface
  protected interface CheckTensorOps {
    void check(PropagationCallGraphBuilder cgBuilder, CallGraph CG, TensorTypeAnalysis result);
  }

  @Override
  protected PythonTensorAnalysisEngine makeEngine(List<File> pythonPath, String... name)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    return makeEngine(PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH, pythonPath, name);
  }

  /**
   * Builds an engine with a specific k-CFA depth. Mirrors the depth-parameterized analyzer
   * construction used in the Java streams tooling so individual tests can opt into deeper context
   * sensitivity (wala/ML#379, wala/ML#530) while the default stays at {@link
   * PythonTensorAnalysisEngine#DEFAULT_TARGETED_CFA_DEPTH}.
   *
   * @param targetedCfaDepth The k-CFA depth for the targeted context selector.
   * @param pythonPath The additional Python path entries for module resolution.
   * @param name The script module file names to analyze.
   * @return The configured engine.
   */
  protected PythonTensorAnalysisEngine makeEngine(
      int targetedCfaDepth, List<File> pythonPath, String... name)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        new PythonTensorAnalysisEngine(
            pythonPath, PythonTensorAnalysisEngine.TENSORFLOW, targetedCfaDepth);
    Set<Module> modules = HashSetFactory.make();
    for (String n : name) {
      modules.add(getScript(n));
    }
    engine.setModuleFiles(modules);
    return engine;
  }

  @Override
  protected PythonAnalysisEngine<TensorTypeAnalysis> makeEngine(String... name)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    return makeEngine(emptyList(), name);
  }

  protected void checkTensorOp(
      PropagationCallGraphBuilder cgBuilder,
      CallGraph CG,
      TensorTypeAnalysis result,
      String fn,
      String in,
      String out) {
    boolean found = false;
    Set<CGNode> nodes =
        CG.getNodes(
            MethodReference.findOrCreate(
                TypeReference.findOrCreate(PythonTypes.pythonLoader, "Ltensorflow/functions/" + fn),
                AstMethodReference.fnSelector));
    assert nodes.size() > 0;
    for (CGNode node : nodes) {
      for (Iterator<CGNode> callers = CG.getPredNodes(node); callers.hasNext(); ) {
        CGNode caller = callers.next();
        for (Iterator<CallSiteReference> sites = CG.getPossibleSites(caller, node);
            sites.hasNext(); ) {
          for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next())) {
            TensorVariable orig =
                result.getOut(
                    cgBuilder
                        .getPropagationSystem()
                        .findOrCreatePointsToSet(
                            cgBuilder.getPointerKeyForLocal(caller, call.getUse(1))));
            boolean thisOne = (in == null || in.equals(orig.getTypes().toString()));

            TensorVariable reshaped =
                result.getOut(
                    cgBuilder
                        .getPropagationSystem()
                        .findOrCreatePointsToSet(
                            cgBuilder.getPointerKeyForLocal(caller, call.getDef())));
            thisOne &= (out == null || out.equals(reshaped.getTypes().toString()));

            if (thisOne) {
              found = true;
              break;
            }
          }
        }
      }
    }
    assert found;
  }

  protected void checkTensorOps(String url, CheckTensorOps check)
      throws IllegalArgumentException, CancelException, IOException, URISyntaxException {
    PythonTensorAnalysisEngine e = new PythonTensorAnalysisEngine();
    e.setModuleFiles(Collections.singleton(new SourceURLModule(new URI(url).toURL())));
    PropagationCallGraphBuilder cgBuilder =
        (PropagationCallGraphBuilder) e.defaultCallGraphBuilder();
    CallGraph CG = cgBuilder.makeCallGraph(cgBuilder.getOptions());
    TensorTypeAnalysis result = e.performAnalysis(cgBuilder);
    System.err.println(result);
    check.check(cgBuilder, CG, result);
  }

  public static void main(String[] args)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TestPythonMLCallGraphShape driver = new TestPythonMLCallGraphShape() {};

    PythonAnalysisEngine<?> E = driver.makeEngine(Util.getPathFiles(args[1]), args[0]);

    CallGraphBuilder<? super InstanceKey> builder = E.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(E.getOptions(), new NullProgressMonitor());

    CAstCallGraphUtil.AVOID_DUMP.set(false);
    CAstCallGraphUtil.dumpCG(
        ((SSAPropagationCallGraphBuilder) builder).getCFAContextInterpreter(),
        E.getPointerAnalysis(),
        CG);
  }

  /**
   * The errors the analysis reports for a file, with the call graph it built, so a test can tell a
   * function that reports nothing from one the analysis never reached.
   *
   * @param callGraph The call graph.
   * @param errors The reported errors, keyed by the value each is reported at.
   */
  public record ErrorReport(CallGraph callGraph, Map<PointerKey, AnalysisError> errors) {}

  /**
   * Analyzes a file and returns the errors the analysis reports for it, as {@link
   * PythonTensorAnalysisEngine#getErrors()} gives them to the linter and the language server (<a
   * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>), with the call graph.
   *
   * @param filename The file to analyze.
   * @return The reported errors and the call graph.
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the file.
   */
  protected ErrorReport getErrors(String filename)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine = makeEngine(emptyList(), filename);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    Util.addPytestEntrypoints(builder);
    CallGraph callGraph = builder.makeCallGraph(builder.getOptions());
    engine.performAnalysis(builder);
    return new ErrorReport(callGraph, engine.getErrors());
  }

  /**
   * An error the analysis reports, as its line, its kind and the types it names, so a test compares
   * what the error says rather than how its message is written.
   *
   * @param line The line it is reported on.
   * @param kind Its class.
   * @param details The types and values it names: a reshape's input and target types, a
   *     convolution's input type and spatial dimensions, else its message.
   */
  public record ReportedError(int line, Class<? extends AnalysisError> kind, List<Object> details) {

    /**
     * A reshape of an input whose number of elements is not its target's.
     *
     * @param line The line it is reported on.
     * @param from The input's type.
     * @param to The target type.
     * @return The error.
     */
    public static ReportedError reshape(int line, TensorType from, TensorType to) {
      return new ReportedError(line, ReshapeError.class, List.of(from, to));
    }

    /**
     * A convolution of an input whose rank is not the convolution's.
     *
     * @param line The line it is reported on.
     * @param from The input's type.
     * @param dimensions The convolution's spatial dimensions.
     * @return The error.
     */
    public static ReportedError conv(int line, TensorType from, int dimensions) {
      return new ReportedError(line, ConvError.class, List.of(from, dimensions));
    }

    /**
     * Describes an error the analysis reported.
     *
     * @param error The error.
     * @return The error as its line, its kind and the types it names.
     */
    static ReportedError of(AnalysisError error) {
      int line = error.position().getFirstLine();
      if (error instanceof ReshapeError r) return reshape(line, r.from(), r.to());
      if (error instanceof ConvError c) return conv(line, c.from(), c.dimensions());
      return new ReportedError(line, error.getClass(), List.of(error.toString()));
    }
  }

  /**
   * Tests the errors the analysis reports in a function of a fixture (<a
   * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>). The function must be analyzed,
   * so a function that reports nothing is told apart from one the analysis never reached, and the
   * errors reported in it must be exactly the expected ones.
   *
   * @param filename The fixture.
   * @param functionName The function of the fixture whose errors are tested.
   * @param expectedErrors The errors expected in the function, none for a function that must report
   *     nothing.
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the fixture.
   */
  protected void testErrors(String filename, String functionName, Set<ReportedError> expectedErrors)
      throws ClassHierarchyException, CancelException, IOException {
    ErrorReport report = this.getErrors(filename);
    String declaringClass = "Lscript " + filename + "/" + functionName;
    assertTrue(
        functionName + " is analyzed",
        StreamSupport.stream(report.callGraph().spliterator(), false)
            .anyMatch(node -> isDeclaredBy(node, declaringClass)));

    Set<ReportedError> reported = new HashSet<>();
    report
        .errors()
        .forEach(
            (key, error) -> {
              if (key instanceof LocalPointerKey
                  && isDeclaredBy(((LocalPointerKey) key).getNode(), declaringClass))
                reported.add(ReportedError.of(error));
            });

    assertEquals("The errors reported in " + functionName, expectedErrors, reported);
  }

  /**
   * Whether a call-graph node is the body of the function a class name names.
   *
   * @param node The node.
   * @param declaringClass The function's class name.
   * @return {@code true} iff the node's method is declared by that class.
   */
  private static boolean isDeclaredBy(CGNode node, String declaringClass) {
    return node.getMethod().getDeclaringClass().getName().toString().equals(declaringClass);
  }
}
