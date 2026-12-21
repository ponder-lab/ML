package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.NumpyBehavior;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.StreamSupport;
import org.junit.Test;

/**
 * Tests which of a program's functions may run with TensorFlow's NumPy behavior enabled (<a
 * href="https://github.com/wala/ML/issues/1533">wala/ML#1533</a>). The switch is per process: each
 * script the analysis is given runs as a process of its own, the pytest test functions run as one,
 * and a process runs what it calls and the bodies of the modules it imports. Each fixture asserts,
 * at run time, whether its function sees the switch.
 */
public class TestNumpyBehaviorProcesses extends AbstractTensorTest {

  private static final String PROJECT = "np_behavior";

  /** Of two scripts, only the one that enables NumPy behavior runs its function with it. */
  @Test
  public void testTwoScripts() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("f_on"), List.of("f_off"), false, "driver_on.py", "driver_off.py");
  }

  /** A script that imports a module enabling NumPy behavior at its top level runs with it. */
  @Test
  public void testImportedModule() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("g"), List.of("f_off"), false, "importer.py", "shared_enabler.py", "driver_off.py");
  }

  /**
   * A script that imports a package's submodule, {@code import pkg.mod}, runs the package's
   * initializer, which enables NumPy behavior.
   */
  @Test
  public void testPackageSubmodule() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("k"),
        List.of(),
        false,
        "importer_dotted.py",
        "np_pkg/__init__.py",
        "np_pkg/mod.py");
  }

  /**
   * A script that imports a submodule from its package, {@code from pkg import mod}, runs the
   * package's initializer, which enables NumPy behavior.
   */
  @Test
  public void testPackageFromImport() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("k"), List.of(), false, "importer_from.py", "np_pkg/__init__.py", "np_pkg/mod.py");
  }

  /** An import inside a function enables NumPy behavior for the process that calls it. */
  @Test
  public void testImportInFunction() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("m"), List.of(), false, "importer_in_function.py", "shared_enabler.py");
  }

  /**
   * A script that imports a module by a name computed at run time may import one that enables NumPy
   * behavior, so it may run with it when any module of the program enables it.
   */
  @Test
  public void testDynamicImport() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("d"),
        List.of("f_off"),
        false,
        "dynamic_importer.py",
        "shared_enabler.py",
        "driver_off.py");
  }

  /** NumPy behavior enabled through {@code tf.experimental.numpy}. */
  @Test
  public void testPublicExport() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("s"), List.of(), false, "spelling_public.py");
  }

  /** NumPy behavior enabled through the {@code tnp} alias of TensorFlow's NumPy module. */
  @Test
  public void testAlias() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("s"), List.of(), false, "spelling_alias.py");
  }

  /** NumPy behavior enabled through the function imported by name. */
  @Test
  public void testImportedFunction() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("s"), List.of(), false, "spelling_from.py");
  }

  /**
   * A script that imports a module with the built-in {@code __import__}, by a name computed at run
   * time, may run a function of it that enables NumPy behavior.
   */
  @Test
  public void testDynamicBuiltinImport()
      throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("b"),
        List.of("f_off"),
        false,
        "dynamic_builtin.py",
        "dyn_enabler_fn.py",
        "driver_off.py");
  }

  /** NumPy behavior enabled through the function a star import binds, which is read as a global. */
  @Test
  public void testStarImport() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("s"), List.of(), false, "spelling_star.py");
  }

  /**
   * Pytest collects every test module before it runs a test, so a test of a module that does not
   * enable NumPy behavior runs with it when another collected module does.
   */
  @Test
  public void testPytestRun() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("test_on", "test_off"), List.of(), true, "test_np_on.py", "test_np_off.py");
  }

  /** Control for {@link #testPytestRun()}: alone, a test module runs without NumPy behavior. */
  @Test
  public void testPytestRunAlone() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of(), List.of("test_plain"), true, "test_np_plain.py");
  }

  /**
   * Control for {@link #testPytestRun()}: a script that enables NumPy behavior is a process of its
   * own, so the pytest run beside it runs its tests without it.
   */
  @Test
  public void testPytestRunBesideScript()
      throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(List.of("f_on"), List.of("test_plain"), true, "test_np_plain.py", "driver_on.py");
  }

  /**
   * Pytest imports a {@code conftest.py} before it collects the test modules beside it, so a test
   * of a module that does not enable NumPy behavior runs with it when the {@code conftest.py} does.
   */
  @Test
  public void testPytestRunConftest() throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("test_conftest"),
        List.of(),
        true,
        "conftest_run/conftest.py",
        "conftest_run/test_np_conftest.py");
  }

  /**
   * A script that imports a module by a name computed at run time may run a function of it that
   * enables NumPy behavior, though no call the analysis resolves reaches that function.
   */
  @Test
  public void testDynamicallyImportedFunction()
      throws ClassHierarchyException, CancelException, IOException {
    assertEnabled(
        List.of("e"),
        List.of("f_off"),
        false,
        "dynamic_caller.py",
        "dyn_enabler_fn.py",
        "driver_off.py");
  }

  /**
   * Analyzes the given scripts of the project and checks which of the given functions may run with
   * NumPy behavior enabled.
   *
   * @param enabled The functions that run with it.
   * @param disabled The functions that run without it.
   * @param pytest Whether to add the pytest test functions as entrypoints.
   * @param files The scripts, relative to the project.
   */
  private void assertEnabled(
      List<String> enabled, List<String> disabled, boolean pytest, String... files)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(
            getPathFiles(PROJECT),
            Arrays.stream(files).map(f -> PROJECT + "/" + f).toArray(String[]::new));
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    if (pytest) Util.addPytestEntrypoints(builder);
    CallGraph cg = builder.makeCallGraph(builder.getOptions());

    for (String function : enabled)
      for (CGNode node : nodes(cg, function))
        assertTrue(
            function + " runs with NumPy behavior", NumpyBehavior.mayBeEnabled(builder, node));

    for (String function : disabled)
      for (CGNode node : nodes(cg, function))
        assertFalse(
            function + " runs without NumPy behavior", NumpyBehavior.mayBeEnabled(builder, node));
  }

  /**
   * The nodes of a function the call graph holds, at least one.
   *
   * @param cg The call graph.
   * @param function The function's name.
   * @return Its nodes.
   */
  private static List<CGNode> nodes(CallGraph cg, String function) {
    List<CGNode> nodes =
        StreamSupport.stream(cg.spliterator(), false)
            .filter(
                n ->
                    n.getMethod().getDeclaringClass().getName().toString().endsWith("/" + function))
            .collect(Collectors.toList());
    assertEquals(function + " is reached once", 1, nodes.size());
    return nodes;
  }
}
