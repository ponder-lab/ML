package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.stream.Collectors.toSet;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.lsp.AnalysisError;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import java.util.stream.StreamSupport;
import org.junit.Test;

/**
 * Tests the errors the analysis reports (<a
 * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>), as {@link
 * com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine#getErrors()} gives them to the
 * linter and the language server. Each operation is in its own function of {@code
 * tf2_test_diagnostics.py}, and each test reads the errors reported in that function: a must-fail
 * operation reports its error, at its line and with its severity, and a valid one reports nothing.
 */
public class TestDiagnostics extends AbstractTensorTest {

  private static final String FILE = "tf2_test_diagnostics.py";

  /**
   * Describes each error reported in a function of {@link #FILE}, after asserting that the analysis
   * reached the function, so an empty result means it reports nothing rather than that it was never
   * analyzed or its name was not matched.
   *
   * @param function The function's name.
   * @return Each error as its line, its severity and its message.
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the file.
   */
  private Set<String> getErrorsIn(String function)
      throws ClassHierarchyException, CancelException, IOException {
    String declaringClass = "Lscript " + FILE + "/" + function;
    ErrorReport report = this.getErrors(FILE);
    assertTrue(
        function + " is analyzed",
        StreamSupport.stream(report.callGraph().spliterator(), false)
            .anyMatch(node -> isOf(node, declaringClass)));
    return report.errors().entrySet().stream()
        .filter(e -> isIn(e.getKey(), declaringClass))
        .map(e -> describe(e.getValue()))
        .collect(toSet());
  }

  /**
   * Whether an error's key is a value of the given function.
   *
   * @param key The key the error is reported at.
   * @param declaringClass The function's class name.
   * @return {@code true} iff the key is a local of that function.
   */
  private static boolean isIn(PointerKey key, String declaringClass) {
    return key instanceof LocalPointerKey
        && isOf(((LocalPointerKey) key).getNode(), declaringClass);
  }

  /**
   * Whether a call-graph node is the body of the given function.
   *
   * @param node The node.
   * @param declaringClass The function's class name.
   * @return {@code true} iff the node's method is declared by that class.
   */
  private static boolean isOf(CGNode node, String declaringClass) {
    return node.getMethod().getDeclaringClass().getName().toString().equals(declaringClass);
  }

  /**
   * Describes an error as its line, its severity and its message.
   *
   * @param error The error.
   * @return The description.
   */
  private static String describe(AnalysisError error) {
    return error.position().getFirstLine() + " " + error.severity() + ": " + error;
  }

  /** Reshaping 6 values to 8 is reported, as a warning at the reshape. */
  @Test
  public void testReshapeMismatch() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("11 Warning: Cannot reshape float32[2][3] to float32[4][2]"),
        this.getErrorsIn("reshape_mismatch"));
  }

  /** Reshaping 6 values to a shape of 6 reports nothing. */
  @Test
  public void testReshapeValid() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("reshape_valid"));
  }

  /** Reshaping to a shape whose size is inferred, {@code [-1]}, reports nothing. */
  @Test
  public void testReshapeInferred() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("reshape_inferred"));
  }

  /**
   * Reshaping a scalar to {@code [1]} is valid but is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1184; once the check compares element counts, this
   * reports nothing.
   */
  @Test
  public void testReshapeScalar() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("31 Warning: Cannot reshape int32 to int32[1]"), this.getErrorsIn("reshape_scalar"));
  }

  /**
   * A 2D convolution of a rank-3 input fails, but nothing is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1396; once the convolution check reads the input
   * again, this reports a convolution error at line 39.
   */
  @Test
  public void testConv2DMismatch() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("conv2d_rank3"));
  }

  /** A 2D convolution of a rank-4 input reports nothing. */
  @Test
  public void testConv2DValid() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("conv2d_valid"));
  }

  /**
   * A 3D convolution of a rank-4 input fails, but nothing is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1396; once the convolution check reads the input
   * again, this reports a convolution error at line 57.
   */
  @Test
  public void testConv3DMismatch() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("conv3d_rank4"));
  }

  /** A 3D convolution of a rank-5 input reports nothing. */
  @Test
  public void testConv3DValid() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), this.getErrorsIn("conv3d_valid"));
  }

  /**
   * The file reports exactly the two reshape errors, so no error is reported outside the functions
   * the other tests read.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1184 and https://github.com/wala/ML/issues/1396;
   * once they are fixed, the scalar reshape's error goes and the two convolution errors come.
   */
  @Test
  public void testAllErrors() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of(
            "11 Warning: Cannot reshape float32[2][3] to float32[4][2]",
            "31 Warning: Cannot reshape int32 to int32[1]"),
        this.getErrors(FILE).errors().values().stream()
            .map(TestDiagnostics::describe)
            .collect(toSet()));
  }
}
