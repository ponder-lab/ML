package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.eclipse.lsp4j.DiagnosticSeverity.Error;
import static org.eclipse.lsp4j.DiagnosticSeverity.Warning;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * Tests the errors the analysis reports (<a
 * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>), as {@link
 * com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine#getErrors()} gives them to the
 * linter and the language server.
 */
public class TestDiagnostics extends AbstractTensorTest {

  /** Reshaping 6 values to 8 is reported, as a warning at the reshape. */
  @Test
  public void testReshapeMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_reshape_error.py",
        "reshape_mismatch",
        Set.of(new ExpectedError(8, Warning, "Cannot reshape float32[2][3] to float32[4][2]")));
  }

  /** Reshaping 6 values to a shape of 6 reports nothing. */
  @Test
  public void testReshapeValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_reshape_no_error.py", "reshape_valid", Set.of());
  }

  /** Reshaping to a shape whose size is inferred, {@code [-1]}, reports nothing. */
  @Test
  public void testReshapeInferred() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_reshape_inferred_no_error.py", "reshape_inferred", Set.of());
  }

  /**
   * Reshaping a scalar to {@code [1]} is valid but is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1184; once the check compares element counts, this
   * reports nothing.
   */
  @Test
  public void testReshapeScalar() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_reshape_scalar_error.py",
        "reshape_scalar",
        Set.of(new ExpectedError(7, Warning, "Cannot reshape int32 to int32[1]")));
  }

  /**
   * A 2D convolution of a rank-3 input is reported, as an error at its input (<a
   * href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testConv2DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_conv2d_error.py",
        "conv2d_rank3",
        Set.of(
            new ExpectedError(
                8,
                Error,
                "Bad type to convolve float32[5][5][1], needs 4 dimensions (possible fix:"
                    + " tf.reshape(tf.ones([5, 5, 1]), [5, 5, 1, 1]))")));
  }

  /** A 2D convolution of a rank-4 input reports nothing. */
  @Test
  public void testConv2DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv2d_no_error.py", "conv2d_valid", Set.of());
  }

  /**
   * A 3D convolution of a rank-4 input is reported, as an error at its input, on the call's second
   * line (<a href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testConv3DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_conv3d_error.py",
        "conv3d_rank4",
        Set.of(
            new ExpectedError(
                9,
                Error,
                "Bad type to convolve float32[4][4][4][1], needs 5 dimensions (possible fix:"
                    + " tf.reshape(tf.ones([4, 4, 4, 1]), [4, 4, 4, 1, 1]))")));
  }

  /** A 3D convolution of a rank-5 input reports nothing. */
  @Test
  public void testConv3DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv3d_no_error.py", "conv3d_valid", Set.of());
  }
}
