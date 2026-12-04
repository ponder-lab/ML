package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import org.junit.Test;

/**
 * Tests the errors the analysis reports (<a
 * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>), as {@link
 * com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine#getErrors()} gives them to the
 * linter and the language server. Each check has its own fixture, {@code
 * tf2_test_<check>_errors.py}, with one function per case, and each test reads one case with {@link
 * #testErrors(String, String)} against the {@code # expect} markers in the fixture. See "Testing
 * Diagnostics" in {@code CONTRIBUTING.md} for adding a check's tests.
 */
public class TestDiagnostics extends AbstractTensorTest {

  private static final String RESHAPE = "tf2_test_reshape_errors.py";

  private static final String CONV = "tf2_test_conv_errors.py";

  /** Reshaping 6 values to 8 is reported, as a warning at the reshape. */
  @Test
  public void testReshapeMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(RESHAPE, "reshape_mismatch");
  }

  /** Reshaping 6 values to a shape of 6 reports nothing. */
  @Test
  public void testReshapeValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors(RESHAPE, "reshape_valid");
  }

  /** Reshaping to a shape whose size is inferred, {@code [-1]}, reports nothing. */
  @Test
  public void testReshapeInferred() throws ClassHierarchyException, CancelException, IOException {
    testErrors(RESHAPE, "reshape_inferred");
  }

  /**
   * Reshaping a scalar to {@code [1]} is valid but is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1184; once the check compares element counts, this
   * reports nothing, and the fixture's marker goes.
   */
  @Test
  public void testReshapeScalar() throws ClassHierarchyException, CancelException, IOException {
    testErrors(RESHAPE, "reshape_scalar");
  }

  /**
   * A 2D convolution of a rank-3 input fails, but nothing is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1396; once the convolution check reads the input
   * again, this reports a convolution error, and the fixture gets its marker.
   */
  @Test
  public void testConv2DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(CONV, "conv2d_rank3");
  }

  /** A 2D convolution of a rank-4 input reports nothing. */
  @Test
  public void testConv2DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors(CONV, "conv2d_valid");
  }

  /**
   * A 3D convolution of a rank-4 input fails, but nothing is reported.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1396; once the convolution check reads the input
   * again, this reports a convolution error, and the fixture gets its marker.
   */
  @Test
  public void testConv3DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(CONV, "conv3d_rank4");
  }

  /** A 3D convolution of a rank-5 input reports nothing. */
  @Test
  public void testConv3DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors(CONV, "conv3d_valid");
  }
}
