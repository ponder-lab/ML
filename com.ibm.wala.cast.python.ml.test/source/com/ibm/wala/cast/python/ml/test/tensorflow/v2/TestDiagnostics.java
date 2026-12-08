package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis.ConvError;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis.ReshapeError;
import com.ibm.wala.cast.python.ml.types.TensorType;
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

  /** Reshaping 6 values to 8 is reported at the reshape, naming the input and target types. */
  @Test
  public void testReshapeMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_reshape_error.py",
        "reshape_mismatch",
        Set.of(
            new ReshapeError(
                TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4, 2), at(8), null)));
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
        Set.of(new ReshapeError(TensorType.of(INT_32), TensorType.of(INT_32, 1), at(7), null)));
  }

  /**
   * A 2D convolution of a rank-3 input is reported at the convolution, naming the input's type (<a
   * href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testConv2DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_conv2d_error.py",
        "conv2d_rank3",
        Set.of(new ConvError(TensorType.of(FLOAT_32, 5, 5, 1), 2, at(8), null)));
  }

  /** A 2D convolution of a rank-4 input reports nothing. */
  @Test
  public void testConv2DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv2d_no_error.py", "conv2d_valid", Set.of());
  }

  /**
   * A 2D convolution of a rank-3 input passed by keyword is reported at the input, naming its type
   * (<a href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testConv2DKeywordMismatch()
      throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_conv2d_keyword_error.py",
        "conv2d_keyword_rank3",
        Set.of(new ConvError(TensorType.of(FLOAT_32, 5, 5, 1), 2, at(9), null)));
  }

  /**
   * A 2D convolution of a rank-3 input passed through a starred argument fails, but nothing is
   * reported, since the check cannot locate the input behind the starred argument.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1429; once the input is read from the starred tuple,
   * this reports a convolution error at line 10.
   */
  @Test
  public void testConv2DStarredMismatch()
      throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv2d_starred_error.py", "conv2d_starred_rank3", Set.of());
  }

  /**
   * A 2D convolution of a rank-3 input passed through a keyword dictionary fails, but nothing is
   * reported, since the call passes no {@code input} or {@code inputs} keyword the check can read.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1429; once the input is read from the dictionary's
   * {@code input} entry, this reports a convolution error at line 10.
   */
  @Test
  public void testConv2DKeywordDictionaryMismatch()
      throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv2d_kwargs_error.py", "conv2d_kwargs_rank3", Set.of());
  }

  /**
   * A 3D convolution of a rank-4 input is reported at the convolution's input, naming its type (<a
   * href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testConv3DMismatch() throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "tf2_test_conv3d_error.py",
        "conv3d_rank4",
        Set.of(new ConvError(TensorType.of(FLOAT_32, 4, 4, 4, 1), 3, at(9), null)));
  }

  /** A 3D convolution of a rank-5 input reports nothing. */
  @Test
  public void testConv3DValid() throws ClassHierarchyException, CancelException, IOException {
    testErrors("tf2_test_conv3d_no_error.py", "conv3d_valid", Set.of());
  }
}
