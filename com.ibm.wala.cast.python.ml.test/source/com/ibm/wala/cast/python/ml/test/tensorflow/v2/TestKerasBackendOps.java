package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The Keras backend's {@code tf.keras.backend.square}, {@code sqrt}, {@code flatten}, {@code
 * reshape} and {@code softmax} are typed as their {@code tf} counterparts, reading their input by
 * position or by the keyword {@code x} (<a
 * href="https://github.com/wala/ML/issues/1558">wala/ML#1558</a>).
 */
public class TestKerasBackendOps extends AbstractTensorTest {

  /** A {@code float32} tensor of shape {@code (2, 3, 5)}. */
  private static final TensorType FLOAT32_2_3_5 = TensorType.of(FLOAT_32, 2, 3, 5);

  /** A {@code int32} tensor of shape {@code (2, 3)}. */
  private static final TensorType INT32_2_3 = TensorType.of(INT_32, 2, 3);

  /** A {@code float64} tensor of shape {@code (2, 3)}. */
  private static final TensorType FLOAT64_2_3 = TensorType.of(FLOAT_64, 2, 3);

  /** A {@code float32} tensor of shape {@code (30,)}. */
  private static final TensorType FLOAT32_30 = TensorType.of(FLOAT_32, 30);

  /** A {@code int32} tensor of shape {@code (6,)}. */
  private static final TensorType INT32_6 = TensorType.of(INT_32, 6);

  /** A {@code float32} tensor of shape {@code (1,)}. */
  private static final TensorType FLOAT32_1 = TensorType.of(FLOAT_32, 1);

  /** A {@code float32} tensor of shape {@code (5, 6)}. */
  private static final TensorType FLOAT32_5_6 = TensorType.of(FLOAT_32, 5, 6);

  /** A {@code int32} tensor of shape {@code (3, 2)}. */
  private static final TensorType INT32_3_2 = TensorType.of(INT_32, 3, 2);

  /** A {@code float32} tensor of shape {@code (10, 3)}. */
  private static final TensorType FLOAT32_10_3 = TensorType.of(FLOAT_32, 10, 3);

  /** A {@code float32} tensor of shape {@code (1, 3, 5)}. */
  private static final TensorType FLOAT32_1_3_5 = TensorType.of(FLOAT_32, 1, 3, 5);

  /** The input passed by position. */
  @Test
  public void testKerasBackendSquare()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_square.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3_5)));
  }

  /** The input passed by keyword. */
  @Test
  public void testKerasBackendSquareKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_square_keyword.py", "consume", 1, 1, Map.of(2, Set.of(INT32_2_3)));
  }

  /** The result read as an operand of a subtraction. */
  @Test
  public void testKerasBackendSquareOperand()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_square_operand.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(FLOAT32_1_3_5)));
  }

  /** The input passed by position. */
  @Test
  public void testKerasBackendSqrt() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_sqrt.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3_5)));
  }

  /** The input passed by keyword. */
  @Test
  public void testKerasBackendSqrtKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_sqrt_keyword.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT64_2_3)));
  }

  /** The input passed by position. */
  @Test
  public void testKerasBackendFlatten()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_flatten.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_30)));
  }

  /** The input passed by keyword. */
  @Test
  public void testKerasBackendFlattenKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_flatten_keyword.py", "consume", 1, 1, Map.of(2, Set.of(INT32_6)));
  }

  /** A scalar input gives one axis of one element. */
  @Test
  public void testKerasBackendFlattenScalar()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_flatten_scalar.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_1)));
  }

  /** The input and {@code shape} passed by position. */
  @Test
  public void testKerasBackendReshape()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_reshape.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_5_6)));
  }

  /** The input and {@code shape} passed by keyword. */
  @Test
  public void testKerasBackendReshapeKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_reshape_keyword.py", "consume", 1, 1, Map.of(2, Set.of(INT32_3_2)));
  }

  /** The input passed by position and {@code shape}, holding a {@code -1}, by keyword. */
  @Test
  public void testKerasBackendReshapeMixed()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_reshape_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(FLOAT32_10_3)));
  }

  /** The input passed by position. */
  @Test
  public void testKerasBackendSoftmax()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_softmax.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3_5)));
  }

  /** The input and {@code axis} passed by keyword. */
  @Test
  public void testKerasBackendSoftmaxKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_softmax_keyword.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(FLOAT64_2_3)));
  }

  /** The input passed by position and {@code axis} by keyword. */
  @Test
  public void testKerasBackendSoftmaxMixed()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_softmax_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(FLOAT32_2_3_5)));
  }

  /**
   * The result read as an operand of a subtraction, squaring a reduction over an axis list the
   * analysis can't read, which keeps the input's rank since {@code keepdims} is true
   * (wala/ML#1562), with each axis it may reduce unresolved.
   */
  @Test
  public void testKerasBackendSquareUnreadAxis()
      throws ClassHierarchyException, CancelException, IOException {
    // TODO: Expect `FLOAT32_1_3_5` once https://github.com/wala/ML/issues/1548 is fixed.
    test(
        "tf2_test_keras_backend_square_unread_axis.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(1), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }
}
