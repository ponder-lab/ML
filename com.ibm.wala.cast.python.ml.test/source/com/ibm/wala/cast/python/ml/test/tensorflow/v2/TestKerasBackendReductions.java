package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Collections.emptyList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The Keras backend's reductions, {@code tf.keras.backend.mean}, {@code var}, {@code std}, {@code
 * sum}, {@code max}, {@code min} and {@code prod}, are typed as their {@code tf.reduce_*}
 * counterparts, reading their input by position or by the keyword {@code x} (<a
 * href="https://github.com/wala/ML/issues/1554">wala/ML#1554</a>).
 */
public class TestKerasBackendReductions extends AbstractTensorTest {

  /** A {@code float32} tensor of shape {@code (2, 3)}. */
  private static final TensorType FLOAT32_2_3 = TensorType.of(FLOAT_32, 2, 3);

  /** An {@code int32} tensor of shape {@code (2, 3)}. */
  private static final TensorType INT32_2_3 = TensorType.of(INT_32, 2, 3);

  /** A {@code float32} tensor of shape {@code (1, 1, 4)}. */
  private static final TensorType FLOAT32_1_1_4 = TensorType.of(FLOAT_32, 1, 1, 4);

  /** The input passed by position, with {@code axis} and {@code keepdims} by position. */
  @Test
  public void testKerasBackendMean() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_mean.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_1_1_4)));
  }

  /** The input passed by keyword. */
  @Test
  public void testKerasBackendMeanKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_mean_keyword.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3)));
  }

  /** The input passed by position, with {@code axis} and {@code keepdims} by keyword. */
  @Test
  public void testKerasBackendMeanMixed()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_mean_mixed.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_1_1_4)));
  }

  /** A {@code bool} input is converted to {@code floatx()}, {@code float32} by default. */
  @Test
  public void testKerasBackendMeanBool()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_mean_bool.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A {@code bool} input is converted to {@code floatx()}, whose dtype is unknown where {@code
   * set_floatx} is reachable.
   */
  @Test
  public void testKerasBackendMeanBoolSetFloatx()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_mean_bool_set_floatx.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, emptyList()))));
  }

  /** An integer input keeps its dtype. */
  @Test
  public void testKerasBackendMeanInt()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_mean_int.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /** {@code var} reduces over {@code axis}. */
  @Test
  public void testKerasBackendVar() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_var.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3)));
  }

  /** {@code std} reduces over {@code axis}. */
  @Test
  public void testKerasBackendStd() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_std.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3)));
  }

  /** {@code sum} reduces over {@code axis}, keeping the input's dtype. */
  @Test
  public void testKerasBackendSum() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_sum.py", "consume", 1, 1, Map.of(2, Set.of(INT32_2_3)));
  }

  /** {@code max} reduces over {@code axis}, keeping the input's dtype. */
  @Test
  public void testKerasBackendMax() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_max.py", "consume", 1, 1, Map.of(2, Set.of(INT32_2_3)));
  }

  /** {@code min} reduces over {@code axis}, keeping the input's dtype. */
  @Test
  public void testKerasBackendMin() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_min.py", "consume", 1, 1, Map.of(2, Set.of(INT32_2_3)));
  }

  /** {@code prod} reduces its whole input to a scalar when no {@code axis} is given. */
  @Test
  public void testKerasBackendProd() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_prod.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /** {@code sum} raises on a {@code bool} input, so its result is no tensor (wala/ML#1557). */
  @Test
  public void testKerasBackendSumBool()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_sum_bool.py", "consume", 0, 0, Map.of());
  }

  /** {@code var} raises on an integer input, so its result is no tensor. */
  @Test
  public void testKerasBackendVarInt()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_var_int.py", "consume", 0, 0, Map.of());
  }

  /** {@code std} raises on an integer input, so its result is no tensor. */
  @Test
  public void testKerasBackendStdInt()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_std_int.py", "consume", 0, 0, Map.of());
  }

  /** {@code var} of a {@code complex64} input is {@code float32}. */
  @Test
  public void testKerasBackendVarComplex()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_backend_var_complex.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /** {@code mean}'s result is typed where another operation reads it as an operand. */
  @Test
  public void testKerasBackendMeanOperand()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_mean_operand.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3)));
  }

  /** {@code var}'s result is typed where another operation reads it as an operand. */
  @Test
  public void testKerasBackendVarOperand()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_var_operand.py", "consume", 1, 1, Map.of(2, Set.of(FLOAT32_2_3)));
  }

  /** {@code sum}'s result is typed where another operation reads it as an operand. */
  @Test
  public void testKerasBackendSumOperand()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_backend_sum_operand.py", "consume", 1, 1, Map.of(2, Set.of(INT32_2_3)));
  }
}
