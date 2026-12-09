package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A helper that converts a value only when the value has some dtype returns, on the path where it
 * converts nothing, no member of that dtype (<a
 * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>).
 */
public class TestDTypeGuardRefinement extends AbstractTensorTest {

  /** A float64 array the helper converts reaches the consumer as float32 only. */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A float64 tensor the helper's {@code tf.is_tensor} arm casts reaches the consumer as float32.
   */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A float64 variable, which the test excludes by its kind, keeps its dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1053; the float32 is the cast the variable never
   * reaches, so once the kind test is decided the consumer reads float64 alone.
   */
  @Test
  public void testVariable() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_variable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3), TensorType.of(FLOAT_32, 3))));
  }

  /** A dtype test whose arm does not reassign the value refines nothing. */
  @Test
  public void testNoConversion() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_no_conversion.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * The converted array reaches the consumer as float32 through a caller of the helper, whose call
   * result is typed from what the helper returns.
   */
  @Test
  public void testCaller() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_caller.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /** A helper called with a float64 and a float32 array returns float32 for both. */
  @Test
  public void testMixed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A dense tensor fails an {@code isinstance} test against {@code np.ndarray}, so the array arm's
   * integer array does not reach the consumer.
   */
  @Test
  public void testInstanceOfTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_ndarray_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A NumPy scalar's {@code astype} is a scalar, no {@code ndarray}, so an {@code isinstance} test
   * of one against {@code np.ndarray} is not decided true: the arm that runs, the float64 array,
   * reaches the consumer, beside the other arm's integer array, since the test stays undecided.
   */
  @Test
  public void testInstanceOfScalarAsType()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_ndarray_scalar.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3), TensorType.of(INT_64, 3))));
  }

  /**
   * An operation on a helper's refined result reads the refined dtype: the operand's value read
   * drops the float64 the helper's test rules out of its unconverted path (wala/ML#1446).
   */
  @Test
  public void testOperand() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_operand.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * An operation on a refined value in the helper itself reads the refined dtype: the operand is
   * the test's φ, whose unconverted arm brings no float64 (wala/ML#1446).
   */
  @Test
  public void testLocalOperand() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_local_operand.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }
}
