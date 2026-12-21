package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A tensor has an {@code astype} method only where the program enables NumPy behavior, so an {@code
 * astype} call converts a tensor its receiver holds only there (<a
 * href="https://github.com/wala/ML/issues/1533">wala/ML#1533</a>).
 */
public class TestNumpyBehavior extends AbstractTensorTest {

  /**
   * Without NumPy behavior, the tensor a helper's parameter holds beside an array has no {@code
   * astype}, so it reaches the consumer as itself only. The float64 array is the unconverted array
   * of the guard's untaken arm, <a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>'s.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1053; once the guard's untaken arm no longer joins
   * the unconverted array, drop the float64 array.
   */
  @Test
  public void testWithout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_astype_tensor_without_numpy_behavior.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_64, 5, 5),
                TensorType.of(FLOAT_32, 5, 20),
                TensorType.of(FLOAT_64, 5, 20))));
  }

  /**
   * NumPy behavior gives a {@code tf.Variable} no {@code astype}, so the variable reaches the
   * consumer as itself only. The float64 array is <a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>'s.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1053; once the guard's untaken arm no longer joins
   * the unconverted array, drop the float64 array.
   */
  @Test
  public void testVariable() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_astype_variable_numpy_behavior.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_64, 5, 5),
                TensorType.of(FLOAT_32, 5, 20),
                TensorType.of(FLOAT_64, 5, 20))));
  }

  /**
   * NumPy behavior gives a {@code tf.SparseTensor} no {@code astype}, so the sparse tensor reaches
   * the consumer as itself only. The float64 array is <a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>'s.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1053; once the guard's untaken arm no longer joins
   * the unconverted array, drop the float64 array.
   */
  @Test
  public void testSparseTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_astype_sparse_tensor_numpy_behavior.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_64, 5, 5).asSparse(),
                TensorType.of(FLOAT_32, 5, 20),
                TensorType.of(FLOAT_64, 5, 20))));
  }

  /** Under NumPy behavior, the helper converts the tensor too. */
  @Test
  public void testEnabled() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_astype_tensor_numpy_behavior.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 5), TensorType.of(FLOAT_32, 5, 20))));
  }
}
