package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The matrix multiplication operator, {@code @} (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>), which multiplies its operands as
 * {@code tf.matmul} does rather than elementwise.
 */
public class TestMatMulOperator extends AbstractTensorTest {

  /** The product of two tensors is their matrix product, not their elementwise one. */
  @Test
  public void testMatrixProduct() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_matmul_operator.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_5_FLOAT32)));
  }

  /** A batch of matrices multiplies each matrix. */
  @Test
  public void testBatchedProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_batched.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_7_2_5_FLOAT32)));
  }

  /** A chain of products multiplies left to right. */
  @Test
  public void testChainedProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_chained.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_5_FLOAT32)));
  }

  /** An augmented assignment multiplies as the operator does. */
  @Test
  public void testAugmentedProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_augmented.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_5_FLOAT32)));
  }

  /** The product of two NumPy arrays is their matrix product. */
  @Test
  public void testArrayProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_numpy.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT64)));
  }

  /** A tensor converts an array beside it to its own dtype. */
  @Test
  public void testMixedProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT32)));
  }

  /** A tensor converts an array before it to its own dtype, as NumPy defers to the tensor. */
  @Test
  public void testMixedProductRight() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_mixed_right.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT32)));
  }

  /** Two arrays of different dtypes promote as NumPy promotes them. */
  @Test
  public void testPromotedProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_promoted.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT64)));
  }

  /**
   * An array the program's arithmetic makes, beside an array NumPy makes, promotes with it, and the
   * second array's own dtype is no dtype of the product.
   */
  @Test
  public void testPromotedComputedProduct()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_matmul_operator_promoted_computed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT64)));
  }
}
