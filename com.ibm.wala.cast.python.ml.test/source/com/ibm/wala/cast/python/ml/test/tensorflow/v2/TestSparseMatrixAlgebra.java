package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The algebra of {@code tf_sparse}'s {@code SparseMatrix} (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>, <a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>), on {@code
 * tf2_test_sparse_matrix_algebra.py} and one fixture per operator. The library's elementwise
 * operators return another {@code SparseMatrix}, as the product of two matrices does, while the
 * product of a matrix and a dense tensor is a dense tensor.
 */
public class TestSparseMatrixAlgebra extends AbstractTensorTest {

  private static final String FILE = "tf2_test_sparse_matrix_algebra.py";

  /** The sum of two matrices is a matrix. */
  @Test
  public void testSum() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sum", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32.asSparseMatrix())));
  }

  /** The negation of a matrix is a matrix. */
  @Test
  public void testNegated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_negated", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32.asSparseMatrix())));
  }

  /** The product of a matrix and a dense tensor is a dense tensor. */
  @Test
  public void testProduct() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_product", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /** The product of a matrix and a dense tensor is a dense tensor. */
  @Test
  public void testDenseProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_product.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /** The product of a dense tensor and a matrix is a dense tensor. */
  @Test
  public void testDenseProductRight() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_product_right.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_FLOAT32)));
  }

  /** The product of two matrices is a matrix. */
  @Test
  public void testSparseProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_product_sparse.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_3_FLOAT32.asSparseMatrix())));
  }

  /** A matrix scaled elementwise is a matrix. */
  @Test
  public void testScaled() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_scaled.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32.asSparseMatrix())));
  }

  /** A dense matrix pooled by an assignment matrix, {@code S^T A S}, is dense. */
  @Test
  public void testPooled() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_pooled.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }
}
