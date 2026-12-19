package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code SparseMatrix.matmul} and {@code SparseMatrix.dropout} of the {@code tf_sparse} library (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). A product's rows are the
 * matrix's.
 */
public class TestSparseMatrixMatmul extends AbstractTensorTest {

  /** The product of a matrix and a dense tensor has the tensor's columns and dtype. */
  @Test
  public void testProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /** A dropped matrix is a matrix, so its product is too. */
  @Test
  public void testDropped() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul_dropped.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /** A product computed in splits is the same product. */
  @Test
  public void testSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul_split.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }
}
