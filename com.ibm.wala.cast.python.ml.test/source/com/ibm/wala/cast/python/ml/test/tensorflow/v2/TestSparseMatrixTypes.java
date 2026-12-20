package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The matrices of the {@code tf_sparse} library (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>): a {@code SparseMatrix} is a
 * sparse {@code float32} matrix, as are the matrices its functions and methods make.
 */
public class TestSparseMatrixTypes extends AbstractTensorTest {

  /**
   * A matrix is a sparse {@code float32} matrix of its {@code shape}, whatever its values' dtype.
   */
  @Test
  public void testShape() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32.asSparseMatrix())));
  }

  /**
   * A matrix whose {@code shape} is omitted takes its extents from its index, which are sizes the
   * analysis does not compute.
   */
  @Test
  public void testShapeOmitted() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_shape_omitted.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32.asSparseMatrix())));
  }

  /** A matrix's transpose has its axes swapped. */
  @Test
  public void testTranspose() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_transpose.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_3_FLOAT32.asSparseMatrix())));
  }

  /** A matrix's dense tensor has its shape. */
  @Test
  public void testToDense() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_to_dense.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /** A dropped matrix keeps its shape. */
  @Test
  public void testDropout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_dropout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32.asSparseMatrix())));
  }

  /** An identity matrix is square. */
  @Test
  public void testEye() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_eye.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_3_FLOAT32.asSparseMatrix())));
  }

  /** A diagonal matrix is as wide as its diagonal. */
  @Test
  public void testDiags() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_diags.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_3_FLOAT32.asSparseMatrix())));
  }
}
