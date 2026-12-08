package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code SparseMatrix.matmul} and {@code SparseMatrix.dropout} of the {@code tf_sparse} library (<a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). A matrix's shape is not modeled,
 * so a product's rows read as a fixed size the analysis does not compute.
 */
public class TestSparseMatrixMatmul extends AbstractTensorTest {

  /** The product of a matrix and a dense tensor has the tensor's columns and dtype. */
  @Test
  public void testProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE, new NumericDim(2))))));
  }

  /** A dropped matrix is a matrix, so its product is too. */
  @Test
  public void testDropped() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul_dropped.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE, new NumericDim(2))))));
  }

  /** A product computed in splits is the same product. */
  @Test
  public void testSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_matmul_split.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }
}
