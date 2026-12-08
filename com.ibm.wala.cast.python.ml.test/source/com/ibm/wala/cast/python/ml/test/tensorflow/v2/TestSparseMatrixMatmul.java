package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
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
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>), on {@code
 * tf2_test_sparse_matrix_matmul.py}. A matrix's shape is not modeled, so a product's rows read as a
 * fixed size the analysis does not compute.
 */
public class TestSparseMatrixMatmul extends AbstractTensorTest {

  private static final String FILE = "tf2_test_sparse_matrix_matmul.py";

  /**
   * A product of the matrix's rows and a number of columns.
   *
   * @param columns The columns.
   * @return Its {@code float32} type.
   */
  private static TensorType product(int columns) {
    List<Dimension<?>> dims = List.of(UnresolvedDim.INSTANCE, new NumericDim(columns));
    return new TensorType(FLOAT_32, dims);
  }

  /** The product of a matrix and a dense tensor has the tensor's columns and dtype. */
  @Test
  public void testProduct() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_product", 1, 1, Map.of(2, Set.of(product(2))));
  }

  /** A dropped matrix is a matrix, so its product is too. */
  @Test
  public void testDropped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dropped", 1, 1, Map.of(2, Set.of(product(2))));
  }

  /** A product computed in splits is the same product. */
  @Test
  public void testSplit() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_split", 1, 1, Map.of(2, Set.of(product(4))));
  }
}
