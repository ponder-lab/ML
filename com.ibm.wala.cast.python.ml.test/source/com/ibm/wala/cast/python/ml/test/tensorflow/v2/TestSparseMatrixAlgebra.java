package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The algebra of {@code tf_sparse}'s {@code SparseMatrix} (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), on {@code
 * tf2_test_sparse_matrix_algebra.py}. A {@code SparseMatrix} is no tensor evidence for an operator
 * over it, as a SciPy sparse matrix is not (<a
 * href="https://github.com/wala/ML/issues/766">wala/ML#766</a>): the library's operators return
 * another {@code SparseMatrix}. Each matrix is also passed to a call, so its points-to set is kept
 * and is what the evidence check reads.
 */
public class TestSparseMatrixAlgebra extends AbstractTensorTest {

  private static final String FILE = "tf2_test_sparse_matrix_algebra.py";

  /** The sum of two {@code SparseMatrix} objects is no tensor. */
  @Test
  public void testSum() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sum", 0, 0, Map.of());
  }

  /** The negation of a {@code SparseMatrix} is no tensor. */
  @Test
  public void testNegated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_negated", 0, 0, Map.of());
  }

  /**
   * The product of a {@code SparseMatrix} and a dense tensor is a dense tensor at run time. The
   * front end lowers {@code @} as {@code *}, and a {@code SparseMatrix} is no tensor here, so the
   * product reads as a tensor of unknown shape and dtype.
   */
  @Test
  public void testProduct() throws ClassHierarchyException, CancelException, IOException {
    // TODO: wala/ML#1418: TENSOR_3_2_FLOAT32 once a `SparseMatrix`'s shape, dtype and `@` are
    // modeled.
    test(FILE, "consume_product", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }
}
