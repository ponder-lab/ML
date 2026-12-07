package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * An {@code isinstance} test against {@code tf_sparse.SparseMatrix} (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), on {@code
 * tf2_test_isinstance_sparse_matrix.py}. The {@code tf_sparse} library's summary gives the class an
 * object and its constructors an allocation of its instance type, so the test reads the objects the
 * tested value may be.
 */
public class TestIsInstanceSparseMatrix extends AbstractTensorTest {

  private static final String FILE = "tf2_test_isinstance_sparse_matrix.py";

  /**
   * A dense argument never takes the arm a test against {@code tf.sparse.SparseTensor} or {@code
   * tf_sparse.SparseMatrix} guards, though that arm's result would reach the test.
   */
  @Test
  public void testDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dense", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /** A {@code SparseMatrix} takes the arm its test guards alone. */
  @Test
  public void testMatrixArm() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_matrix_arm", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** A dense tensor takes the other arm alone. */
  @Test
  public void testDenseArm() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dense_arm", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }
}
