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

  /**
   * A batch of dense features takes neither the {@code SparseMatrix} arm of the batching helper nor
   * the conversion of {@code cast_x}, though the batch flows back through {@code cast_x}, so it
   * holds no sparse matrix and no dense copy of one.
   */
  @Test
  public void testBatchDense() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_batch_dense.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * A batch of tensor features read through a property that calls them only when they are a
   * function takes no {@code SparseMatrix} arm: a tensor is not callable, so the object the
   * property's call arm makes stands for no value and passes no test against the class. The array
   * the feature helper's list arm makes of the batch takes nothing from the matrix the batching
   * helper's dead arm allocates, since {@code np.array} makes no array of a matrix's shape.
   */
  @Test
  public void testBatchTensorProperty()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_batch_property.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * A cast never makes a {@code SparseMatrix}, so a cast whose input may be one does not pass a
   * test against the class, and the arm the test guards is never taken.
   */
  @Test
  public void testCastInputMatrixArm()
      throws ClassHierarchyException, CancelException, IOException {
    testUnreached("tf2_test_sparse_matrix_cast_input.py", "consume_matrix");
  }

  /** A cast makes no dense copy of a {@code SparseMatrix} its input may be. */
  @Test
  public void testCastInputDenseArm() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_cast_input.py",
        "consume_dense",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  /**
   * A cast whose input may be a {@code SparseMatrix} or a tensor of a shape the analysis cannot
   * read takes no shape from the matrix: its result's shape is unknown, not the matrix's.
   */
  @Test
  public void testCastInputUnknownShape()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_matrix_cast_unknown.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }
}
