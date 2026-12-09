package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The {@code values} of the sparse tensor a {@code tf_sparse} {@code SparseMatrix} converts to are
 * the matrix's own values (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
 */
public class TestSparseValues extends AbstractTensorTest {

  /** A matrix constructed from a float32 tensor. */
  @Test
  public void testMatrix() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_values_matrix.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /** A matrix's dropout keeps the matrix's values' dtype. */
  @Test
  public void testDropout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sparse_values_dropout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }
}
