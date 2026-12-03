package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code Dense} layer whose size is computed, from a layer's {@code build} {@code input_shape} or
 * from stored attributes, has that size as its last axis (wala/ML#1112), on {@code
 * tf2_test_dense_build_size.py}. The field the constructor stores the size in holds nothing the
 * analysis reads there, so the size is resolved at the constructor's calls.
 */
public class TestDenseBuildSize extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dense_build_size.py";

  private static final TensorType TENSOR_2_13_FLOAT32 = TensorType.of(FLOAT_32, 2, 13);

  /** A size {@code build} reads from its {@code input_shape}'s last axis. */
  @Test
  public void testBuildSize() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cross", 1, 1, Map.of(2, Set.of(TENSOR_2_13_FLOAT32)));
  }

  /** The same layer applied to the first one's output keeps the size. */
  @Test
  public void testChainedBuildSize() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_chained", 1, 1, Map.of(2, Set.of(TENSOR_2_13_FLOAT32)));
  }

  /** A size that is a product of stored attributes. */
  @Test
  public void testAttributeProductSize()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_heads", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 8))));
  }
}
