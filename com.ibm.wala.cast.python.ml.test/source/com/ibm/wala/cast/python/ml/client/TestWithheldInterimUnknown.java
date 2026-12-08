package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The resolver's withholding of a memberless unknown shape an evaluation computed after reading an
 * interim ⊥ ({@link WorklistTypeResolver#WITHHOLD_INTERIM_UNKNOWN_PROPERTY}, <a
 * href="https://github.com/wala/ML/issues/680">wala/ML#680</a>), on {@code
 * tf2_test_withheld_interim_unknown.py}. A {@code np.array} of the value a loop feeds back is read
 * before the loop's values reach it, and its transfer answers ⊤ for that operand; the {@code
 * tf.matmul} over it then keeps a member of unknown shape that no run has.
 */
public class TestWithheldInterimUnknown extends AbstractTensorTest {

  private static final String FILE = "tf2_test_withheld_interim_unknown.py";

  /**
   * Runs a test with the withholding on or off, restoring the property afterwards.
   *
   * @param on Whether the withholding is on.
   * @param test The test.
   * @throws Exception On analysis failure.
   */
  private static void withWithholding(boolean on, ThrowingRunnable test) throws Exception {
    String before = System.getProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
    System.setProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, String.valueOf(on));
    try {
      test.run();
    } finally {
      if (before == null)
        System.clearProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
      else System.setProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, before);
    }
  }

  /** A test body that may throw. */
  @FunctionalInterface
  private interface ThrowingRunnable {
    void run() throws Exception;
  }

  /** With the withholding on, the product in the loop reads the shape the loop's values have. */
  @Test
  public void testLoopedOn() throws Exception {
    withWithholding(
        true, () -> test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32))));
  }

  /** With the withholding turned off, the product in the loop keeps a member of unknown shape. */
  @Test
  public void testLoopedOff() throws Exception {
    withWithholding(
        false,
        () ->
            test(
                FILE,
                "consume_looped",
                1,
                1,
                Map.of(2, Set.of(TENSOR_3_3_FLOAT32, TENSOR_UNKNOWN_SHAPE_FLOAT32))));
  }

  /** By default, with no property set, the withholding is on. */
  @Test
  public void testLoopedByDefault() throws Exception {
    String before = System.getProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
    System.clearProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
    try {
      test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
    } finally {
      if (before != null)
        System.setProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, before);
    }
  }

  /** Control: the same product once, outside a loop, with the withholding on. */
  @Test
  public void testOnce() throws Exception {
    withWithholding(
        true, () -> test(FILE, "consume_once", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32))));
  }
}
