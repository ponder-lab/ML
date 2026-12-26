package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that an elementwise operation whose rank-0 side mixes an element of an array with a Python
 * scalar, beside an operand the analysis can't read, is a tensor (<a
 * href="https://github.com/wala/ML/issues/1567">wala/ML#1567</a>).
 */
public class TestMixedScalarBesideOpaque extends AbstractTensorTest {

  private static final String FILE = "tf2_test_mixed_scalar_beside_opaque.py";

  /**
   * An accumulator that starts from {@code 0} and adds elements of an {@code int64} array.
   *
   * <p>TODO: Expect {@code int64} once https://github.com/wala/ML/issues/1570 is fixed. The
   * accumulator's {@code 0} reads as {@code int32}, where TensorFlow and NumPy convert it to the
   * element's dtype.
   */
  @Test
  public void testAccumulated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_accumulated", 1, 1, Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /** An element of an {@code int64} array or {@code None}. */
  @Test
  public void testMaybeNone() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_maybe_none", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_INT64)));
  }

  /** Control: an accumulator of Python numbers alone stays no tensor. */
  @Test
  public void testNumber() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_number", 0, 0, Map.of());
  }

  /**
   * Control: a Python number from a configuration or a default, multiplied by an operand the
   * analysis can't read, stays no tensor, though the configuration's value is a member that is no
   * Python scalar.
   */
  @Test
  public void testConfigurationNumber()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_batch", 0, 0, Map.of());
  }
}
