package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that the {@code start}, {@code stop} and {@code step} attributes of a {@code range} object
 * are Python {@code int}s, with the values of the {@code range} call's arguments (<a
 * href="https://github.com/wala/ML/issues/1566">wala/ML#1566</a>).
 */
public class TestRangeAttributes extends AbstractTensorTest {

  private static final String FILE = "tf2_test_range_attributes.py";

  /**
   * {@code r.start} beside a NumPy element is a Python {@code int}, so the sum takes the element's
   * dtype and shape.
   */
  @Test
  public void testStartBesideArray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_start", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /** The same for {@code r.stop}. */
  @Test
  public void testStopBesideArray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stop", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /** The same for {@code r.step}. */
  @Test
  public void testStepBesideArray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_step", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /**
   * {@code r.start} subtracted from a rank-0 {@code int64} tensor is a Python {@code int}, so the
   * difference is the tensor's dtype and shape.
   */
  @Test
  public void testStartBesideTensor() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_tensor_start", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /** {@code range(3).start} is {@code 0}. */
  @Test
  public void testDefaultStart() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_default_start", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 0))));
  }

  /** {@code range(3).stop} is its argument. */
  @Test
  public void testOnlyStop() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_only_stop", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /** {@code range(0, 300).step} is {@code 1}. */
  @Test
  public void testDefaultStep() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_default_step", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 1))));
  }

  /** {@code range(4, 300, 2).start} is its first argument. */
  @Test
  public void testGivenStart() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_given_start", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4))));
  }

  /** {@code range(4, 300, 2).step} is its third argument. */
  @Test
  public void testGivenStep() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_given_step", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }
}
