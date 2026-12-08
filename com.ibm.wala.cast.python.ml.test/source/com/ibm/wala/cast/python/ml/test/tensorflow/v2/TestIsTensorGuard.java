package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code tf.is_tensor(x)} test (<a
 * href="https://github.com/wala/ML/issues/1415">wala/ML#1415</a>), on {@code
 * tf2_test_is_tensor_guard.py}. Each helper returns a {@code (2)} tensor from its tensor arm and a
 * {@code (5)} tensor from its other arm, so its result reads which arms the test lets run.
 */
public class TestIsTensorGuard extends AbstractTensorTest {

  private static final String FILE = "tf2_test_is_tensor_guard.py";

  /** A tensor takes the tensor arm alone. */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_tensor", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** A NumPy array takes the other arm alone. */
  @Test
  public void testNumpy() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_numpy", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /** A value that may be a tensor or a list takes both arms. */
  @Test
  public void testEither() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_either", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_5_FLOAT32)));
  }

  /** A test bound to a local before the branch reads as the test itself. */
  @Test
  public void testBound() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_bound", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * An LSTM's result with its states is a list at run time, which its summary allocates as a
   * tensor, so the test decides nothing.
   */
  @Test
  public void testLstmState() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_lstm_state", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_5_FLOAT32)));
  }

  /**
   * A parsed sparse feature is the spec's own allocation, which is no tensor as a spec, so the test
   * decides nothing.
   */
  @Test
  public void testParsed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_parsed", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_5_FLOAT32)));
  }

  /** A helper's result fed back around a loop keeps taking the tensor arm alone. */
  @Test
  public void testLooped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }
}
