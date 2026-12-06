package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A NumPy subscript of {@code np.array(v)} that a loop assigns back to {@code v} (<a
 * href="https://github.com/wala/ML/issues/1414">wala/ML#1414</a>), on {@code
 * tf2_test_loop_carried_ndarray_subscript.py}. Each subscript is {@code (2)} of {@code int32} at
 * run time.
 */
public class TestLoopCarriedNdarraySubscript extends AbstractTensorTest {

  private static final String FILE = "tf2_test_loop_carried_ndarray_subscript.py";

  /** The subscript in a loop over an array. */
  @Test
  public void testLooped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /** The subscript in a loop over a tensor the first iteration converts. */
  @Test
  public void testLoopedFromTensor() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_looped_from_tensor", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /** Control: the same statement once, outside a loop. */
  @Test
  public void testOnce() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_once", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /**
   * A sampling helper whose NumPy arm subscripts the value it converts, around a loop. The arm a
   * tensor never takes adds a member of unknown shape.
   *
   * <p>TODO: wala/ML#1415 and wala/ML#1256: {@code (2)} of {@code int32} alone once the {@code
   * tf.is_tensor} guard is decided for a value its own arm's result does not reach.
   */
  @Test
  public void testSampled() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_sampled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE, TensorType.of(INT_32, 2))));
  }
}
