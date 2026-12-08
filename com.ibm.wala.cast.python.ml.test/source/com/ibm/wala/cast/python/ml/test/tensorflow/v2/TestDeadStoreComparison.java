package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A comparison of a size read off a shape list into which a store the branch fold rules out would
 * write a {@code tf.size} tensor (<a
 * href="https://github.com/wala/ML/issues/1417">wala/ML#1417</a>), on {@code
 * tf2_test_dead_store_comparison.py}. The pointer analysis adds the store's allocation to the
 * size's points-to set, and the tensor analysis cuts the store's edge, so the size reads as no
 * tensor; the comparison gate's evidence must not count that allocation either.
 */
public class TestDeadStoreComparison extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dead_store_comparison.py";

  /**
   * Every axis is known, so the store does not run: the size is a Python integer, and its
   * comparison with {@code 2} a Python {@code bool}.
   */
  @Test
  public void testDeadStore() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dead", 0, 0);
  }

  /**
   * Control: an axis is {@code None}, so the store runs, the size is a scalar {@code int32} tensor,
   * and its comparison is a tensor.
   */
  @Test
  public void testLiveStore() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_live", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }
}
