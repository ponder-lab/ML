package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code tf.gather} whose operand a loop feeds back (<a
 * href="https://github.com/wala/ML/issues/1421">wala/ML#1421</a>), on {@code
 * tf2_test_gather_loop.py}. The operand is ⊥ when the gather is first evaluated, so the gather
 * contributes ⊥ until the loop's values reach it, rather than a member of unknown shape.
 */
public class TestLoopCarriedGather extends AbstractTensorTest {

  private static final String FILE = "tf2_test_gather_loop.py";

  /** The gather in a loop reads the shape the loop's values have. */
  @Test
  public void testLooped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** Control: the same gather once, outside a loop. */
  @Test
  public void testOnce() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_once", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }
}
