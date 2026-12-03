package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that {@code tf.math.logical_not} is a {@code bool} tensor of its input's shape (<a
 * href="https://github.com/wala/ML/issues/1374">wala/ML#1374</a>), on {@code
 * tf2_test_logical_not.py}. Before its summary, a call had no target and its result no type.
 */
public class TestLogicalNot extends AbstractTensorTest {

  private static final String FILE = "tf2_test_logical_not.py";

  /**
   * A negated vector.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testVector() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_vector", 1, 1, Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * A padding mask, through the top-level alias {@code tf.logical_not}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testMask() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mask", 1, 1, Map.of(2, Set.of(TensorType.of(BOOL, 4, 7))));
  }

  /**
   * A loss masked with that mask and averaged per sequence keeps its rank.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testSequenceLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sequence_loss", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4))));
  }

  /**
   * The negation of a tensor of unknown shape has an unknown shape.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnknownInput() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unknown", 1, 1, Map.of(2, Set.of(new TensorType(BOOL, null))));
  }
}
