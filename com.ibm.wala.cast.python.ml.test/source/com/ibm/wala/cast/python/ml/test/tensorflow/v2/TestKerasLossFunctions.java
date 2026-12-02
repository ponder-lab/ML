package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The Keras loss functions {@code categorical_crossentropy}, {@code
 * sparse_categorical_crossentropy} and {@code binary_crossentropy} (wala/ML#1373), on {@code
 * tf2_test_keras_loss_functions.py}. They had no summary, so a call to one had no target and its
 * loss no type.
 */
public class TestKerasLossFunctions extends AbstractTensorTest {

  private static final String FILE = "tf2_test_keras_loss_functions.py";

  /** The categorical loss reduces the class axis. */
  @Test
  public void testCategorical() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_categorical", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** The sparse loss reduces the prediction's class axis, whatever the labels' rank. */
  @Test
  public void testSparse() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sparse", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** The binary loss is the mean over the last axis. */
  @Test
  public void testBinary() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_binary", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** A constant {@code axis} other than the last is the one reduced. */
  @Test
  public void testAxis() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_axis", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** An {@code axis} passed positionally, after {@code label_smoothing}. */
  @Test
  public void testPositionalAxis() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_positional_axis", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * An {@code axis} passed positionally to the sparse loss, which takes no {@code label_smoothing},
   * so its {@code axis} follows {@code from_logits}.
   */
  @Test
  public void testSparsePositionalAxis()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sparse_positional_axis", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * The binary loss broadcasts labels of a larger rank against the prediction before the mean, so
   * {@code (5, 1)} labels and a {@code (5,)} prediction give a {@code (5,)} loss, not a scalar.
   */
  @Test
  public void testBroadcast() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_broadcast", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /**
   * An {@code axis} computed at run time is not read as a constant, so it may be any of the
   * prediction's axes: the {@code (2, 3)} prediction's loss reads as either {@code (3,)} or {@code
   * (2,)}, the run-time loss among them.
   */
  @Test
  public void testComputedAxis() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE, "consume_computed_axis", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /** A binary loss a function returns, read through the loss's allocation. */
  @Test
  public void testReturnedBinary() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_returned_binary", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** The loss has the prediction's dtype. */
  @Test
  public void testDouble() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_double", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT64)));
  }

  /** A loss of a function's parameters, as a wrapping loss computes it. */
  @Test
  public void testWrapped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_wrapped", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }
}
