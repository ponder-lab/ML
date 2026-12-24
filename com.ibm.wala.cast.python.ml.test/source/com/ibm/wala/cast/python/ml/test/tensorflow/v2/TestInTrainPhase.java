package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code tf.keras.backend.in_train_phase} and {@code in_test_phase} call each callable argument,
 * since the phase may select either, so a function reached only through one gets the types it is
 * passed there (<a href="https://github.com/wala/ML/issues/1553">wala/ML#1553</a>).
 */
public class TestInTrainPhase extends AbstractTensorTest {

  /** What the training branch passes {@code consume}: a mean kept over two axes. */
  private static final TensorType TRAINING = TensorType.of(FLOAT_32, 1, 1, 4);

  /** What the inference branch passes {@code consume}. */
  private static final TensorType INFERENCE = TensorType.of(FLOAT_32, 4);

  /** The sink's types when both branches reach it. */
  private static final Map<Integer, Set<TensorType>> BOTH = Map.of(2, Set.of(TRAINING, INFERENCE));

  /** Both branches are called when passed by position. */
  @Test
  public void testInTrainPhase() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase.py", "consume", 1, 1, BOTH);
  }

  /** Both branches are called when passed by keyword. */
  @Test
  public void testInTrainPhaseKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase_keyword.py", "consume", 1, 1, BOTH);
  }

  /** Both branches are called when one is passed by position and one by keyword. */
  @Test
  public void testInTrainPhaseMixed() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase_mixed.py", "consume", 1, 1, BOTH);
  }

  /** {@code in_test_phase} calls both branches too. */
  @Test
  public void testInTestPhase() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_test_phase.py", "consume", 1, 1, BOTH);
  }

  /** The result is what either callable branch returns. */
  @Test
  public void testInTrainPhaseResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_in_train_phase_result.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4))));
  }

  /** Given tensors rather than callables, the result is either tensor. */
  @Test
  public void testInTrainPhaseTensors()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_in_train_phase_tensors.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4))));
  }
}
