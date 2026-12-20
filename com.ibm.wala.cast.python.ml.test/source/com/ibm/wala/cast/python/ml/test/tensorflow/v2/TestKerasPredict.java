package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A Keras model's {@code predict} returns NumPy arrays of its forward pass's shapes and dtypes, not
 * the forward pass's tensors (wala/ML#1535).
 */
public class TestKerasPredict extends AbstractTensorTest {

  /** A model of one output returns an array of that output's shape and dtype. */
  @Test
  public void testPredict() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_ndarray.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** A model of two outputs returns a tuple of two arrays, one of each output's shape and dtype. */
  @Test
  public void testPredictMultiOutput()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_multi_output.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /**
   * {@code predict} runs the model on batches of 32 rows and concatenates their outputs, so its
   * array has the input's 100 rows, not a batch's.
   */
  @Test
  public void testPredictRows() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_rows.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 3))));
  }

  /**
   * {@code predict} over a dataset returns a row for each of its elements, a number its batches do
   * not show, so the rows are unresolved.
   */
  @Test
  public void testPredictDataset() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_dataset.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * A model that returns a dict returns, from {@code predict}, a dict of arrays under the same
   * keys, so a key reads its own output's array.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1536; remove {@code expected = AssertionError.class}
   * once a rebuilt structure pairs each array with its key.
   */
  @Test(expected = AssertionError.class)
  public void testPredictDict() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_predict_dict.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** A {@code predict} output is no tensor, so a {@code tf.is_tensor} test of it is false. */
  @Test
  public void testPredictIsTensor() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_predict_is_tensor.py", "consume", 0, 0);
  }

  /**
   * A {@code Sequential} model's {@code predict} returns an array of its forward pass's shape and
   * dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/832; remove {@code expected = AssertionError.class}
   * once a {@code Sequential} model's forward pass is typed.
   */
  @Test(expected = AssertionError.class)
  public void testSequentialPredict() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_sequential.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }
}
