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
   * keys. A rebuilt structure holds every array in every leaf's place, so a key reads every
   * output's array.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1536; the key should read its own output's array,
   * {@code TENSOR_2_3_FLOAT32} alone.
   */
  @Test
  public void testPredictDict() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_dict.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /** {@code predict} given {@code x} by keyword returns an array with the input's rows. */
  @Test
  public void testPredictKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_keyword.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * {@code predict} runs the first {@code steps} batches of {@code batch_size} rows only, so its
   * array has 30 of the input's 100 rows. The call passes {@code x} by position and the others by
   * keyword.
   */
  @Test
  public void testPredictSteps() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_steps.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 30, 3))));
  }

  /**
   * Given {@code steps} but no {@code batch_size}, {@code predict} sizes its batches from the
   * steps, which then cover every one of the input's 100 rows.
   */
  @Test
  public void testPredictStepsOnly() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_steps_only.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 3))));
  }

  /**
   * Given a number of steps no constant holds, {@code predict} returns the input's rows or fewer,
   * so the rows are the input's or unresolved.
   */
  @Test
  public void testPredictUnreadSteps()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_unread_steps.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 3), TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * Given an array of rows no constant holds, {@code predict} returns as many rows, so the rows are
   * unresolved.
   */
  @Test
  public void testPredictUnreadRows() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_unread_rows.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * Given {@code steps} and a {@code batch_size} no constant holds, {@code predict} returns as many
   * rows as those batches hold, a number the call does not show.
   */
  @Test
  public void testPredictUnreadBatchSize()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_unread_batch_size.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * Given {@code steps} batches of {@code batch_size} over rows no constant holds, {@code predict}
   * returns at most those batches' rows, a number the call does not show.
   */
  @Test
  public void testPredictUnreadRowsSteps()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_unread_rows_steps.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * Given either an array or a generator of batches, {@code predict} returns the array's rows or as
   * many as the generator yields. The forward pass over a generator's batches is untyped, so its
   * array's shape is unknown rather than of unresolved rows.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1538; the generator's array should read {@code
   * TENSOR_UNRESOLVED_3_FLOAT32}.
   */
  @Test
  public void testPredictMixedInput() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_mixed_input.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 3), TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A functional model built with a list of outputs returns, from {@code predict}, a list of
   * arrays, so an element is the array of the output at that position.
   */
  @Test
  public void testPredictFunctionalOutputs()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_functional_outputs.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3, 5))));
  }

  /**
   * A functional model built with a list of outputs it appends returns, from {@code predict}, a
   * list of {@code float32} arrays, which keep their dtype through a reshape and a concatenation.
   * The appended list's positions are unknown, so the shape is unresolved.
   */
  @Test
  public void testPredictAppendedOutputs()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_appended_outputs.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * An element of what {@code predict} returns for a functional model built with a list of outputs
   * has {@code predict}'s rows, the first {@code steps} batches of {@code batch_size}, not the
   * model's.
   */
  @Test
  public void testPredictOutputsRows()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_outputs_rows.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 30, 3, 5))));
  }

  /**
   * A functional model built with a list of one output returns, from {@code predict}, that output's
   * array itself, so an element is a row of it.
   */
  @Test
  public void testPredictOneOutputList()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_one_output_list.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_5_FLOAT32)));
  }

  /** An element of the array {@code predict} returns is a row of it. */
  @Test
  public void testPredictSubscript() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_predict_subscript.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** Iterating the array {@code predict} returns binds its rows. */
  @Test
  public void testPredictIterate() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_predict_iterate.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** A {@code predict} output is no tensor, so a {@code tf.is_tensor} test of it is false. */
  @Test
  public void testPredictIsTensor() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_predict_is_tensor.py", "consume", 0, 0);
  }

  /**
   * A {@code Sequential} model's {@code predict} returns an array of its forward pass's shape and
   * dtype. Its forward pass is untyped, so the array is too, and the sink holds no tensor.
   *
   * <p>TODO: https://github.com/wala/ML/issues/832; the sink should hold {@code
   * TENSOR_2_3_FLOAT32}.
   */
  @Test
  public void testSequentialPredict() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_keras_predict_sequential.py", "consume", 0, 0);
  }
}
