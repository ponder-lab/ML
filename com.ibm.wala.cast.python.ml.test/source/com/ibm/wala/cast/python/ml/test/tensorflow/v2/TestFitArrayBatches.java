package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that {@code fit}, {@code evaluate} and {@code predict} on an array feed the model's step
 * batches of {@code batch_size} rows along the array's first axis, the last holding the remainder,
 * rather than the whole array (<a href="https://github.com/wala/ML/issues/1360">wala/ML#1360</a>).
 * The batch size defaults to 32, as it does when given as {@code None}.
 */
public class TestFitArrayBatches extends AbstractTensorTest {

  private static final String FILE = "tf2_test_fit_array_batches.py";

  /** A batch of 100 rows of 784 {@code float32} features. */
  private static final TensorType TENSOR_100_784_FLOAT32 = TensorType.of(FLOAT_32, 100, 784);

  /** A batch size that divides the rows gives every batch that size. */
  @Test
  public void testDivisible() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_divisible", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** A batch size that does not divide the rows gives a last batch of the remainder. */
  @Test
  public void testRemainder() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_remainder",
        1,
        1,
        Map.of(2, Set.of(TENSOR_100_784_FLOAT32, TensorType.of(FLOAT_32, 50, 784))));
  }

  /** Fewer rows than the batch size give one batch of every row. */
  @Test
  public void testShort() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_short", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 50, 784))));
  }

  /** An omitted batch size is 32. */
  @Test
  public void testDefault() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_default", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 784))));
  }

  /** A batch size of {@code None} is 32. */
  @Test
  public void testNone() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_none", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 784))));
  }

  /** A batch size passed by position is read as one passed by keyword. */
  @Test
  public void testPositional() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_positional", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /**
   * A batch size the analysis cannot read gives a batch of unknown extent, not the default's and
   * not the whole array's.
   */
  @Test
  public void testUnreadable() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unreadable",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new NumericDim(784))))));
  }

  /**
   * Rows the analysis cannot count give a full batch and a remainder batch of an extent of its own
   * that is not known.
   */
  @Test
  public void testUnknownRows() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unknown_rows",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TENSOR_100_784_FLOAT32,
                new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new NumericDim(784))))));
  }

  /** {@code evaluate} batches as {@code fit} does. */
  @Test
  public void testEvaluated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_evaluated", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** {@code predict} batches as {@code fit} does, its batch size being its second argument. */
  @Test
  public void testPredicted() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_predicted", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /**
   * A {@code predict_step} override's data is the batch itself, since Keras hands a step its inputs
   * alone, unwrapped, where there are no targets.
   */
  @Test
  public void testPredictData() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_predict_data", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /**
   * As {@link #testPredictData()}, for a {@code train_step} override of a {@code fit} with no
   * targets.
   */
  @Test
  public void testUntargetedData() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_untargeted_data", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** As {@link #testUntargetedData()}, for a {@code fit} whose targets are {@code None}. */
  @Test
  public void testNoneTargetsData() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_none_targets_data", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /**
   * A {@code predict_step} override's data is no tensor where its inputs are several, given as a
   * tuple, since Keras wraps them in a tuple of their own.
   */
  @Test
  public void testMultiInputData() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_multi_input_data", 0, 0);
  }

  /**
   * A validation split batches the training part and the validation part on their own, whose rows
   * are not read, so a batch of an extent not known joins the full batch.
   */
  @Test
  public void testValidationSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_validation_split",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TENSOR_100_784_FLOAT32,
                new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new NumericDim(784))))));
  }

  /**
   * A number of steps with no batch size gives a batch size derived from the steps, not the
   * default, which is not read here.
   */
  @Test
  public void testSteps() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_steps",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new NumericDim(784))))));
  }

  /** As {@link #testSteps()}, for {@code predict}'s {@code steps}. */
  @Test
  public void testPredictSteps() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_predict_steps",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new NumericDim(784))))));
  }

  /**
   * A {@code predict_step} override's subscript of its data reads a row of the batch, since the
   * data is the batch itself (<a href="https://github.com/wala/ML/issues/1364">wala/ML#1364</a>).
   */
  @Test
  public void testDataRow() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_data_row", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 784))));
  }

  /** A number of steps of {@code None} is none, so the batch size is the default. */
  @Test
  public void testNoneSteps() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_none_steps",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 784), TensorType.of(FLOAT_32, 24, 784))));
  }

  /** A validation split of zero is none, so the rows are batched whole. */
  @Test
  public void testZeroSplit() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_zero_split", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** The targets a {@code train_step} override unpacks are batched with the inputs. */
  @Test
  public void testTargets() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_targets", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 100))));
  }
}
