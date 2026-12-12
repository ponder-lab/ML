package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests the components of {@code tf.keras.backend.ctc_decode}'s result: a list of decoded
 * sequences, each an {@code int64} tensor of the batch by the decoded length, which varies per
 * call, and the {@code float32} log probabilities of the batch by the paths decoded (<a
 * href="https://github.com/wala/ML/issues/1468">wala/ML#1468</a>).
 */
public class TestCtcDecode extends AbstractTensorTest {

  /**
   * A row of the first decoded sequence, read as {@code decoded[0][0][0]}, is an {@code int64}
   * vector of the decoded length.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRow() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_row.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(DynamicDim.INSTANCE)))));
  }

  /**
   * The first decoded sequence is an {@code int64} matrix of the batch, {@code y_pred}'s leading
   * dimension, by the decoded length.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testSequence() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_sequence.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(new NumericDim(1), DynamicDim.INSTANCE)))));
  }

  /**
   * The log probabilities of a greedy decode are {@code float32} of the batch by one path.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLogProbabilities() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_log_probabilities.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_1_FLOAT32)));
  }

  /**
   * The log probabilities of a beam search are {@code float32} of the batch by {@code top_paths}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBeamSearch() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_ctc_decode_beam.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * The list of decoded sequences is no tensor, by its tensor types as by its shapes and dtypes.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testList() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_ctc_decode_list.py", "consume", 0, 0, Map.of());
  }

  /**
   * A row of the log probabilities, read as {@code ctc_decode(...)[1][0]}, is a {@code float32}
   * vector of the paths decoded.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLogProbabilitiesRow()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_log_probabilities_row.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_FLOAT32)));
  }

  /**
   * Where {@code y_pred}'s shape does not resolve, the batch is unresolved, not dynamic: nothing
   * shows that it is {@code None}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnresolvedBatch() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_unresolved_batch.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(1))))));
  }

  /**
   * Where a beam search's {@code top_paths} is passed but not read, the number of paths is
   * unresolved: it is a fixed integer, so nothing shows that it is {@code None}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnresolvedPaths() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_unresolved_paths.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(new NumericDim(1), UnresolvedDim.INSTANCE)))));
  }

  /**
   * A beam search passed {@code greedy}, {@code beam_width} and {@code top_paths} positionally
   * reads them as it reads them by keyword.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPositional() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_ctc_decode_positional.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }
}
