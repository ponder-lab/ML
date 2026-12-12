package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The NumPy arrays in a Keras layer application's first argument, which Keras converts to tensors
 * before {@code call} runs (<a href="https://github.com/wala/ML/issues/1428">wala/ML#1428</a>), on
 * {@code tf2_test_keras_call_input.py}. A floating array is cast to the layer's compute dtype, so
 * the {@code float64} array {@code np.ones([2])} reaches {@code call} as a {@code float32} tensor.
 */
public class TestKerasCallInput extends AbstractTensorTest {

  private static final String FILE = "tf2_test_keras_call_input.py";

  private static final TensorType TENSOR_2_FLOAT32 = TensorType.of(FLOAT_32, 2);

  private static final TensorType TENSOR_2_FLOAT64 = TensorType.of(FLOAT_64, 2);

  /** The converted array itself, as {@code call} receives it. */
  @Test
  public void testInput() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_input", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An operation on the converted array reads the converted dtype from its operand. */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_array", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An array in a list is converted, as the list's element. */
  @Test
  public void testListed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_listed", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An array in a dict in a list is converted, at any depth. */
  @Test
  public void testNested() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_nested", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An integer array keeps its dtype. */
  @Test
  public void testInteger() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_integer", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 2))));
  }

  /** An array passed as a later argument stays an array, of its own dtype. */
  @Test
  public void testOther() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_other", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /** A variable passes through as itself, with its dtype. */
  @Test
  public void testVariable() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_variable", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /** A {@code tf.Module}'s {@code __call__} converts nothing. */
  @Test
  public void testModule() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_module", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /** Calling {@code call} itself bypasses {@code __call__}, so nothing is converted. */
  @Test
  public void testDirect() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_direct", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /** The array passed as the keyword {@code inputs} is converted too. */
  @Test
  public void testKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keyword", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A later parameter that happens to be named {@code inputs} is not the first argument, so its
   * array is not converted.
   */
  @Test
  public void testLaterInputs() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_later_inputs", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /**
   * A list a layer returns and a loop applies the layer to again is converted once: its element at
   * a position keeps that position's reading.
   */
  @Test(timeout = 60_000)
  public void testRelayed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_relayed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A fresh list whose first element is a conversion a layer returned, applied in a loop: the list
   * is copied, and the conversion in it passes as it is.
   */
  @Test(timeout = 60_000)
  public void testRefreshed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_refreshed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A list of a graph's tensors that a model relays through its pooling layers in a loop keeps each
   * position's reading: the index the layer gathers stays an {@code int32} index.
   */
  @Test(timeout = 60_000)
  public void testPooled() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_pooled.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /**
   * The tensor a layer converts its input to is dense, so an {@code isinstance} test against {@code
   * tf.sparse.SparseTensor} rules out the sparse arm, whose result would otherwise reach the
   * consumer.
   */
  @Test
  public void testSparseArm() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_sparse_arm.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 4))));
  }

  /**
   * The tensor a layer converts its input to is no list, so an {@code isinstance} test against
   * {@code list} rules out the arm that makes an array of one, whose reading on the loop would
   * otherwise reach the consumer as an unknown dtype.
   */
  @Test
  public void testListArm() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_list_arm.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 4), TensorType.of(INT_32, 2))));
  }

  /**
   * The copy a layer makes of its input list holds what the list holds, so a value the analysis
   * does not hold, written into the list before the layer is applied, leaves an {@code isinstance}
   * guard on the copy's element undecided, and the sparse arm the program takes reaches the
   * consumer.
   */
  @Test
  public void testUnseenElement() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_unseen.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3).asSparse())));
  }

  /**
   * The copy a layer makes of a list a concatenation made holds the concatenation's elements, so
   * {@code call} unpacks a tensor from it.
   */
  @Test
  public void testConcatenated() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_keras_call_input_concatenated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }
}
