package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The results of {@code tf.py_function} and {@code tf.numpy_function}, which return one tensor for
 * a single {@code Tout} and a list of one tensor per entry for a list or tuple {@code Tout} (<a
 * href="https://github.com/wala/ML/issues/1436">wala/ML#1436</a>). The call does not state the
 * shapes the function returns, so each shape is unknown.
 */
public class TestFunctionResults extends AbstractTensorTest {

  /** A list {@code Tout} gives each returned tensor the dtype at its position. */
  @Test
  public void testListTout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_list_tout.py",
        "consume_first",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
    test(
        "tf2_test_py_function_list_tout.py",
        "consume_second",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /** Two calls with swapped {@code Tout} lists each return their own dtypes. */
  @Test
  public void testListToutContexts() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_list_tout_contexts.py",
        "consume_ints_first",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
    test(
        "tf2_test_py_function_list_tout_contexts.py",
        "consume_floats_first",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A {@code Tout} list built by repetition has its entries in contents, not at positions, so each
   * returned tensor has the entries' dtype.
   */
  @Test
  public void testListToutRepeated() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_list_tout_repeated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A dataset mapped through a list-{@code Tout} function and batched unpacks one tensor per entry.
   */
  @Test
  public void testListToutMap() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_list_tout_map.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /** A {@code tf.numpy_function} with a tuple {@code Tout} gives each returned tensor its dtype. */
  @Test
  public void testNumpyFunctionTupleTout()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_function_tuple_tout.py",
        "consume_first",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, null))));
    test(
        "tf2_test_numpy_function_tuple_tout.py",
        "consume_second",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, null))));
  }

  /** A single {@code Tout} still returns one tensor of that dtype. */
  @Test
  public void testSingleTout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_single_tout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * The result of a list-{@code Tout} call is a list, not a tensor, so a function given it whole is
   * reached with no tensor parameter.
   */
  @Test
  public void testListToutWhole() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_py_function_list_tout_whole.py", "consume", 0, 0, Map.of());
  }

  /**
   * A tensor stored into the returned list is read beside the function's own at that position (<a
   * href="https://github.com/wala/ML/issues/1451">wala/ML#1451</a>).
   */
  @Test
  public void testStoredResult() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_stored_result.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT64, TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A read before a store into the returned list reads the function's own tensor beside the stored
   * one (<a href="https://github.com/wala/ML/issues/1451">wala/ML#1451</a>).
   */
  @Test
  public void testReadBeforeStore() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_read_before_store.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TENSOR_2_INT64)));
  }

  /**
   * A read before another function's tensor is stored into the returned list reads the list's own
   * tensor beside the stored one (<a
   * href="https://github.com/wala/ML/issues/1451">wala/ML#1451</a>).
   */
  @Test
  public void testStoredForeignResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_stored_foreign.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * A read before one position of the returned list is stored into another reads that position's
   * own tensor beside the stored one (<a
   * href="https://github.com/wala/ML/issues/1451">wala/ML#1451</a>).
   */
  @Test
  public void testStoredWithinResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_stored_within.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TENSOR_UNKNOWN_SHAPE_INT64)));
  }

  /**
   * A read of the returned list at an index past an {@code int}'s range names no position of the
   * list, and leaves its own tensors readable (<a
   * href="https://github.com/wala/ML/issues/1451">wala/ML#1451</a>).
   */
  @Test
  public void testLargeIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_large_index.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A {@code Tout} the analysis does not resolve, here {@code tf.as_dtype}'s result, still leaves
   * the call a tensor, of unknown dtype and shape: the call's result holds the summary's tensor
   * whatever {@code Tout} is.
   */
  @Test
  public void testUnresolvedTout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_unresolved_tout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, null))));
  }

  /**
   * A dataset mapped through a three-entry list-{@code Tout} function and padded per component
   * unpacks one {@code int32} tensor per entry. The nested {@code padded_shapes} gives each
   * component its shape, so it is not read as the shape of the element as a whole, which would make
   * each component's shape a dimension. The function's list is a structure of its results in the
   * element, so the first component's entry pads it to the longest in the batch (<a
   * href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testListToutPadded() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_list_tout_padded.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_NONE_INT32)));
  }

  /**
   * A {@code padded_batch} after a list-{@code Tout} function's map pads each component to its
   * {@code padded_shapes} entry, here to the longest in the batch (<a
   * href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunction()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_NONE_INT32)));
  }

  /**
   * A fixed {@code padded_shapes} entry after a list-{@code Tout} function's map gives its
   * component that extent (<a href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctionFixed()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_fixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_4_INT32)));
  }

  /**
   * The second component of a {@code padded_batch} after a list-{@code Tout} function's map takes
   * the second {@code padded_shapes} entry, not the first (<a
   * href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctionSecond()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_second.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * A {@code padded_batch} after a map returning a tuple of two functions' results reads each
   * component's {@code padded_shapes} entry at its position, although neither function's result has
   * a shape (<a href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctions()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_tuple.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * A {@code padded_batch} after a one-entry list-{@code Tout} function's map pads its one
   * component to its {@code padded_shapes} entry (<a
   * href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctionOne()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_one.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_NONE_INT32)));
  }

  /**
   * A flat {@code padded_shapes} after a single-result function's map is the shape of the element
   * as a whole, so a constant subscript of a batch reads one padded element, not the argument's
   * extent at that index (<a href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctionFlatSubscript()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_flat_subscript.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 4))));
  }

  /**
   * A component of an enumerated batch after a list-{@code Tout} function's map is read at its
   * position, as it is in a loop over the batch, not as a row of the whole element (<a
   * href="https://github.com/wala/ML/issues/1467">wala/ML#1467</a>).
   */
  @Test
  public void testPaddedAfterFunctionEnumerated()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_padded_batch_py_function_enumerated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_NONE_INT32)));
  }

  /**
   * A {@code Tout} that may be a single dtype or a list gives the returned tensor the single
   * dtype's type alone, since for the list the call returns a list.
   */
  @Test
  public void testMixedTout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_function_mixed_tout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /** A {@code Tout} that may be either of two lists gives each position the dtypes of both. */
  @Test
  public void testEitherTout() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_either_tout.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /** A {@code Tout} entry whose dtype is not read leaves its tensor's dtype unknown. */
  @Test
  public void testUnreadToutEntry() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_py_function_unread_tout_entry.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }
}
