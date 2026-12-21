package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests lists one of whose elements is stored at an index the analysis cannot read. Such a store
 * adds an {@code int}'s key to the list's object catalog beside the integer indices already in it,
 * and a reader that filtered the catalog as a value set dropped those indices with the key, so it
 * saw a list with no elements (<a href="https://github.com/wala/ML/issues/1391">wala/ML#1391</a>).
 * The stored value replaces one of the elements, so it is a value every element may have, which a
 * read at a constant index missed (<a
 * href="https://github.com/wala/ML/issues/1394">wala/ML#1394</a>). Each result is passed to its own
 * consumer.
 */
public class TestCatalogUnreadIndex extends AbstractTensorTest {

  private static final String FILE = "tf2_test_catalog_unread_index.py";

  /**
   * A stack of a list of two {@code (3, 7)} tensors, one of them replaced by another. A stack needs
   * equal element shapes and dtypes, so the stored tensor has the others' shape: a different one
   * raises at run time.
   */
  @Test
  public void testStack() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stack", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3, 7))));
  }

  /**
   * A concatenation along the first axis of a list of two {@code (3, 7)} tensors, one of them
   * replaced by a {@code (2, 7)} tensor. The run has {@code (5, 7)}. Each element is read on its
   * own, as either tensor, so the analysis also has neither or both replaced, {@code (6, 7)} and
   * {@code (4, 7)}.
   */
  @Test
  public void testConcat() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_concat",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 6, 7),
                TensorType.of(FLOAT_32, 5, 7),
                TensorType.of(FLOAT_32, 4, 7))));
  }

  /**
   * A ragged constant of a list of two lists of integers, one of them replaced by a list of a
   * float: the result is {@code int32}, or {@code float32} when the float is among its values.
   */
  @Test
  public void testRagged() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_ragged",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_RAGGED_INT32, TENSOR_2_RAGGED_FLOAT32)));
  }

  /**
   * An element of a dataset sliced from a list of two {@code (3, 7)} tensors, one of them replaced
   * by another. As in {@link #testStack()}, slicing packs the list, so the stored tensor has the
   * others' shape.
   */
  @Test
  public void testSlices() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_slices", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }

  /**
   * A read at a constant index of a list of two {@code (3, 7)} tensors, one of them replaced by a
   * {@code (2, 5)} tensor: the read element may be the replaced one.
   */
  @Test
  public void testElement() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_element",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7), TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * A read at a constant index of a list built by two appends, one element then replaced by a
   * {@code (2, 5)} tensor: an appended element has no position, so the store may replace it.
   */
  @Test
  public void testAppended() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_appended",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7), TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * The elements of a list iterated after one of its two {@code (3, 7)} tensors is replaced by a
   * {@code (2, 5)} tensor. Iteration read the stored value before as well, through the field the
   * store writes for its key's type.
   */
  @Test
  public void testIterated() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_iterated",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7), TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * The first of two names a list is unpacked into, after one of its two {@code (3, 7)} tensors is
   * replaced by a {@code (2, 5)} tensor.
   */
  @Test
  public void testUnpacked() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unpacked",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7), TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * A read at a constant index of a list whose elements a loop over {@code range} replaces: the
   * loop's index is an {@code int} of unknown value, so each store is at an unread index.
   */
  @Test
  public void testLooped() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_looped",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5), TensorType.of(FLOAT_32, 3, 7))));
  }

  /**
   * A read at index {@code -1} of a list of a {@code (3, 7)} and a {@code (2, 5)} tensor reads the
   * last, {@code (2, 5)} (wala/ML#1398).
   */
  @Test
  public void testNegative() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_negative", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * A read at index {@code -1} of a list of a {@code (3, 7)} and a {@code (2, 5)} tensor, one of
   * them replaced by a {@code (4, 4)} tensor, reads any of the three (wala/ML#1398). The run has
   * {@code (4, 4)}. The store at an index the analysis cannot read is in the body that builds the
   * list, so that body does not show the list's length: a comprehension's list is filled by such
   * stores. Every element is then read.
   */
  @Test
  public void testNegativeStored() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_negative_stored",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 3, 7),
                TensorType.of(FLOAT_32, 2, 5),
                TensorType.of(FLOAT_32, 4, 4))));
  }

  /**
   * A read at a constant key of a dictionary, after a {@code (2, 5)} tensor is stored under a key
   * the analysis cannot read, reads that tensor beside the {@code (3, 7)} tensor the key was given
   * (wala/ML#1397).
   */
  @Test
  public void testKeyed() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_keyed",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7), TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * The consumer at the end of a {@code Sequential} chain whose layer list a weight-normalization
   * helper rewrites in place, {@code layers[i] = WeightNorm(layers[i])} with {@code i} an unread
   * index, built on a {@code (1, 100, 80)} input through a reflection pad and a {@code Conv1D} of
   * 128 filters and kernel 7. The run has {@code (1, 100, 128)}. The store reaches every position,
   * and its value wraps a read of the list at the same unread index, so every position may be a
   * wrapper of any layer and the chain composes every layer at every position.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1402; once an in-place rewrite keeps each element at
   * its own position, this reads {@code (1, 100, 128)} alone. A convolution behind such a wrapper
   * can also read as unknown: https://github.com/wala/ML/issues/1401.
   */
  @Test
  public void testSequentialWeightNorm()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_sequential_weight_norm.py",
        "Consumer.call",
        1,
        2,
        Map.of(
            3,
            Set.of(
                TensorType.of(FLOAT_32, 1, 100, 128),
                TensorType.of(FLOAT_32, 1, 94, 128),
                TensorType.of(FLOAT_32, 1, 88, 128),
                TensorType.of(FLOAT_32, 1, 100, 80),
                TensorType.of(FLOAT_32, 1, 106, 80),
                TensorType.of(FLOAT_32, 1, 112, 80))));
  }

  /**
   * A concatenation along the first axis of a list made by repetition, {@code [None] * 2}, whose
   * elements are then stored at an index the analysis cannot read (<a
   * href="https://github.com/wala/ML/issues/1546">wala/ML#1546</a>). The stores reach the
   * repetition's elements, so the list holds the stored {@code (3, 7)} tensors as well as {@code
   * None}. The run has {@code (6, 7)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1547; the elements have no positions, and the
   * concatenation reads no shape.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRepetitionConcat() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_repetition_concat.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A stack of the same list. The run has {@code (2, 3, 7)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1547; the stack reads neither a shape nor a dtype,
   * as it did before the stores reached the elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRepetitionStack() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_repetition_stack.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /**
   * An element of the same list read at an index the analysis cannot read.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRepetitionElement() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_repetition_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }

  /**
   * An element of the same list read at a constant index.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRepetitionConstantElement()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_repetition_constant_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }

  /**
   * Each element of the same list, read by iterating it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRepetitionIterated()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_repetition_iterated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }

  /**
   * An element read at an index the analysis cannot read of a list made by concatenation, {@code
   * [None] + [None]}, whose elements are then stored at such an index.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testConcatenationElement()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_catalog_unread_index_concatenation_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }
}
