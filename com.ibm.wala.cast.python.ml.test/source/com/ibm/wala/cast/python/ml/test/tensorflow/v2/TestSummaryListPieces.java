package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The pieces {@code tf.unstack} and {@code tf.split} write into the lists they return, read through
 * the list wherever it goes, not only by a subscript of the call's result (<a
 * href="https://github.com/wala/ML/issues/1437">wala/ML#1437</a>).
 */
public class TestSummaryListPieces extends AbstractTensorTest {

  /** A loop over a dataset whose map function returns a {@code tf.unstack} result. */
  @Test
  public void testMapUnstack() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_map_unstack.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(3))))));
  }

  /** A map function returning a tuple of a {@code tf.unstack} result. */
  @Test
  public void testMapUnstackTuple() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_map_unstack_tuple.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(3))))));
  }

  /** A loop over a dataset whose map function returns a {@code tf.split} result. */
  @Test
  public void testMapSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_map_split.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(1), new NumericDim(3))))));
  }

  /**
   * Two datasets mapping {@code tf.unstack} over elements of different shapes each read their own
   * pieces: the summary's node for each call keeps its own {@code value}.
   */
  @Test
  public void testMapUnstackShapes() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_map_unstack_shapes.py",
        "consume_ints",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(3))))));
    test(
        "tf2_test_map_unstack_shapes.py",
        "consume_floats",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, List.of(new NumericDim(5))))));
  }

  /** A function given a {@code tf.unstack} result reads a piece by its index. */
  @Test
  public void testUnstackCallee() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_unstack_callee.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(3))))));
  }

  /**
   * Stacking a {@code tf.unstack} result restores the unstacked tensor, {@code (2, 3)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1439; the stack reads a leading axis of 3, the
   * number of indices the summary writes, not the unstacked axis's length.
   */
  @Test(expected = AssertionError.class)
  public void testStackUnstack() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_stack_unstack.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, List.of(new NumericDim(2), new NumericDim(3))))));
  }

  /**
   * A function given a {@code tf.unstack} result whose piece the program overwrote reads what it
   * wrote: the list's field then holds a value the summary did not write, so the field is not read
   * as the piece.
   */
  @Test
  public void testUnstackOverwritten()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_unstack_overwritten.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, List.of(new NumericDim(7))))));
  }
}
