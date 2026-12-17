package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT32;
import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests tensors carried through Python's builtin {@code zip} inside functions: unpacked in a {@code
 * for} loop, subscripted off {@code list(zip(...))}, and transposed by {@code zip(*rows)} before a
 * concatenation. In the loop and subscript forms each position holds a tensor of its own dtype, so
 * a field read off the wrong position shows as an extra member.
 */
public class TestZip extends AbstractTensorTest {

  private static final String FILE = "tf2_test_zip.py";

  private static final TensorType TENSOR_1_60_2_FLOAT32 = TensorType.of(FLOAT32, 1, 60, 2);

  private static final TensorType TENSOR_1_60_2_INT32 = TensorType.of(INT32, 1, 60, 2);

  /**
   * A concatenation of {@code (1, 60, 2)} tensors along axis 1 over a list whose length the
   * analysis does not count: the runtime extent is a fixed {@code 120}, so the axis is {@link
   * UnresolvedDim} (wala/ML#721).
   */
  private static final TensorType TENSOR_1_UNRESOLVED_2_FLOAT32 =
      new TensorType(
          FLOAT_32, asList(new NumericDim(1), UnresolvedDim.INSTANCE, new NumericDim(2)));

  /** The first loop variable of {@code for p, q in zip(a, b)} is an element of {@code a}. */
  @Test
  public void testLoopFirst() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_loop_first", 1, 1, Map.of(2, Set.of(TENSOR_1_60_2_FLOAT32)));
  }

  /** The second loop variable of {@code for p, q in zip(a, b)} is an element of {@code b}. */
  @Test
  public void testLoopSecond() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_loop_second", 1, 1, Map.of(2, Set.of(TENSOR_1_60_2_INT32)));
  }

  /** Field 0 of {@code list(zip(a, b))[0]} is an element of {@code a}. */
  @Test
  public void testIndexFirst() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_index_first", 1, 1, Map.of(2, Set.of(TENSOR_1_60_2_FLOAT32)));
  }

  /** Field 1 of {@code list(zip(a, b))[0]} is an element of {@code b}. */
  @Test
  public void testIndexSecond() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_index_second", 1, 1, Map.of(2, Set.of(TENSOR_1_60_2_INT32)));
  }

  /**
   * The first concatenation over {@code list(zip(*rows))} joins the rows' first fields along axis
   * 1. The rows are unpacked into {@code zip}'s arguments, and {@code list} copies a tuple {@code
   * zip} built, a list whose length the analysis does not count, so the extent along the axis is
   * unresolved where the runtime has {@code 120}.
   */
  @Test
  public void testStarFirst() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_star_first", 1, 1, Map.of(2, Set.of(TENSOR_1_UNRESOLVED_2_FLOAT32)));
  }

  /**
   * The second concatenation over {@code list(zip(*rows))} joins the rows' second fields along axis
   * 1.
   */
  @Test
  public void testStarSecond() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_star_second", 1, 1, Map.of(2, Set.of(TENSOR_1_UNRESOLVED_2_FLOAT32)));
  }

  /**
   * A loop over {@code list(y)} for a {@code (3, 2)} tensor {@code y} binds its rows, as a loop
   * over {@code y} does. The {@code list} summary copies the elements the pointer analysis sees,
   * but a tensor's rows are typed by the iteration hooks of {@code TensorGeneratorFactory}, which
   * see through {@code reversed(y)} alone, so the loop variable reaches no tensor.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1102.
   */
  @Test(expected = AssertionError.class)
  public void testListOfTensor() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_list_element", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT32, 2))));
  }

  /**
   * A loop over {@code list(d)} for a dict {@code d} binds its keys, strings here, so the consumer
   * is reached with no tensor, although the dict's values are tensors.
   */
  @Test
  public void testListOfDictKeys() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keys", 0, 0);
  }

  /** The second component of a loop over {@code list(d.items())} is one of the dict's values. */
  @Test
  public void testListOfDictItems() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_item_values",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT32, 2), TensorType.of(FLOAT32, 3))));
  }

  /** A loop over {@code list(s)} for a string {@code s} binds no tensor. */
  @Test
  public void testListOfString() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_string", 0, 0);
  }

  /** A loop over {@code list(range(n))} binds no tensor. */
  @Test
  public void testListOfRange() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_range", 0, 0);
  }

  /**
   * A column subscripted off {@code list(zip(*rows))}, whose rows are lists of tensors with last
   * axes {@code 2} and {@code 4}, and concatenated: the column at position 1 holds the rows'
   * elements at position 1 alone, so it reads the deltas' {@code (1, U, 4)} (wala/ML#1486).
   */
  @Test
  public void testStarColumn() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_star_column.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(1), UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * Field 0 of {@code list(zip(xs, ys))[1]}, over list literals, is the element of {@code xs} at
   * position 1 alone (wala/ML#1486).
   */
  @Test
  public void testLiteralColumn() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_literal_column.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT32, 4, 5))));
  }

  /**
   * Field 1 of {@code tuple(zip(xs, ys))[1]}, over list literals, is the element of {@code ys} at
   * position 1 alone (wala/ML#1486).
   */
  @Test
  public void testTupleColumn() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_tuple_column.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT32, 7))));
  }

  /**
   * Field 0 of {@code list(zip(xs, ys))[4]}, past the positions the summary of {@code zip} holds
   * one by one, reads every element of {@code xs} (wala/ML#1486).
   */
  @Test
  public void testPastPositions() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_past_positions.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT32, 1),
                TensorType.of(FLOAT32, 2),
                TensorType.of(FLOAT32, 3),
                TensorType.of(FLOAT32, 4),
                TensorType.of(FLOAT32, 5))));
  }

  /**
   * The first loop variable of {@code for p, q in zip(a, b)}, over the tensors themselves rather
   * than lists of them, is a row of {@code a} (wala/ML#1509).
   */
  @Test
  public void testTensorsLoopFirst() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_tensors_loop.py", "consume_first", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /**
   * The second loop variable of {@code for p, q in zip(a, b)}, over the tensors themselves, is a
   * row of {@code b} (wala/ML#1509).
   */
  @Test
  public void testTensorsLoopSecond() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_zip_tensors_loop.py", "consume_second", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * Rows of tensors whose last axes differ, transposed by {@code zip(*rows)}, concatenated per
   * column in a comprehension and unpacked: the column of deltas, {@code (1, 80, 4)} at run time,
   * is computed from the second column alone (wala/ML#1486).
   */
  @Test
  public void testStarMixedLastAxes() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_zip_star_mixed.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(1), UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }
}
