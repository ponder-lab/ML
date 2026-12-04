package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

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
 * Tests the Keras utility {@code pad_sequences} (<a
 * href="https://github.com/wala/ML/issues/1390">wala/ML#1390</a>), which pads or truncates each
 * sequence in NumPy and returns a NumPy array of shape {@code (len(sequences), maxlen)} followed by
 * the sequences' trailing axes, of {@code dtype}. It had no summary, so its call reached nothing
 * and its result was no tensor. Each result is passed to its own consumer, whose parameter is read
 * in its own body, with no sink.
 */
public class TestPadSequences extends AbstractTensorTest {

  private static final String FILE = "tf2_test_pad_sequences.py";

  /**
   * Two float32 sequences padded to a constant {@code maxlen} of 5, with a {@code float32} dtype.
   */
  @Test
  public void testFloat() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_float", 1, 2, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * Through {@code tf.keras.utils}, two lists of integers padded to the longer one's length, with
   * the default {@code int32} dtype.
   */
  @Test
  public void testUtils() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_utils", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 2, 2))));
  }

  /** Two rank-2 sequences keep their trailing axis. */
  @Test
  public void testRank3() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_rank3", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 2, 4, 7))));
  }

  /** Imported by name from {@code tensorflow.keras.preprocessing.sequence}. */
  @Test
  public void testImported() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_imported", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 2, 3))));
  }

  /**
   * Sequences built by appending, passed through a parameter: the count is unresolved, as the
   * appended sequences a run holds are not known, and so is the length, which {@code
   * int(max_length)} gives; the dtype is the {@code dtype} argument's.
   */
  @Test
  public void testParameter() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_param",
        1,
        2,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** The {@code pad_sequences(sequences)} form, with no other argument. */
  @Test
  public void testDefault() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_default", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 2, 2))));
  }

  /**
   * A {@code maxlen} supplied as a value the analysis cannot read is an unresolved length, not the
   * longest sequence's.
   */
  @Test
  public void testMaxlenParameter() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_maxlen_param",
        1,
        2,
        Map.of(
            2, Set.of(new TensorType(INT_32, asList(new NumericDim(2), UnresolvedDim.INSTANCE)))));
  }

  /**
   * Sequences whose trailing axes may be either of two shapes give a result of either shape: in one
   * run the sequences share theirs, as they must for the call not to raise.
   */
  @Test
  public void testMixedTrailing() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_mixed",
        1,
        2,
        Map.of(2, Set.of(TensorType.of(INT_32, 2, 3, 7), TensorType.of(INT_32, 2, 3, 5))));
  }

  /**
   * A sequence stored at an index the analysis cannot name, which at run time replaces the indexed
   * one: the result's trailing axes are either sequence's, and its count is unresolved.
   */
  @Test
  public void testStoredAtUnreadIndex()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_stored",
        1,
        2,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4), new NumericDim(7))),
                new TensorType(
                    INT_32,
                    asList(UnresolvedDim.INSTANCE, new NumericDim(4), new NumericDim(5))))));
  }

  /** A NumPy array of sequences: its first axis counts them and its second is their length. */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_array", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 4, 8))));
  }

  /** The same with {@code maxlen} omitted, which pads to the array's own length. */
  @Test
  public void testArrayDefault() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_array_default", 1, 2, Map.of(2, Set.of(TensorType.of(INT_32, 4, 6))));
  }

  /**
   * A sequence of one of two lengths, 3 or 5, padded beside a sequence of length 4: the result's
   * length is the longer of the two, 4 or 5 by which length the first has, and never 3.
   */
  @Test
  public void testAmbiguousLength() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_ambiguous",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2, 4), TensorType.of(INT_32, 2, 5))));
  }

  /**
   * A NumPy {@code object} dtype, which no numeric dtype names, reads as the unknown dtype; the
   * shape is still read.
   */
  @Test
  public void testObject() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_object", 1, 1, Map.of(2, Set.of(TensorType.of(UNKNOWN, 2, 2))));
  }
}
