package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a dictionary copied over another's {@code items()} with a value computed from each
 * item, {@code {k: v[0:1] for k, v in batch.items()}} or the same copy written in a loop, keeps
 * each key paired with its own value where a {@code **} spread or a constant-key read takes it (<a
 * href="https://github.com/wala/ML/issues/1331">wala/ML#1331</a>). The copy is written under a key
 * the analysis does not know, so each of its fields held every key's value, and a keyword parameter
 * bound by the spread, or a key read passed on directly, read all of them.
 *
 * <p>Each fixture slices a batch of three keys: {@code mels}, a float32 {@code (1, 3, 80)} slice;
 * {@code ids}, an int32 {@code (1,)}; and {@code utt}, a string {@code (1,)}.
 */
public class TestComputedCopyPairing extends AbstractTensorTest {

  /** What a parameter reads when the copy's field holds every key's value. */
  private static final Set<TensorType> JOIN =
      Set.of(
          TensorType.of(FLOAT_32, 1, 3, 80),
          TensorType.of(INT_32, 1, 3, 80),
          TensorType.of(STRING, 1, 3, 80),
          TensorType.of(FLOAT_32, 1),
          TensorType.of(INT_32, 1),
          TensorType.of(STRING, 1));

  /**
   * A comprehension copy spread with {@code **} binds {@code mels} to its own slice alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testComprehensionSplat()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_comprehension_splat.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 3, 80))));
  }

  /**
   * A constant-key read of a comprehension copy, passed straight to a function, reads its key's
   * slice alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testComprehensionKeyRead()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_comprehension_key_read.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 3, 80))));
  }

  /**
   * A copy written in a loop over {@code items()} and spread with {@code **} binds {@code mels} to
   * its own slice alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopSplat() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_loop_splat.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 3, 80))));
  }

  /**
   * A constant-key read of a copy written in a loop over {@code items()} reads its key's slice
   * alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopKeyRead() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_loop_key_read.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 3, 80))));
  }

  /**
   * A function that a copy is spread into and that another call passes its own value keeps that
   * call's value beside the spread's.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testOtherCall() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_other_call.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 3, 80), TensorType.of(INT_32, 2, 2))));
  }

  /**
   * A copy iterated over its {@code items()} yields every key's value, each with its own type: the
   * union of the fields' own values, which a copy keeps per key.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIterated() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_computed_copy_iterated.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 1, 3, 80),
                TensorType.of(INT_32, 1),
                TensorType.of(STRING, 1))));
  }

  /**
   * A copy another function writes a key of afterward holds that write too, so its field is not
   * read as the key's slice alone and keeps the join, beside the {@code (7,)} the write stores.
   *
   * <p>TODO: Read the slice and the write alone, a float32 {@code (1, 3, 80)} and a {@code (7,)},
   * once a field written both by the copy and elsewhere is read per write (<a
   * href="https://github.com/wala/ML/issues/1331">wala/ML#1331</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLaterWrite() throws ClassHierarchyException, CancelException, IOException {
    Set<TensorType> expected = new java.util.HashSet<>(JOIN);
    expected.add(TensorType.of(UNKNOWN, 7));
    test("tf2_test_computed_copy_later_write.py", "consume", 1, 1, Map.of(2, expected));
  }

  /**
   * A comprehension whose value depends on the key is not re-derived per key, so its fields keep
   * the join, of the sliced and the unsliced values.
   *
   * <p>TODO: Read {@code mels}'s slice alone, a float32 {@code (1, 3, 80)}, once a value depending
   * on the key is re-derived per key (<a
   * href="https://github.com/wala/ML/issues/1331">wala/ML#1331</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKeyDependent() throws ClassHierarchyException, CancelException, IOException {
    Set<TensorType> expected = new java.util.HashSet<>(JOIN);
    expected.add(TensorType.of(FLOAT_32, 2, 3, 80));
    expected.add(TensorType.of(INT_32, 2));
    expected.add(TensorType.of(STRING, 2));
    test("tf2_test_computed_copy_key_dependent.py", "consume", 1, 1, Map.of(2, expected));
  }
}
