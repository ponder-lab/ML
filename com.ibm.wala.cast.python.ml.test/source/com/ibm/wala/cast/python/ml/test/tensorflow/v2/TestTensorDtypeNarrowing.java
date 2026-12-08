package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The dtype of an operation between two tensors (<a
 * href="https://github.com/wala/ML/issues/1424">wala/ML#1424</a>), on {@code
 * tf2_test_tensor_dtype_narrowing.py}. Its {@code x} reads as {@code float32} beside an unknown
 * dtype, and TensorFlow raises on tensor operands of different dtypes.
 */
public class TestTensorDtypeNarrowing extends AbstractTensorTest {

  private static final String FILE = "tf2_test_tensor_dtype_narrowing.py";

  private static final TensorType TENSOR_3_4_UNKNOWN = TensorType.of(UNKNOWN, 3, 4);

  /** The left operand's unknown dtype is narrowed by the right operand's. */
  @Test
  public void testLeft() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_left", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /** The same operation with its operands swapped reads the same. */
  @Test
  public void testRight() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_right", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /** An activation's result, read through the sum it is applied to. */
  @Test
  public void testActivated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_activated", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /** A sum a loop feeds back into itself. */
  @Test
  public void testLooped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_looped", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /**
   * An ndarray operand converts as TensorFlow converts it, so it does not narrow the other
   * operand's dtype, and the unknown dtype stays beside {@code float32}.
   */
  @Test
  public void testArrayOperand() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_array_operand",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32, TENSOR_3_4_UNKNOWN)));
  }

  /**
   * True division of two {@code int32} tensors is {@code float64}, which narrowing the operands
   * leaves to the operation's own rule.
   */
  @Test
  public void testTrueDiv() throws ClassHierarchyException, CancelException, IOException {
    // TODO: wala/ML#1425, expected (2,) float64 once fixed.
    test(FILE, "consume_truediv", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  /** Floor division of two {@code int32} tensors is {@code int32}. */
  @Test
  public void testFloorDiv() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_floordiv", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /** A comparison of two {@code int32} tensors is {@code bool}. */
  @Test
  public void testLess() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_less", 1, 1, Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /** The sum of two {@code string} tensors is {@code string}. */
  @Test
  public void testJoined() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_joined", 1, 1, Map.of(2, Set.of(TensorType.of(STRING, 1))));
  }

  /**
   * A sum of a {@code float32} and a {@code float64} tensor cannot run. Either reading may be the
   * true one, so both known dtypes are kept, whichever operand comes first.
   */
  @Test
  public void testDisjoint() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_disjoint",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2), TensorType.of(FLOAT_64, 2))));
  }

  /**
   * A tensor of unknown dtype divided by a constant made with its {@code .dtype} keeps a member
   * that covers the program's {@code float32}: narrowing never trades an unknown dtype for a known
   * one that only the other operand's reading gives.
   */
  @Test
  public void testScaledByOwnDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_scaled_by_own_dtype", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /**
   * An operand of unknown dtype alone times one that may be of unknown dtype or {@code float32}:
   * the right operand's whole reading stands in for the left operand's unknown dtype, so the
   * unknown dtype stays.
   */
  @Test
  public void testUnknownTimesMixed() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unknown_times_mixed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32, TENSOR_3_4_UNKNOWN)));
  }
}
