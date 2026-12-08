package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * An {@code isinstance} test against {@code tf.sparse.SparseTensor} (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), on {@code
 * tf2_test_isinstance_sparse_arm.py}. Each loop feeds a function's result back as its argument, so
 * the sparse arm's result would reach the test that guards it; only a test decided while the
 * pointer analysis runs rules that arm out for a dense argument.
 */
public class TestIsInstanceSparseArm extends AbstractTensorTest {

  private static final String FILE = "tf2_test_isinstance_sparse_arm.py";

  /** A dense argument never takes the sparse arm. */
  @Test
  public void testDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dense", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /** A tuple of classes is tested class by class. */
  @Test
  public void testTuple() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_tuple", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /** A sparse argument takes the sparse arm alone. */
  @Test
  public void testSparse() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sparse", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32.asSparse())));
  }

  /** A cast of a dense tensor is dense, read through the cast's input. */
  @Test
  public void testCastDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cast_dense", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * A cast of a sparse tensor is sparse, read through the cast's input, so the test takes the
   * sparse arm alone. The {@code Cast} generator types the cast's own result as dense, so the
   * consumer reads a dense member beside the sparse one either way: the reading is the same with
   * the cast decided nothing, and this case covers the read-through without witnessing it.
   */
  @Test
  public void testCastSparse() throws ClassHierarchyException, CancelException, IOException {
    // TODO: wala/ML#1419: TENSOR_3_INT32.asSparse() alone once the cast keeps its input's layout.
    test(
        FILE,
        "consume_cast_sparse",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32.asSparse(), TENSOR_3_INT32)));
  }

  /**
   * A cast whose result feeds back to its input: the cast on its own walk adds nothing, so its
   * other input, a dense tensor, decides it.
   */
  @Test
  public void testCastLoop() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cast_loop", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * A class operand that holds one of two classes, {@code tf.sparse.SparseTensor} or {@code list},
   * at run time: a {@code SparseTensor} is an instance of the first and not the second, so the test
   * decides nothing and both arms are kept.
   */
  @Test
  public void testClassValue() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_class_value", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * A cast of a value no summary models ({@code tf.roll}): what the cast's input holds is not seen,
   * so the test decides nothing and both arms are kept, the sparse arm's product beside the dense
   * one. The cast's input is among the values the guard reads, so the check after the analysis
   * opens the guard; without that, the guard would wait on the empty input and close both arms.
   * Should {@code tf.roll} be modeled, another call no summary models takes its place.
   */
  @Test
  public void testUnmodeledCastInput()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unmodeled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE, TENSOR_INT32_UNKNOWN_SHAPE.asSparse())));
  }

  /**
   * A sparse argument {@code tf.sparse.from_dense} makes, which the model allocates as a dense
   * tensor, decides nothing, so both arms are taken.
   */
  @Test
  public void testFromDense() throws ClassHierarchyException, CancelException, IOException {
    // TODO: wala/ML#1353: TENSOR_3_INT32.asSparse() alone once `tf.sparse.from_dense` allocates a
    // `SparseTensor`.
    test(
        FILE,
        "consume_from_dense",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32.asSparse(), TENSOR_3_INT32)));
  }

  /** A Python number is no sparse tensor, so a number or a dense tensor never takes that arm. */
  @Test
  public void testConstantMember() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_constant_member.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /** Past the depth of casts the test reads through, a cast of a dense tensor keeps both arms. */
  @Test
  public void testDeepCast() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_deep_cast.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32, TENSOR_3_INT32.asSparse())));
  }

  /** A cast of a value that may be sparse or dense keeps both arms. */
  @Test
  public void testCastMixed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_cast_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32, TENSOR_3_INT32.asSparse())));
  }

  /**
   * A class value that may be either of two decided classes, one the object is an instance of and
   * one it is not, keeps both arms.
   */
  @Test
  public void testClassPair() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_class_pair.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_INT32)));
  }
}
