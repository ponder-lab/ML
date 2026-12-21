package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A helper that converts a value only when the value has some dtype returns, on the path where it
 * converts nothing, no member of that dtype (<a
 * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>).
 */
public class TestDTypeGuardRefinement extends AbstractTensorTest {

  /** A float64 array the helper converts reaches the consumer as float32 only. */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A float64 tensor the helper's {@code tf.is_tensor} arm casts reaches the consumer as float32.
   */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A float64 variable, which the test excludes by its kind, keeps its dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1053; the float32 is the cast the variable never
   * reaches, so once the kind test is decided the consumer reads float64 alone.
   */
  @Test
  public void testVariable() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_variable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3), TensorType.of(FLOAT_32, 3))));
  }

  /** A dtype test whose arm does not reassign the value refines nothing. */
  @Test
  public void testNoConversion() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_no_conversion.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * The converted array reaches the consumer as float32 through a caller of the helper, whose call
   * result is typed from what the helper returns.
   */
  @Test
  public void testCaller() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_caller.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /** A helper called with a float64 and a float32 array returns float32 for both. */
  @Test
  public void testMixed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_mixed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A dense tensor fails an {@code isinstance} test against {@code np.ndarray}, so the array arm's
   * integer array does not reach the consumer.
   */
  @Test
  public void testInstanceOfTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_ndarray_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A NumPy scalar's {@code astype} is a scalar, no {@code ndarray}, so an {@code isinstance} test
   * of one against {@code np.ndarray} is not decided true: the arm that runs, the float64 array,
   * reaches the consumer, beside the other arm's integer array, since the test stays undecided.
   */
  @Test
  public void testInstanceOfScalarAsType()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_ndarray_scalar.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3), TensorType.of(INT_64, 3))));
  }

  /**
   * A dtype test against an attribute that names no dtype the refinement knows, {@code np.str_},
   * refines nothing; the branch fold decides the test false for the float64 array, so the
   * conversion does not run and the float64 array alone reaches the consumer, as at run time.
   */
  @Test
  public void testUnnamedDType() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_unnamed_dtype.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /** A dtype test conjoined with a test of another kind refines nothing. */
  @Test
  public void testOtherTest() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_other_test.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * Python constants the helper is also called with carry no float64, so the float64 array's
   * refinement holds beside them: the consumer reads the converted array and the float constant's
   * scalar, and no float64 array.
   */
  @Test
  public void testConstants() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_constants.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32))));
  }

  /**
   * An operation on a helper's refined result reads the refined dtype: the operand's value read
   * drops the float64 the helper's test rules out of its unconverted path (wala/ML#1446).
   */
  @Test
  public void testOperand() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_operand.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * An operation on a refined value in the helper itself reads the refined dtype: the operand is
   * the test's φ, whose unconverted arm brings no float64 (wala/ML#1446).
   */
  @Test
  public void testLocalOperand() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_local_operand.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A dtype test with the dtype on the left, {@code np.float64 == x.dtype}, refines as one with it
   * on the right: a float64 and a float32 array the fold cannot tell apart both reach the consumer
   * as float32.
   */
  @Test
  public void testReversedOperands() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_reversed.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A dtype test against a variable holding {@code np.float64} names no dtype the refinement reads,
   * so the float64 array keeps its dtype beside the conversion.
   */
  @Test
  public void testDTypeVariable() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_dtype_variable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A dtype test against an attribute of an object other than the NumPy or TensorFlow module names
   * no dtype the refinement reads, so the float64 array keeps its dtype beside the conversion.
   */
  @Test
  public void testDTypeHolder() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_dtype_holder.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A conjunct that calls a function with no argument tests nothing of the value, so the refinement
   * declines and the float64 array keeps its dtype.
   */
  @Test
  public void testCallConjunct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_call_conjunct.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A conjunct inverted with {@code ~} is no negated test: {@code ~} of either bool is truthy, so
   * the refinement declines and the float64 array keeps its dtype.
   */
  @Test
  public void testInvertedConjunct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_inverted_conjunct.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A tensor test given its argument by keyword, {@code tf.is_tensor(x=x)}, is not read, so the
   * refinement declines and the float64 tensor keeps its dtype.
   */
  @Test
  public void testTensorTestKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor_keyword.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A builtin function the helper is also called with may carry any dtype by the refinement's
   * reading, so it declines and the float64 array keeps its dtype.
   */
  @Test
  public void testBuiltinFunction() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_builtin.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /**
   * A Python bool the helper is also called with carries the bool dtype alone, so the float64
   * array's refinement holds beside it (wala/ML#1453). The float32 scalar is the conversion of the
   * merged value, which may be the bool.
   */
  @Test
  public void testBool() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_bool.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32))));
  }

  /**
   * {@code None}, which the helper is also called with, carries no dtype, so the float64 array's
   * refinement holds beside it.
   */
  @Test
  public void testNone() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_none.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A string, which the helper is also called with, carries no dtype, so the float64 array's
   * refinement holds beside it. The float32 scalar is the conversion of the merged value, which may
   * be the string.
   */
  @Test
  public void testString() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_string.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32))));
  }

  /**
   * A Python complex, which the helper is also called with, is read as able to carry any dtype, so
   * the refinement declines and the float64 array keeps its dtype. The float32 scalar is the
   * conversion of the merged value, which may be the complex.
   *
   * <p>TODO: Read no float64 once a complex is read as carrying the complex128 dtype alone
   * (https://github.com/wala/ML/issues/1458).
   */
  @Test
  public void testComplex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_complex.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_64, 3), TensorType.of(FLOAT_32))));
  }

  /**
   * A list, which the helper is also called with, carries no dtype, so the float64 array's
   * refinement holds beside it. The float32 vector of two is the conversion of the merged value,
   * which may be the list.
   */
  @Test
  public void testList() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_list.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32, 2))));
  }

  /**
   * A Python bool may carry the bool dtype, so a test {@code x.dtype == tf.bool} declines beside
   * one and the bool tensor keeps its dtype beside the conversion (wala/ML#1453). The int32 scalar
   * is the conversion of the merged value, which may be the bool.
   */
  @Test
  public void testBoolBesideBoolTest()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_bool_test.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 3), TensorType.of(INT_32, 3), TensorType.of(INT_32))));
  }

  /**
   * A float64 array {@code np.random.randn} draws with dimensions is an array, so a constructor's
   * helper converts it, and it reaches the consumer as float32 (wala/ML#1053).
   */
  @Test
  public void testRandom() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_random.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 20))));
  }

  /**
   * An array arithmetic makes of a float32 array carries no float64, so beside it a float64 array a
   * constructor's helper converts reaches the consumer as float32 (wala/ML#1053).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1474; the float32 of unknown shape is the product
   * over a sum NumPy's {@code sum} has no summary for, so once it has one the consumer reads (4, 3)
   * float32 alone.
   */
  @Test
  public void testArithmetic() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_arithmetic.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3), new TensorType(FLOAT_32, null))));
  }

  /**
   * The product of a float64 array and a Python number is an array of a known rank, so a
   * constructor's helper converts it, and it reaches the consumer as float32 (wala/ML#1053).
   */
  @Test
  public void testArrayProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_array_product.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * The sum of an array and a tensor is a tensor, so the float64 sum passes the helper's array test
   * unconverted, and the conversion never runs (wala/ML#1053). The analysis allocates an array at
   * the operator for the array operand, which is read as the tensor it is, since the other operand
   * is a dense tensor.
   */
  @Test
  public void testTensorSum() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor_sum.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * The product of a row of the sum of an array and a tensor is a tensor, so the float64 product
   * passes the helper's array test unconverted, and the conversion never runs (wala/ML#1053).
   */
  @Test
  public void testTensorSumProduct() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor_sum_product.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * A row of the sum of an array and a tensor is a tensor, so the float64 row passes the helper's
   * array test unconverted, and the conversion never runs (wala/ML#1053).
   */
  @Test
  public void testTensorSumRow() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor_sum_row.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * A slice of a row of the sum of an array and a tensor is a tensor, so the float64 slice passes
   * the helper's array test unconverted, and the conversion never runs (wala/ML#1053).
   */
  @Test
  public void testTensorSumSlice() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_tensor_sum_slice.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * The sum of an array and a tensor an op without a summary makes may be a tensor the analysis
   * does not see, since the op's result holds no object, so the helper's array test is not decided
   * for it and the conversion's float32 stays beside the float64 sum (wala/ML#1053). The op's
   * result has no shape the analysis knows, so neither has the sum.
   */
  @Test
  public void testUnseenTensorSum() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_unseen_tensor_sum.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, new TensorType(FLOAT_64, null))));
  }

  /**
   * An array a loop scales, from a float64 array, is made of arrays alone, its own earlier value
   * among them, so a constructor's helper converts it and it reaches the consumer as float32
   * (wala/ML#1053).
   */
  @Test
  public void testArrayLoop() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_array_loop.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * A {@code tf_sparse} identity matrix holds float32 values, so beside it a float64 array a
   * constructor's helper converts reaches the consumer as float32 (wala/ML#1053). The matrix
   * reaches the consumer too, as itself: it has no {@code astype}, so the helper's conversion is no
   * member of its (wala/ML#1418).
   */
  @Test
  public void testSparseEye() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_sparse_eye.py",
        "consume",
        1,
        1,
        Map.of(
            2, Set.of(TensorType.of(FLOAT_32, 5, 5).asSparse(), TensorType.of(FLOAT_32, 5, 20))));
  }

  /**
   * A property that calls the value it holds when that is a function makes, for a tensor, nothing,
   * since a tensor is not callable, so a float64 array a constructor's helper converts beside the
   * property's value reaches the consumer as float32 (wala/ML#1053).
   */
  @Test
  public void testCalledTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_called_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * An object of a class the program defines, which carries a float64 dtype but is no array, is not
   * one a call of a tensor makes, so it may pass the helper's test unconverted (wala/ML#1053). The
   * helper is analyzed for each construction (wala/ML#1052), so the array is converted, and for the
   * object, whose test is left undecided, the {@code astype} call it never reaches reads as a
   * float32 tensor of unknown shape.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1542; once the test is decided false for an instance
   * of a program class, the consumer reads the converted array alone.
   */
  @Test
  public void testObject() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_object.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3), TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Arithmetic on NumPy scalars makes a scalar, of rank 0, which may be no array, so the helper's
   * array test is left undecided for it (wala/ML#1053). The helper is analyzed for each
   * construction (wala/ML#1052), so the float64 array beside it is converted. The float32 scalar is
   * the conversion the scalar never takes.
   */
  @Test
  public void testScalarArithmetic() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_scalar_arithmetic.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32), TensorType.of(FLOAT_64))));
  }

  /**
   * A dtype test whose false edge rejoins its true edge, as an {@code if} without an {@code else}
   * does, may hold past the join, so a float64 array keeps its dtype on the path that converts
   * nothing (wala/ML#1527).
   */
  @Test
  public void testRejoined() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_rejoined.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_INT32, TensorType.of(FLOAT_64, 4, 3))));
  }

  /**
   * An array an op whose summary returns its argument makes a tensor of may be a tensor, so the
   * array test does not rule its float64 out (wala/ML#1526).
   */
  @Test
  public void testPassThrough() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dtype_guard_pass_through.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2), TensorType.of(FLOAT_32, 2))));
  }
}
