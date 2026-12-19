package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A chain of type tests on one value, {@code isinstance(x, list)}, {@code isinstance(x,
 * np.ndarray)} and {@code tf.is_tensor(x)}, whose path past the chain returns the value (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). Each arm returns a {@code (1)},
 * {@code (2)} or {@code (3)} float32 tensor, so the consumer reads which arms the tests let run,
 * and the value's own type when the path past the chain runs. That path is dead when each object
 * the value may be is caught by some arm, and a test reads only the objects the earlier tests let
 * reach it.
 */
public class TestTypeTestChains extends AbstractTensorTest {

  /** An array takes the array arm alone. */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_type_test_chain_array.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** A tensor takes the tensor arm alone. */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_tensor.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * A value that is an array or a tensor takes the array or the tensor arm: the array test rules
   * out the array before the tensor test, which holds for the rest, so no path past the chain runs.
   */
  @Test
  public void testArrayOrTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_array_or_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /** A value that is a list or an array takes the list or the array arm, and no path past them. */
  @Test
  public void testListOrArray() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_list_or_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_FLOAT32, TENSOR_2_FLOAT32)));
  }

  /**
   * An array plus a number, which the program's arithmetic makes, is no tensor, so with the tensor
   * test first it takes the array arm alone.
   */
  @Test
  public void testTensorTestFirst() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_tensor_test_first.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An array plus a number, which the program's arithmetic makes, is an array. */
  @Test
  public void testArrayPlusNumber() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_array_plus_number.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** A row of a matrix is an array. */
  @Test
  public void testMatrixRow() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_matrix_row.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** A slice of a vector is an array. */
  @Test
  public void testVectorSlice() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_vector_slice.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * An element of a vector is a NumPy scalar, which is no array and takes the path past the chain.
   * The analysis gives a NumPy scalar the type of an array of rank 0, which a 0-d array has too, so
   * the array test is not decided and its arm stays.
   */
  @Test
  public void testVectorElement() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_vector_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64, TENSOR_2_FLOAT32)));
  }

  /**
   * An array plus a tensor is a tensor, since NumPy defers to a tensor's operator, though the
   * analysis allocates an array at the arithmetic for the array operand.
   */
  @Test
  public void testArrayPlusTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_array_plus_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** A tensor plus a number is a tensor. */
  @Test
  public void testTensorPlusNumber() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_tensor_plus_number.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * An array plus a value that is an array or a tensor is an array or a tensor, so neither the
   * array test nor the tensor test is decided, and the path past the chain stays. The list test
   * fails, since arithmetic over arrays and tensors makes no list.
   */
  @Test
  public void testArrayPlusArrayOrTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_array_plus_array_or_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2), TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * A tensor plus an object whose class defines the reflected operator is what that operator
   * returns, here a list, so no test is decided.
   */
  @Test
  public void testTensorPlusObject() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_tensor_plus_object.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TENSOR_UNKNOWN_SHAPE_FLOAT32,
                TENSOR_1_FLOAT32,
                TENSOR_2_FLOAT32,
                TENSOR_3_FLOAT32)));
  }

  /**
   * A row of a tensor is a tensor.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1528; the row holds no object, so no test is
   * decided. Once it is a tensor's allocation, the consumer reads the tensor arm's {@code (3)}
   * alone.
   */
  @Test
  public void testTensorRow() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_tensor_row.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT32, TENSOR_1_FLOAT32, TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * A tensor the program's arithmetic makes takes a negated array test's arm alone, so the path
   * past the test doesn't run.
   */
  @Test
  public void testNegated() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_negated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** An array the program's arithmetic makes skips a negated array test's arm. */
  @Test
  public void testNegatedArray() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_negated_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_2_INT64)));
  }

  /** A tensor the program's arithmetic makes skips a negated tensor test's arm. */
  @Test
  public void testNegatedTensorTest() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_negated_tensor_test.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_FLOAT32)));
  }

  /**
   * A negated array test earlier in a chain rules the tensor out of the later tensor test, which an
   * array alone reaches.
   */
  @Test
  public void testNegatedEarlier() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_chain_negated_earlier.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }
}
