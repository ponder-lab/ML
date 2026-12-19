package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A type test of what an op whose summary returns its argument returns (<a
 * href="https://github.com/wala/ML/issues/1526">wala/ML#1526</a>), such as {@code tf.math.lgamma}.
 * The op makes a tensor of its argument at run time, but the summary returns the argument's own
 * object, so the test reads such an object as a dense tensor too. The helper's arms return a {@code
 * (2)} or a {@code (3)} float32 tensor for an array or a tensor, and its path past them returns the
 * value.
 */
public class TestPassThroughTypeTests extends AbstractTensorTest {

  /**
   * The op's result for an array takes the tensor arm.
   *
   * <p>TODO: https://github.com/wala/ML/issues/513; the array object stands for the tensor too, so
   * neither test is decided. Once the op allocates its result, the consumer reads the tensor arm's
   * {@code (3)} alone.
   */
  @Test
  public void testArray() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_pass_through_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2), TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * The op's result for a number takes the tensor arm. A number is no array, and the path past the
   * tests returns no tensor for it.
   */
  @Test
  public void testNumber() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_pass_through_number.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** An array no such summary returns takes the array arm alone. */
  @Test
  public void testArrayNotReturned() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_type_test_pass_through_array_not_returned.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }
}
