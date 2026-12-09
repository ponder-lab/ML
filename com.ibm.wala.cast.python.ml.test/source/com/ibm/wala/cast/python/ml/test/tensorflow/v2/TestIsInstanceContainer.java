package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * An {@code isinstance} test against a built-in container class, {@code list}, {@code tuple} or
 * {@code dict}, decided by what the object is: a tensor or an array an op on the allowlist makes is
 * none, a container the program makes is one of its own class, and any other object is read as
 * either (<a href="https://github.com/wala/ML/issues/1432">wala/ML#1432</a>).
 */
public class TestIsInstanceContainer extends AbstractTensorTest {

  /** A cast is a tensor, never a list, so the arm that casts a list is ruled out. */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_container_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** An array {@code np.zeros} makes is never a list, so the arm that casts a list is ruled out. */
  @Test
  public void testNumpy() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_container_numpy.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** A list the program makes is a list, so only the arm that stacks it is taken. */
  @Test
  public void testList() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_container_list.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * An instance of the program's subclass of {@code list} is a list, but its class is no built-in
   * container, so the test is read as either and both arms reach the consumer.
   */
  @Test
  public void testSubclass() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_container_subclass.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_5_FLOAT32)));
  }

  /**
   * {@code tf.py_function} returns a list for a list of output types, although its summary
   * allocates a tensor, so the test is read as either and the arm for a list is kept. The summary
   * does not call the function, so the element's shape is unknown.
   */
  @Test
  public void testPyFunction() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_container_py_function.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }
}
