package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests class methods and constructors that program code reaches with features and with an index,
 * each through one construct (wala/ML#1052). A class method is called through a trampoline, whose
 * own call site took one of the two sites of the method's call string, so the method had one node
 * for every caller of its caller; it now takes the trampoline's string.
 */
public class TestClassMethodContexts extends AbstractTensorTest {

  /** The features converted by a class method that a helper calls read their own type alone. */
  @Test
  public void testHelperFeatures() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_helper.py",
        "consume_features",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 4))));
  }

  /** The index converted by a class method that a helper calls reads its own type alone. */
  @Test
  public void testHelperIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_helper.py",
        "consume_index",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 5))));
  }

  /**
   * The features converted by a class method that a constructor calls read their own type alone.
   */
  @Test
  public void testConstructorFeatures()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_constructor.py",
        "consume_features",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 4))));
  }

  /** The index converted by a class method that a constructor calls reads its own type alone. */
  @Test
  public void testConstructorIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_constructor.py",
        "consume_index",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 5))));
  }

  /**
   * The features of a graph's copy, which a method of the graph constructs. The method runs once
   * per graph, but the constructor it calls already allocated the graph, so the receiver context
   * leaves the call to the call string, which the method has none of to extend: the constructor has
   * one node for both copies, and the features read the index's types beside their own, each shape
   * with each dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1052; once a constructor that a method calls is
   * separated by the method's receiver, the features read their own type alone.
   */
  @Test
  public void testCopyFeatures() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_copy.py",
        "consume_features",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 5, 4),
                TensorType.of(INT_32, 5),
                TensorType.of(FLOAT_32, 5),
                TensorType.of(INT_32, 5, 4))));
  }

  /**
   * The index of a graph's copy, which a method of the graph constructs, reads the features' types
   * beside its own, as {@link #testCopyFeatures} explains.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1052; once a constructor that a method calls is
   * separated by the method's receiver, the index reads its own type alone.
   */
  @Test
  public void testCopyIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_copy.py",
        "consume_index",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 5),
                TensorType.of(FLOAT_32, 5, 4),
                TensorType.of(FLOAT_32, 5),
                TensorType.of(INT_32, 5, 4))));
  }

  /**
   * The features converted by a recursive class method that a helper calls. The method's call to
   * itself keeps one site, as a function's does, so its recursive calls have one node for both of
   * the helper's calls, and the features read the index's types beside their own, each shape with
   * each dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1318; once a recursive helper's callers are
   * separated, the features read their own type alone.
   */
  @Test
  public void testRecursionFeatures() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_recursion.py",
        "consume_features",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 5, 4),
                TensorType.of(INT_32, 5),
                TensorType.of(FLOAT_32, 5),
                TensorType.of(INT_32, 5, 4))));
  }

  /**
   * The index converted by a recursive class method that a helper calls reads the features' types
   * beside its own, as {@link #testRecursionFeatures} explains.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1318; once a recursive helper's callers are
   * separated, the index reads its own type alone.
   */
  @Test
  public void testRecursionIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_class_method_recursion.py",
        "consume_index",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 5),
                TensorType.of(FLOAT_32, 5, 4),
                TensorType.of(FLOAT_32, 5),
                TensorType.of(INT_32, 5, 4))));
  }
}
