package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests Python's builtin {@code max} over tensors (<a
 * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>): given several positional
 * arguments, it returns one of them, and given one, it iterates it and returns one of its elements.
 * The builtin had no summary, so its call reached nothing and its result was no tensor. Each result
 * is passed to its own consumer, whose parameter is read in its own body, with no sink.
 */
public class TestMinMaxBuiltin extends AbstractTensorTest {

  private static final String FILE = "tf2_test_min_max_builtin.py";

  /** Given the tensors themselves as positional arguments, the result is one of them. */
  @Test
  public void testCandidate() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_candidate", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Given a list of tensors, the result is one of the list's tensors.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1129; the call with one positional argument still
   * returns nothing.
   */
  @Test(expected = AssertionError.class)
  public void testListed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_listed", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Over a rank-1 tensor, the result is a scalar of the tensor's dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1129; the call with one positional argument still
   * returns nothing. Reading the argument's elements in the summary is not enough: an element read
   * off a tensor reads as the tensor itself, so the result would have the tensor's shape.
   */
  @Test(expected = AssertionError.class)
  public void testElement() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_element", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }
}
