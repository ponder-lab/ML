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

  /** Given a list of tensors, the result is one of the list's tensors. */
  @Test
  public void testListed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_listed", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Over a rank-1 tensor, the result is a scalar of the tensor's dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1129; the call still returns nothing: the summary
   * reads no element off a tensor, whose rows are not modeled as its elements.
   */
  @Test(expected = AssertionError.class)
  public void testElement() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_element", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }
}
