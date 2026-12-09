package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code dim is None} guard over the elements of a static shape's {@code as_list()} (<a
 * href="https://github.com/wala/ML/issues/1399">wala/ML#1399</a>), on {@code
 * tf2_test_dim_is_none.py}. A {@code get_shape_list} utility collects the indexes of the axes whose
 * size is {@code None} and stores {@code tf.shape(tensor)[index]} into the list at each, an index
 * the analysis cannot read, so the store may replace any element (<a
 * href="https://github.com/wala/ML/issues/1394">wala/ML#1394</a>). Where every axis is known, the
 * guard is never taken, no index is collected, and the store does not run.
 */
public class TestDimIsNone extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dim_is_none.py";

  private static final String FORMS_FILE = "tf2_test_dim_is_none_forms.py";

  /** A size of a shape whose every axis is known is a Python integer. */
  @Test
  public void testStatic() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_static", 0, 0);
  }

  /**
   * Control: a size of a shape whose every axis is known, but into whose list the program stores
   * {@code None} before the test, may be a scalar {@code int32} tensor.
   */
  @Test
  public void testCleared() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cleared", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Control: a list of a shape whose every axis is known, extended by {@code [None]} before the
   * test, has an element the test finds {@code None}, so the element stored there may be a scalar
   * {@code int32} tensor.
   */
  @Test
  public void testExtended() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_extended", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Control: a list of a shape whose every axis is known, given an {@code append(None)} before the
   * test, has an element the test finds {@code None}, so the element stored there may be a scalar
   * {@code int32} tensor.
   */
  @Test
  public void testAppended() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_appended", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A size of a shape whose every axis is known, whose list is measured by {@code len} and given an
   * {@code append} of a value that is not {@code None} before the test, is a Python integer.
   */
  @Test
  public void testCounted() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_counted", 0, 0);
  }

  /** A size of a shape with an axis of unknown size may be a scalar {@code int32} tensor. */
  @Test
  public void testDynamic() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dynamic", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A size of a shape whose every axis is known, under a negated test, {@code dim is not None},
   * that skips the index, is a Python integer.
   */
  @Test
  public void testNegated() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_negated", 0, 0);
  }

  /**
   * A size of a shape whose every axis is known, under {@code None is dim}, is a Python integer.
   */
  @Test
  public void testReversed() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_reversed", 0, 0);
  }

  /**
   * A size of a shape whose every axis is known, whose test enumerates the tensor's {@code shape}
   * attribute rather than its list, is a Python integer.
   */
  @Test
  public void testAttribute() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_attribute", 0, 0);
  }

  /**
   * Control: a list of a shape whose every axis is known, stored into another object before the
   * test, may take {@code None} through that object, so the element stored there may be a scalar
   * {@code int32} tensor.
   */
  @Test
  public void testHeld() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_held", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Control: a list of a shape whose every axis is known, given to another function before the
   * test, may take {@code None} there, so the element stored there may be a scalar {@code int32}
   * tensor.
   */
  @Test
  public void testLogged() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_logged", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A size of a shape whose every axis is known, into whose list the program stores a constant
   * before the test, is a Python integer: the constant is not {@code None}.
   */
  @Test
  public void testConstant() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_constant", 0, 0);
  }

  /**
   * Control: a list of a shape whose every axis is known, into which the program stores a value the
   * analysis cannot read before the test, may take {@code None} there, so the element stored there
   * may be a scalar {@code int32} tensor.
   */
  @Test
  public void testUnread() throws ClassHierarchyException, CancelException, IOException {
    test(FORMS_FILE, "consume_unread", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A size of a Keras input's batch axis, which is {@code None}, is a scalar {@code int32} tensor:
   * the test of an axis that is not a known integer is not folded.
   */
  @Test
  public void testKerasInput() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dim_is_none_keras_input.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A list literal another name may alias and append to through it is not read as empty by a {@code
   * not} test, so both arms return.
   */
  @Test
  public void testAliased() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dim_is_none_aliased.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_2_INT32)));
  }

  /**
   * A list used inside the arm its own {@code not} test guards: deciding that arm asks the same
   * test again, which declines, so the analysis completes with both arms.
   */
  @Test
  public void testGuardedUse() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dim_is_none_guarded_use.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_2_INT32)));
  }

  /**
   * A list passed to a function with no call target may be added to, so a {@code not} test of it is
   * not read as empty and both arms return.
   */
  @Test
  public void testUnresolvedCallee() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dim_is_none_unresolved_callee.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_2_INT32)));
  }

  /**
   * A value appended to the static shape list that may be {@code None} keeps the {@code dim is
   * None} test undecided, so the element stored for it may be a scalar {@code int32} tensor.
   */
  @Test
  public void testMaybeNone() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dim_is_none_maybe_none.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A truth test of the static shape list stores nothing into it, so a size of a shape whose every
   * axis is known stays a Python integer.
   */
  @Test
  public void testTruthTest() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_dim_is_none_truth_test.py", "consume", 0, 0);
  }
}
