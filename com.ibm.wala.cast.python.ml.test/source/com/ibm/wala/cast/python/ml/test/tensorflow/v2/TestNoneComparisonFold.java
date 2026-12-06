package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A comparison with {@code None} (<a
 * href="https://github.com/wala/ML/issues/1416">wala/ML#1416</a>), on {@code
 * tf2_test_none_comparison_fold.py}. The branch fold read {@code None}'s constant value, {@code
 * null}, as a value that does not fold, so no comparison with {@code None} was decided. Each
 * function's guard tests a parameter whose only value is its {@code None} default, except the
 * control's, which is passed a dtype. The pointer analysis decides {@code is None} and truth tests
 * itself (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>), so this fold is what
 * decides a comparison of {@code None} with another constant, as in {@code testEqualsZero} and
 * {@code testEqualsString}.
 */
public class TestNoneComparisonFold extends AbstractTensorTest {

  private static final String FILE = "tf2_test_none_comparison_fold.py";

  /** {@code dtype is not None} over the {@code None} default cuts the {@code astype} arm. */
  @Test
  public void testDefaultNone() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_default", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  /** Control: a passed dtype takes the {@code astype} arm. */
  @Test
  public void testPassedDtype() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_passed", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32, TENSOR_2_INT64)));
  }

  /** {@code if flag:} over the {@code None} default reads {@code None} as false. */
  @Test
  public void testTruth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_truth", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** {@code dtype is None} over the {@code None} default takes its arm alone. */
  @Test
  public void testIsNone() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_is_none", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /** {@code v == 0} over the {@code None} default is false: {@code None} equals no number. */
  @Test
  public void testEqualsZero() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_equals_zero", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * {@code mode == "train"} over the {@code None} default is false: {@code None} equals no string.
   */
  @Test
  public void testEqualsString() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_equals_string", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }
}
