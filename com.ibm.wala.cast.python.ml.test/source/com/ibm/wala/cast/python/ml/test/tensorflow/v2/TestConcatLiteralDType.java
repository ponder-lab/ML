package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code tf.concat} whose {@code values} list holds a Python literal (wala/ML#1362), on {@code
 * tf2_test_concat_literal_dtype.py}. TensorFlow converts every element that is not a tensor to the
 * dtype of the list's first tensor, so a literal takes the tensors' dtype wherever it sits. The
 * analysis read the dtype from the first element alone, so a leading literal gave the result the
 * literal's default dtype.
 */
public class TestConcatLiteralDType extends AbstractTensorTest {

  private static final String FILE = "tf2_test_concat_literal_dtype.py";

  /** A leading integer literal before an {@code int64} tensor. */
  @Test
  public void testLiteralFirstInt() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_literal_first_int", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /** A leading float literal before a {@code float64} tensor. */
  @Test
  public void testLiteralFirstFloat() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_literal_first_float", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT64)));
  }

  /** Control: a tensor first, then a literal. */
  @Test
  public void testTensorFirst() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_tensor_first", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /** Literals on both sides of an {@code int64} tensor. */
  @Test
  public void testLiteralAround() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_literal_around", 1, 1, Map.of(2, Set.of(TENSOR_5_INT64)));
  }

  /** Control: with no tensor in the list, the first literal's default dtype stays. */
  @Test
  public void testLiteralsOnly() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_literals_only", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * A first element that is a literal in one execution and an {@code int64} tensor in the other,
   * before an {@code int64} tensor: the result is {@code int64} in both.
   */
  @Test
  public void testMixed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mixed", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /** A NumPy {@code int32} array before an {@code int64} tensor is converted (wala/ML#1363). */
  @Test
  public void testNdarray() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_ndarray", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /**
   * A first element that may be a literal or an {@code int64} tensor, before an {@code int32}
   * tensor: when it is the literal, the result takes the second element's dtype, so the walk goes
   * on past the first element.
   */
  @Test
  public void testMixedBeforeOtherDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_mixed_before_other",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT64, TENSOR_4_INT32)));
  }

  /** The literals around a dataset's {@code int64} element, inside a {@code map}, batched. */
  @Test
  public void testMapped() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_mapped",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, List.of(new NumericDim(2), new NumericDim(5))))));
  }
}
