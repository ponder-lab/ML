package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code tf.concat} whose elements' sizes on a shared axis exist only in the dataflow, from the
 * project's {@code ariadne-types.json} sidecar, on {@code sidecar_concat_proj} (<a
 * href="https://github.com/wala/ML/issues/1382">wala/ML#1382</a>). Each element is a reshape to a
 * size loaded from a configuration, which the analysis cannot read, so the concatenation's own
 * reading leaves axis 1 {@link UnresolvedDim}. The elements agree with the result on that axis, so
 * the sizes their states allow there fill it.
 */
public class TestSidecarConcatAxis extends AbstractTensorTest {

  private static final String[] FILES = {
    "sidecar_concat_proj/concat_axis.py",
    "sidecar_concat_proj/params.py",
    "sidecar_concat_proj/processor.py"
  };

  private static final String PROJECT = "sidecar_concat_proj";

  /**
   * A {@code float32} tensor of shape {@code (2, axis1, last)}.
   *
   * @param axis1 The size of axis 1, or {@code null} for {@link UnresolvedDim}.
   * @param last The size of the last axis.
   * @return The type.
   */
  private static TensorType float32(Integer axis1, int last) {
    return new TensorType(
        FLOAT_32,
        asList(
            new NumericDim(2),
            axis1 == null ? UnresolvedDim.INSTANCE : new NumericDim(axis1),
            new NumericDim(last)));
  }

  /**
   * One element annotated {@code (2, 36, 2)} beside one the analysis reads as {@code (2,
   * Unresolved, 3)}: the result is {@code (2, 36, 5)}, since the unannotated element allows any
   * size on axis 1 and the annotated one only 36.
   */
  @Test
  public void testAnnotated()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_annotated",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(36, 5))));
  }

  /**
   * {@link #testAnnotated()} with the elements in the other order: the same {@code (2, 36, 5)}, as
   * the elements' order changes neither what they allow nor their sum.
   */
  @Test
  public void testAnnotatedSwapped()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_annotated_swapped",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(36, 5))));
  }

  /**
   * An element that is one of two values, annotated with 36 and 48 on axis 1, beside one that
   * allows any size there: the result is {@code (2, 36, 5)} or {@code (2, 48, 5)}.
   */
  @Test
  public void testTwoSizes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_two_sizes",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(36, 5), float32(48, 5))));
  }

  /**
   * Two elements annotated with 36 and 48 on axis 1: no execution concatenates them, so the feed
   * offers nothing and the concatenation's own reading, {@code (2, Unresolved, Dynamic)}, stands.
   */
  @Test
  public void testDisagreeing()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_disagreeing",
        PROJECT,
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(2), UnresolvedDim.INSTANCE, DynamicDim.INSTANCE)))));
  }

  /**
   * Neither element annotated: both allow any size on axis 1, so the result keeps the
   * concatenation's own {@code (2, Unresolved, 6)}.
   */
  @Test
  public void testUnannotated()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_unannotated",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(null, 6))));
  }

  /**
   * Elements whose dtype comes from the configuration, one of them annotated {@code float32}: the
   * concatenation's own reading has an unknown dtype, and since {@code tf.concat}'s elements share
   * the result's dtype, the result is the annotated element's {@code float32}, on {@code (2, 36,
   * 5)}.
   */
  @Test
  public void testUnknownDType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_unknown_dtype",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(36, 5))));
  }

  /**
   * A start element of a dtype the analysis cannot read, scaled by a parameters module's constant,
   * beside a slice that may be {@code int64} or of that dtype, as a sequence model prepends a start
   * token: neither element narrows the result's dtype, so the result keeps every dtype the elements
   * have, {@code int64} and unknown, as a dtype fill would, rather than only unknown.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1243; {@code (2, 4)}, where TensorFlow gives it,
   * once the parameters module's constant has its value where it is read.
   */
  @Test
  public void testDTypeUnion()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_dtype_union",
        PROJECT,
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(INT_64, asList(new NumericDim(2), DynamicDim.INSTANCE)),
                new TensorType(UNKNOWN, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * The annotated element passed to the concatenation in the function that binds it: the list
   * element holds the annotation's {@code (2, 36, 2)} and also the reshape's own {@code (2,
   * Unresolved, 2)}, which allows any size on axis 1, so the result stays {@code (2, Unresolved,
   * 5)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1264; {@code (2, 36, 5)} once the annotated element
   * reaches the list without the reading the annotation refines.
   */
  @Test
  public void testDirect()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        FILES,
        "concat_axis.py",
        "consume_direct",
        PROJECT,
        1,
        1,
        Map.of(2, Set.of(float32(null, 5))));
  }
}
