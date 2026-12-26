package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a slice {@code x[:k]} along an axis whose length is not known has an extent that is
 * not known either, since it is the smaller of {@code k} and the axis's length, rather than {@code
 * k} (<a href="https://github.com/wala/ML/issues/1366">wala/ML#1366</a>).
 */
public class TestSliceUnknownAxis extends AbstractTensorTest {

  private static final String FILE = "tf2_test_slice_unknown_axis.py";

  /** An axis of a fixed length the analysis cannot compute, sliced. */
  private static final TensorType TENSOR_UNRESOLVED_39_FLOAT32 =
      new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE, new NumericDim(39)));

  /** Control: an axis of known length shorter than the bound keeps its length. */
  @Test
  public void testKnown() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_known", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 39))));
  }

  /** An axis whose length is a run-time integer the analysis cannot compute. */
  @Test
  public void testUnknown() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unknown", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_39_FLOAT32)));
  }

  /** An axis a reshape infers from {@code -1}. */
  @Test
  public void testReshaped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_reshaped", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_39_FLOAT32)));
  }

  /** Control: the single-axis form, already read this way (wala/ML#841). */
  @Test
  public void testSingleAxis() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_single_axis", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_39_FLOAT32)));
  }

  /** An axis whose static length is {@code None} stays dynamic. */
  @Test
  public void testDynamic() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_dynamic",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, List.of(DynamicDim.INSTANCE, new NumericDim(39))))));
  }

  /**
   * A capped element of a mapped dataset, padded and batched: {@code padded_batch} pads each batch
   * to its longest element rather than to the cap. The element's axis is the module global {@code
   * n}, a fixed size the analysis can't compute, so the padded axis is unresolved (wala/ML#1565);
   * TensorFlow's static shape there is {@code 5}, not {@code None}.
   */
  @Test
  public void testMapped() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_mapped",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    List.of(new NumericDim(2), UnresolvedDim.INSTANCE, new NumericDim(39))))));
  }
}
