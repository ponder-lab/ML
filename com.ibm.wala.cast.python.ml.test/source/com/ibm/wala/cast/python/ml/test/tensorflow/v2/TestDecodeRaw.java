package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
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
 * The values {@code tf.io.decode_raw} decodes (wala/ML#1365), on {@code tf2_test_decode_raw.py}.
 * The op had no summary, so its result was no tensor, and a reshape of it kept its shape but lost
 * the {@code out_type} dtype. The values have {@code out_type}, and the input's axes followed by
 * one of the decoded values.
 */
public class TestDecodeRaw extends AbstractTensorTest {

  private static final String FILE = "tf2_test_decode_raw.py";

  private static final Dimension<?> TWO = new NumericDim(2);

  private static TensorType of(String dtype, Dimension<?>... dims) {
    return new TensorType(dtype, List.of(dims));
  }

  /** A scalar string decodes to a vector whose length the string gives. */
  @Test
  public void testScalar() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_scalar", 1, 1, Map.of(2, Set.of(of(FLOAT_32, DynamicDim.INSTANCE))));
  }

  /** A vector of strings decodes to a row each. */
  @Test
  public void testVector() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_vector", 1, 1, Map.of(2, Set.of(of(INT_32, TWO, DynamicDim.INSTANCE))));
  }

  /** A {@code fixed_length} fixes the decoded axis at a size the analysis does not compute. */
  @Test
  public void testFixed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_fixed", 1, 1, Map.of(2, Set.of(of(INT_32, TWO, UnresolvedDim.INSTANCE))));
  }

  /** An explicit {@code fixed_length=None} is no fixed length. */
  @Test
  public void testNoneLength() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE, "consume_none_length", 1, 1, Map.of(2, Set.of(of(INT_32, TWO, DynamicDim.INSTANCE))));
  }

  /** Both arguments passed by keyword. */
  @Test
  public void testKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keyword", 1, 1, Map.of(2, Set.of(of(UINT_8, DynamicDim.INSTANCE))));
  }

  /**
   * A reshape of the decoded values keeps their dtype, and its placeholder axis is dynamic, as the
   * decoded axis it divides is (wala/ML#1563).
   */
  @Test
  public void testReshaped() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_reshaped",
        1,
        1,
        Map.of(2, Set.of(of(FLOAT_32, DynamicDim.INSTANCE, new NumericDim(3)))));
  }

  /** Decoded and reshaped records in a {@code Dataset.map}, batched. */
  @Test
  public void testBatched() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_batched",
        1,
        1,
        Map.of(2, Set.of(of(FLOAT_32, TWO, DynamicDim.INSTANCE, new NumericDim(3)))));
  }
}
