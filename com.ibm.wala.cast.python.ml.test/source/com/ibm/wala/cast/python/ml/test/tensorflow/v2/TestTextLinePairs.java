package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A tuple an earlier {@code map} returns over a dataset of a file's lines, whose element is not
 * mirrored, spread into a later function's parameters (wala/ML#1371), on {@code
 * tf2_test_text_line_pairs.py}. The later function was called with the whole element as its first
 * parameter, which read as the tuple stacked, with a leading dimension of its length.
 */
public class TestTextLinePairs extends AbstractTensorTest {

  private static final String FILE = "tf2_test_text_line_pairs.py";

  private static TensorType of(String dtype, Dimension<?>... dims) {
    return new TensorType(dtype, List.of(dims));
  }

  /** The pair's first member, a line. */
  @Test
  public void testLine() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_line", 1, 1, Map.of(2, Set.of(of(STRING))));
  }

  /** The pair's second member, the line's hash bucket. */
  @Test
  public void testBucket() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_bucket", 1, 1, Map.of(2, Set.of(of(INT_64))));
  }

  /** The pair after a {@code filter}, which carries the element structure. */
  @Test
  public void testFiltered() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_filtered", 1, 1, Map.of(2, Set.of(of(STRING))));
  }

  /** A triple a later function builds from the pair, spread again. */
  @Test
  public void testStacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stacked", 1, 1, Map.of(2, Set.of(of(STRING, new NumericDim(2)))));
  }

  /** The pair spread into {@code flat_map}'s function. */
  @Test
  public void testFlat() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_flat", 1, 1, Map.of(2, Set.of(of(STRING))));
  }

  /**
   * A tokenizing pipeline's batches over the lines, as a {@code tf.function} step takes them: the
   * shape a lookup of the pair's first member gives keeps its rank.
   */
  @Test
  public void testStep() throws ClassHierarchyException, CancelException, IOException {
    TensorType batch = of(INT_64, new NumericDim(64), DynamicDim.INSTANCE);
    test(FILE, "step", 2, 2, Map.of(2, Set.of(batch), 3, Set.of(batch)));
  }

  /**
   * A function of more parameters than {@code map}'s calls pass, over a dataset whose element is
   * mirrored, stays reachable: no call of the summary fits it, so none is dropped.
   */
  @Test
  public void testFive() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_five", 1, 1, Map.of(2, Set.of(of(FLOAT_32, new NumericDim(2)))));
  }

  /** The same over a dataset whose element is not mirrored. */
  @Test
  public void testFiveLines() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_five_lines", 1, 1, Map.of(2, Set.of(of(FLOAT_32, new NumericDim(2)))));
  }
}
