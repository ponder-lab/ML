package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A ragged tensor's {@code values} attribute (wala/ML#1368), on {@code tf2_test_ragged_values.py}.
 * The attribute had no model, so its reading carried a spurious scalar member and no allocation, a
 * dataset whose {@code map} returned it had an element the analysis did not model, and a tuple
 * built from that element read with an unknown rank. A tokenizing pipeline's batches now reach the
 * step with their rank.
 */
public class TestRaggedValues extends AbstractTensorTest {

  private static final String FILE = "tf2_test_ragged_values.py";

  private static TensorType of(String dtype, Dimension<?>... dims) {
    return new TensorType(dtype, List.of(dims));
  }

  /** The values of a split's tokens: one axis of unknown length. */
  @Test
  public void testValues() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_values", 1, 1, Map.of(2, Set.of(of(STRING, DynamicDim.INSTANCE))));
  }

  /** The values of a doubly ragged tensor keep its inner ragged axis. */
  @Test
  public void testNested() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_nested",
        1,
        1,
        Map.of(2, Set.of(of(INT_32, DynamicDim.INSTANCE, RaggedDim.INSTANCE))));
  }

  /** The values a {@code map} returns. */
  @Test
  public void testMapped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mapped", 1, 1, Map.of(2, Set.of(of(STRING, DynamicDim.INSTANCE))));
  }

  /**
   * A component of a tuple a later {@code map} builds from them, hashed. The hash reads its input
   * through the values' allocation, whose receiver does not resolve in every context the split is
   * called in, so the shape is unknown.
   */
  @Test
  public void testUnpacked() throws ClassHierarchyException, CancelException, IOException {
    // TODO: wala/ML#1368: expect `(?)` of `int64`, the rank-1 ids, once a delegated read of the
    // values resolves its receiver in each context.
    test(FILE, "consume_unpacked", 1, 1, Map.of(2, Set.of(new TensorType(INT_64, null))));
  }

  /** A tokenizing pipeline's batches, as a {@code tf.function} step takes them. */
  @Test
  public void testStep() throws ClassHierarchyException, CancelException, IOException {
    TensorType full = of(INT_64, new NumericDim(64), DynamicDim.INSTANCE);
    TensorType rest = of(INT_64, new SymbolicDim("?"), DynamicDim.INSTANCE);
    TensorType maskFull = of(BOOL, new NumericDim(64), UnresolvedDim.INSTANCE);
    TensorType maskRest = of(BOOL, new SymbolicDim("?"), UnresolvedDim.INSTANCE);
    test(
        FILE,
        "step",
        3,
        3,
        Map.of(2, Set.of(full, rest), 3, Set.of(full, rest), 4, Set.of(maskFull, maskRest)));
  }
}
