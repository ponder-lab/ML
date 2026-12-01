package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The tokenizing, hashing and densifying ops of a text pipeline (wala/ML#1001), on {@code
 * tf2_test_strings_split.py}. {@code tf.strings.split}, the {@code tf.strings} hashing ops and a
 * ragged tensor's {@code to_tensor()} had no model, so each one's result was no tensor, and a
 * dataset tokenized through them had elements of unknown dtype and shape. Their dtypes and ranks
 * are static, though the extents a string's tokens give are not.
 */
public class TestStringsSplit extends AbstractTensorTest {

  private static final String FILE = "tf2_test_strings_split.py";

  private static final Dimension<?> TWO = new NumericDim(2);

  private static TensorType of(String dtype, Dimension<?>... dims) {
    return new TensorType(dtype, List.of(dims));
  }

  /** A scalar's tokens: a dense vector whose length the string gives. */
  @Test
  public void testScalarSplit() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_scalar_split", 1, 1, Map.of(2, Set.of(of(STRING, DynamicDim.INSTANCE))));
  }

  /** A vector's tokens: one ragged row per string. */
  @Test
  public void testVectorSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE, "consume_vector_split", 1, 1, Map.of(2, Set.of(of(STRING, TWO, RaggedDim.INSTANCE))));
  }

  /** A matrix's tokens: the input's axes followed by a ragged one. */
  @Test
  public void testMatrixSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_matrix_split",
        1,
        1,
        Map.of(2, Set.of(of(STRING, TWO, TWO, RaggedDim.INSTANCE))));
  }

  /** Hashed tokens keep their ragged shape and are {@code int64}. */
  @Test
  public void testHashed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_hashed", 1, 1, Map.of(2, Set.of(of(INT_64, TWO, RaggedDim.INSTANCE))));
  }

  /** Densified hashed tokens: the ragged axis becomes dynamic. */
  @Test
  public void testHashedDense() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_hashed_dense",
        1,
        1,
        Map.of(2, Set.of(of(INT_64, TWO, DynamicDim.INSTANCE))));
  }

  /** {@code to_hash_bucket_strong} is typed as {@code to_hash_bucket_fast} is. */
  @Test
  public void testHashedStrong() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_hashed_strong",
        1,
        1,
        Map.of(2, Set.of(of(INT_64, TWO, RaggedDim.INSTANCE))));
  }

  /** A densified {@code tf.ragged.constant}. */
  @Test
  public void testConstantDense() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_constant_dense",
        1,
        1,
        Map.of(2, Set.of(of(STRING, TWO, DynamicDim.INSTANCE))));
  }

  /** A densified {@code tf.RaggedTensor.from_row_lengths}. */
  @Test
  public void testRowLengthsDense() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_row_lengths_dense",
        1,
        1,
        Map.of(2, Set.of(of(STRING, TWO, DynamicDim.INSTANCE))));
  }

  /** A {@code shape} argument, which is not read, leaves the shape unknown and keeps the dtype. */
  @Test
  public void testShapedDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_shaped_dense", 1, 1, Map.of(2, Set.of(new TensorType(STRING, null))));
  }

  /**
   * A ragged sum, which no summary gives, so its {@code to_tensor} has no summary: the call is
   * recognized by its attribute read off a tensor.
   */
  @Test
  public void testSumDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sum_dense", 1, 1, Map.of(2, Set.of(of(INT_64, TWO, DynamicDim.INSTANCE))));
  }

  /** Control: a user class's own {@code to_tensor} is its own method, not a tensor's. */
  @Test
  public void testBox() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_box", 0, 0);
  }

  /** The tokenized ids of a batched text dataset. */
  @Test
  public void testMapped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mapped", 1, 1, Map.of(2, Set.of(of(INT_64, TWO, DynamicDim.INSTANCE))));
  }
}
