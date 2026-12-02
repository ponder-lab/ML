package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.CompoundDim;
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
 * Tests that inside a subclassed model's {@code call}, an operation on the batch {@code fit} cuts
 * from an array has that batch's first dimension rather than the whole array's (<a
 * href="https://github.com/wala/ML/issues/1367">wala/ML#1367</a>).
 */
public class TestFitLayerBatches extends AbstractTensorTest {

  private static final String FILE = "tf2_test_fit_layer_batches.py";

  /** A batch of 100 rows of 784 {@code float32} features. */
  private static final TensorType TENSOR_100_784_FLOAT32 = TensorType.of(FLOAT_32, 100, 784);

  /** A batch of 100 rows of 32 {@code float32} features. */
  private static final TensorType TENSOR_100_32_FLOAT32 = TensorType.of(FLOAT_32, 100, 32);

  /** Control: the model's own input, already the batch (wala/ML#1360). */
  @Test
  public void testInputs() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_inputs", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** A row of the batch. */
  @Test
  public void testRow() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_row", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 784))));
  }

  /** A matrix product of the batch. */
  @Test
  public void testMatmul() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_matmul", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 8))));
  }

  /** An elementwise product of the batch. */
  @Test
  public void testMul() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mul", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** A reshape of the batch whose first axis is inferred. */
  @Test
  public void testReshape() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_reshape", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 28, 28))));
  }

  /**
   * A {@code Flatten} layer on the batch, whose flattened axis the layer's generator reads as the
   * compound of the axes it folds.
   */
  @Test
  public void testFlatten() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_flatten",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    List.of(new NumericDim(100), new CompoundDim(List.of(new NumericDim(784))))))));
  }

  /** A {@code Dense} layer on the batch. */
  @Test
  public void testDense() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dense", 1, 1, Map.of(2, Set.of(TENSOR_100_32_FLOAT32)));
  }

  /** A user layer called on a {@code Dense} layer's output. */
  @Test
  public void testInner() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_inner", 1, 1, Map.of(2, Set.of(TENSOR_100_32_FLOAT32)));
  }

  /**
   * A {@code Conv2D} layer on a batch of images, whose spatial axes the layer's generator does not
   * compute.
   */
  @Test
  public void testConv() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_conv",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    List.of(
                        new NumericDim(100),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(4))))));
  }

  /** The first of two inputs given as a tuple. */
  @Test
  public void testFirst() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_first", 1, 1, Map.of(2, Set.of(TENSOR_100_784_FLOAT32)));
  }

  /** The second of two inputs given as a tuple. */
  @Test
  public void testSecond() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_second", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 100, 16))));
  }

  /** Control: a model called directly. */
  @Test
  public void testDirect() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_direct", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 10, 32))));
  }

  /** Control: {@code fit} on a batched dataset. */
  @Test
  public void testBatchedDataset() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_batched_dataset", 1, 1, Map.of(2, Set.of(TENSOR_100_32_FLOAT32)));
  }
}
