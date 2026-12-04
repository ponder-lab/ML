package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that {@code strategy.reduce(reduce_op, value, axis)} is {@code value} without {@code axis},
 * of {@code value}'s dtype (<a href="https://github.com/wala/ML/issues/111">wala/ML#111</a>), on
 * {@code tf2_test_strategy_reduce.py}. Before its summary, a call had no target and its result no
 * type.
 */
public class TestStrategyReduce extends AbstractTensorTest {

  private static final String FILE = "tf2_test_strategy_reduce.py";

  /**
   * A mean over axis 0 drops it.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testAxis0() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_axis0", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A sum over axis 1 drops it.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testAxis1() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_axis1", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4))));
  }

  /**
   * A {@code None} axis reduces across replicas only, so the value keeps its shape.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNoneAxis() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_none", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * A mean of per-example losses over axis 0 is a scalar, as a distributed step's mean loss.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testMeanLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mean_loss", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * The arguments passed by keyword.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keyword", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A {@code OneDeviceStrategy}'s {@code reduce}, of a tensor passed directly.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testOneDevice() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_one_device", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }
}
