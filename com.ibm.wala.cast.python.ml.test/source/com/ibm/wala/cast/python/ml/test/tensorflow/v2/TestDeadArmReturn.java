package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A return a constant flag rules out, on {@code tf2_test_dead_arm_return.py} (<a
 * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). The helper returns {@code
 * (outputs, loss_func)} when its flag is true and {@code outputs} otherwise, and its only call
 * passes {@code True}, so the call's result is the first return's tuple alone.
 */
public class TestDeadArmReturn extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dead_arm_return.py";

  /** The unpacked loss function is no tensor. */
  @Test
  public void testLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_loss", 0, 0);
  }

  /** The unpacked index is the {@code (3,)} {@code int32} tensor the call passes. */
  @Test
  public void testIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_index", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * Through a Keras model's {@code call}, which takes its flag by keyword through the layer call,
   * the unpacked loss function is no tensor.
   */
  @Test
  public void testLayerLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_layer_loss", 0, 0);
  }

  /**
   * Through a Keras model's {@code call}, the unpacked index is the reshaped {@code (3,)} index.
   */
  @Test
  public void testLayerIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_layer_index", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }
}
