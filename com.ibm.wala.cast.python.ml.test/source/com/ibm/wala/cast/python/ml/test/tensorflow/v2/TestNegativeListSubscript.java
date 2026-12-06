package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A negative constant subscript of a list (<a
 * href="https://github.com/wala/ML/issues/1398">wala/ML#1398</a>), on {@code
 * tf2_test_negative_list_subscript.py}. A list's elements are fields named by their index from
 * {@code 0}, so {@code xs[-1]} read a field no list has and its value held no tensor. The pointer
 * analysis now reads {@code xs[-k]} as element {@code n - k} of a list literal of length {@code n}
 * while the list holds its literal's elements alone, as the literal's elements from {@code n - k}
 * on once it may have grown, and as every element once it may have changed otherwise. A list whose
 * length is not known is read as every element; {@code TestCatalogUnreadIndex} has one. Each list
 * is built of {@code (3, 7)}, {@code (2, 5)} and {@code (4, 4)} tensors, and each subscript is
 * {@code (2, 5)} at run time.
 */
public class TestNegativeListSubscript extends AbstractTensorTest {

  private static final String FILE = "tf2_test_negative_list_subscript.py";

  private static final TensorType TENSOR_3_7_FLOAT32 = TensorType.of(FLOAT_32, 3, 7);

  private static final TensorType TENSOR_2_5_FLOAT32 = TensorType.of(FLOAT_32, 2, 5);

  private static final TensorType TENSOR_4_4_FLOAT32 = TensorType.of(FLOAT_32, 4, 4);

  /** {@code xs[-1]} of a list literal that does not change is its last element alone. */
  @Test
  public void testLast() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_last", 1, 1, Map.of(2, Set.of(TENSOR_2_5_FLOAT32)));
  }

  /**
   * {@code xs[-2]} of a list literal grown by {@code append} is any of the literal's elements from
   * its second last on, or the appended one.
   */
  @Test
  public void testAppended() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_appended",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32, TENSOR_4_4_FLOAT32)));
  }

  /**
   * {@code xs[-2]} of a list literal grown by an {@code append} of a value the analysis does not
   * model, which adds nothing to the list's appended contents, is still any of the literal's
   * elements from its second last on.
   */
  @Test
  public void testUnrepresented() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unrepresented",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /** {@code xs[-1]} of a list literal shortened by {@code pop} is any of its elements. */
  @Test
  public void testPopped() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_popped",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32, TENSOR_4_4_FLOAT32)));
  }

  /** Control: a negative subscript past the list's start denotes no element, so none is read. */
  @Test
  public void testOutOfRange() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_out_of_range", 0, 0);
  }
}
