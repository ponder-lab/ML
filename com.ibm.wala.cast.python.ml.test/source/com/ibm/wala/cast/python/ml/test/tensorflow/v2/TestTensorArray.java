package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests the tensors read back from a {@code tf.TensorArray}, which have the dtype the array was
 * built with. A stacked array has the array's size as its leading dimension and its element shape
 * after it, so an array built without an element shape reads an unknown shape (<a
 * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
 */
public class TestTensorArray extends AbstractTensorTest {

  private static final String FILE = "tf2_test_tensor_array.py";

  /**
   * An array built with a positional dtype, written to and stacked.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testStacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stacked", 1, 1, Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * An element read from an array.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRead() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_read", 1, 1, Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * An array filled by {@code unstack} and stacked: it grows ({@code dynamic_size=True}), so its
   * size is dynamic, and its declared element shape is a scalar's.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnstacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unstacked", 1, 1, Map.of(2, Set.of(TENSOR_NONE_INT32)));
  }

  /**
   * {@code tf.gather_nd} of a stacked array, as a beam search reads its best index: one index into
   * the stacked vector gives a vector of one.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGathered() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_gathered", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 1))));
  }

  /**
   * An array built with {@code dtype=} given by keyword.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testKeywordDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keyword", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * An array built with a dtype the analysis does not model, {@code tf.int8}: the stacked tensor's
   * dtype is unknown, never a guessed one.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnreadDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unread", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /**
   * An array of a literal size with a declared element shape stacks to that size by that shape (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testElementShape() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_element_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * An array with a declared element shape reads an element by that shape (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testElementShapeRead() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_element_shape_read.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  /**
   * An array carried through a {@code tf.while_loop} in a namedtuple stacks to its size by its
   * element shape, as a greedy decoder's predictions are read back (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testWhileLoop() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_tensor_array_while_loop.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * An array of a literal size built with an explicit {@code dynamic_size=False} stacks to that
   * size, as one built without it does (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testFixedSize() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_tensor_array_fixed_size.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * An array whose size is a Python {@code int} the analysis does not read stacks to an unresolved
   * size: the size is a fixed integer, so nothing shows that it is {@code None} (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnresolvedSize() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_unresolved_size.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An array whose size is a tensor stacks to a dynamic size, since TensorFlow's static shape does
   * not know a size it reads from a tensor it cannot fold (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTensorSize() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_tensor_size.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_INT32)));
  }

  /**
   * An array's {@code gather} has the array's dtype and an unknown shape, since its shape depends
   * on the indices it gathers (<a href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGather() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_gather.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * An array built with an explicit {@code element_shape=None} stacks to an unknown shape, as one
   * built without an element shape does (<a
   * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNoneElementShape() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tensor_array_none_element_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }
}
