package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a value a dictionary stores under a key that is an object rather than a string or
 * number constant, such as a class, is read back through the dictionary's {@code items()} and
 * {@code values()} and is kept by the dictionaries {@code dict} and {@code OrderedDict} build (<a
 * href="https://github.com/wala/ML/issues/1431">wala/ML#1431</a>). Each program stores a model
 * class under a configuration class and calls the class it reads back, whose method passes a {@code
 * (2,)} {@code float32} tensor to {@code consume}.
 */
public class TestDictObjectKeys extends AbstractTensorTest {

  /** The second component of {@code items()} over a display holds the value under a class key. */
  @Test
  public void testItems() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_dict_object_key_items.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** {@code values()} holds the value under a class key. */
  @Test
  public void testValues() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dict_object_key_values.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** An {@code OrderedDict} of pairs stores each pair's value under its class key. */
  @Test
  public void testOrderedDict() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dict_object_key_ordered.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** {@code dict} of pairs stores each pair's value under its class key. */
  @Test
  public void testDictOfPairs() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_dict_object_key_pairs.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /** {@code dict} of a dictionary keeps the value under a class key, read back by subscript. */
  @Test
  public void testDictCopy() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_dict_object_key_copy.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * The values of a dictionary unpacked into names: each name may be any value, since the order of
   * the dictionary's keys is not modeled, and {@code values()} keeps them without positions.
   */
  @Test
  public void testValuesUnpacked() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dict_values_unpacked.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TensorType.of(INT_32, 3))));
  }

  /**
   * A dictionary built from pairs whose keys are integers computed at run time keeps each value
   * where a read by any constant key finds it (<a
   * href="https://github.com/wala/ML/issues/1397">wala/ML#1397</a>), as a subscript store by such a
   * key does.
   */
  @Test
  public void testComputedKeysRead() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dict_computed_keys_read.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A copy of a dictionary stored into under an integer key computed at run time keeps the value
   * where a read by any constant key finds it, as the original does (<a
   * href="https://github.com/wala/ML/issues/1397">wala/ML#1397</a>).
   */
  @Test
  public void testComputedKeyCopied() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_dict_computed_key_copied.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }
}
