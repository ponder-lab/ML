package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests a dictionary read by {@code get} or {@code pop} whose key is not a constant (<a
 * href="https://github.com/wala/ML/issues/1517">wala/ML#1517</a>): the read yields every value the
 * dictionary may hold, beside the default, so a class it looks up is instantiated and its methods
 * are called.
 */
public class TestDictComputedKeyRead extends AbstractTensorTest {

  /**
   * A class a {@code get} looks up by a key an {@code items()} loop yields, instantiated into a
   * list whose elements' {@code augment} is called with a tensor.
   */
  @Test
  public void testGetComputedKeyDispatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_get_computed_key_dispatch.py",
        "Mask.augment",
        1,
        1,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * As {@link #testGetComputedKeyDispatch}, with the dictionary the loop iterates read by {@code
   * pop} from one {@code json.loads} parses, so neither its keys nor its values are seen.
   */
  @Test
  public void testGetComputedKeyLoadedConfigDispatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_loaded_config_dispatch.py",
        "Mask.augment",
        1,
        1,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /** As {@link #testGetComputedKeyDispatch}, with {@code pop} in place of {@code get}. */
  @Test
  public void testPopComputedKeyDispatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_pop_computed_key_dispatch.py",
        "Mask.augment",
        1,
        1,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /** The default of a {@code get} whose key is not a constant, a class the program then calls. */
  @Test
  public void testGetComputedKeyDefault()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_get_computed_key_default.py",
        "Identity.augment",
        1,
        1,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * The tensors a {@code get} whose key is not a constant reads: every value of the dictionary, as
   * the key may name any of them.
   */
  @Test
  public void testGetComputedKeyValues()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_get_computed_key_values.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4))));
  }
}
