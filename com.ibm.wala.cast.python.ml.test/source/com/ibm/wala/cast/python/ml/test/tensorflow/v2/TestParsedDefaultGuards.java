package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A flag read by {@code pop} with a default from a parsed configuration decides no guard: the
 * dictionary may hold any value under the key, so the default alone does not stand for the flag (<a
 * href="https://github.com/wala/ML/issues/1339">wala/ML#1339</a>, <a
 * href="https://github.com/wala/ML/issues/1495">wala/ML#1495</a>). Each fixture's {@code consume}
 * receives the {@code (2, 3)} tensor of the arm the flag selects as well as the {@code (4,)} one of
 * the arm its default selects.
 */
public class TestParsedDefaultGuards extends AbstractTensorTest {

  /** The flag is a local. */
  @Test
  public void testLocal() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_parsed_default_local.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_FLOAT32)));
  }

  /**
   * The flag is a local popped from a parameter replaced by {@code {}} when empty, so the
   * dictionary is that literal or the parsed one.
   */
  @Test
  public void testLocalOfReplacedParameter()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_parsed_default_if_not.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_FLOAT32)));
  }

  /** The flag is a field. */
  @Test
  public void testField() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_parsed_default_field.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_FLOAT32)));
  }

  /** The flag is a field popped from a parameter replaced by {@code {}} when empty. */
  @Test
  public void testFieldOfReplacedParameter()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_parsed_default_field_if_not.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_FLOAT32)));
  }
}
