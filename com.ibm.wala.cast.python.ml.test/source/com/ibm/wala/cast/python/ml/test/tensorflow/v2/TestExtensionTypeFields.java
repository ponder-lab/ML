package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a field of a {@code tf.experimental.ExtensionType} subclass holds what the constructor
 * its metaclass generates stores in it: the argument passed for the field, by position or by
 * keyword, converted to a tensor where the field is a tensor's (wala/ML#1524).
 */
public class TestExtensionTypeFields extends AbstractTensorTest {

  /**
   * A field passed by position.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPositional() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_positional.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Fields passed by keyword, in another order than the class declares them.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_keyword.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field passed by position, read beside one passed by keyword.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testMixed() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_mixed.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field passed by keyword, read beside one passed by position.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testMixedKeyword() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_mixed.py",
        "consume_mask",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_BOOL)));
  }

  /**
   * A field a base declares comes before the class's own.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testInherited() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_inherited.py",
        "consume_inherited",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A field the class declares comes after its base's.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testInheritedOwn() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_inherited.py",
        "consume_own",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * A tensor field given a nested list holds the tensor the list converts to.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConverted() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_converted.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A tuple field given a list holds a tuple, so a test for a tuple must not be decided false
   * although the list the program makes is no tuple (wala/ML#205).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTupleField() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_extension_type_tuple_field.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A field that is no tensor's keeps its argument, so the size it holds shapes a tensor. The field
   * also holds the tensor its argument would convert to, as the analysis does not read the field's
   * declared type, and a tensor as a size gives a dynamic dimension.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testIntField() throws ClassHierarchyException, CancelException, IOException {
    // TODO: Just (3, 2) once the analysis reads that the field is an `int`'s (wala/ML#205).
    test(
        "tf2_test_extension_type_int_field.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32, TENSOR_NONE_2_FLOAT32)));
  }

  /**
   * A class's own constructor runs, and what it stores in a tensor field is converted after it.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testInit() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_extension_type_init.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field the call omits holds its class default. The generated constructor also converts the
   * argument it was not given, as it serves every call of the class, so the field also holds a
   * tensor, and a tensor as a size gives a dynamic dimension.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testDefaultField() throws ClassHierarchyException, CancelException, IOException {
    // TODO: Just (3, 2) once the analysis reads that the field is an `int`'s (wala/ML#205).
    test(
        "tf2_test_extension_type_default_field.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32, TENSOR_NONE_2_FLOAT32)));
  }
}
