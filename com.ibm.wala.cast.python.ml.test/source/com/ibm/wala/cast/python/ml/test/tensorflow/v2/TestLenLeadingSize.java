package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code len} of a tensor or an ndarray is the size of its leading axis, so a size computed from it
 * folds where that size is known (<a
 * href="https://github.com/wala/ML/issues/1254">wala/ML#1254</a>). Where it is not a number, the
 * size stays unresolved.
 */
public class TestLenLeadingSize extends AbstractTensorTest {

  private static final String FILE = "tf2_test_len_leading_size.py";

  /** The length of an ndarray of shape {@code (3, 4)}. */
  @Test
  public void testArrayLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_array_len", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** The length of a tensor of shape {@code (5, 2)}. */
  @Test
  public void testTensorLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_tensor_len", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /** The length of a loop variable over ndarrays of lengths 3 and 2, one size per array. */
  @Test
  public void testEitherLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_either_len", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32, TENSOR_2_FLOAT32)));
  }

  /**
   * The length of an ndarray whose leading size the analysis does not compute, still unresolved.
   */
  @Test
  public void testUnknownLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unknown_len", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /** The length of a list literal, which the points-to analysis gives (wala/ML#1246). */
  @Test
  public void testListLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_list_len", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * A parameter that one call passes 10 and others the lengths of ndarrays of lengths 3 and 2, one
   * size per call.
   */
  @Test
  public void testParameterLen() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_param_len",
        1,
        1,
        Map.of(2, Set.of(TENSOR_10_FLOAT32, TENSOR_3_FLOAT32, TENSOR_2_FLOAT32)));
  }

  /**
   * A literal 10 and the length of an ndarray of shape {@code (3, 4)}, each passed to {@code wrap},
   * which passes it through {@code wrap_inner} to {@code ones_nested}. Call strings two deep give
   * {@code ones_nested} one node for both, reached from two nodes of {@code wrap_inner}: the
   * literal's branch of the walk reaches no {@code len}, which the other branch does.
   */
  @Test
  public void testNestedLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_nested_len", 1, 1, Map.of(2, Set.of(TENSOR_10_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * The length of a dataset of five elements of shape {@code (3,)}: its number of elements, which
   * the engine does not read from the dataset's element type, so the size stays unresolved rather
   * than reading as the element's 3.
   */
  @Test
  public void testDatasetLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dataset_len", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /** The length of an ndarray of shape {@code (3, 4)}, passed to a method through its receiver. */
  @Test
  public void testMethodLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_method_len", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * The length of an ndarray of shape {@code (3, 4)}, passed by a starred argument, which the walk
   * does not map to a parameter (wala/ML#751), so the size stays unresolved.
   */
  @Test
  public void testStarredLen() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_starred_len", 1, 1, Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /** A {@code Dense} layer whose units are the length of an ndarray of shape {@code (3, 4)}. */
  @Test
  public void testDenseUnits() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_dense_units", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }
}
