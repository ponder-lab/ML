package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code tf.argsort}, {@code tf.math.cumsum} and the sorted segment reductions (<a
 * href="https://github.com/wala/ML/issues/1420">wala/ML#1420</a>), on {@code
 * tf2_test_sort_segment_ops.py}, and a top-k selection per segment built from them.
 */
public class TestSortAndSegmentOps extends AbstractTensorTest {

  private static final String FILE = "tf2_test_sort_segment_ops.py";

  /** The indices that sort a vector are an {@code int32} vector of its length. */
  @Test
  public void testArgsort() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_argsort", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /** The indices that sort a {@code float32} matrix along its last axis keep its shape. */
  @Test
  public void testArgsortMatrix() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_argsort_matrix", 1, 1, Map.of(2, Set.of(TENSOR_2_2_INT32)));
  }

  /** A running sum keeps its input's shape and dtype. */
  @Test
  public void testCumsum() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cumsum", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  /** A sorted segment sum has a dynamic leading axis and its data's other axes and dtype. */
  @Test
  public void testSegmentSum() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_segment_sum", 1, 1, Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /** A sorted segment maximum reads as the sum does. */
  @Test
  public void testSegmentMax() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_segment_max", 1, 1, Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /** A sorted segment mean reads as the sum does. */
  @Test
  public void testSegmentMean() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_segment_mean", 1, 1, Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /** A sorted segment minimum reads as the sum does. */
  @Test
  public void testSegmentMin() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_segment_min", 1, 1, Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /** A sorted segment product reads as the sum does. */
  @Test
  public void testSegmentProd() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_segment_prod", 1, 1, Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /** A rank-1 index gathered by a top-k selection per segment is rank 1. */
  @Test
  public void testTopk() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_topk", 1, 1, Map.of(2, Set.of(TENSOR_NONE_INT32)));
  }
}
