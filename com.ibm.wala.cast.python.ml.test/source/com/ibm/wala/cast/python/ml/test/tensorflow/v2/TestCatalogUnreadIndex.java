package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests containers read through their object catalogs when one of their elements is stored at an
 * index the analysis cannot read (<a
 * href="https://github.com/wala/ML/issues/1391">wala/ML#1391</a>). Such a store adds an {@code
 * int}'s key to the catalog beside the integer indices already in it, and a reader that filtered
 * the catalog as a value set dropped those indices with the key, so it saw a container with no
 * elements. Each container holds two elements of one shape, so the store replaces one with another
 * of that shape, and each result is passed to its own consumer.
 */
public class TestCatalogUnreadIndex extends AbstractTensorTest {

  private static final String FILE = "tf2_test_catalog_unread_index.py";

  /** A stack of a list of two {@code (3, 7)} tensors. */
  @Test
  public void testStack() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stack", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3, 7))));
  }

  /** A concatenation along the first axis of a list of two {@code (3, 7)} tensors. */
  @Test
  public void testConcat() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_concat", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 6, 7))));
  }

  /** A ragged constant of a list of two lists of integers. */
  @Test
  public void testRagged() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_ragged", 1, 1, Map.of(2, Set.of(TENSOR_2_RAGGED_INT32)));
  }

  /** An element of a dataset sliced from a list of two {@code (3, 7)} tensors. */
  @Test
  public void testSlices() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_slices", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
  }
}
