package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A value stored into a dictionary under a key the analysis cannot read, on {@code
 * tf2_test_dict_unread_key.py} (<a href="https://github.com/wala/ML/issues/1397">wala/ML#1397</a>).
 * Such a store may replace the value of any key or add one, so a read of the dictionary at any
 * constant key may have the stored value. A read at a constant key used to read the field the key
 * names alone, and missed it. The stored value is a {@code (2, 5)} tensor, which each read has at
 * run time; {@code TestCatalogUnreadIndex.testKeyed} has a replaced string key.
 */
public class TestDictUnreadKey extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dict_unread_key.py";

  /** A read at the key the store adds, which no other write names. */
  @Test
  public void testAdded() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_added", 1, 1, Map.of(2, Set.of(TENSOR_2_5_FLOAT32)));
  }

  /** A read at an integer key, after a store under an {@code int} of unknown value. */
  @Test
  public void testIntKey() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_int_key", 1, 1, Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /** {@code d.get} at a constant key. */
  @Test
  public void testGet() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_get", 1, 1, Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /**
   * A read in a function the dictionary is passed to after the store, through two attributes, so
   * the read's receiver arrives after the store: the read is then added at once, where the other
   * reads here arrive first and wait for the store.
   */
  @Test
  public void testCallee() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_callee", 1, 1, Map.of(2, Set.of(TENSOR_3_7_FLOAT32, TENSOR_2_5_FLOAT32)));
  }

  /**
   * A read of a dictionary's method by name, {@code d.get}, reads the method alone: the IR reads
   * {@code d.get} and {@code d["get"]} alike, and the function stored under an unread key is not
   * called by {@code d.get(...)}.
   */
  @Test
  public void testMethod() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_method", 1, 1, Map.of(2, Set.of(TENSOR_3_7_FLOAT32)));
  }
}
