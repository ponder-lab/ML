package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The ids a {@code tf.lookup} table's {@code lookup} gives back (wala/ML#1361), on {@code
 * tf2_test_lookup_table.py}. The tables and their initializers had no summary, so a lookup's result
 * was no tensor, and an element a {@code Dataset.map} produced through one had an unknown dtype and
 * shape. A lookup's result has the table's value dtype and the shape of its keys.
 */
public class TestLookupTable extends AbstractTensorTest {

  private static final String FILE = "tf2_test_lookup_table.py";

  /** A {@code StaticHashTable} over {@code int64} values. */
  @Test
  public void testHash() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_hash", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 2))));
  }

  /** A {@code StaticVocabularyTable} gives {@code int64} ids. */
  @Test
  public void testVocabulary() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_vocabulary", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 2))));
  }

  /** Python list values give the table their default dtype, and the keys are of rank 2. */
  @Test
  public void testListValues() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_list_values", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2, 1))));
  }

  /** A {@code value_dtype} argument sets the table's value dtype, and a scalar key a scalar id. */
  @Test
  public void testValueDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_value_dtype", 1, 1, Map.of(2, Set.of(new TensorType(FLOAT_64, List.of()))));
  }

  /** A {@code StaticHashTable} over a {@code TextFileInitializer} has its {@code value_dtype}. */
  @Test
  public void testTextFile() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_text_file", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 2))));
  }

  /**
   * A {@code value_dtype} the analysis cannot read, over Python list values: the list's default
   * dtype is not the table's, so the dtype is unknown.
   */
  @Test
  public void testUnreadValueDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unread_value_dtype", 1, 1, Map.of(2, Set.of(TensorType.of(UNKNOWN, 1))));
  }

  /** Control: a table and its initializer are no tensors. */
  @Test
  public void testTable() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_table", 0, 0);
  }

  /** The lookup inside a {@code Dataset.map}, batched. */
  @Test
  public void testMapped() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mapped", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 2, 2))));
  }
}
