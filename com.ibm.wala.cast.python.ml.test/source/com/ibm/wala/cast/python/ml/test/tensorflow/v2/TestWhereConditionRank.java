package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code tf.where(condition, x, y)}'s result is the broadcast of its three inputs (wala/ML#482), on
 * {@code tf2_test_where_condition_rank.py}. The condition's shape was ignored, so a condition of a
 * higher rank than the values read as the values' shape.
 */
public class TestWhereConditionRank extends AbstractTensorTest {

  private static final String FILE = "tf2_test_where_condition_rank.py";

  private static final TensorType TENSOR_4_5_INT32 = TensorType.of(INT_32, 4, 5);

  /** A rank-2 mask selecting between two scalars is rank 2. */
  @Test
  public void testMask() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_mask", 1, 1, Map.of(2, Set.of(TENSOR_4_5_INT32)));
  }

  /** The same, cast, as a step computes a duration mask. */
  @Test
  public void testCastMask() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cast_mask", 1, 1, Map.of(2, Set.of(TENSOR_4_5_INT32)));
  }

  /** A rank-2 condition, a row and a scalar broadcast to the condition's shape. */
  @Test
  public void testRow() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_row", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** A row condition between two matrices takes the matrices' shape. */
  @Test
  public void testValues() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_values", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** Two list literals, which TensorFlow converts to tensors, take their own shape. */
  @Test
  public void testListValues() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_list_values", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /** A rank-2 condition with a list literal row and a scalar takes the condition's shape. */
  @Test
  public void testListRow() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_list_row", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2, 3))));
  }

  /** A condition of unknown shape may widen the result to any rank. */
  @Test
  public void testUnknownCondition() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unknown", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }
}
