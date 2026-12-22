package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * {@code np.where} (<a href="https://github.com/wala/ML/issues/1550">wala/ML#1550</a>). Called with
 * the condition alone, it returns a tuple of index arrays, each rank 1 and {@code int64}, so an
 * array indexed by one keeps a leading axis. Called with {@code x} and {@code y}, it returns the
 * array it selects. NumPy takes no keyword arguments here, so each call passes its arguments by
 * position.
 */
public class TestNpWhere extends AbstractTensorTest {

  /** An index array: rank 1 of a length the analysis cannot compute, {@code int64}. */
  private static final TensorType INDICES = new TensorType(INT_64, List.of(UnresolvedDim.INSTANCE));

  /** A slot of the condition-only form. */
  @Test
  public void testNpWhereIndex() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_np_where_index.py", "consume", 1, 1, Map.of(2, Set.of(INDICES)));
  }

  /** An array indexed by a slot keeps its leading axis, of the slot's length. */
  @Test
  public void testNpWhereIndexRows() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_index_rows.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(UnresolvedDim.INSTANCE, new NumericDim(50))))));
  }

  /** A slot a program unpacks from the condition-only form over a rank-2 condition. */
  @Test
  public void testNpWhereIndexUnpacked()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_np_where_index_unpacked.py", "consume", 1, 1, Map.of(2, Set.of(INDICES)));
  }

  /** The selecting form returns the broadcast of its inputs. */
  @Test
  public void testNpWhereSelect() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_np_where_select.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /**
   * A subscript of the selecting form's result is a row of the selected array, not an index array.
   */
  @Test
  public void testNpWhereSelectRow() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_np_where_select_row.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT32)));
  }

  /** A test of whether the selecting form's result is an array holds, so the guarded call runs. */
  @Test
  public void testNpWhereSelectIsInstance()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_isinstance.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /** A method of the selecting form's result is an array's. */
  @Test
  public void testNpWhereSelectTranspose()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_transpose.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }
}
