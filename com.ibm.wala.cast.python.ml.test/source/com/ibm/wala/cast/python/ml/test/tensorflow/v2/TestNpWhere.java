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

  /** Python ints select into {@code int64}, as NumPy converts them, not {@code int32}. */
  @Test
  public void testNpWhereSelectInts() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_ints.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 3))));
  }

  /** Python floats select into {@code float64}, as NumPy converts them, not {@code float32}. */
  @Test
  public void testNpWhereSelectFloats()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_floats.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /** Python bools select into {@code bool}. */
  @Test
  public void testNpWhereSelectBools()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_bools.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 3))));
  }

  /** A Python int and a Python float select into {@code float64}, the higher kind. */
  @Test
  public void testNpWhereSelectIntFloat()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_int_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /** An array keeps its dtype beside a Python int of a lower kind. */
  @Test
  public void testNpWhereSelectArrayInt()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_array_int.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /** An integer array beside a Python float selects into {@code float64}, the float's kind. */
  @Test
  public void testNpWhereSelectIntArrayFloat()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_int_array_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /** A Python float whose value the analysis does not know selects into {@code float64}. */
  @Test
  public void testNpWhereSelectUnknownFloat()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_unknown_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * An argument that may be a {@code float32} array or a Python int selects into {@code float32} as
   * the array and into {@code int64} as the int.
   */
  @Test
  public void testNpWhereSelectScalarOrArray()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_scalar_or_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(INT_64, 3))));
  }

  /**
   * An argument that may be an {@code int32} array or a Python float, beside an {@code int32}
   * array, selects into {@code int32} as the array and into {@code float64} as the float.
   */
  @Test
  public void testNpWhereSelectScalarOrArrayBesideArray()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_scalar_or_array_beside_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3), TensorType.of(FLOAT_64, 3))));
  }

  /** An array keeps its dtype beside a Python int that comes first. */
  @Test
  public void testNpWhereSelectScalarArray()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_np_where_select_scalar_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }
}
