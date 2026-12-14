package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a tensor's {@code numpy()} returns an array of the tensor's shape and dtype, and that
 * the bound method {@code t.numpy} is no tensor (wala/ML#1105). Before, the call had no type, since
 * a tensor allocation carries no method summaries, and the attribute read was typed as an element
 * of the tensor.
 */
public class TestTensorNumpyMethod extends AbstractTensorTest {

  private static final String FILE = "tf2_test_tensor_numpy_method.py";

  private static final String[] SIDECAR_FILES = {"sidecar_proj/driver_numpy_feed.py"};

  private static final String SIDECAR_FILE = "driver_numpy_feed.py";

  private static final String SIDECAR_PROJECT = "sidecar_proj";

  /** A crop of the sidecar-annotated image: spatial extents unknown, the channel kept. */
  private static final TensorType CROP =
      new TensorType(
          UINT_8, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3)));

  /** The array {@code numpy()} returns has the cast tensor's shape and dtype. */
  @Test
  public void testNumpyResult() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_array", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2, 2))));
  }

  /** A row of that array is an element of it. */
  @Test
  public void testNumpyResultRow() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_row", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /** The bound method {@code t.numpy}, passed without being called, is no tensor. */
  @Test
  public void testNumpyMethodNotATensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_method", 0, 0);
  }

  /**
   * Control for {@link #testNumpyResultOfDataflowTypedTensor()}: the crop of an array typed only by
   * the project's sidecar is a tensor of the array's dtype and channel.
   */
  @Test
  public void testDataflowTypedTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        SIDECAR_FILES,
        SIDECAR_FILE,
        "consume_crop",
        SIDECAR_PROJECT,
        1,
        1,
        Map.of(2, Set.of(CROP)));
  }

  /**
   * The array {@code numpy()} returns has its receiver's shape and dtype when the receiver is typed
   * only in the dataflow, here by the project's sidecar. Before, the result carried only what the
   * points-to substrate resolves for the receiver, which the sidecar does not reach, so it had
   * neither shape nor dtype.
   */
  @Test
  public void testNumpyResultOfDataflowTypedTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        SIDECAR_FILES,
        SIDECAR_FILE,
        "consume_array",
        SIDECAR_PROJECT,
        1,
        1,
        Map.of(2, Set.of(CROP)));
  }

  /**
   * A height and a width unpacked from a row of the array {@code numpy()} returns are scalars, so a
   * constant built of them is a vector of four (wala/ML#1478).
   */
  @Test
  public void testRowUnpack() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_row_unpack.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4))));
  }

  /** Boxes divided by such a constant keep their rank (wala/ML#1478). */
  @Test
  public void testRowScale() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_row_scale.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 4))));
  }

  /**
   * Control: a constant built of values an unmodeled call returns has an unknown shape, since each
   * value may be a sequence (wala/ML#1478).
   */
  @Test
  public void testRowUnknown() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_row_unknown.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /** Control: a row indexed by {@code None} gains an axis, so no element is read (wala/ML#1478). */
  @Test
  public void testRowNone() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_row_none.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Control: an index that is a tuple-valued variable selects along several axes, so no element is
   * read (wala/ML#1478).
   */
  @Test
  public void testTupleIndex() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_numpy_tuple_index.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }
}
