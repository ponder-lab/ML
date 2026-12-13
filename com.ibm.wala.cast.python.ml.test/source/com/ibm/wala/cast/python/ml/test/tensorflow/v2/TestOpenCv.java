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
 * The images OpenCV's {@code cv2} module reads and converts (<a
 * href="https://github.com/wala/ML/issues/1478">wala/ML#1478</a>). Their height and width are fixed
 * by the image file, so each is unresolved.
 */
public class TestOpenCv extends AbstractTensorTest {

  /** A color image of {@code uint8}: height, width and three channels. */
  private static final TensorType COLOR_IMAGE =
      new TensorType(
          UINT_8, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3)));

  /** By default, {@code imread} reads a color image. */
  @Test
  public void testImread() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_opencv_imread.py", "consume", 1, 1, Map.of(2, Set.of(COLOR_IMAGE)));
  }

  /** With {@code IMREAD_GRAYSCALE}, {@code imread} reads an image of height and width alone. */
  @Test
  public void testImreadGrayscale() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_opencv_imread_grayscale.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(UINT_8, List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /** A conversion with {@code COLOR_BGR2RGB} keeps the image's shape and dtype. */
  @Test
  public void testCvtColor() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_opencv_cvtcolor.py", "consume", 1, 1, Map.of(2, Set.of(COLOR_IMAGE)));
  }

  /** A resize keeps the image's rank, channels and dtype. */
  @Test
  public void testResize() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_opencv_resize.py", "consume", 1, 1, Map.of(2, Set.of(COLOR_IMAGE)));
  }

  /**
   * Boxes scaled by the factor a rescale computes from an image's height and width keep their
   * shape: the image is an array, so the factor is a Python number.
   */
  @Test
  public void testScaleFactor() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_opencv_scale_factor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_4_FLOAT32)));
  }

  /** Flags a {@code **} spread may pass leave the shape and the dtype unknown. */
  @Test
  public void testImreadSpread() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_opencv_imread_spread.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /**
   * {@code IMREAD_UNCHANGED} keeps the file's channels and depth, so the shape and the dtype are
   * unknown.
   */
  @Test
  public void testImreadUnchanged() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_opencv_imread_unchanged.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /** A call with the default flags beside one with {@code IMREAD_GRAYSCALE} reads a color image. */
  @Test
  public void testImreadMixed() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_opencv_imread_mixed.py", "consume", 1, 1, Map.of(2, Set.of(COLOR_IMAGE)));
  }
}
