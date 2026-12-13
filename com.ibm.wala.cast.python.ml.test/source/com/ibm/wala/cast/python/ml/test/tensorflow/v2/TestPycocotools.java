package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * The values the {@code pycocotools} {@code COCO} class returns (<a
 * href="https://github.com/wala/ML/issues/1478">wala/ML#1478</a>): an annotation's {@code bbox} is
 * a list of four Python floats, so the boxes a data loader builds from the annotations keep their
 * shape.
 */
public class TestPycocotools extends AbstractTensorTest {

  /**
   * An array of boxes built from the annotations {@code loadAnns} returns is {@code (n, 4)}, {@code
   * n} a count the analysis does not compute, or {@code (0, 4)} where no annotation passes the
   * filter.
   */
  @Test
  public void testBoxes() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_pycocotools_boxes.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_4_FLOAT32, TensorType.of(FLOAT_32, 0, 4))));
  }
}
