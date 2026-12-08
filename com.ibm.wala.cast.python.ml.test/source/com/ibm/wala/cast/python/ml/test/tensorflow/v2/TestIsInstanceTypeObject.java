package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * An {@code isinstance} test against {@code tf.sparse.SparseTensor} of a builtin type object (<a
 * href="https://github.com/wala/ML/issues/1422">wala/ML#1422</a>), on {@code
 * tf2_test_isinstance_type_object.py}.
 */
public class TestIsInstanceTypeObject extends AbstractTensorTest {

  /**
   * The type object {@code int} takes the other arm at run time. Its object is keyed by its type,
   * with no allocation site naming the summary that makes it, so the test decides nothing for it
   * and both arms are kept: the sparse arm's {@code (2,)} {@code float32} and the other arm's
   * {@code (3,)} {@code int32}.
   */
  @Test
  public void testTypeObject() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_isinstance_type_object.py",
        "consume_densified",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_INT32, TENSOR_2_FLOAT32)));
  }
}
