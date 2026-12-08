package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * An {@code isinstance} test against {@code tf.sparse.SparseTensor} of a {@code
 * tf.io.VarLenFeature} specification (<a
 * href="https://github.com/wala/ML/issues/1422">wala/ML#1422</a>), on {@code
 * tf2_test_isinstance_feature_spec.py}. The model allocates a {@code SparseTensor} for the
 * specification, and {@code tf.io.parse_single_example} returns that object unchanged as the parsed
 * value, so the test decides nothing for it and both arms are kept: the sparse arm's {@code (2,)}
 * {@code float32} and the other arm's {@code (3,)} {@code int32}.
 */
public class TestIsInstanceFeatureSpec extends AbstractTensorTest {

  private static final String FILE = "tf2_test_isinstance_feature_spec.py";

  /** The specification itself, no {@code SparseTensor}, takes the other arm at run time. */
  @Test
  public void testSpec() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_spec", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32, TENSOR_2_FLOAT32)));
  }

  /**
   * The parsed value, a {@code SparseTensor}, takes the sparse arm at run time; it is the
   * specification's object, so both arms are kept here too.
   */
  @Test
  public void testParsed() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_parsed", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32, TENSOR_2_FLOAT32)));
  }
}
