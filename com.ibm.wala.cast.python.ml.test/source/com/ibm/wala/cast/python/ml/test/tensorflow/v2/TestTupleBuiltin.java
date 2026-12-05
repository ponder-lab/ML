package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests Python's builtin {@code tuple} over a list of tensors (<a
 * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>): it returns a tuple of the list's
 * tensors. The builtin had no summary, so its call reached nothing and its result held no tensor.
 * Each element is passed to its own consumer, whose parameter is read in its own body, with no
 * sink.
 */
public class TestTupleBuiltin extends AbstractTensorTest {

  private static final String FILE = "tf2_test_tuple_builtin.py";

  /** Iterating the tuple binds the loop variable to the list's tensors. */
  @Test
  public void testIterated() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_iterated", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** Subscripting the tuple reads the list's tensors. */
  @Test
  public void testSubscripted() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_subscripted", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /** Unpacking the tuple binds each name to the list's tensors. */
  @Test
  public void testUnpacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_unpacked", 1, 2, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }
}
