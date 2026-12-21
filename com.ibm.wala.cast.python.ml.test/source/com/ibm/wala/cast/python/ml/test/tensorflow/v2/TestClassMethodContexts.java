package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests class methods that a helper or a constructor calls with one of its parameters, and a
 * graph's copy that a method of the graph constructs, each reached once with features and once with
 * an index (wala/ML#1052). A class method is called through a trampoline, whose own call site took
 * one of the two sites of the method's call string, so the method had one node for every caller of
 * the helper; it now takes the trampoline's string.
 */
public class TestClassMethodContexts extends AbstractTensorTest {

  private static final String FILE = "tf2_test_class_method_contexts.py";

  /** The index as it runs. */
  private static final TensorType INDEX = TensorType.of(INT_32, 5);

  /** The features as they run. */
  private static final TensorType FEATURES = TensorType.of(FLOAT_32, 5, 4);

  /** The index and the features joined in one node, each shape with each dtype. */
  private static final Set<TensorType> JOINED =
      Set.of(INDEX, FEATURES, TensorType.of(FLOAT_32, 5), TensorType.of(INT_32, 5, 4));

  /** The features converted by a class method that a helper calls read their own type alone. */
  @Test
  public void testHelperFeatures() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_helper_features", 1, 1, Map.of(2, Set.of(FEATURES)));
  }

  /** The index converted by a class method that a helper calls reads its own type alone. */
  @Test
  public void testHelperIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_helper_index", 1, 1, Map.of(2, Set.of(INDEX)));
  }

  /**
   * The features converted by a class method that a constructor calls read their own type alone.
   */
  @Test
  public void testConstructedFeatures()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_constructed_features", 1, 1, Map.of(2, Set.of(FEATURES)));
  }

  /** The index converted by a class method that a constructor calls reads its own type alone. */
  @Test
  public void testConstructedIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_constructed_index", 1, 1, Map.of(2, Set.of(INDEX)));
  }

  /**
   * The features of a graph's copy, which a method of the graph constructs. The method runs once
   * per graph, but the constructor it calls already allocated the graph, so the receiver context
   * leaves the call to the call string, which the method has none of to extend: the constructor has
   * one node for both copies, and the features read the index's types beside their own, each shape
   * with each dtype.
   *
   * <p>TODO: Reads {@link #FEATURES} alone once wala/ML#1052 separates a constructor that a method
   * calls by the method's receiver.
   */
  @Test
  public void testCopiedFeatures() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_copied_features", 1, 1, Map.of(2, JOINED));
  }

  /**
   * The index of a graph's copy, which a method of the graph constructs, reads the features' types
   * beside its own, as {@link #testCopiedFeatures} explains.
   *
   * <p>TODO: Reads {@link #INDEX} alone once wala/ML#1052 separates a constructor that a method
   * calls by the method's receiver.
   */
  @Test
  public void testCopiedIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_copied_index", 1, 1, Map.of(2, JOINED));
  }

  /**
   * The index converted by a recursive class method that a helper calls: the method's call to
   * itself keeps one site, as a function's does, so its recursive calls have one node for both of
   * the helper's calls, and the index reads the features' types beside its own, each shape with
   * each dtype.
   *
   * <p>TODO: Reads {@link #INDEX} alone once wala/ML#1318 separates a recursive helper's callers.
   */
  @Test
  public void testWalkedIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_walked_index", 1, 1, Map.of(2, JOINED));
  }
}
