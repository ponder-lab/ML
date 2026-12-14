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
 * An element of a list a comprehension builds, read at a constant index, is computed from the
 * comprehension's iterable's element at that index alone, where the iterable holds it there alone
 * (wala/ML#1486).
 */
public class TestComprehensionElements extends AbstractTensorTest {

  /** The concatenation of a column a {@code tuple} copies, the deltas' column of rows. */
  @Test
  public void testTupleCopy() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_comprehension_element_tuple.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(1), UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /** The concatenation of the second list of a list literal, whose rows are {@code 7} wide. */
  @Test
  public void testListLiteral() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_comprehension_element_literal.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(7))))));
  }

  /**
   * A comprehension with a filter may drop an element, so its second element is computed from
   * either list.
   */
  @Test
  public void testFiltered() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_comprehension_element_filtered.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(3))),
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(7))))));
  }
}
