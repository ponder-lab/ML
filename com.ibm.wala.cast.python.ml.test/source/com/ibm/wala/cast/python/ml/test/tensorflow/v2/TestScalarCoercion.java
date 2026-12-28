package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a Python scalar computed from Python numbers ({@code n ** 0.5}) imposes no dtype on
 * the tensor it is combined with (<a href="https://github.com/wala/ML/issues/992">wala/ML#992</a>).
 * TensorFlow converts a Python number to the tensor's dtype, so the parameter-dtype coercion of
 * wala/ML#828 must leave the parameter at its fed dtype, {@code float32} here, where it reported
 * the scalar's own promoted {@code float64}. The test method is the entrypoint, so the fixture is
 * named as pytest finds it.
 */
public class TestScalarCoercion extends AbstractTensorTest {

  private static final String FILE = "scalar_coercion_test.py";

  private static final TensorType FED = TensorType.of(FLOAT_32, 4, 5, 10);

  private static final String NUMBER_MEMBER_FILE = "tf2_test_number_member_operand.py";

  /** The binary form, {@code inputs * n ** 0.5}: the parameter keeps its fed dtype. */
  @Test
  public void testScalarPowerKeepsFedDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale", 1, 3, Map.of(2, Set.of(FED)));
  }

  /** The augmented form, {@code inputs *= n ** 0.5}: the parameter keeps its fed dtype. */
  @Test
  public void testScalarPowerInPlaceKeepsFedDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_in_place", 1, 2, Map.of(2, Set.of(FED)));
  }

  /** The product itself is {@code float32}, as it was before. */
  @Test
  public void testProductDType() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "sink", 1, 1, Map.of(2, Set.of(FED)));
  }

  /** A unary minus over the computed number, {@code inputs * -(n ** 0.5)}: still a number. */
  @Test
  public void testNegatedScalarPowerKeepsFedDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_negated", 1, 2, Map.of(2, Set.of(FED)));
  }

  /** Control: a float literal beside the parameter left it alone before as well. */
  @Test
  public void testFloatLiteralKeepsFedDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "scale_by_literal", 1, 2, Map.of(2, Set.of(FED)));
  }

  /**
   * A Python int of unknown value, {@code self.delta} scaled by {@code -1}, subtracted from a
   * parameter imposes no dtype on it, as a literal does not (wala/ML#780): the parameter keeps the
   * {@code float32} the caller passes.
   */
  @Test
  public void testUnknownIntKeepsFedDType()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_subtract_unknown_int.py",
        "Monitor.__call__",
        1,
        2,
        Map.of(3, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A Python float the analysis does not fold, {@code 0.5 / self._rho}, on the left of a {@code
   * float32} tensor gives a {@code float32} product, not the {@code float64} the float's own
   * reading has (wala/ML#1472).
   */
  @Test
  public void testUnknownFloatLeftOfTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_scalar_left_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 4))));
  }

  /**
   * A Python int the analysis does not fold, {@code self._n * 2}, on the left of a {@code float32}
   * tensor gives a {@code float32} product (wala/ML#1472).
   */
  @Test
  public void testUnknownIntLeftOfTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_scalar_left_int.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /**
   * A Python float the analysis does not fold, on the left of an {@code int64} NumPy array,
   * promotes the product to {@code float64}, as NumPy does (wala/ML#1472).
   */
  @Test
  public void testUnknownFloatLeftOfIntegralArray()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_scalar_left_integral_array.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * An accumulator that starts at the Python int {@code 0} and then holds the {@code int64} array
   * sum {@code acc + e} reads {@code int64}: the {@code 0} converts to the element's dtype on the
   * path where it meets the element, rather than imposing {@code int32} on the sum (wala/ML#1570).
   */
  @Test
  public void testNumberMemberLeftOfArray()
      throws ClassHierarchyException, CancelException, IOException {
    test(NUMBER_MEMBER_FILE, "consume_array_sum", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /**
   * The same accumulator less a Python int, {@code acc - h}, reads {@code int64}: its {@code 0}
   * less a number is a Python number, not a tensor (wala/ML#1570).
   */
  @Test
  public void testNumberMemberLeftOfNumber()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        NUMBER_MEMBER_FILE,
        "consume_array_difference",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT64)));
  }

  /**
   * An accumulator that starts at the Python int {@code 0} and then holds the sum of {@code
   * float32} tensors reads {@code float32} (wala/ML#1570).
   */
  @Test
  public void testNumberMemberLeftOfTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(NUMBER_MEMBER_FILE, "consume_tensor_sum", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Control: an accumulator that starts at the Python float {@code 0.0} and then holds the sum of
   * {@code float32} tensors reads {@code float32} (wala/ML#1570).
   */
  @Test
  public void testFloatNumberMemberLeftOfTensor()
      throws ClassHierarchyException, CancelException, IOException {
    test(NUMBER_MEMBER_FILE, "consume_float_sum", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }
}
