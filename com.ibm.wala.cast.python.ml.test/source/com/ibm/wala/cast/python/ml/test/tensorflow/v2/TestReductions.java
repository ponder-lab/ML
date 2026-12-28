package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_INT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_INT64;
import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests of reduction and per-element rounding ops ({@code reduce_*}, {@code argmax}/{@code argmin},
 * {@code top_k}, {@code ceil}), carved from the {@code TestTensorflow2Model} monolith
 * (wala/ML#635); the assertions are verbatim.
 */
public class TestReductions extends AbstractTensorTest {

  /**
   * The fixture whose reductions' {@code axis} may be {@code None} or a number of unknown value.
   */
  private static final String NONE_OR_UNREAD_AXIS_FILE = "tf2_test_reduce_axis_none_or_unread.py";

  @Test
  public void testReduceMean()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testReduceMax()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_max.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Generator-dispatch test for {@code tf.reduce_min(input_tensor)}. Mirrors {@link
   * #testReduceMax()} — the {@link com.ibm.wala.cast.python.ml.client.ReduceMin} generator extends
   * {@link com.ibm.wala.cast.python.ml.client.ReduceMax}, sharing the axis-collapse / keepdims
   * shape inference and input-dtype passthrough.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_min.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testReduceProd()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_prod.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testReduceLogSumExp()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testReduceAll()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_all.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * Tests that {@code tf.reduce_all} of a {@code float32} input, passed by position, on which it
   * raises, is no tensor (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAllFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_all_float.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_any} of an {@code int32} input, passed by position, on which it
   * raises, is no tensor (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAnyInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_any_int.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.math.reduce_all} of an {@code int64} input, passed by keyword, on which it
   * raises, is no tensor (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAllInt64Keyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_all_int64_keyword.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.math.reduce_any} of a {@code float32} input, passed by position with
   * {@code axis} by keyword, on which it raises, is no tensor (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAnyFloatMixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_any_float_mixed.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that of an input that may be {@code bool} or {@code float32}, only the {@code bool}
   * member gives a {@code tf.reduce_all} result (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAllBoolOrFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_all_bool_or_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * Tests that {@code tf.reduce_any} of a Python list of {@code bool} values is a {@code bool}
   * scalar (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAnyList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_any_list.py", "consume", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * Tests that {@code tf.reduce_all} of a comparison's {@code bool} result reduces it along {@code
   * axis} (wala/ML#1560).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceAllComparison()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_all_comparison.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 3))));
  }

  /**
   * A {@code tf.reduce_all} over an input the analysis can't read is a {@code bool} tensor, as any
   * input the operation accepts is {@code bool} (wala/ML#1560).
   */
  @Test
  public void testReduceAllUnreadInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_all_unread_input.py",
        "consume_all",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_BOOL)));
  }

  /** The same for {@code tf.math.reduce_any}, with its input passed by keyword (wala/ML#1560). */
  @Test
  public void testReduceAnyUnreadInputKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_all_unread_input.py",
        "consume_any",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_BOOL)));
  }

  @Test
  public void testReduceMean2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceMean3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceMean4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_kwargs.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceMean5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_kwargs.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceMean6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_kwargs.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  @Test
  public void testReduceMean7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_kwargs.py", "i", 1, 1, Map.of(2, Set.of(TENSOR_2_1_FLOAT32)));
  }

  @Test
  public void testReduceMean8()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_kwargs.py", "j", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Tests that the mean of an {@code int32} tensor keeps {@code int32}, as TensorFlow truncates
   * rather than promoting it to a float (wala/ML#1556).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMeanInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_int.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Tests that the mean of an {@code int64} tensor along an axis keeps {@code int64}
   * (wala/ML#1556).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMeanInt64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_int64.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /**
   * Tests that {@code tf.reduce_mean} of a {@code bool} input, on which it raises, is no tensor
   * (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMeanBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_mean_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_sum} of a {@code bool} input, on which it raises, is no tensor
   * (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceSumBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_max} of a {@code bool} input, on which it raises, is no tensor
   * (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMaxBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_max_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_min} of a {@code bool} input, on which it raises, is no tensor
   * (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceMinBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_min_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_prod} of a {@code bool} input, on which it raises, is no tensor
   * (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceProdBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_prod_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of a {@code bool} input, on which it raises, is no
   * tensor (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpBool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_bool.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of an {@code int32} input, passed by position, on which
   * it raises, is no tensor (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_int.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of an {@code int64} input, passed by keyword, on which
   * it raises, is no tensor (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpInt64Keyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_int64_keyword.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of a {@code uint8} input, passed by position with {@code
   * axis} by keyword, on which it raises, is no tensor (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpUint8Mixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_uint8_mixed.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of a {@code complex64} input, on which it raises, is no
   * tensor (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpComplex64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_complex64.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} of a {@code complex128} input, on which it raises, is no
   * tensor (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpComplex128()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_logsumexp_complex128.py", "consume", 0, 0, Map.of());
  }

  /**
   * Tests that {@code tf.reduce_logsumexp} keeps a {@code float64} input's dtype (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpFloat64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_logsumexp_float64.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2))));
  }

  /**
   * Tests that of an input that may be {@code float32} or {@code int32}, only the {@code float32}
   * member gives a {@code tf.reduce_logsumexp} result (wala/ML#1559).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceLogSumExpIntOrFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_logsumexp_int_or_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Tests that of an input that may be {@code float32} or {@code bool}, only the {@code float32}
   * member gives a {@code tf.reduce_sum} result (wala/ML#1557).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReduceSumBoolOrFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_sum_bool_or_float.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testReduceSum()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Guards that {@code tf.reduce_sum} preserves an integer input's dtype rather than promoting it
   * to {@code float32}. Previously the {@code Reduce*} ops inherited {@code ReduceMean}'s integer
   * promotion via {@code extends ReduceMean}, so {@code reduce_sum} of an {@code int32} was
   * mistyped {@code float32}. Fixed by the {@code Reduction}-base hierarchy (wala/ML#514); the
   * promotion itself was wrong for the mean too (wala/ML#1556).
   */
  @Test
  public void testReduceSumInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_int.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Verifies that {@code tf.math.argmax(x, axis=0)} routes through the dedicated {@link
   * com.ibm.wala.cast.python.ml.client.Argmax} generator and emits the precise {@code int64} dtype
   * (the TF default for argmax indices) and the precise {@code (3,)} shape ({@code (2, 3)} with
   * {@code axis=0} removed). Shape precision was unblocked by wala/ML#530.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmax()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_argmax.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_INT64)));
  }

  /**
   * Counterpart of {@link #testArgmax()} for {@code tf.math.argmin}. Same semantics: dtype defaults
   * to {@code int64} (overridable via {@code output_type}, see {@link #testArgminOutputType()}),
   * and shape is the precise {@code (3,)} ({@code (2, 3)} with {@code axis=0} removed), unblocked
   * by wala/ML#530. See {@link com.ibm.wala.cast.python.ml.client.Argmin}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_argmin.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_INT64)));
  }

  /**
   * Verifies that {@code tf.math.argmax(x, axis=0, output_type=tf.int32)} honors the explicit
   * {@code output_type} override and emits an {@code int32}-dtype tensor instead of the {@code
   * int64} default. Exercises the dtype-arg dispatch path on {@link
   * com.ibm.wala.cast.python.ml.client.Argmax} after the wala/ML#463 fix. The fixture's sink {@code
   * f(x, y)} has two parameters so that each tensor's inferred type can be checked independently.
   * The result {@code y} (vn=3) has the precise {@code (3,) int32} shape ({@code (2, 3)} with
   * {@code axis=0} removed), unblocked by wala/ML#530.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmaxOutputType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmax_output_type.py",
        "f",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_3_FLOAT32),
            3, Set.of(TENSOR_3_INT32)));
  }

  /**
   * Like {@link #testArgmaxOutputType()} but passes {@code output_type} positionally ({@code
   * tf.math.argmax(x, 0, tf.int32)}). Shape inference must not misread the positional {@code
   * output_type} argument as {@link com.ibm.wala.cast.python.ml.client.ReduceMean}'s {@code
   * keepdims} (they share positional index 2); the result {@code y} (vn=3) is the precise {@code
   * (3,) int32}, not a {@code keepdims=true} union (e.g. {@code (1, 3)}). Regression guard for the
   * {@code getKeepDimsValues} override on {@link com.ibm.wala.cast.python.ml.client.Argmax}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmaxOutputTypePositional()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmax_output_type_positional.py",
        "f",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_3_FLOAT32),
            3, Set.of(TENSOR_3_INT32)));
  }

  /**
   * Tests that {@code tf.math.argmax} resolves its input when passed by keyword ({@code
   * tf.math.argmax(input=x, axis=0)}). {@link com.ibm.wala.cast.python.ml.client.Argmax} delegates
   * shape inference to {@link com.ibm.wala.cast.python.ml.client.ReduceMean}, whose input parameter
   * is named {@code input_tensor}; argmax's is named {@code input}, so without overriding the
   * input-parameter name the keyword lookup fails and shape inference throws {@code
   * IllegalStateException}. The result {@code y} (vn=3) is the precise {@code (3,) int64}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmaxInputKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmax_input_keyword.py",
        "f",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_3_FLOAT32),
            3, Set.of(TENSOR_3_INT64)));
  }

  /**
   * Counterpart of {@link #testArgmaxOutputType()} for {@code tf.math.argmin}. Same dispatch path
   * via the inherited {@link com.ibm.wala.cast.python.ml.client.Argmin} extends {@link
   * com.ibm.wala.cast.python.ml.client.Argmax} relationship; the result {@code y} (vn=3) has the
   * precise {@code (3,) int32} shape, unblocked by wala/ML#530.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgminOutputType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmin_output_type.py",
        "f",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_3_FLOAT32),
            3, Set.of(TENSOR_3_INT32)));
  }

  /**
   * Companion to {@link #testArgmaxOutputType()} that exercises the *single-parameter sink, two
   * call sites* shape: {@code def f(a): ...; f(x); f(y)}. Parameter {@code a} should union {@code
   * x}'s and {@code y}'s tensor types across the two call sites &mdash; verifies that the {@code
   * output_type=tf.int32} override on {@code y} survives the second sink call rather than being
   * clobbered by the {@code int64} default. The {@code y} contribution to the union is the precise
   * {@code (3,) int32} shape, unblocked by wala/ML#530.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgmaxOutputTypeDoubleSink()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmax_output_type_double_sink.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_3_INT32)));
  }

  /**
   * Counterpart of {@link #testArgmaxOutputTypeDoubleSink()} for {@code tf.math.argmin}; the {@code
   * y} contribution to the union is the precise {@code (3,) int32} shape, unblocked by wala/ML#530.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testArgminOutputTypeDoubleSink()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_argmin_output_type_double_sink.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_3_INT32)));
  }

  @Test
  public void testReduceSum2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceSum3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceSum4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_kwargs.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceSum5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_kwargs.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testReduceSum6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_kwargs.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * Exercises the {@code tf.math.reduce_sum} (ref="math") binding via {@code
   * tf.math.reduce_sum(input_tensor=x, axis=1, keepdims=True)}.
   */
  @Test
  public void testReduceSum7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_kwargs.py", "i", 1, 1, Map.of(2, Set.of(TENSOR_2_1_FLOAT32)));
  }

  @Test
  public void testReduceSum8()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_sum_kwargs.py", "j", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Pure passthrough on {@code x}. See {@link com.ibm.wala.cast.python.ml.client.Ceil}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCeil()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ceil.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Companion to {@link #testCeil} that exercises the {@code x} side of the fixture (the input to
   * {@code tf.math.ceil}, asserted at the second sink {@code g(x)}). Combined with {@link
   * #testCeil} (the {@code y} side, the {@code ceil} output), this covers both ends of the
   * passthrough.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCeilInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ceil.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Keyword-argument variant of {@link #testCeil}: {@code tf.math.ceil(x=x)}. Exercises the keyword
   * arg-resolution path on the {@code PassThroughUnaryTensorGenerator} base.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCeilKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ceil_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Companion to {@link #testCeilKw} that exercises the {@code x} side of the keyword-arg fixture.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCeilKwInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ceil_kw.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * 2-arg-sink variant of {@link #testCeil}: same input and op, but with one combined sink {@code
   * f(y, x)} instead of two separate single-arg sinks {@code f(y); g(x)}. This is the same shape as
   * the wala/ML#495 multi-tensor-sink pattern; the difference is that #495 is specifically about
   * dataset-loader outputs (`fashion_mnist`/`cifar100`/etc.) flowing through {@link
   * com.ibm.wala.cast.python.ml.client.TensorGenerator#shapesFromSSAChain}'s fallback path. For
   * {@code ceil} on {@code tf.constant}, no fallback is involved, so the pattern works precisely
   * today &mdash; this test asserts the lattice-correct {@code (3,) float32} on both params and
   * stands as a canary: if #495 ever generalizes beyond dataset loaders to per-op generators, this
   * test will start failing.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCeilPair()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ceil_pair.py",
        "f",
        2,
        2,
        Map.of(2, Set.of(TENSOR_3_FLOAT32), 3, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * Guards the {@code k}-default path of the top_k composer (<a
   * href="https://github.com/wala/ML/issues/609">wala/ML#609</a>): with {@code k} omitted it
   * defaults to {@code 1}, so {@code values} of a {@code (4,)} input is {@code (1,)} float32.
   */
  @Test
  public void testTopkDefaultK()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_topk_default_k.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_1_FLOAT32)));
  }

  /**
   * Guards the non-constant-{@code k} path of the top_k composer (<a
   * href="https://github.com/wala/ML/issues/609">wala/ML#609</a>): when {@code k} is not a
   * resolvable integer constant (here from {@code json.loads}), the last axis of {@code
   * input.shape[:-1] + (k,)} is unknown but the rank is not. The input is rank 1, so {@code values}
   * is rank 1 with an {@link UnresolvedDim} extent — a fixed runtime integer the analysis could not
   * compute (wala/ML#721), since a {@code json.loads} result is not a tensor and carries no {@code
   * None}-evidence.
   *
   * <p>This assertion was changed from ⊤ (the previous "degrade rather than guess" reading). #609's
   * refusal is about the VALUE of {@code k}; preserving {@code input.shape[:-1]} guesses nothing —
   * it asserts only the input's rank, which the analysis holds, and marks the last axis unknown.
   * Dropping the rank discarded a fact to avoid asserting a different one, and being strictly more
   * permissive than ⊤ it can reject no caller that ⊤ accepted.
   */
  @Test
  public void testTopkNonConstantK()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_topk_nonconstant_k.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * The top_k input is an elementwise binop (`logits + labels * MAX_FLOAT`), whose result is
   * overlay-resolved and carries no points-to allocation at the synthetic top_k node. The input
   * shape is read in the caller's frame (wala/ML#718) rather than from the empty points-to set, so
   * the rank survives and {@code indices} composes to {@code (2, Dynamic)} int32 — the corpus form
   * of the row (a plain-local input does not exercise this empty-substrate path).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testTopkBinopInputIndices() throws Exception {
    test(
        "tf2_test_topk_binop_input.py",
        "consume_indices",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * The {@code values} companion of {@link #testTopkBinopInputIndices()}: same shape {@code (2,
   * Dynamic)}, with the binop input's float32 dtype also read in the caller's frame.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testTopkBinopInputValues() throws Exception {
    test(
        "tf2_test_topk_binop_input.py",
        "consume_values",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * Guards the unknown-input-shape path of the top_k composer (<a
   * href="https://github.com/wala/ML/issues/609">wala/ML#609</a>): when the input tensor's shape is
   * ⊤ (here {@code tf.ones(json.loads(...))}), {@code input.shape[:-1] + (k,)} can't be composed
   * and the result degrades to ⊤. The dtype stays precise (float32).
   */
  @Test
  public void testTopkUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_topk_unknown_input.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Guards the top_k output-shape composer (<a href="https://github.com/wala/ML/issues/609">
   * wala/ML#609</a>): {@code values, indices = tf.math.top_k(x, k=2)} on a {@code (5,)} input
   * yields {@code values} of shape {@code (2,)} float32, composed as {@code input.shape[:-1] +
   * (k,)} by {@link com.ibm.wala.cast.python.ml.client.TopK} rather than left at ⊤. Destructuring
   * (not the wala/ML#480 attribute-access path) gives the precise per-element type.
   */
  @Test
  public void testTopkShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_topk_shape.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/603">wala/ML#603</a>: slicing a
   * NamedTuple result ({@code tf.math.top_k}) walks an object catalog whose keys include the string
   * field aliases {@code values}/{@code indices} alongside the integer element indices. Those
   * non-integer keys must be filtered rather than crashing {@code getFieldIndex}; the slice then
   * recovers the element dtypes ({@code float32} values, {@code int32} indices). No {@code
   * read_data} is involved, so this is a case wala/ML#380 would not fix.
   *
   * <p>The composed {@code (k,) = (2,)} shape appears for both elements (the wala/ML#609 composer).
   * The named tuple is a tuple, so the slice reads no shape of its own: it once read the tuple as
   * the stack of its elements and added a ⊤ component for each, which wala/ML#1121 drops, leaving
   * the element types alone.
   *
   * <p>Also a regression guard for the receiver-to-result edge of a {@code slice} call
   * (wala/ML#916): the named tuple is a pass-through receiver, so its element types reach the slice
   * result only along the assignment-graph edge from the receiver, not through a shape pin. A slice
   * result supplied to the pointer analysis without that edge reads right at every pinned tensor
   * slice and loses these types, so this test failing while the tensor slice tests pass means that
   * edge is gone.
   */
  @Test
  public void testTopkSliceCatalog()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_topk_slice_catalog.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_2_INT32)));
  }

  /**
   * Pins the output type of {@code tf.math.unsorted_segment_sum} (wala/ML#570). The output dtype
   * inherits from the {@code data} input ({@code float32}); the shape is the concrete {@code (2,
   * 3)} — {@code [num_segments] ++ data.shape[segment_ids.ndim:]} with the static {@code
   * num_segments = 2}, rank-1 {@code segment_ids}, and {@code (3, 3)} {@code data} (wala/ML#582).
   * Verified via a {@code consume_sum} sink on the aggregation result.
   */
  @Test
  public void testUnsortedSegmentSum()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unsorted_segment.py", "consume_sum", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Pins the output type of {@code tf.math.unsorted_segment_max} (wala/ML#570). Same dtype-from-
   * {@code data} and static-{@code num_segments} {@code (2, 3)} shape recovery as {@link
   * #testUnsortedSegmentSum} (wala/ML#582).
   */
  @Test
  public void testUnsortedSegmentMax()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unsorted_segment.py", "consume_max", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Pins the output type of {@code tf.math.unsorted_segment_mean} (wala/ML#570). Same dtype-from-
   * {@code data} and static-{@code num_segments} {@code (2, 3)} shape recovery as {@link
   * #testUnsortedSegmentSum} (wala/ML#582).
   */
  @Test
  public void testUnsortedSegmentMean()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unsorted_segment.py",
        "consume_mean",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Tier-5 generator (wala/ML#449): {@code tf.math.top_k(input, k)}. Returns a {@code (values,
   * indices)} 2-tuple. The dedicated {@link com.ibm.wala.cast.python.ml.client.TopK} generator
   * implements {@link com.ibm.wala.cast.python.ml.client.TupleElementProvider} with per-index dtype
   * precision ({@code values} inherits input dtype; {@code indices} is fixed at {@code int32}), and
   * a named field read off the result, {@code result.values}, is the component at the position the
   * name stands for, as a destructuring read is (<a
   * href="https://github.com/wala/ML/issues/480">wala/ML#480</a>), so it is the {@code (2,)} values
   * of the input's dtype.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTopKValues()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_top_k.py", "f_values", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * Counterpart of {@link #testTopKValues()} for the {@code indices} element of {@code
   * tf.math.top_k}'s tuple result: the {@code (2,)} indices, of {@code int32} (wala/ML#480).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTopKIndices()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_top_k.py", "f_indices", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  /**
   * The tensor-{@code k} path of the top_k composer: {@code k = tf.minimum(..., tf.shape(x)[1])} is
   * a tensor, so it is not a resolvable constant, but the input is rank 2 and top_k's output is
   * {@code input.shape[:-1] + (k,)}. The rank is preserved and only the last axis is unknown;
   * because {@code k} is a tensor, TensorFlow's static shape reports {@code None} there, so it is
   * {@link DynamicDim} — {@code (2, Dynamic)} int32 for {@code indices}. This is the construct that
   * leaves a downstream parameter rankless when the rank is dropped instead (wala/ML#721,
   * wala/ML#609).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testTopkTensorKIndices() throws Exception {
    test(
        "tf2_test_topk_tensor_k.py",
        "consume_indices",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * The {@code values} companion of {@link #testTopkTensorKIndices()}: same shape {@code (2,
   * Dynamic)}, the input's float32 dtype.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testTopkTensorKValues() throws Exception {
    test(
        "tf2_test_topk_tensor_k.py",
        "consume_values",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * A reduction whose supplied {@code axis} holds a value the analysis cannot read: it is not the
   * omitted default, so the reduction does not collapse to a scalar. The axis may be a scalar or a
   * list, so the shape is unknown.
   */
  @Test
  public void testReduceSumComputedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_computed_axis.py",
        "consume_axis",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A reduction whose supplied {@code keepdims} holds a value the analysis cannot read: either
   * value is possible, so the reduced axis is both kept and dropped.
   */
  @Test
  public void testReduceSumComputedKeepDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_computed_axis.py",
        "consume_keep",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_2_1_FLOAT32)));
  }

  /** Control: a reduction with neither argument reduces every axis to a scalar. */
  @Test
  public void testReduceSumOmittedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_computed_axis.py",
        "consume_default",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A reduction with no {@code axis}, of an input whose shape is unknown, is a scalar: it reduces
   * every axis whatever the input's rank (wala/ML#1380).
   */
  @Test
  public void testReduceMaxUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_omitted",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /** As {@link #testReduceMaxUnknownInput()}, with {@code axis=None} supplied (wala/ML#1380). */
  @Test
  public void testReduceSumNoneAxisUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_none",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A reduction over every axis that keeps them has the input's rank, so it stays unknown for an
   * input of unknown shape (wala/ML#1380).
   */
  @Test
  public void testReduceMaxKeepDimsUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_keep",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A reduction over a given axis of an input of unknown shape has an unknown shape (wala/ML#1380).
   */
  @Test
  public void testReduceSumAxisUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_axis",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A supplied {@code axis} the analysis cannot read is not the omitted default and may be any
   * axis, so the reduction of an input of unknown shape stays unknown rather than a scalar
   * (wala/ML#1380).
   */
  @Test
  public void testReduceSumUnreadAxisUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_unread_axis",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A reduction with {@code keepdims} over an axis the analysis can't read keeps its input's rank,
   * with an axis of size {@code 1} kept and any other unresolved (wala/ML#1562).
   */
  @Test
  public void testReduceSumUnreadAxisKeepDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_keep",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(new NumericDim(1), UnresolvedDim.INSTANCE)))));
  }

  /**
   * The same with the input, {@code axis} and {@code keepdims} passed by keyword (wala/ML#1562).
   */
  @Test
  public void testReduceMeanUnreadAxisKeepDimsKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_keep_keyword",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * A list of axes with an entry the analysis can't read reduces the axes it surely names to {@code
   * 1} and leaves the rest unresolved (wala/ML#1562).
   */
  @Test
  public void testReduceSumUnreadAxisListKeepDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_list",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(new NumericDim(1), UnresolvedDim.INSTANCE)))));
  }

  /**
   * Without {@code keepdims}, a list of axes with an entry the analysis can't read gives an unknown
   * rank, not the reduction of the entries it reads (wala/ML#1562).
   */
  @Test
  public void testReduceSumUnreadAxisList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_list_no_keep",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A dynamic input axis stays dynamic under {@code keepdims} over an axis the analysis can't read
   * (wala/ML#1562).
   */
  @Test
  public void testReduceSumUnreadAxisKeepDimsDynamic()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_dynamic",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_UNRESOLVED_FLOAT32)));
  }

  /**
   * The same over a module global the analysis can't read, read inside a function (wala/ML#1565).
   */
  @Test
  public void testReduceSumUnreadGlobalAxisKeepDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unread_axis_keepdims.py",
        "consume_global",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * A reduction with {@code keepdims} over an axis list the analysis can't read keeps its rank, so
   * a subtraction that broadcasts it keeps its rank too (wala/ML#1562). Its unresolved axes meet
   * {@code 3} and {@code 5} in the broadcast, which reads them as unresolved.
   */
  @Test
  public void testReduceMeanUnreadAxisKeepDimsOperand()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // TODO: Expect `(1, 3, 5)` once https://github.com/wala/ML/issues/1548 is fixed.
    test(
        "tf2_test_reduce_unread_axis_keepdims_operand.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(1), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * A supplied {@code keepdims} the analysis cannot read may be true, so the reduction of an input
   * of unknown shape stays unknown rather than a scalar (wala/ML#1380).
   */
  @Test
  public void testReduceMaxUnreadKeepDimsUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_unread_keep",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * {@code argmax}'s omitted axis is axis 0, not every axis, so its result of an input of unknown
   * shape stays unknown rather than a scalar (wala/ML#1380).
   */
  @Test
  public void testArgmaxUnknownInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_unknown_input.py",
        "consume_argmax",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_INT64)));
  }

  /** {@code tf.math.is_nan} is a {@code bool} tensor of its argument's shape (wala/ML#1076). */
  @Test
  public void testIsNan()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reduce_any_is_nan.py", "nan_sink", 1, 1, Map.of(2, Set.of(TENSOR_2_2_BOOL)));
  }

  /**
   * {@code tf.reduce_any} reduces over every axis by default to a scalar {@code bool}, as {@code
   * tf.reduce_all} does in {@link #testReduceAllOfComparison()} (wala/ML#1076).
   */
  @Test
  public void testReduceAny()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_is_nan.py",
        "any_sink",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * The control for {@link #testIsNan()} and {@link #testReduceAny()}: the modeled {@code
   * tf.reduce_all} of a comparison is a scalar {@code bool}.
   */
  @Test
  public void testReduceAllOfComparison()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_is_nan.py",
        "all_sink",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * The {@code tf.math.reduce_any} spelling is the same function as {@code tf.reduce_any}. The
   * result is {@code bool} (wala/ML#1076).
   */
  @Test
  public void testReduceAnyMathAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "math_any_sink",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * {@code tf.reduce_any} over {@code axis=1} drops that axis. The result is {@code bool}
   * (wala/ML#1076).
   */
  @Test
  public void testReduceAnyKeywordAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "axis_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * {@code tf.reduce_any} reads a positional axis as the keyword one. The result is {@code bool}
   * (wala/ML#1076).
   */
  @Test
  public void testReduceAnyPositionalAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "positional_axis_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * {@code tf.reduce_any} counts a negative axis from the end. The result is {@code bool}
   * (wala/ML#1076).
   */
  @Test
  public void testReduceAnyNegativeAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "negative_axis_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * {@code tf.reduce_any} over a list of every axis is a scalar. The result is {@code bool}
   * (wala/ML#1076).
   */
  @Test
  public void testReduceAnyAxisList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "axis_list_sink",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * {@code tf.reduce_any} with {@code keepdims=True} keeps the reduced axis as {@code 1}. The
   * result is {@code bool} (wala/ML#1076).
   */
  @Test
  public void testReduceAnyKeepdims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "keepdims_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2, 1))));
  }

  /**
   * {@code tf.reduce_any} over every axis with {@code keepdims=True} keeps each as {@code 1}. The
   * result is {@code bool} (wala/ML#1076).
   */
  @Test
  public void testReduceAnyKeepdimsAllAxes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "keepdims_all_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 1, 1))));
  }

  /**
   * {@code tf.math.is_nan} is {@code bool} whatever its argument's floating dtype, here {@code
   * float64} (wala/ML#1076).
   */
  @Test
  public void testIsNanOfFloat64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_any_forms.py",
        "float64_nan_sink",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2, 3))));
  }

  /**
   * A reduction inside a function over a module global axis the analysis can't read reads the axis
   * as unreadable, as it does at module level, not as {@code None}: the module never binds the
   * global to {@code None} (wala/ML#1565).
   */
  @Test
  public void testReduceSumGlobalAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_unread",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /** The same with {@code axis} passed by keyword (wala/ML#1565). */
  @Test
  public void testReduceSumGlobalAxisKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_unread_keyword",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /** The same with every argument passed by keyword (wala/ML#1565). */
  @Test
  public void testReduceSumGlobalAxisAllKeywords()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_unread_all_keywords",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * Without {@code keepdims}, a module global axis the analysis can't read gives an unknown rank,
   * not a scalar (wala/ML#1565).
   */
  @Test
  public void testReduceSumGlobalAxisNoKeepDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_unread_reduced",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /** A module global axis bound to a {@code len} result the analysis can't read (wala/ML#1565). */
  @Test
  public void testReduceSumGlobalLengthAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_length",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /** A module global axis bound to a literal reduces that axis (wala/ML#1565). */
  @Test
  public void testReduceSumGlobalLiteralAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_literal",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(2), new NumericDim(1))))));
  }

  /**
   * A module global axis the module binds to {@code None} still reduces every axis (wala/ML#1565).
   */
  @Test
  public void testReduceSumGlobalNoneAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_none",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))))));
  }

  /**
   * A module global axis the module binds to {@code None} on one branch and to {@code 1} on the
   * other reads both (wala/ML#1565, wala/ML#1568).
   */
  @Test
  public void testReduceSumGlobalMaybeNoneAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_maybe_none",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(FLOAT_32, asList(new NumericDim(2), new NumericDim(1))))));
  }

  /**
   * Control: a module global axis the module binds to {@code 1} on one branch and to {@code None}
   * on the other, the order the constant folder already left unfolded, reads both (wala/ML#1568).
   */
  @Test
  public void testReduceSumGlobalMaybeNoneReversedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_maybe_none_reversed",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(FLOAT_32, asList(new NumericDim(2), new NumericDim(1))))));
  }

  /**
   * A module global axis the module binds to {@code None} on one branch and to a value the analysis
   * can't read on the other keeps the {@code None} the module binds (wala/ML#1565), beside the
   * reduction over an axis it can't read (wala/ML#1569).
   */
  @Test
  public void testReduceSumGlobalMaybeNoneUnreadAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_maybe_none_unread",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * A reduction with {@code keepdims} whose {@code axis}, passed by position, may be {@code None}
   * or a Python number the analysis can't read reads both the reduction over every axis and the
   * reduction over an axis it can't read (wala/ML#1569).
   */
  @Test
  public void testReduceSumNoneOrUnreadAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NONE_OR_UNREAD_AXIS_FILE,
        "consume_positional",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /** The same with the {@code axis} passed by keyword (wala/ML#1569). */
  @Test
  public void testReduceMaxNoneOrUnreadAxisKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NONE_OR_UNREAD_AXIS_FILE,
        "consume_keyword",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * The same with the input, {@code axis} and {@code keepdims} passed by keyword (wala/ML#1569).
   */
  @Test
  public void testReduceMeanNoneOrUnreadAxisAllKeywords()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NONE_OR_UNREAD_AXIS_FILE,
        "consume_all_keywords",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * Without {@code keepdims}, an {@code axis} that may be {@code None} or a Python number the
   * analysis can't read gives an unknown rank, not the scalar of the reduction over every axis
   * (wala/ML#1569).
   */
  @Test
  public void testReduceSumNoneOrUnreadAxisReduced()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NONE_OR_UNREAD_AXIS_FILE,
        "consume_reduced",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * An {@code argmax} whose {@code axis} may be {@code None} or a Python number the analysis can't
   * read gives an unknown rank, not the reduction over axis {@code 0} alone (wala/ML#1569).
   */
  @Test
  public void testArgmaxNoneOrUnreadAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        NONE_OR_UNREAD_AXIS_FILE,
        "consume_argmax",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_INT64)));
  }

  /**
   * A module global axis the module binds by a conditional expression to {@code None} or {@code 1}
   * reads both (wala/ML#1565).
   */
  @Test
  public void testReduceSumGlobalMaybeNoneExpressionAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reduce_global_axis.py",
        "consume_maybe_none_expression",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(new NumericDim(1), new NumericDim(1))),
                new TensorType(FLOAT_32, asList(new NumericDim(2), new NumericDim(1))))));
  }
}
