package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.COMPLEX_128;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.COMPLEX_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.STRING;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_0_0_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_5_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_INT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_2_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_3_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_BOOL;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_INT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_INT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_60000_28_28_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_INT32_UNKNOWN_SHAPE;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_NONE_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_NONE_32_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_NONE_NONE_STRING;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32;
import static java.util.Arrays.asList;
import static java.util.Collections.emptyList;

import com.ibm.wala.cast.python.ml.client.Constant;
import com.ibm.wala.cast.python.ml.client.Linspace;
import com.ibm.wala.cast.python.ml.client.NpArray;
import com.ibm.wala.cast.python.ml.client.NpOnes;
import com.ibm.wala.cast.python.ml.client.NpZeros;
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
 * Tests of tensor-constructor shape and dtype inference ({@code tf.ones}/{@code zeros}/{@code
 * eye}/{@code range}/{@code fill}/{@code one_hot}/{@code constant}/{@code convert_to_tensor}/{@code
 * tf.keras.Input}/{@code np.*}), carved from the {@code TestTensorflow2Model} monolith
 * (wala/ML#635); the assertions are verbatim.
 */
public class TestConstructors extends AbstractTensorTest {

  /**
   * Isolating regression guard for the {@code numpy → tf.constant} dtype/shape bridge (<a
   * href="https://github.com/wala/ML/issues/539">wala/ML#539</a>), surfaced from {@link
   * #testMultilayerPerceptron}. {@code consume(x)} where {@code x = tf.constant(np.ones((2, 3),
   * dtype=np.float32))} infers {@code (2, 3) float32}: {@code np.ones} is now modeled (see {@link
   * NpOnes}), so {@link Constant} recovers the numpy producer's shape and dtype through the value
   * argument rather than falling back to {@code ⊤ shape / UNKNOWN dtype}.
   */
  @Test
  public void testConstantFromNumpy()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_constant_from_numpy.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Companion to {@link #testConstantFromNumpy} for the {@code np.zeros → tf.constant} bridge:
   * {@code consume(x)} where {@code x = tf.constant(np.zeros((2, 3), dtype=np.int32))} infers
   * {@code (2, 3) int32}. Exercises {@link NpZeros} via the {@code createManualGenerator} recovery
   * path (symmetric to the {@code np.ones} bridge in {@link #testMultilayerPerceptron}, but with a
   * non-float dtype). Positive regression guard for wala/ML#539.
   */
  @Test
  public void testConstantFromNpZeros()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_from_np_zeros.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  @Test
  public void testZerosLikeTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_zeros_like_tensor.py", "func2", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testInputWithBatchSize()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t1 = TensorType.of(FLOAT_32, 16, 32);
    TensorType t2 = TensorType.of(FLOAT_32, 5, 10, 10);
    TensorType t3 = new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(5)));

    test(
        "tf2_test_input_batch_size.py",
        "check_input",
        3,
        3,
        Map.of(2, Set.of(t1), 3, Set.of(t2), 4, Set.of(t3)));
  }

  @Test
  public void testInputInt32()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t1 = TensorType.of(INT_32, 32, 10);
    TensorType t2 = TensorType.of(INT_32, 8, 5, 5);

    test("tf2_test_input_int32.py", "check_input", 2, 2, Map.of(2, Set.of(t1), 3, Set.of(t2)));
  }

  @Test
  public void testInputMixedArgs()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // input1: shape=(32, 10), dtype=int32
    TensorType t1 = TensorType.of(INT_32, 32, 10);
    // input2: shape=(16, 5, 5), dtype=float32
    TensorType t2 = TensorType.of(FLOAT_32, 16, 5, 5);
    // input3: shape=(None, 20), dtype=int32
    TensorType t3 = new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(20)));

    test(
        "tf2_test_input_mixed_args.py",
        "check_input",
        3,
        3,
        Map.of(2, Set.of(t1), 3, Set.of(t2), 4, Set.of(t3)));
  }

  /**
   * The `tensor` parameter wraps an existing tensor, so the result takes that tensor's shape and
   * dtype verbatim, with no batch dimension prepended (wala/ML#617).
   */
  @Test
  public void testInputTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t = TensorType.of(FLOAT_32, 2, 3);

    test("tf2_test_input_tensor_kw.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
    test("tf2_test_input_tensor_pos.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
  }

  /**
   * A ragged `Input` has the same tracked shape and dtype as a dense one, so the `ragged` parameter
   * is modeled by treating it as transparent to shape and dtype inference (wala/ML#617).
   */
  @Test
  public void testInputRagged()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t = new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(10)));

    test("tf2_test_input_ragged_kw.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
  }

  /**
   * The `type_spec` parameter supplies the full type, so the result takes the spec's shape and
   * dtype verbatim, with no batch dimension prepended (wala/ML#617).
   */
  @Test
  public void testInputTypeSpec()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t = new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(4)));

    test("tf2_test_input_type_spec_kw.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
  }

  /**
   * A sparse `Input` has the same logical shape and dtype as a dense one, so the `sparse` parameter
   * is modeled by treating it as transparent to shape and dtype inference (wala/ML#616).
   */
  @Test
  public void testInputSparse()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t = new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(10)));

    test("tf2_test_input_sparse_kw.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
    test("tf2_test_input_sparse_pos.py", "check_input", 1, 1, Map.of(2, Set.of(t)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/598">wala/ML#598</a>: a bare
   * {@code numpy.array} value propagates its {@code TensorType} to a callee parameter. The issue's
   * reproducer; {@code f}'s parameter types to {@code (3,)} {@code float64}: {@code NpArray} infers
   * the list-literal shape, and the dtype from numpy's promotion of the Python float literals (<a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>). The runtime dtype is {@code
   * float64} (numpy promotes Python {@code float} to {@code float64}, not the {@code float32}
   * TF-literal convention).
   */
  @Test
  public void testNpArrayBareParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nparray_param.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the integer-promotion path of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: a bare {@code numpy.array} of
   * Python ints types to {@code (3,)} {@code int64}, because numpy promotes Python {@code int} to
   * {@code int64} (not the {@code int32} TF-literal convention).
   */
  @Test
  public void testNpArrayIntParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nparray_int_param.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 3))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the boolean path of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: an all-boolean literal array
   * types to {@code (2,)} {@code bool}.
   */
  @Test
  public void testNpArrayBoolParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nparray_bool_param.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the string path of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: an all-string literal array types
   * to {@code (2,)} {@code string} (a string leaf subsumes the array in numpy's promotion).
   */
  @Test
  public void testNpArrayStringParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_string_param.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(STRING, 2))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the nested-literal promotion path of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: a nested literal mixing ints and
   * a float promotes to {@code (2, 2)} {@code float64}, exercising the walk's descent through
   * nested lists and the float-over-int promotion.
   */
  @Test
  public void testNpArrayNestedParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_nested_param.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 2))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the complex path of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: an all-complex literal array
   * types to {@code (2,)} {@code complex128} (numpy promotes Python {@code complex} to {@code
   * complex128}).
   */
  @Test
  public void testNpArrayComplexParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_complex_param.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(COMPLEX_128, 2))));
  }

  /**
   * Companion to {@link #testNpArrayBareParam()} for the non-literal source of <a
   * href="https://github.com/wala/ML/issues/626">wala/ML#626</a>: when {@code x} is itself an
   * {@code np.ndarray} rather than a Python literal, numpy preserves the source's dtype. The
   * nested-array {@code (2,)} shape propagates through the outer {@code np.array} via the producer
   * registration (wala/ML#625), and the preserved {@code int64} dtype arrives through {@code
   * NpArray}'s dtype feed from the source argument's dataflow state (<a
   * href="https://github.com/wala/ML/issues/772">wala/ML#772</a>), lifting the former ⊤-dtype
   * floor.
   */
  @Test
  public void testNpArrayArraySource()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_array_source.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(new NumericDim(2))))));
  }

  /**
   * The corpus metrics-mask shape (<a href="https://github.com/wala/ML/issues/774">wala/ML#774</a>
   * and <a href="https://github.com/wala/ML/issues/775">wala/ML#775</a>): {@code np.zeros} feeds
   * {@code np.array} with an explicit {@code np.bool_} dtype, which overrides the source's dtype at
   * runtime. The wala/ML#774 decline correctly refused to borrow the operand's float64 while the
   * token was unresolvable; with the {@code bool_} token modeled and the scalar shape-argument form
   * parsed ({@code np.zeros(5)} allocates rank 1), both axes resolve exactly.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpArrayUnresolvableDtypeMask()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_bool_mask.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 5))));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/598">wala/ML#598</a>: the
   * {@code tf.constant}-wrapped {@code numpy.array} form also propagates to the callee parameter.
   * It currently types to {@code ⊤} unknown, coarser than the bare form's {@code (3,)} because
   * {@code tf.constant} drops the array shape.
   *
   * <p>The {@code numpy.array} producer registration (wala/ML#625) delivers the concrete type: the
   * wrapped array's {@code (3,)} shape survives {@code tf.constant}, and the dtype is numpy's
   * {@code float64} default for float literals.
   */
  @Test
  public void testNpArrayWrappedParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_nparray_wrapped_param.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/637">wala/ML#637</a>: a {@code
   * tf.constant} with an explicit {@code dtype=tf.complex64} types to {@code complex64} (now
   * modeled by the {@code DType} enum) rather than ⊤, so {@code consume}'s parameter is {@code
   * (2,)} complex64.
   */
  @Test
  public void testConstantComplex64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_complex64.py", "consume", 1, 1, Map.of(2, Set.of(TensorType.of(COMPLEX_64, 2))));
  }

  @Test
  public void testRange()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Regression test for wala/ML#451 (reproducer 3): each element {@code i} from {@code for i in
   * tf.range(...)} is a 0-D scalar int32 tensor. The receiving function {@code f}'s parameter must
   * be tensor-classified — never primitive-co-classified downstream. Differs from {@link
   * #testRange()} in being a stripped-down fixture that mirrors the issue body verbatim (no
   * intermediate {@code start}/{@code limit}/{@code delta} variables, no Python {@code assert}s
   * intervening between the {@code tf.range} call and the {@code for}-loop). Pre-fix, certain binop
   * sources at iteration time could shadow the element's tensor classification with spurious
   * primitive entries (the same {@link ElementWiseOperation} over-dispatch fixed by the binop
   * operand-tensor gate); the cleaner fixture here exercises that path directly.
   */
  @Test
  public void testRangeIterationElementType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_iter.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  @Test
  public void testRange2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range2.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  @Test
  public void testRange3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range3.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  @Test
  public void testRange4() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_range4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testRange5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * Regression test for wala/ML#492. When an explicit {@code dtype=} keyword is supplied to {@code
   * tf.range}, the analyzer honors it instead of defaulting to {@code int32}. {@code tf.range(0, 5,
   * dtype=tf.float32)} infers {@code float32} via {@link Range#getDTypes}'s dtype-arg dispatch.
   */
  @Test
  public void testRangeDType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_dtype.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /**
   * Companion to {@link #testRangeDType()} — explicit {@code dtype=tf.int64} should be honored (not
   * collapsed to the {@code int32} default). Pinpoints that the dtype-arg path resolves arbitrary
   * {@link com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType} values, not just {@code
   * float32}.
   */
  @Test
  public void testRangeDTypeInt64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_dtype_int64.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT64)));
  }

  /**
   * Companion to {@link #testRangeDType()} — 1-positional form {@code tf.range(limit, dtype=...)}.
   * Verifies that the dtype-arg dispatch fires regardless of how many positional args are present
   * (the {@link Range} class's call-string-based shape resolution is independent of dtype lookup).
   */
  @Test
  public void testRangeDType1Arg()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_dtype_1arg.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /**
   * Regression test for the implicit-dtype path of {@link Range}: when no explicit {@code dtype} is
   * supplied but the {@code start}/{@code limit}/{@code delta} arguments are {@code float}-typed,
   * TF promotes the output to {@code float32} at runtime. {@link Range#getDefaultDTypes} now
   * derives its result from the numeric argument types, matching that promotion. Fix for <a
   * href="https://github.com/wala/ML/issues/492">wala/ML#492</a>.
   */
  @Test
  public void testRangeFloatArgs()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_float_args.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  @Test
  public void testConvertToTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  @Test
  public void testConvertToTensor2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testConvertToTensor3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  /**
   * Pins the {@code tf.range} arm of the dimension-provenance split (wala/ML#721): a
   * configuration-sourced limit (an environment read the analysis cannot fold) types the rank-1
   * length as {@link UnresolvedDim} — a fixed runtime size of unknown value — not {@link
   * DynamicDim}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRangeUnresolved()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_range_unresolved.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  @Test
  public void testConvertToTensor4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testConvertToTensor5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testConvertToTensor6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor6.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testConvertToTensor7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor7.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testConvertToTensor8()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor8.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  @Test
  public void testConvertToTensor9()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor9.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testConvertToTensor10()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor10.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  @Test
  public void testConvertToTensor11()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor11.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  @Test
  public void testConvertToTensor12()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor12.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  @Test
  public void testOneHot()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testOneHot2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testOneHot3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot6.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot7.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testOneHot8()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot8.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot9()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot9.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testOneHot10()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot10.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testOneHot11()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot11.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot12()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot12.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot13()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot13.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_INT32)));
  }

  @Test
  public void testOneHot14()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot14.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  @Test
  public void testOneHot15()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot15.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  @Test
  public void testOneHot16()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot16.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  @Test
  public void testOneHot17()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot17.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testOneHot18()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot18.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_5_3_FLOAT32)));
  }

  @Test
  public void testOneHot19()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // Fixed by handling `CONSTANT_OP_CONSTANT`.
    test("tf2_test_one_hot19.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
    test("tf2_test_one_hot19.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_5_3_FLOAT32)));
  }

  @Test
  public void testOneHot20()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_one_hot20.py",
        "test",
        4,
        4,
        Map.of(
            2, Set.of(TENSOR_3_3_FLOAT32),
            3, Set.of(TENSOR_3_3_INT32),
            4, Set.of(TENSOR_3_3_FLOAT32),
            5, Set.of(TENSOR_3_3_FLOAT32)));
  }

  /**
   * A {@code depth} whose points-to set holds None beside an integer reads the integer's extent.
   * TensorFlow raises on a None depth, so that member is a value no execution reaching the call
   * holds; before this the generator threw on it and aborted the analysis (wala/ML#1047, where the
   * class-method dispatch first reached such a call).
   */
  @Test
  public void testOneHot21()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_one_hot21.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_3_FLOAT32)));
  }

  @Test
  public void testEye()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testEye2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testEye3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testEye4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_2_FLOAT32)));
  }

  @Test
  public void testEye5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_2_3_FLOAT32)));
  }

  @Test
  public void testEye6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye6.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_2_2_3_FLOAT32)));
  }

  @Test
  public void testFillKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_fill_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  @Test
  public void testFillMixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_fill_mixed.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testRangeStartLimitKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_start_limit_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  @Test
  public void testRange1PosLimitDeltaKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_1_pos_limit_delta_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  @Test
  public void testRange1PosDeltaKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {

    test("tf2_test_range_1_pos_delta_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_1_INT32)));
  }

  @Test
  public void testRangeStartDeltaKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_start_delta_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  @Test
  public void testRangeStartKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_start_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  @Test
  public void testRangeKw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_kw.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  @Test
  public void testRangeMixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_range_mixed.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  @Test
  public void testInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_input.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_NONE_32_FLOAT32)));
  }

  @Test
  public void testInput2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_input2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_NONE_NONE_STRING)));
  }

  /**
   * Regression guard for wala/ML#355: when the {@code shape} argument to {@code tf.keras.Input} is
   * unresolvable from the static analyzer's perspective (here, sourced from {@code json.loads},
   * which Ariadne does not model), {@code Input.getDefaultShapes} must return {@code null} (⊤,
   * tensor with unknown shape) rather than {@code Collections.emptySet()} (⊥, not a tensor). The ⊥
   * return previously made the call's result silently disappear from the tensor analysis despite
   * being a tensor at runtime; the fix in ponder-lab/ML@078208f6 restores ⊤ propagation, so the
   * call site is recognized as a tensor with concrete dtype but unknown shape.
   */
  @Test
  public void testInputUnresolvableShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_input_unresolvable_shape.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/604">wala/ML#604</a>: when an
   * allocator's {@code shape} argument is unresolvable (here {@code tf.zeros(json.loads(...))},
   * whose source Ariadne does not model), {@code TensorTypeAllocator.getDefaultShapes} must return
   * {@code null} (⊤, tensor with unknown shape) rather than throwing {@code
   * UnsupportedOperationException}, which previously aborted the whole analysis. Recovering the
   * content-dependent shape itself is the user-annotation problem tracked by wala/ML#370; this
   * guard only pins the non-crashing ⊤ floor.
   */
  @Test
  public void testZerosUnresolvableShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_unresolvable_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  @Test
  public void testConvertToTensor13()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convert_to_tensor13.py",
        "test",
        3,
        3,
        Map.of(
            2, Set.of(TENSOR_3_FLOAT32),
            3, Set.of(TENSOR_2_2_INT32),
            4, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * A value typed only by dataflow keeps its type through a summary routed through {@code
   * tf.convert_to_tensor}: {@code tf.tanh} of a Keras layer's call result reads the layer's {@code
   * (2, 3) float32} alone, with no wholly-unknown member beside it (wala/ML#947).
   */
  @Test
  public void testConvertToTensor14()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor14.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * The direct counterpart of {@link #testConvertToTensor14()}: {@code tf.convert_to_tensor} of a
   * Keras layer's call result, with no {@code dtype} argument, reads the layer's {@code (2, 3)
   * float32} alone (wala/ML#947).
   */
  @Test
  public void testConvertToTensor14Direct()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor14.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * The decline of {@link #testConvertToTensor14Direct()}: with a {@code dtype} argument the
   * conversion's feed is withheld, since the result's dtype is then the argument's and not the
   * value's (wala/ML#947). The seed takes its {@code float32} from the argument and its {@code (2,
   * 3)} from the value, so it agrees with the pass-through edge. Pinned so a change to that decline
   * is visible rather than silent.
   */
  @Test
  public void testConvertToTensor14Dtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_convert_to_tensor14.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testEye7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_eye7.py",
        "test",
        3,
        3,
        Map.of(
            2, Set.of(TENSOR_2_3_INT32),
            3, Set.of(TENSOR_3_3_FLOAT32),
            4, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Guards function-style {@code np.array(x, dtype)} shape-preservation. Mirrors {@link
   * #testAstype}'s shape/dtype contract but through the function-call path rather than the
   * method-call path: {@code np.array(x_train, np.float32)} should yield a tensor with {@code
   * x_train}'s shape {@code (60000, 28, 28)} and dtype {@code float32}.
   *
   * <p>Positive regression guard for wala/ML#404: {@code np.array} is modeled in {@code numpy.xml}
   * as a {@code Lnumpy/array} class whose {@code do} method returns a fresh {@code Lnumpy/ndarray},
   * and {@link NpArray} reads shape from arg 0 ({@code x}) and dtype from arg 1 ({@code dtype}).
   */
  @Test
  public void testNpArrayPreservesShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_preserves_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_60000_28_28_FLOAT32)));
  }

  /**
   * An {@code np.array} of a list whose elements are assigned in a {@code try} whose bare {@code
   * except} continues the loop. The exception reaches the list's points-to set as a key with no
   * allocation site, and the type feed of {@link NpArray} threw on it outside the worklist
   * resolver, so the analysis failed (wala/ML#1357). The result's dtype is the {@code "float32"}
   * argument's.
   *
   * <p>TODO: wala/ML#1477, expecting {@code [Unresolved, 10] of float32}: the appended value is
   * scaled by {@code np.abs(data).max()}, whose summaries are missing.
   */
  @Test
  public void testNpArrayExceptContinue()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_except_continue.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * An {@code np.array} of a list a loop grows with {@code append}, each element of shape {@code
   * (10,)}: the result's leading axis is the number appended, a count the analysis does not
   * compute, and its trailing axis is the elements' (wala/ML#1358).
   */
  @Test
  public void testNpArrayAppended()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_appended.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_10_FLOAT32)));
  }

  /**
   * As {@link #testNpArrayAppended()}, each element appended a list display of four numbers, so the
   * result is {@code (n, 4)} (wala/ML#1358).
   */
  @Test
  public void testNpArrayAppendedRows()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_appended_rows.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_4_FLOAT32)));
  }

  /**
   * An {@code np.array} of an ndarray's {@code shape}, a tuple of one Python int per axis, is as
   * long as the array's rank (wala/ML#1478).
   */
  @Test
  public void testNpArrayShapeTuple()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_array_shape_tuple.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * An {@code np.array} of a concatenation of ndarrays' {@code shape}s is as long as their ranks'
   * sum: a {@code shape} forces the concatenation's rank as a literal of scalars does
   * (wala/ML#1478).
   */
  @Test
  public void testNpArrayShapeConcat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_shape_concat.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 6))));
  }

  /**
   * An image's metadata, an {@code np.array} of a concatenation of the shape tuples a helper is
   * passed and of {@code tuple} calls on one-element lists, is a vector of unresolved length: a
   * {@code tuple} of a literal, and a concatenation with one, force the rank as the literal does
   * (wala/ML#1478).
   */
  @Test
  public void testNpArrayImageMeta()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_image_meta.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /**
   * An {@code np.array} of a {@code tuple} copied from a one-element list of a number computed from
   * an array's height is a vector: the copy holds the number, a Python float of unknown value,
   * without a position, so the length is unresolved (wala/ML#1478).
   */
  @Test
  public void testNpArrayCopiedNumber()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_copied_number.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /**
   * An {@code np.array} of a one-element list of a number computed from an array's height is a
   * vector of one element (wala/ML#1478).
   */
  @Test
  public void testNpArrayListedNumber()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_listed_number.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_1_FLOAT32)));
  }

  /**
   * An image's metadata built from the shape tuples a {@code dict} copy holds and from the scale
   * factor a rescale computes from the image's height and width is a vector of unresolved length
   * (wala/ML#1478).
   */
  @Test
  public void testNpArrayImageMetaRescaled()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_image_meta_rescaled.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /**
   * A slice of an ndarray's {@code shape} is a tuple of Python ints, not a tensor: only an array
   * built of the {@code shape} or a concatenation with it reads its length, so a function the slice
   * is passed to has no tensor parameter (wala/ML#1478).
   */
  @Test
  public void testArrayShapeSliceParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_array_shape_slice_parameter.py", "consume", 0, 0, Map.of());
  }

  /** Control: an {@code np.array} of a repetition, whose length is not counted (wala/ML#960). */
  @Test
  public void testNpArrayRepetition()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_repetition.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Control: an {@code np.array} of a concatenation with a list of unknown length is a vector of
   * unresolved length (wala/ML#907, wala/ML#1478).
   */
  @Test
  public void testNpArrayConcatAppended()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_array_concat_appended.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT32)));
  }

  /**
   * As {@link #testNpArrayExceptContinue()}, through a NumPy function built on {@code np.array}:
   * the dtype read of its argument, which its type feed declares from, threw on the exception's key
   * (wala/ML#1357). The read takes the exception as a member of unknown dtype.
   *
   * <p>TODO: wala/ML#1359, expecting {@code [Unresolved] of float64} alone.
   */
  @Test
  public void testNpRepeatExceptContinue()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_repeat_except_continue.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_FLOAT64, TENSOR_UNRESOLVED_UNKNOWN_DTYPE)));
  }

  /**
   * Pins {@link NpOnes} directly (isolated from the {@code tf.constant} bridge of {@link
   * #testConstantFromNumpy}): {@code consume_ones(x)} where {@code x = np.ones((2, 3),
   * dtype=np.float32)} should yield {@code (2, 3) float32} &mdash; shape from the shape-tuple
   * argument, dtype from the explicit {@code dtype} argument. Positive regression guard for
   * wala/ML#539.
   */
  @Test
  public void testNpOnes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_ones_zeros.py", "consume_ones", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Pins {@link NpZeros} directly: {@code consume_zeros(x)} where {@code x = np.zeros((4,),
   * dtype=np.int64)} should yield {@code (4,) int64}. Companion to {@link #testNpOnes}; positive
   * regression guard for wala/ML#539.
   */
  @Test
  public void testNpZeros()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_ones_zeros.py", "consume_zeros", 1, 1, Map.of(2, Set.of(TENSOR_4_INT64)));
  }

  /**
   * Pins {@link NpOnes}'s default dtype: {@code consume_ones_default(x)} where {@code x =
   * np.ones((2, 3))} (no {@code dtype} argument) should yield {@code (2, 3) float64}, since NumPy
   * defaults to {@code float64} (unlike {@code tf.ones}, which defaults to {@code float32}). Guards
   * the {@code float64} default override in {@link NpOnes#getDefaultDTypes} for wala/ML#539.
   */
  @Test
  public void testNpOnesDefaultDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_ones_zeros.py",
        "consume_ones_default",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFull} with an explicit dtype: {@code
   * np.full([3], 7, dtype=np.int32)} yields {@code (3,) int32}, the shape from the shape argument
   * and the dtype from the {@code dtype} argument.
   */
  @Test
  public void testNpFull()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py",
        "consume_full_int32",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFull}'s fill-value dtype for a Python float:
   * {@code np.full((2, 3), 1.5)} yields {@code (2, 3) float64}, NumPy's dtype for a Python float.
   */
  @Test
  public void testNpFullFloatFill()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_full.py", "consume_full_float", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFull}'s fill-value dtype for a Python int:
   * {@code np.full([4], 2)} yields {@code (4,) int64}, not TensorFlow's {@code int32} literal
   * convention.
   */
  @Test
  public void testNpFullIntFill()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py",
        "consume_full_int",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 4))));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFull}'s fill-value dtype for a Python bool:
   * {@code np.full([2], True)} yields {@code (2,) bool}.
   */
  @Test
  public void testNpFullBoolFill()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py",
        "consume_full_bool",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 2))));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFull}'s fill-value dtype for a NumPy scalar:
   * {@code np.full([2], np.float32(1.0))} yields {@code (2,) float32}, the scalar's own dtype.
   */
  @Test
  public void testNpFullNumpyScalarFill()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py", "consume_full_np_scalar", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFullLike}: {@code np.full_like(arr, 0)} with
   * {@code arr} a {@code (2, 3) int32} array yields {@code (2, 3) int32}, the shape and the dtype
   * of {@code arr}.
   */
  @Test
  public void testNpFullLike()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_full.py", "consume_full_like", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * Pins that {@link com.ibm.wala.cast.python.ml.client.NpFullLike} takes its dtype from the
   * prototype, not the fill value: {@code np.full_like(arr, 0.5)} with {@code arr} an {@code int32}
   * array stays {@code (2, 3) int32}.
   */
  @Test
  public void testNpFullLikeFloatFill()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py",
        "consume_full_like_float_fill",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * Pins {@link com.ibm.wala.cast.python.ml.client.NpFullLike}'s {@code shape} argument: {@code
   * np.full_like(arr, 1, shape=(4,))} yields {@code (4,) int32}, the given shape with the
   * prototype's dtype.
   */
  @Test
  public void testNpFullLikeShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py",
        "consume_full_like_shape",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 4))));
  }

  /**
   * Pins a concatenation of {@code np.full} results: {@code np.concatenate([np.full([n], i,
   * dtype=np.int32), np.full([m], j, dtype=np.int32)])} with {@code n = 2} and {@code m = 3} yields
   * {@code (5,) int32}.
   */
  @Test
  public void testNpFullConcatenate()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_full.py", "consume_concat", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 5))));
  }

  /**
   * Guards {@code tf.fill}'s {@code .shape}-argument recovery (<a
   * href="https://github.com/wala/ML/issues/610">wala/ML#610</a>): {@code tf.fill(x.shape, 5.0)}
   * where {@code x} is {@code (2, 2)} yields {@code (2, 2) float32}. The {@code dims} argument is a
   * {@code .shape} property read with an empty points-to set, so resolution falls to {@link
   * com.ibm.wala.cast.python.ml.client.Fill#getDefaultShapes}, which recovers the source tensor's
   * shape rather than dropping to ⊤.
   */
  @Test
  public void testFillShapeArg()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_fill_shape_arg.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/606">wala/ML#606</a>: when
   * {@code tf.fill}'s {@code dims} argument is unresolvable (here from {@code json.loads}), {@link
   * com.ibm.wala.cast.python.ml.client.Fill#getDefaultShapes} must return ⊤ rather than throwing
   * {@code UnsupportedOperationException}, which previously aborted the whole analysis. {@code
   * Fill} extends {@code Constant}, so the base allocator floor (wala/ML#604) doesn't cover it. The
   * result is ⊤-shape {@code int32} (the fill value's dtype).
   */
  @Test
  public void testFillUnresolvableDims()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_fill_unresolvable_dims.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_INT32_UNKNOWN_SHAPE)));
  }

  /**
   * Guards allocator-shape recovery from a {@code .shape} argument (<a
   * href="https://github.com/wala/ML/issues/604">wala/ML#604</a>): {@code tf.ones(x.shape)} where
   * {@code x} is {@code (2, 2)} yields {@code (2, 2) float32}. The shape argument is a {@code
   * .shape} property read with an empty points-to set, so resolution falls to {@link
   * com.ibm.wala.cast.python.ml.client.TensorTypeAllocator#getDefaultShapes}, which recovers the
   * source tensor's shape via {@code getShapeFromShapeAttributeArgument} rather than dropping to ⊤.
   */
  @Test
  public void testOnesTensorShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ones_tensor_shape.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Guards the {@code tf.eye} unresolvable-{@code num_rows} floor (<a
   * href="https://github.com/wala/ML/issues/611">wala/ML#611</a>): when {@code num_rows} is
   * unresolvable (here from {@code json.loads}), the result is still a rank-2 square matrix, so it
   * floors to {@code (Dynamic, Dynamic)} float32 rather than throwing "num_rows parameter is
   * required" (which previously aborted the whole analysis).
   */
  @Test
  public void testEyeUnresolvable()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_eye_unresolvable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }

  /**
   * Complements {@link #testEyeUnresolvableBatchShape()}: when {@code batch_shape} is a list
   * literal whose length (and hence the output rank) is statically known but whose element is
   * unresolvable (here from {@code json.loads}), precision is preserved rather than floored to ⊤.
   * The single leading batch dimension is a fixed runtime size the analysis cannot compute ({@link
   * UnresolvedDim}, wala/ML#721) and the {@code (num_rows, num_columns)} suffix stays exact, so
   * {@code tf.eye(3, batch_shape=[<unknown>])} types to {@code (Unresolved, 3, 3)} float32. See <a
   * href="https://github.com/wala/ML/issues/611">wala/ML#611</a>.
   */
  @Test
  public void testEyeDynamicBatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t =
        new TensorType(
            FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(3), new NumericDim(3)));
    test("tf2_test_eye_dynamic_batch.py", "consume", 1, 1, Map.of(2, Set.of(t)));
  }

  /**
   * Guards the {@code tf.eye} unresolvable-{@code batch_shape} floor (<a
   * href="https://github.com/wala/ML/issues/611">wala/ML#611</a>): when {@code batch_shape} is
   * present but unresolvable (here from {@code json.loads}), the number of leading batch dimensions
   * is unknown, so the overall rank can't be known and the result floors to ⊤ rather than throwing
   * "Batch shape argument for tf.eye() should be a list of dimensions." (which previously aborted
   * the whole analysis). The dtype stays float32.
   *
   * <p>TODO: https://github.com/wala/ML/issues/370; the {@code batch_shape} value here is
   * content-dependent (it comes from {@code json.loads}), so recovering it is the user-annotation
   * problem that issue tracks, the same recovery path the allocator shape floor points at.
   * Orthogonally, a structurally-inferable tensor {@code batch_shape} (e.g. {@code tf.shape(x)},
   * whose rank, and often values, are statically known) can be recovered without an annotation;
   * that is tracked by <a href="https://github.com/wala/ML/issues/619">wala/ML#619</a>. The
   * already-recoverable known-rank case is guarded by {@link #testEyeDynamicBatch()}.
   */
  @Test
  public void testEyeUnresolvableBatchShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_eye_unresolvable_batch_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Regression for the {@code getIntValueFromInstanceKey} non-numeric-constant degradation (<a
   * href="https://github.com/wala/ML/issues/590">wala/ML#590</a>): {@code tf.eye(True)} models the
   * Python {@code bool} as a {@code Boolean} constant, which degrades to {@code int(True) == 1} (a
   * {@code (1, 1)} identity) rather than throwing a {@code ClassCastException} on the {@code
   * Number} cast.
   */
  @Test
  public void testEyeBoolDim()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye_bool_dim.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_1_1_FLOAT32)));
  }

  /**
   * Companion to {@link #testEyeBoolDim} covering the {@code int(False) == 0} branch of {@code
   * getIntValueFromInstanceKey} (<a href="https://github.com/wala/ML/issues/590">wala/ML#590</a>):
   * {@code tf.eye(False)} degrades the {@code Boolean} to {@code 0}, yielding a {@code (0, 0)}
   * identity.
   */
  @Test
  public void testEyeBoolDimFalse()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye_bool_dim_false.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_0_0_FLOAT32)));
  }

  /**
   * Covers {@code tf.eye} with a {@code batch_shape}, which prepends the batch dimensions to the
   * identity shape (<a href="https://github.com/wala/ML/issues/591">wala/ML#591</a>): a {@code (3,
   * 3)} identity with {@code batch_shape=[2]} is {@code (2, 3, 3)}. Exercises the fresh-list
   * construction that replaced the shared-list mutation.
   */
  @Test
  public void testEyeBatchShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_eye_batch_shape.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_3_FLOAT32)));
  }

  /**
   * Verifies that {@code tf.linspace(0.0, 10.0, 5)} routes through the dedicated {@link Linspace}
   * generator and emits the precise rank-1 shape {@code (5,)} with {@code float32} dtype (derived
   * from the float-typed {@code start} argument).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLinspace()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_linspace.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT32)));
  }

  /**
   * Companion to {@link #testLinspace()} that exercises the integer-promotion branch in {@link
   * com.ibm.wala.cast.python.ml.client.Linspace#getDefaultDTypes}. {@code tf.linspace} with integer
   * {@code start}/{@code stop} promotes the output to {@code float64} (verified on TF 2.9), not
   * {@code float32}. The float-input case is covered by {@link #testLinspace()}.
   */
  @Test
  public void testLinspaceInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_linspace_int.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_FLOAT64)));
  }

  /**
   * Drives the {@code axis}-passed branch in {@link
   * com.ibm.wala.cast.python.ml.client.Linspace#getDefaultShapes}. With {@code axis=1} and vector
   * {@code start}/{@code stop}, {@code tf.linspace} interpolates along axis 1, producing a
   * higher-rank result whose runtime shape is {@code (2, 5)} with dtype {@code float32}.
   *
   * <p>The static analysis currently returns ⊤ (unknown shape) for any axis-passed call — combining
   * {@code start}'s rank with {@code num} is not yet implemented; the generator trades precision
   * for soundness. The assertion encodes the observed result with a TODO pointing at the precision
   * improvement that would narrow it.
   *
   * <p>TODO: https://github.com/wala/ML/issues/475; once it is fixed and {@code
   * Linspace.getDefaultShapes} computes the precise output shape from {@code start.shape[:axis] +
   * (num,) + start.shape[axis:]}, narrow the assertion to {@code Set.of(TENSOR_2_5_FLOAT32)} (a new
   * constant).
   *
   * <p>Companion to {@link #testLinspace()} (covering the absent-axis branch).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLinspaceAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_linspace_axis.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Regression test for `wala/ML#447`: scalar `tf.constant(<bool>)` exercises the {@link
   * java.lang.Boolean} arm of {@code TensorGenerator.getDTypesOfValue}. Without it, dtype inference
   * threw {@code IllegalStateException: Unknown constant type: class java.lang.Boolean}.
   */
  @Test
  public void testBoolConstant()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_bool_constant.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_BOOL)));
  }

  /**
   * List-of-bool form of {@link #testBoolConstant} — exercises the recursive {@code
   * getDTypesOfValue} call (line 1625) on a list whose elements are `Boolean` constants.
   */
  @Test
  public void testBoolConstant2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_bool_constant.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_3_BOOL)));
  }

  @Test
  public void testVariablePositional()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_variable_positional.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT32)));
  }

  @Test
  public void testVariableKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_variable_keyword.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
    test("tf2_test_variable_keyword.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testVariableMixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_variable_mixed.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_INT64)));
  }

  @Test
  public void testVariablePositionalComplex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {

    test("tf2_test_variable_positional_complex.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  @Test
  public void testVariablePositionalShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {

    test(
        "tf2_test_variable_positional_shape.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  @Test
  public void testVariablePositionalDType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {

    test("tf2_test_variable_positional_dtype.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT64)));
  }

  /**
   * Probes <a href="https://github.com/wala/ML/issues/743">wala/ML#743</a> value-sensitively: the
   * unpassed integer default {@code n} determines the constructed tensor's leading dimension, so
   * the shape resolves only if the default materializes in the pointer analysis.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testParamDefault2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_param_default2.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * Probes <a href="https://github.com/wala/ML/issues/745">wala/ML#745</a>: two modules each define
   * {@code make} with a different integer default, so any cross-module union of the intermediate
   * default globals shows up as the sibling's shape in either sink.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testParamDefaultCollision()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String[] files = {
      "defaults_collision/mod_a.py", "defaults_collision/mod_b.py", "defaults_collision/driver.py"
    };
    test(
        files,
        "driver.py",
        "consume",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
    test(
        files,
        "driver.py",
        "consume2",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 3))));
  }

  /**
   * Class-method variant of {@link #testParamDefaultCollision()} (wala/ML#745): two modules each
   * define {@code Maker.make} with a different integer default.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testParamDefaultCollision2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String[] files = {
      "defaults_collision/cls_a.py",
      "defaults_collision/cls_b.py",
      "defaults_collision/driver_cls.py"
    };
    test(
        files,
        "driver_cls.py",
        "consume",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
    test(
        files,
        "driver_cls.py",
        "consume2",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 5, 3))));
  }

  /**
   * Two scripts of the same file name in different directories each define {@code main} and run it
   * without arguments, one with a {@code None} batch size as its first default and the other with a
   * Boolean. A union of the two functions' default globals gives the batch size the Boolean as
   * well, which the batch-size read cannot take (<a
   * href="https://github.com/wala/ML/issues/1337">wala/ML#1337</a>).
   *
   * <p>The batch size is {@code bs or 2}, whose branch on {@code bs}'s {@code None} is decided, so
   * {@code bs}'s {@code None} does not reach it (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>; <a
   * href="https://github.com/wala/ML/issues/1338">wala/ML#1338</a> keeps it where the branch is not
   * decided).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testParamDefaultCollision3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String[] files = {
      "defaults_collision/first/tf2_test_defaults.py",
      "defaults_collision/second/tf2_test_defaults.py"
    };
    test(
        files,
        "first/tf2_test_defaults.py",
        "consume",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
    test(
        files,
        "second/tf2_test_defaults.py",
        "consume2",
        "defaults_collision",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 7, 5))));
  }

  /**
   * The numpy dtype-token witnesses of <a
   * href="https://github.com/wala/ML/issues/775">wala/ML#775</a>: the {@code np.ndarray}
   * constructor resolves its {@code np.int32} token through the {@code zeros} typing contract.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNdarrayConstructor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_dtype_tokens.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * The builtin-token companion of {@link #testNdarrayConstructor()}: {@code np.array(...,
   * dtype=int)}, where numpy promotes the Python builtin to int64.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpArrayBuiltinIntDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_dtype_tokens.py",
        "consume2",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 2, 2))));
  }

  /**
   * The {@code bool} sibling of {@link #testNpArrayBuiltinIntDtype()} (<a
   * href="https://github.com/wala/ML/issues/796">wala/ML#796</a>): the builtin resolves through the
   * front-end's builtin-function table like {@code int} and {@code float}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpArrayBuiltinBoolDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_builtin_bool.py", "consume", 1, 1, Map.of(2, Set.of(TensorType.of(BOOL, 3))));
  }

  /**
   * The {@code np.eye} identity-matrix allocator (<a
   * href="https://github.com/wala/ML/issues/797">wala/ML#797</a>): shape from the constant {@code
   * N} argument, dtype the NumPy {@code float64} default.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpEye()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_eye.py", "consume", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_64, 3, 3))));
  }

  /**
   * The one-hot fancy-indexing idiom over the {@code np.eye} allocation (<a
   * href="https://github.com/wala/ML/issues/797">wala/ML#797</a>): the row-select subscript
   * inherits the base array's {@code float64} dtype.
   *
   * <p>TODO: https://github.com/wala/ML/issues/798; the pinned {@code (3,)} shape is the
   * scalar-index row-select result; the length-4 list index actually selects four rows, so the
   * runtime shape is {@code (4, 3)}. Flip when it lands.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpEyeOneHot()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_eye.py", "consume2", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * The inverse output of {@code np.unique} (<a
   * href="https://github.com/wala/ML/issues/799">wala/ML#799</a>): always {@code int64} regardless
   * of the input dtype, rank 1 with a statically unresolvable length.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpUniqueInverse()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_unique.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * The values output of {@code np.unique} (<a
   * href="https://github.com/wala/ML/issues/799">wala/ML#799</a>): dtype preserved from the input,
   * rank 1 with a statically unresolvable length.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpUniqueValues()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_unique.py",
        "consume2",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * The {@code TUDataset.read_data} two-branch label idiom (<a
   * href="https://github.com/wala/ML/issues/799">wala/ML#799</a>): regression labels are float,
   * classification labels are int densified through the unique inverse and a shape-preserving
   * reshape; the union must carry both dtypes rather than collapsing to a wrong definite when the
   * labels branch's producer is unmodeled.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpUniqueTwoBranchLabels()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_unique.py",
        "consume3",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_64, 2),
                new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * The {@code np.uint8} token companion of {@link #testNdarrayConstructor()} on the {@code
   * np.zeros} allocator.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpZerosUint8()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_dtype_tokens.py",
        "consume3",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 2))));
  }

  /**
   * The inter-procedural builtin dtype token (the NLPGNN graph-reader pattern, wala/ML#775): the
   * builtin {@code int} flows as an argument into a reader helper whose {@code dtype} parameter
   * reaches {@code np.array}, resolving through the call edge, and the subtraction preserves the
   * declared dtype through the elementwise broadcast.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInterproceduralDtypeToken()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dtype_token_flow.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 3))));
  }

  /**
   * The two-hop corpus form of {@link #testInterproceduralDtypeToken()}: the token forwards through
   * {@code Loader.read_file} into {@code read_raw_text}, whose comprehension-built rows feed {@code
   * np.array} with the forwarded {@code dtype}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInterproceduralDtypeToken2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dtype_token_flow.py",
        "consume2",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * The three-hop corpus form of the graph-reader pattern (<a
   * href="https://github.com/wala/ML/issues/796">wala/ML#796</a>): {@code read_data} calls the
   * shared reader with mixed {@code int} and {@code float} tokens over a real file read.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInterproceduralDtypeToken3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dtype_token_flow2.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * The float side of {@link #testInterproceduralDtypeToken3()}'s mixed call sites.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInterproceduralDtypeToken4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dtype_token_flow2.py",
        "consume2",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_FLOAT64)));
  }

  /**
   * The NLPGNN TUDataset downstream chain (<a
   * href="https://github.com/wala/ML/issues/796">wala/ML#796</a>): a typed reader output must
   * survive load-time slicing comprehensions with {@code tolist()}, the tuple return and unpack,
   * the sampling generator's tuple yield and for-loop unpack, and the merge-time {@code np.array}
   * rebase with {@code tf.concat} to reach the model-call parameters.
   *
   * <p>The wala/ML#796 chain work types every merge-side {@code np.array} and the batch-side {@code
   * tf.concat} as {@code int64}. What remains is the {@code edge_index} concat, whose elements pass
   * through the arithmetic comprehension {@code w + strips[i]}: that binary operation is swept as a
   * dataflow source but declines {@code ElementWiseOperation} dispatch, because the
   * operand-evidence gate requires points-to evidence (correctly, since it is what keeps integer
   * arithmetic and list concatenation from being typed as tensors, wala/ML#653) and neither operand
   * has any, their producers minting no allocation site at all.
   *
   * <p>TODO: https://github.com/wala/ML/issues/805; flip to a positive guard when it lands
   * (binary-operator results mint no {@code InstanceKey}), which supplies exactly the operand
   * evidence the gate looks for.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test(expected = AssertionError.class)
  public void testReaderChainMergedDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain.py",
        "consume_merged",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, null))));
  }

  /**
   * {@link #testReaderChainMergedDtype()} with the {@code tolist()} hop removed, isolating the
   * unmodeled ndarray {@code tolist} method from the generator-yield/unpack and merge-rebase hops
   * (<a href="https://github.com/wala/ML/issues/796">wala/ML#796</a>). The merged value resolves
   * since the frame enclosing the reader's comprehension writes the names the comprehension reads
   * (<a href="https://github.com/wala/ML/issues/1066">wala/ML#1066</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReaderChainMergedDtype2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain2.py",
        "consume_merged",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, null))));
  }

  /**
   * Staged probes for the {@code wala/ML#796} downstream chain (see {@code
   * tf2_test_reader_chain3.py}): each probe observes the reader's {@code int64} one hop deeper.
   * Diagnostic scaffolding while the chain lands; the pins localize where the dtype state stops
   * flowing. The unpacked and sliced probes pass and guard the working hops; the listed, dynamic,
   * and rearrayed probes are expected failures pinning the frontier.
   *
   * <p>TODO: https://github.com/wala/ML/issues/796; flip the expected-failure probes to positive
   * guards when the remaining chain hops land.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReaderChainProbeUnpacked()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_unpacked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * The lexical-hop witness (wala/ML#796): a dynamic-bound slice consumed inside the comprehension
   * itself, whose receiver is a lexical read of the enclosing frame's unpacked reader result; the
   * SSA-chain walkers must cross both the closure boundary and the callee tuple to recover the
   * dtype.
   *
   * <p>Regression guard for the receiver-to-result edge of a {@code slice} call (wala/ML#916): the
   * value here flows through a slice of a pass-through (non-tensor) receiver, so it is carried by
   * the assignment-graph edge from the receiver to the slice result, not by a shape pin. A slice
   * result supplied to the pointer analysis without that edge reads right at every pinned tensor
   * slice and loses this value, so this test failing while the tensor slice tests pass means that
   * edge is gone.
   *
   * <p>TODO: https://github.com/wala/ML/issues/796; flip to a positive guard when its remaining
   * residuals land (the reader shape walk's spurious scalar member and the consume-side dtype drop;
   * see the issue's diagnosis comments).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReaderChainProbeLexicalSlice()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_lexical_slice",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * See {@link #testReaderChainProbeUnpacked()}.
   *
   * <p>Regression guard for the receiver-to-result edge of a {@code slice} call (wala/ML#916): the
   * value here flows through a slice of a pass-through (non-tensor) receiver, so it is carried by
   * the assignment-graph edge from the receiver to the slice result, not by a shape pin. A slice
   * result supplied to the pointer analysis without that edge reads right at every pinned tensor
   * slice and loses this value, so this test failing while the tensor slice tests pass means that
   * edge is gone.
   */
  @Test
  public void testReaderChainProbeSliced()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_sliced",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * See {@link #testReaderChainProbeUnpacked()}.
   *
   * <p>Regression guard for the receiver-to-result edge of a {@code slice} call (wala/ML#916): the
   * value here flows through a slice of a pass-through (non-tensor) receiver, so it is carried by
   * the assignment-graph edge from the receiver to the slice result, not by a shape pin. A slice
   * result supplied to the pointer analysis without that edge reads right at every pinned tensor
   * slice and loses this value, so this test failing while the tensor slice tests pass means that
   * edge is gone.
   */
  @Test
  public void testReaderChainProbeListed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_listed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * See {@link #testReaderChainProbeUnpacked()}.
   *
   * <p>Regression guard for the receiver-to-result edge of a {@code slice} call (wala/ML#916): the
   * value here flows through a slice of a pass-through (non-tensor) receiver, so it is carried by
   * the assignment-graph edge from the receiver to the slice result, not by a shape pin. A slice
   * result supplied to the pointer analysis without that edge reads right at every pinned tensor
   * slice and loses this value, so this test failing while the tensor slice tests pass means that
   * edge is gone.
   */
  @Test
  public void testReaderChainProbeDynamic()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_dynamic",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /** See {@link #testReaderChainProbeUnpacked()}. */
  @Test
  public void testReaderChainProbeRearrayed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reader_chain3.py",
        "consume_rearrayed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_UNRESOLVED_INT64)));
  }

  /**
   * The {@code tf.bool} dtype token (<a
   * href="https://github.com/wala/ML/issues/793">wala/ML#793</a>): an explicit {@code
   * dtype=tf.bool} on an allocator resolves to the boolean dtype rather than falling to the float32
   * default, completing the import block's token inventory against the dtype lattice.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testZerosBoolMask()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_bool_mask.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_2_BOOL)));
  }

  /**
   * A NumPy scalar type called on a Python number (<a
   * href="https://github.com/wala/ML/issues/827">wala/ML#827</a>): {@code np.float64(2.0)} is a
   * rank-0 array of the type's own dtype, not of the argument's.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpScalarType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_scalar_types.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT64)));
  }

  /**
   * The reported witness of <a href="https://github.com/wala/ML/issues/827">wala/ML#827</a>: {@code
   * tf.Variable(np.float64(2.0))} keeps the NumPy scalar's {@code float64}, where a Python number
   * would have taken TensorFlow's {@code float32} weak default. The initializer propagation this
   * exercises was never the gap; the scalar type being unmodeled was.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpScalarTypeVariableInitializer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_scalar_types.py",
        "consume2",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT64)));
  }

  /**
   * The integral sibling of {@link #testNpScalarType()}: {@code np.int32(3)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpScalarTypeInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_scalar_types.py", "consume3", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * The float-valued attributes of {@code np.finfo(dtype)} are NumPy scalars of the queried type
   * (wala/ML#907): {@code np.finfo(np.float32).max} is a rank-0 {@code float32}, and a tensor
   * scaled by one, directly or through a module-level constant folded from it, keeps its shape
   * through the broadcast; so does a NumPy array. Every site in the fixture queries {@code
   * np.float32}, so the dtype is exact; see {@link #testNumpyFinfoDTypes()} for why that matters.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNumpyFinfo()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String file = "tf2_test_numpy_finfo.py";
    test(file, "consume_max32", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
    test(file, "consume_scaled_by_folded_max", 1, 1, Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
    test(file, "consume_numpy_scaled", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5))));
  }

  /**
   * The dtype half of the {@code np.finfo} model (wala/ML#907): the queried type's dtype, with the
   * Python {@code float} builtin naming {@code float64} and a type the program decides at run time
   * between two reading as both. The fixture holds three sites of two dtypes on purpose. The
   * attribute values come from one summary helper, which read as the union over every call site
   * while that helper had a single context; since numpy summaries take the targeted context
   * (wala/ML#955) each site reads its own queried type, so the float64 site reads float64 alone.
   * The shape half is rank 0 at every site regardless.
   *
   * <p>Two kinds of assertion sit here. The scalar's dtype set is what this test exists for. The
   * scaled products' dtype, {@code float32} for a {@code float32} tensor whatever the scalar's set
   * holds, PINS WHAT THE ELEMENTWISE RULE DOES TODAY, which wala/ML#922 (the rule differs by
   * operand side) and wala/ML#924 (the dtype half of tensor-times-opaque) may change. If a scaled
   * product goes red on its dtype and the shape still reads {@code (3, 4)}, the elementwise rule
   * was changed under one of those issues: follow the program and update the expectation, do not
   * restore it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNumpyFinfoDTypes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String file = "tf2_test_numpy_finfo_dtypes.py";
    // Each `np.finfo` site now has a context of its own (wala/ML#955: numpy summaries take the
    // targeted context), so the float64 query no longer shares a node with the float32 one and
    // reads
    // its own dtype alone, which is the run-time dtype the fixture asserts.
    test(file, "consume_eps64", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT64)));
    // A float32 tensor scaled by the attribute stays float32: the elementwise rule keeps the tensor
    // operand's dtype against a scalar co-operand, whatever the scalar's own dtype set holds.
    Set<TensorType> scaled = Set.of(TENSOR_3_4_FLOAT32);
    test(file, "consume_scaled_by_eps64", 1, 1, Map.of(2, scaled));
    test(file, "consume_scaled_by_py_float_tiny", 1, 1, Map.of(2, scaled));
    test(file, "consume_scaled_by_two_valued_dtype", 1, 1, Map.of(2, scaled));
  }

  /**
   * What the {@code np.finfo} model declines (wala/ML#907): {@code np.iinfo}, whose {@code min} and
   * {@code max} are Python ints, and the integer-valued {@code finfo} attributes such as {@code
   * bits}, also Python ints. Neither is modeled, so the operand stays opaque and not provably
   * scalar. Its points-to set is empty, so the elementwise rule reads the product as a tensor of
   * unknown shape, the sound answer, since a tensor scaled by anything is a tensor or raises
   * (wala/ML#924, wala/ML#1163). Before, the product was not typed at all.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNumpyFinfoDeclines()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String file = "tf2_test_numpy_finfo.py";
    test(file, "consume_iinfo_scaled", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
    test(file, "consume_bits_scaled", 1, 1, Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The scalar type's other role (<a href="https://github.com/wala/ML/issues/827">wala/ML#827</a>):
   * {@code np.zeros((2, 3), dtype=np.float64)} still resolves its dtype token, which making the
   * name callable must not cost.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpScalarTypeAsDTypeToken()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_scalar_types.py", "consume4", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * {@code tf.random.categorical(logits, 3)} over {@code (2, 10)} logits draws a fresh {@code (2,
   * 3)} tensor of the default {@code int64}, not the logits.
   */
  @Test
  public void testRandomCategoricalDefault()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_random_categorical.py",
        "consume_default",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 2, 3))));
  }

  /** The {@code num_samples} and {@code dtype} keywords give a {@code (2, 1)} {@code int32}. */
  @Test
  public void testRandomCategoricalInt32()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_random_categorical.py",
        "consume_int32",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2, 1))));
  }

  /**
   * A draw fed back as the next step's input, as a sampling loop does: the loop variable is the
   * initial {@code (2, 3)} prompt or a {@code (2, 1)} draw. A draw that aliased its logits carried
   * their shape into the lookup, which added a dimension each round.
   */
  @Test
  public void testRandomCategoricalFedBack()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_random_categorical.py",
        "consume_fed_back",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2, 3), TensorType.of(INT_32, 2, 1))));
  }

  /**
   * {@code tf.range} over an argument that may be {@code 4} or {@code False}: {@code tf.range}
   * rejects a bool limit at run time, so the bool yields no tensor and the result is the {@code
   * (4,)} range. Reading the bool as a number threw and ended the whole analysis.
   */
  @Test
  public void testRangeBoolArgument()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_range_bool_argument.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 4))));
  }

  /**
   * {@code k or 7} with {@code k} of {@code 3} evaluates to {@code k}, so the range is {@code
   * (3,)}. Lowering {@code or} to a made-up {@code False} when {@code k} is truthy dropped that
   * value and left only {@code (7,)}. The branch on {@code k}'s truthiness is decided, so the
   * {@code 7} the other arm gives does not reach the range (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   */
  @Test
  public void testRangeOverOrOperand()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_bool_op_operand.py",
        "consume_or",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * {@code k and 5} evaluates to {@code k} itself when {@code k} is falsy, so with {@code k} of
   * {@code 2} or {@code 0} the bound is {@code 5} or {@code 0}. Lowering {@code and} to a made-up
   * {@code False} dropped the {@code 0}. Each call's branch on {@code k} is decided, so the {@code
   * 2} that the call passing {@code 2} never gives does not reach the range (wala/ML#1256).
   */
  @Test
  public void testRangeOverAndOperand()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_bool_op_operand.py",
        "consume_and",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 5), TensorType.of(INT_32, 0))));
  }

  /**
   * A beam width read as {@code parent_ids.shape[2] or tf.shape(parent_ids)[2]}, as a beam-search
   * helper reads it: the operand is the static extent or the shape element, never a bool. The
   * static extent is not resolved as an integer here, so the range keeps the shape element's
   * unresolved length.
   */
  @Test
  public void testRangeOverShapeOrIdiom()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_bool_op_operand.py",
        "consume_beam",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * A {@code tf.zeros} whose shape list holds a scalar tensor, {@code [0, tf.reduce_max(d), 8]}:
   * the list's length fixes rank 3, and the tensor element is a dimension TensorFlow's static shape
   * reports as {@code None}.
   */
  @Test
  public void testZerosShapeListTensorElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_tensor_shape_element.py",
        "consume_reduced",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new NumericDim(0), DynamicDim.INSTANCE, new NumericDim(8))))));
  }

  /** A {@code tf.ones} whose shape list ends in a scalar tensor, {@code [3, tf.reduce_max(d)]}. */
  @Test
  public void testOnesShapeListTensorElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_tensor_shape_element.py",
        "consume_ones",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(3), DynamicDim.INSTANCE)))));
  }

  /**
   * A shape list whose first element may be the constant {@code 4} or a scalar tensor: the position
   * keeps both, one member per possibility. The flag that picks one is one the analysis cannot read
   * (wala/ML#1256).
   */
  @Test
  public void testZerosShapeListConstantOrTensorElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_tensor_shape_element.py",
        "consume_either",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 4, 2),
                new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(2))))));
  }

  /**
   * A Python float built by {@code float(n)}, in a list given to {@code tf.constant}, is float32.
   */
  @Test
  public void testConstantOfFloatBuiltinList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_float_list",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1))));
  }

  /**
   * A Python float built by {@code float(n)}, given to {@code tf.constant}, is a float32 scalar.
   */
  @Test
  public void testConstantOfFloatBuiltinScalar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_float_scalar",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /** A Python int built by {@code int(s)}, given to {@code tf.constant}, is an int32 scalar. */
  @Test
  public void testConstantOfIntBuiltinScalar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_int_scalar",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /** A Python bool built by {@code bool(n)}, in a list given to {@code tf.constant}, is bool. */
  @Test
  public void testConstantOfBoolBuiltinList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_bool_list",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 1))));
  }

  /**
   * The results of {@code float(n)}, {@code int(s) - 1} and {@code bool(n)} are Python values, not
   * tensors: the sink is reached with no tensor parameter.
   */
  @Test
  public void testScalarBuiltinIsNotTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_builtin_number_dtype.py", "consume_number", 0, 0);
  }

  /**
   * TensorFlow reads the Python {@code float} type, {@code tf.zeros([2], dtype=float)}, as float32.
   */
  @Test
  public void testZerosOfFloatToken()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_tf_zeros_float",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /** TensorFlow reads the Python {@code float} type, {@code tf.cast(t, float)}, as float32. */
  @Test
  public void testCastToFloatToken()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_tf_cast_float",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /**
   * NumPy converts a Python float built by {@code float(n)} to float64: {@code
   * np.array([float(n)])}.
   */
  @Test
  public void testNpArrayOfFloatBuiltin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_np_float",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 1))));
  }

  /** {@code tf.constant} of {@code np.array([float(n)])} keeps the array's float64. */
  @Test
  public void testConstantOfNpArrayOfFloatBuiltin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_np_constant_float",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 1))));
  }

  /** NumPy converts a Python int built by {@code int(n)} to int64: {@code np.array([int(n)])}. */
  @Test
  public void testNpArrayOfIntBuiltin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_np_int",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 1))));
  }

  /**
   * An {@code isinstance(x, float)} guard on a parameter called with a tensor and with a float: the
   * {@code else} arm's sink.
   */
  @Test
  public void testIsinstanceFloatGuardElse()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_isinstance_float.py",
        "consume_guard",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * The {@code isinstance(x, float)} arm's sink. The guard is not pruned, so the tensor argument
   * reaches this arm too; the value is the same whether {@code float} names the builtin or an
   * import.
   */
  @Test
  public void testIsinstanceFloatGuardThen()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_isinstance_float.py",
        "consume_float_arm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A function annotated {@code (x: float) -> bool} still analyzes, its parameter typed by the
   * tensor it is called with and its comparison a second tensor variable, as when {@code float}
   * named an import.
   */
  @Test
  public void testFloatAnnotatedFunction()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_isinstance_float.py", "g", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /** NumPy converts a fill value built by {@code float(n)}: {@code np.full((2, 3), float(n))}. */
  @Test
  public void testNpFullOfFloatBuiltin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_np_full_float",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 3))));
  }

  /** NumPy converts a prototype built by {@code float(n)}: {@code np.full_like(float(n), 3)}. */
  @Test
  public void testNpFullLikeOfFloatBuiltin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_builtin_number_dtype.py",
        "consume_np_full_like_float",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT64)));
  }

  /**
   * A list literal that grows by {@code append} has a length that is not known, rather than the
   * literal's (wala/ML#1404).
   */
  @Test
  public void testConstantOfGrownList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_length_grown.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * A list a comprehension builds has a length that is not known, rather than one (wala/ML#1404).
   */
  @Test
  public void testConstantOfComprehension()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_length_comprehension.py",
        "f",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(2))))));
  }

  /**
   * A shape argument that grows by {@code append} has a rank that is not known, rather than the
   * literal's (wala/ML#1404).
   */
  @Test
  public void testZerosOfGrownShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_argument_grown.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, null))));
  }

  /**
   * A shape argument appended a value whose points-to set is empty, {@code json.loads("3")}, has a
   * rank that is not known, rather than the literal's (wala/ML#1404): the append adds nothing to
   * the list's appended contents, but the list grew.
   */
  @Test
  public void testZerosOfShapeAppendedUnmodeledValue()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_argument_unmodeled_append.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, null))));
  }

  /**
   * A shape argument built from {@code []} by appending values whose points-to sets are empty has a
   * rank that is not known, rather than rank 0 (wala/ML#1404).
   */
  @Test
  public void testZerosOfShapeBuiltFromUnmodeledAppends()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_argument_unmodeled_appends.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, null))));
  }

  /**
   * A list literal appended a value whose points-to set is empty has a length that is not known,
   * rather than the literal's (wala/ML#1404).
   */
  @Test
  public void testConstantOfListAppendedUnmodeledValue()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_length_unmodeled_append.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An {@code enumerate} index over a list that may grow is an int of unknown value, so {@code
   * tf.fill([n], i)} is int32 (wala/ML#780).
   */
  @Test
  public void testFillOfEnumerateIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_fill_enumerate_index.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * An {@code enumerate} index over a list that may grow, given to {@code tf.constant}, is an int32
   * scalar (wala/ML#780).
   */
  @Test
  public void testConstantOfEnumerateIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_enumerate_index.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A {@code tf.constant} whose {@code dtype} argument is another tensor's {@code .dtype} has that
   * tensor's dtype, not its literal's (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypeAttribute()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_direct",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /** As {@link #testConstantDTypeAttribute}, through a helper's parameter. */
  @Test
  public void testConstantDTypeAttributeOfParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_param",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A helper's {@code tf.constant}, at a call of the helper that gives no dtype: the literal's
   * dtype, whatever another call of the helper gives (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypeOmittedInHelper()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_made_omitted",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * The same helper's {@code tf.constant}, at a call that gives another tensor's {@code .dtype}
   * through the helper's parameter (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypeAttributeInHelper()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_made_attribute",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A {@code dtype} that may be {@code None} or a dtype object gives both the literal's dtype and
   * the object's (<a href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypeMember()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_member",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32, SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A {@code dtype} that may be {@code None} or another tensor's {@code .dtype}, which no points-to
   * set holds (<a href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>). The program
   * gives an {@code int32} and a {@code float32} constant.
   */
  @Test
  public void testConstantDTypeUnseenMember()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // TODO: wala/ML#1427, expected () int32 beside a member covering float32 once fixed.
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_unseen_member",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A {@code tf.constant} whose {@code dtype} argument is a string names that dtype (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypeString()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_string",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Another tensor's {@code .dtype} passed positionally through a helper's parameter (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantDTypePositionalInHelper()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_positional_in_helper",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A {@code tf.zeros_like} given another tensor's {@code .dtype} (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testZerosLikeDTypeAttribute()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_zeros_like",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * A {@code tf.constant} whose {@code dtype} argument does not resolve has an unknown dtype, not
   * its literal's (<a href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>).
   */
  @Test
  public void testConstantUnresolvedDType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_dtype_attribute.py",
        "consume_unresolved",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, emptyList()))));
  }

  /**
   * NumPy converts an {@code enumerate} index over a list that may grow as it does an int: {@code
   * np.full([3], i)} is int64 (wala/ML#780).
   */
  @Test
  public void testNpFullOfEnumerateIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_full_enumerate_index.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_3_INT64)));
  }

  /**
   * A tensor of a Python int too large for int32 is int64, as TensorFlow makes it (<a
   * href="https://github.com/wala/ML/issues/1459">wala/ML#1459</a>).
   */
  @Test
  public void testConstantBigInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_constant_big_int.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, emptyList()))));
  }
}
