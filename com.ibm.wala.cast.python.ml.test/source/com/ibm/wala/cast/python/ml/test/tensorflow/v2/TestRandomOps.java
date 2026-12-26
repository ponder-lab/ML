package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_10_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_10_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_30_3_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_7_5_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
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
 * Tests of random-distribution allocator inference ({@code tf.random.gamma}/{@code poisson}/ {@code
 * truncated_normal}), regrouped per the wala/ML#635 Phase 3 rulings; the assertions are verbatim.
 */
public class TestRandomOps extends AbstractTensorTest {

  /**
   * Regression guard for wala/ML#449's closing fix: {@code tf.random.truncated_normal(shape)} now
   * dispatches to the {@code TruncatedNormal} generator (via {@code PROPERTY_NAME_GENERATORS}) and
   * resolves to precise {@code (2, 3) float32}. Pre-fix this fell through to {@code
   * ReadDataFallback} and emitted {@code ⊤ shape / UNKNOWN dtype}.
   */
  @Test
  public void testTruncatedNormal()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_truncated_normal.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testGamma()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_10_2_FLOAT32)));
  }

  @Test
  public void testGamma2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_10_2_FLOAT64)));
  }

  @Test
  public void testGamma3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_7_5_2_FLOAT32)));
  }

  @Test
  public void testGamma4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_30_3_2_FLOAT32)));
  }

  @Test
  public void testGamma5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_30_3_2_FLOAT32)));
  }

  @Test
  public void testGamma6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma6.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_30_3_2_FLOAT32)));
  }

  @Test
  public void testGammaMixed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_gamma_mixed.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_30_3_2_FLOAT32)));
  }

  @Test
  public void testPoisson()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_poisson.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_10_2_FLOAT32)));
  }

  @Test
  public void testPoisson2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_poisson2.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_10_2_FLOAT32)));
  }

  @Test
  public void testPoisson3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_poisson3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_10_2_FLOAT64)));
  }

  @Test
  public void testPoisson4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_poisson4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_7_5_2_FLOAT32)));
  }

  @Test
  public void testGamma7()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gamma7.py",
        "test",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_FLOAT64),
            3, Set.of(TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testPoisson5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_poisson5.py",
        "test",
        2,
        2,
        Map.of(
            2, Set.of(TENSOR_2_FLOAT64),
            3, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Guards the {@code tf.random.gamma} unresolvable-{@code shape} floor (<a
   * href="https://github.com/wala/ML/issues/611">wala/ML#611</a>): when the {@code shape} argument
   * is unresolvable (here from {@code json.loads}) the output rank can't be known, so the result
   * floors to ⊤ rather than throwing (which previously aborted the whole analysis). The dtype stays
   * float32.
   */
  @Test
  public void testGammaUnresolvable()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gamma_unresolvable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Guards the {@code tf.random.poisson} unresolvable-{@code shape} floor (<a
   * href="https://github.com/wala/ML/issues/611">wala/ML#611</a>): same as {@link
   * #testGammaUnresolvable()}, the output rank rides on the unresolvable {@code shape}, so the
   * result floors to ⊤ rather than throwing.
   */
  @Test
  public void testPoissonUnresolvable()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_poisson_unresolvable.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The reported witness of <a href="https://github.com/wala/ML/issues/827">wala/ML#827</a>: {@code
   * tf.Variable(rng.randn())} over the module-alias form. A shapeless draw is a Python number, so
   * the variable takes TensorFlow's {@code float32} weak default rather than NumPy's {@code
   * float64}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomScalarDraw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * The array half of {@link #testNpRandomScalarDraw()}: {@code np.random.randn(2, 3)} names its
   * shape variadically and draws {@code float64}, so the same call site's arity decides both axes.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume2", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * The rank-1 variadic draw, {@code np.random.rand(4)}: the sibling distribution of {@link
   * #testNpRandomRandn()} under the same signature shape.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRand()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume3", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT64)));
  }

  /**
   * The sized draw, {@code np.random.normal(0.0, 1.0, (5, 2))}: the shape is the {@code size}
   * argument, so the two distribution parameters ahead of it must not be read as dimensions.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomNormal()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume4", 1, 1, Map.of(2, Set.of(TENSOR_5_2_FLOAT64)));
  }

  /**
   * The sibling distribution under the sized signature, {@code np.random.uniform(0.0, 1.0, (2,
   * 2))}: the two share a generator, so this pins that both names reach it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomUniform()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume5", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT64)));
  }

  /**
   * The sized family's own shapeless draw, {@code np.random.normal()}: omitting {@code size} is the
   * scalar case that {@link #testNpRandomScalarDraw()} reaches through an empty argument list, so
   * the two recognitions are pinned separately.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomSizedScalarDraw()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random.py", "consume6", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * {@code np.random.random([3, 10, 4])}: the only parameter is {@code size}, so a positional list
   * at position 0 is the drawn {@code float64} array's shape (<a
   * href="https://github.com/wala/ML/issues/1561">wala/ML#1561</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandom()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random_random.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_10_4_FLOAT64)));
  }

  /**
   * {@code np.random.random(size=(2, 3))}: the keyword form of {@link #testNpRandomRandom()}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomKeyword()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_random_keyword.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * {@code np.random.random(4)}: an integer {@code size} draws a rank-1 array of that length.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomInt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_np_random_random_int.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT64)));
  }

  /**
   * {@code np.random.random()}: without a {@code size}, the draw is a Python {@code float}, which
   * the analysis encodes as a rank-0 {@code float32} as for the other draws.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomScalar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_random_scalar.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * {@code np.random.random(None)}: an explicit {@code None} size is the scalar draw of {@link
   * #testNpRandomRandomScalar()}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomNone()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_random_none.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * {@code np.random.uniform(0.0, 1.0, None)}: an explicit {@code None} size is the scalar draw for
   * the other sized draws too, since the scalar check precedes the shape read in their shared base
   * (<a href="https://github.com/wala/ML/issues/1561">wala/ML#1561</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomUniformNone()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_uniform_none.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * {@code np.random.random_sample((2, 3))}: the older name of {@code np.random.random} draws the
   * same array.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomSample()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_random_sample.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * {@code np.random.RandomState(0).random((2, 3))}: a {@code RandomState} instance's {@code
   * random} draws as the module-level function does.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomStateRandom()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state_random.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * {@code np.random.RandomState(0).random_sample(4)}: a {@code RandomState} instance's {@code
   * random_sample} draws as the module-level function does.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomStateRandomSample()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state_random_sample.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_FLOAT64)));
  }

  /**
   * A Keras layer called on {@code np.random.random([3, 10, 4])} receives a {@code float32} tensor
   * of that shape in {@code call}, since the layer casts a floating input to its compute dtype.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpRandomRandomLayerInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_random_layer.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_10_4_FLOAT32)));
  }

  /**
   * A seeded generator object reaches the same draws as the module-level surface, so `size` shapes
   * the result exactly as it does for `np.random.uniform` (wala/ML#827).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRandomStateUniform()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state.py",
        "consume_uniform",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 20))));
  }

  /**
   * The same generator's normal draw (wala/ML#827).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRandomStateNormal()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state.py",
        "consume_normal",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3, 4))));
  }

  /**
   * The draw-then-narrow idiom: the cast keeps the drawn shape and changes only the dtype
   * (wala/ML#827). Before the generator was modeled this reached a consumer with its dtype
   * recovered and its shape absent, which is the dangerous half of that pair.
   *
   * <p>Regression guard for <a href="https://github.com/wala/ML/issues/849">wala/ML#849</a>, where
   * converting the narrowed array unioned a ⊤-shaped member beside the exact one and summarized the
   * whole value to unknown rank. The conversion reached the narrowing's allocation and found no
   * generator anchored on it; the receiver is never passed as an argument, so it now resolves
   * through the caller-aware receiver walk.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRandomStateDrawThenCast()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state.py",
        "consume_cast",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 20))));
  }

  /**
   * Control for {@link #testRandomStateDrawThenCast()}: the module-level surface with the same
   * narrowing.
   *
   * <p>This is the control that established the extra member of <a
   * href="https://github.com/wala/ML/issues/849">wala/ML#849</a> did not belong to the generator
   * object, since both surfaces produced it identically. It keeps that role now that the defect is
   * fixed: the two surfaces must stay in agreement, so a regression reaching only one of them fails
   * here rather than passing unnoticed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModuleDrawThenCastControl()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state.py",
        "consume_module_cast",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 20))));
  }

  /**
   * Isolates the tensor conversion from the narrowing (wala/ML#849): consuming a narrowed array
   * directly, without converting it, is exact and single-membered. Together with the two blocked
   * cases above, this places the extra member on the conversion of a narrowed value rather than on
   * the narrowing, which an earlier reading of this issue had it on.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRawCastProbe()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_random_state.py",
        "consume_raw_cast",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 20))));
  }

  /**
   * The array arm of {@code permutation}: the draw shuffles along the first axis only, so the
   * argument's shape survives it unchanged (wala/ML#858). Before it was modeled the value reached
   * its consumer with no rank at all, which forfeits every axis rather than one.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testPermutationArrayArm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_permutation.py",
        "consume_array_arm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 20))));
  }

  /**
   * The integer arm, which disagrees with the array arm and is why the two are distinguished rather
   * than collapsed into a pass-through: {@code permutation(10)} is a shuffled {@code arange}, rank
   * one of that length, where passing the integer's own scalar shape through would report a scalar
   * the runtime never produces.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testPermutationIntegerArm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_permutation.py",
        "consume_int_arm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 10))));
  }

  /**
   * The module-level surface of the same operation, which must agree with the generator object's.
   * The two are separate classes in the model, so one can be wired without the other.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testPermutationModuleSurface()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_permutation.py",
        "consume_module_arm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3, 7))));
  }

  /**
   * An integer argument that carries more than one value, so no single length resolves. The result
   * is still rank one and still indices; only the extent degrades. Falling through to the array arm
   * here would map the number to its own scalar shape and report a scalar where the runtime gives a
   * vector, which is the same confidently wrong shape the two arms exist to prevent, reached by the
   * other route (wala/ML#858).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testPermutationMultiValuedLength()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_permutation_multivalued.py",
        "consume_multivalued",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An integer of unknown value is the integer arm: the draw is a vector of indices, not the
   * integer's own scalar shape (<a href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
   */
  @Test
  public void testPermutationUnknownLength()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_permutation_unknown_length.py",
        "consume_positional",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An integer that is a literal on one path and of unknown value on the other is still the integer
   * arm (<a href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
   */
  @Test
  public void testPermutationLiteralOrUnknownLength()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_permutation_unknown_length.py",
        "consume_mixed",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An argument that is an integer on one path and an array on the other reads its integer member
   * as a vector, never as the integer's scalar (<a
   * href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
   */
  @Test
  public void testPermutationArrayOrInteger()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // TODO: wala/ML#859, expecting `(3,)` of float64 and `(4,)` of int64 once each member is read
    // under its own arm. Today the set takes the array arm whole: the literal's length is lost, its
    // int32 joins the dtypes, and the shapes and dtypes cross.
    test(
        "tf2_test_permutation_unknown_length.py",
        "consume_array_or_integer",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_64, asList(new NumericDim(3))),
                new TensorType(INT_32, asList(new NumericDim(3))),
                new TensorType(INT_64, asList(new NumericDim(3))),
                new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE)),
                new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)),
                new TensorType(INT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * Rows indexed by a permutation of unknown length keep the axis they index (<a
   * href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
   */
  @Test
  public void testPermutationUnknownLengthRows()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_permutation_unknown_length.py",
        "consume_rows",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE, new NumericDim(7))))));
  }

  /**
   * A stack of an array and its rows indexed by a permutation of unknown length has both their axes
   * and the new one (<a href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
   */
  @Test
  public void testPermutationUnknownLengthStacked()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_permutation_unknown_length.py",
        "consume_stacked",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_64,
                    asList(UnresolvedDim.INSTANCE, new NumericDim(7), new NumericDim(2))))));
  }
}
