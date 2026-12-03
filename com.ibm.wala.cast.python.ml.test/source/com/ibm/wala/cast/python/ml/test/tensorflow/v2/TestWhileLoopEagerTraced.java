package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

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
 * Tests how a {@code tf.while_loop}'s loop variables are read where the loop runs eagerly and where
 * it may run traced (<a href="https://github.com/wala/ML/issues/1379">wala/ML#1379</a>), on {@code
 * tf2_test_while_loop_eager_traced.py}. Eagerly, the body sees the initial value and then what it
 * last returned, and {@code shape_invariants} is ignored; traced, it sees the invariant's shape.
 */
public class TestWhileLoopEagerTraced extends AbstractTensorTest {

  private static final String FILE = "tf2_test_while_loop_eager_traced.py";

  /** The eager readings of an accumulator that grows from {@code (0, 4)} by a row per iteration. */
  private static final Set<TensorType> EAGER_GROWTH =
      Set.of(
          TensorType.of(FLOAT_32, 0, 4),
          TensorType.of(FLOAT_32, 1, 4),
          new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))));

  /** The readings of the same accumulator where the loop may run traced, with the invariant's. */
  private static final Set<TensorType> TRACED_GROWTH =
      Set.of(
          TensorType.of(FLOAT_32, 0, 4),
          TensorType.of(FLOAT_32, 1, 4),
          new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))),
          new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(4))));

  /**
   * A sampler's loop that runs eagerly: its samples keep their shape, so they read exactly {@code
   * (2, 1)}, though the invariant leaves the second axis {@code None}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testEagerSamples() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_sampled", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2, 1))));
  }

  /**
   * An accumulator a loop run eagerly grows: its initial value, its first step, and an {@code
   * Unresolved} extent for the steps past it, with no {@code Dynamic} member from the invariant.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testEagerGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_eager_growth", 1, 1, Map.of(2, EAGER_GROWTH));
  }

  /**
   * A loop two callers run with different initial values that it does not grow. Both callers' loops
   * share one body, whose return therefore holds both values, so each loop joins its initial value
   * with the other's and reads an {@code Unresolved} extent beside the two exact ones. That is
   * sound, though TensorFlow gives only {@code (2, 4)} and {@code (3, 4)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTwoCallers() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_two_callers",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 4),
                TensorType.of(FLOAT_32, 3, 4),
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * The same loop in a model's {@code train_step}, which {@code fit} runs traced: the invariant's
   * {@code Dynamic} axis joins the eager readings.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testFitGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_fit_growth", 1, 1, Map.of(2, TRACED_GROWTH));
  }

  /**
   * The loop under a function the decorator factory {@code @tf.function(input_signature=[...])}
   * wraps: the factory's {@code Function} is applied to the function.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testDecoratorFactoryGrowth()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_factory_growth", 1, 1, Map.of(2, TRACED_GROWTH));
  }

  /**
   * The loop under a function {@code @tf.function(jit_compile=False)} wraps, the factory with an
   * option and no signature.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testDecoratorOptionGrowth()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_jit_growth", 1, 1, Map.of(2, TRACED_GROWTH));
  }

  /**
   * The loop under a bound method {@code tf.function(self._step)} wraps and stores on the instance.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBoundMethodGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_bound_growth", 1, 1, Map.of(2, TRACED_GROWTH));
  }

  /**
   * The loop under another object's method {@code tf.function(obj.method)} wraps.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testWrappedMethodGrowth()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_wrapped_method_growth", 1, 1, Map.of(2, TRACED_GROWTH));
  }

  /**
   * The same loop in the model's own {@code predict} method, which the program calls directly and
   * which therefore runs eagerly.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUserPredictGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_predict_growth", 1, 1, Map.of(2, EAGER_GROWTH));
  }

  /**
   * The same loop under {@code fit} on a model compiled with {@code run_eagerly=True}, which runs
   * its steps eagerly.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRunEagerlyGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_run_eagerly_growth", 1, 1, Map.of(2, EAGER_GROWTH));
  }
}
