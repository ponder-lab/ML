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

  /**
   * The eager readings of an accumulator that grows from {@code (0, 4)} by a row per iteration: its
   * initial value, and an {@code Unresolved} extent for the steps, the first among them.
   */
  private static final Set<TensorType> EAGER_GROWTH =
      Set.of(
          TensorType.of(FLOAT_32, 0, 4),
          new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))));

  /** The readings of the same accumulator where the loop may run traced, with the invariant's. */
  private static final Set<TensorType> TRACED_GROWTH =
      Set.of(
          TensorType.of(FLOAT_32, 0, 4),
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
   * An accumulator a loop run eagerly grows: its initial value and an {@code Unresolved} extent for
   * its steps, with no {@code Dynamic} member from the invariant.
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

  /**
   * A loop's result unpacked into names, as a sampler's is (wala/ML#1379): the count is a scalar.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnpackedCount() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unpacked_count", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32))));
  }

  /**
   * The unpacked result's samples, which keep their shape: exactly {@code (2, 1)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnpackedSamples() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_unpacked_prev", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 2, 1))));
  }

  /**
   * The unpacked result's output, which grows by a sample per iteration: its initial {@code (2, 1)}
   * and an {@code Unresolved} extent for its steps, where TensorFlow gives {@code (2, 4)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnpackedOutput() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unpacked_output",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 2, 1),
                new TensorType(INT_32, asList(new NumericDim(2), UnresolvedDim.INSTANCE)))));
  }

  /**
   * A loop's result iterated: each element is one loop variable's last value.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testIteratedResult() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_iterated",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32), TensorType.of(INT_32, 2, 1))));
  }

  /**
   * A two-variable loop's result stacked: two elements, as TensorFlow's {@code (2, 2, 3)} has, not
   * one per position the loop's summary writes.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testStackedResult() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_stacked", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2, 3))));
  }

  /**
   * A two-variable loop's result concatenated: {@code (4, 3)}, from its two elements.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConcatenatedResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_concatenated", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * Loop variables that are a list of two or of three, in one call: a result of two or three,
   * stacked.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testEitherLength() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_either",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2, 3), TensorType.of(FLOAT_32, 3, 2, 3))));
  }

  /**
   * Two calls, one of two loop variables and one of three: each result stacks its own count.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTwoCallLengths() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_two_sites",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2, 3), TensorType.of(FLOAT_32, 3, 2, 3))));
  }

  /**
   * Nine loop variables, one more than the loop's summary passes the condition and the body: the
   * result still has nine, stacked.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNineStacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_nine", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 9, 2, 3))));
  }

  /**
   * Nine loop variables: the ninth element of the result.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNinthElement() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_ninth", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * Loop variables made by repeating a list, whose elements are its contents rather than positions:
   * an element of the unpacked result is {@code (2, 3)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRepeatedElement() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_repeated", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A body that returns a value of another rank than the loop variable's initial one, which an
   * unknown-rank invariant allows: the initial {@code (3,)} and the body's {@code (2, 2)}, which no
   * initial value pairs with and which is kept after the solve, as TensorFlow gives it. The body
   * builds it from constants alone, so every iteration gives it, and no unknown rank is added
   * (wala/ML#1385).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRankChange() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_rank_change",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3), TensorType.of(FLOAT_32, 2, 2))));
  }

  /**
   * A body that adds an axis to the loop variable on every iteration (wala/ML#1385): the initial
   * {@code (3,)}, the first step {@code (1, 3)}, and the unknown rank, since the body's {@code
   * expand_dims} reads only the initial value and does not show the steps past the first, where
   * TensorFlow gives {@code (1, 1, 3)} after two.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRankGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_rank_growth",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 3),
                TensorType.of(FLOAT_32, 1, 3),
                TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A body that stacks the loop variable with itself on every iteration (wala/ML#1385): the initial
   * {@code (3,)}, the first step {@code (2, 3)}, and the unknown rank, where TensorFlow gives
   * {@code (2, 2, 3)} after two.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testStackedGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_stacked_growth",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 3),
                TensorType.of(FLOAT_32, 2, 3),
                TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Eight loop variables, unpacked, with the growing accumulator passed on to another function, as
   * a streaming decoder's feature loop does: its initial {@code (0, 5, 8)} and an {@code
   * Unresolved} extent for its steps, where TensorFlow gives {@code (3, 5, 8)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCalleeOfUnpackedResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_decoded",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 0, 5, 8),
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, new NumericDim(5), new NumericDim(8))))));
  }

  /**
   * A namedtuple as the loop variables, read by a field's name after the loop: the loop returns a
   * namedtuple of the same type, so the name reads the loop variable at its position
   * (wala/ML#1379).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNamedTupleField() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_named_field", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A namedtuple as the loop variables, read by position after the loop.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNamedTupleIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_named_index", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A namedtuple as the loop variables, unpacked after the loop.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNamedTupleUnpacked()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_named_unpacked", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A namedtuple loop variable the body grows, read by name after the loop: the name reads the
   * joined loop variable, its initial {@code (0, 4)} and an {@code Unresolved} extent for its
   * steps, where TensorFlow gives {@code (3, 4)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNamedTupleGrowth() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_named_growth", 1, 1, Map.of(2, EAGER_GROWTH));
  }

  /**
   * Two loop variables in a namedtuple, stacked after the loop: two elements, as TensorFlow's
   * {@code (2, 2, 3)} has.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNamedTupleStacked() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_named_stack", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2, 3))));
  }

  /**
   * A namedtuple as the one loop variable in a list, read by name after the loop.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testListedNamedTuple() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_listed_named", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A namedtuple as the one loop variable in a list, whose field the body reads by name.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBodyFieldRead() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_body_value", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A dict as the one loop variable in a list, read by key after the loop.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testListedDict() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_keyed", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * A tensor as the loop variables, which TensorFlow rejects, so the call that follows never runs:
   * the loop's result is the loop variables as they are, as a summary returning them would make it.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTensorLoopVariables()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_bare", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32))));
  }

  /**
   * Loop variables in either of two namedtuple types whose fields are in swapped orders, read by
   * name after the loop. The name reads both types' positions, each of which joins both types'
   * fields, and the body's arithmetic over them adds more, beside TensorFlow's {@code (2, 3)} of
   * {@code float32}. Each call's flag picks one type, so the arms that build the other add no
   * member of unknown dtype (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   *
   * <p>TODO: Read the field at each type's position only, {@code (2, 3)} of {@code float32}
   * (https://github.com/wala/ML/issues/1387).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testSwappedNamedTuples()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_swapped",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 3),
                TensorType.of(FLOAT_32),
                new TensorType(FLOAT_32, null),
                TensorType.of(FLOAT_64, 2, 3),
                TensorType.of(FLOAT_64),
                new TensorType(FLOAT_64, null),
                TensorType.of(INT_32, 2, 3),
                TensorType.of(INT_32),
                new TensorType(INT_32, null))));
  }
}
