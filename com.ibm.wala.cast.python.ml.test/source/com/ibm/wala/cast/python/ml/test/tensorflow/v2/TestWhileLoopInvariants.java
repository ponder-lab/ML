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
 * Tests that a {@code tf.while_loop}'s {@code shape_invariants} gives its loop variables the shapes
 * the condition and the body see, so an accumulator the body grows has {@code None} on the growing
 * axis however its initial value reads (<a
 * href="https://github.com/wala/ML/issues/1379">wala/ML#1379</a>).
 *
 * <p>The fixture's loop functions run both eagerly and under {@code tf.function}, so each read
 * joins the eager values, the initial value and the body's one step of growth widened to {@code
 * Unresolved}, with the invariant's traced shape.
 */
public class TestWhileLoopInvariants extends AbstractTensorTest {

  private static final String FILE = "tf2_test_while_loop_invariants.py";

  /** The accumulator's initial value. */
  private static final TensorType TENSOR_0_4_FLOAT32 = TensorType.of(FLOAT_32, 0, 4);

  /**
   * The accumulator's eager iterations, whose extents the body's seed shows only one step of. The
   * first step is a value of this, so it is not a member of its own (wala/ML#1379).
   */
  private static final TensorType TENSOR_UNRESOLVED_4_FLOAT32 =
      new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4)));

  /** The eager readings of a growing accumulator. */
  private static final Set<TensorType> EAGER_GROWTH =
      Set.of(TENSOR_0_4_FLOAT32, TENSOR_UNRESOLVED_4_FLOAT32);

  /** The accumulator's type where the invariant leaves its first axis {@code None}. */
  private static final TensorType TENSOR_NONE_4_DYNAMIC_FLOAT32 =
      new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(4)));

  /**
   * The condition sees the accumulator with the invariant's {@code None} first axis, not the
   * initial value's extent of 0.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCondition() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_cond", 1, 1, Map.of(2, union(EAGER_GROWTH, TENSOR_NONE_4_DYNAMIC_FLOAT32)));
  }

  /**
   * The body sees the accumulator as the condition does.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBody() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_body", 1, 1, Map.of(2, union(EAGER_GROWTH, TENSOR_NONE_4_DYNAMIC_FLOAT32)));
  }

  /**
   * A scalar invariant keeps the counter a scalar of its own dtype.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testScalarInvariant() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_counter", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * An invariant of unknown rank, {@code tf.TensorShape(None)}, passed positionally, leaves the
   * accumulator's rank unknown.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnknownRankInvariant()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unknown_rank",
        1,
        1,
        Map.of(2, union(EAGER_GROWTH, TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * An invariant this does not read, {@code i.get_shape()}, leaves the counter as it flows.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGetShapeInvariant() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_get_shape", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * An invariant axis whose size the analysis cannot read leaves the incoming axis as it is, while
   * its {@code None} axis is still relaxed.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnreadInvariantAxis()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unread_axis",
        1,
        1,
        Map.of(2, union(EAGER_GROWTH, TENSOR_NONE_4_DYNAMIC_FLOAT32)));
  }

  /**
   * An invariant axis that may be {@code None}, {@code None if flag else 4}, is {@code Dynamic}
   * where the flag holds: TensorFlow gives the body {@code (None, None)} there, so keeping the
   * incoming 4 would be a wrong concrete size. Where the flag does not hold, as at the calls that
   * pass {@code False}, the axis is 4 and the body gets {@code (None, 4)} (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testMaybeNoneInvariantAxis()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_maybe_none",
        1,
        1,
        Map.of(
            2,
            union(
                union(
                    EAGER_GROWTH,
                    new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, DynamicDim.INSTANCE))),
                new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * An initial value whose rank the analysis cannot read takes the invariant's shape: the loop
   * variable has the invariant's rank in the condition and the body.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnknownRankInitialValue()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_unknown_initial",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TENSOR_NONE_4_DYNAMIC_FLOAT32)));
  }

  /**
   * Control: a loop with no invariants, whose body keeps the shape, is unchanged.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testNoInvariants() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_kept", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4))));
  }

  /**
   * The loop's result, each loop variable's last value (wala/ML#1379): the initial extent of 0 for
   * a loop that does not run, an {@code Unresolved} extent for one run eagerly, as TensorFlow's
   * {@code (3, 4)} is, and the invariant's {@code None} where it may run traced.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testResult() throws ClassHierarchyException, CancelException, IOException {
    test(
        FILE,
        "consume_result",
        1,
        1,
        Map.of(2, union(EAGER_GROWTH, TENSOR_NONE_4_DYNAMIC_FLOAT32)));
  }

  /**
   * The given members with one more.
   *
   * @param members The members.
   * @param member The one more.
   * @return Their union.
   */
  private static Set<TensorType> union(Set<TensorType> members, TensorType member) {
    Set<TensorType> ret = new java.util.HashSet<>(members);
    ret.add(member);
    return ret;
  }
}
