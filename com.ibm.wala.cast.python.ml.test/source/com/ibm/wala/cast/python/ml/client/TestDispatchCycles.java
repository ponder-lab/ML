package com.ibm.wala.cast.python.ml.client;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;
import java.util.function.ToLongFunction;
import org.junit.Test;

/**
 * Tests the generator dispatch of values that form a cycle: the walk computes each value's dispatch
 * a number of times that does not grow with the number of paths through the cycle, and what the
 * values read does not depend on which of them is dispatched first (<a
 * href="https://github.com/wala/ML/issues/1274">wala/ML#1274</a>). Computed again at every visit, a
 * cycle's dispatches numbered its simple paths.
 */
public class TestDispatchCycles extends AbstractTensorTest {

  /** Twelve mutually recursive functions, each returning a call to one of the next two. */
  private static final String RETURN_CYCLE = "tf2_test_dispatch_return_cycle.py";

  /** As {@link #RETURN_CYCLE}, with five functions. */
  private static final String SMALL_RETURN_CYCLE = "tf2_test_dispatch_return_cycle_small.py";

  /** A chain of eighteen binary operators in a loop that carries its first two values. */
  private static final String BINOP_LOOP = "tf2_test_dispatch_binop_loop.py";

  /** Two functions whose results flow into each other. */
  private static final String MUTUAL_RECURSION = "tf2_test_dispatch_mutual_recursion.py";

  /**
   * Two functions, each returning a call through one site to the other or to a base function, so
   * the site's callees are its result's candidates.
   */
  private static final String CALLEE_CYCLE = "tf2_test_dispatch_callee_cycle.py";

  /**
   * A call site whose callees are a function whose return comes from a recursion of its own and a
   * base function.
   */
  private static final String NESTED_CYCLE_CALLEE = "tf2_test_dispatch_nested_cycle_callee.py";

  /**
   * A call site whose two callees each call a helper that calls back into the caller, the second
   * through a function of its own.
   */
  private static final String SHARED_HELPER_CYCLE = "tf2_test_dispatch_shared_helper_cycle.py";

  /**
   * A recursive function that returns its recursive call's result through a constant index into a
   * tuple literal.
   */
  private static final String INDEX_CYCLE = "tf2_test_dispatch_index_cycle.py";

  /** The seeds of the orders other than the pointer analysis's and its reverse to dispatch in. */
  private static final int[] SHUFFLES = {1, 7, 42};

  /**
   * What either call into the cycle reads: the two calls enter the same functions, which the
   * analysis reads once for both, so each result is either call's tensor.
   */
  private static final Set<TensorType> EITHER_ARGUMENT = Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_INT32);

  /** The result of a call to the cycle's first function. */
  @Test
  public void testReturnCycle() throws ClassHierarchyException, CancelException, IOException {
    test(RETURN_CYCLE, "consume", 1, 1, Map.of(2, EITHER_ARGUMENT));
  }

  /** As {@link #testReturnCycle()}, for a call entering the cycle at another function. */
  @Test
  public void testReturnCycleOtherEntry()
      throws ClassHierarchyException, CancelException, IOException {
    test(RETURN_CYCLE, "consume_other", 1, 1, Map.of(2, EITHER_ARGUMENT));
  }

  /**
   * The analysis computes a few hundred dispatches for the twelve functions. Computing each again
   * at every visit, it computed more than twenty million.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testReturnCycleDispatches() throws Exception {
    long dispatches = this.dispatchComputations(RETURN_CYCLE);
    assertTrue(dispatches + " dispatches", dispatches < 5000);
  }

  /** The chain's last value is a tensor of its argument's type. */
  @Test
  public void testBinopLoop() throws ClassHierarchyException, CancelException, IOException {
    test(BINOP_LOOP, "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * As {@link #testReturnCycleDispatches()}, for the loop's chain, whose analysis computed more
   * than seventy thousand dispatches and now computes fewer than a hundred.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testBinopLoopDispatches() throws Exception {
    long dispatches = this.dispatchComputations(BINOP_LOOP);
    assertTrue(dispatches + " dispatches", dispatches < 1000);
  }

  /**
   * The values of the functions' cycle read the same types whichever of them is dispatched first.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testReturnCycleDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(SMALL_RETURN_CYCLE);
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for the loop's chain.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testBinopLoopDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(BINOP_LOOP);
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for two functions whose results flow into each
   * other.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testMutualRecursionDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(MUTUAL_RECURSION);
  }

  /**
   * A subscript of either result reads a row of both base functions' tensors, whichever function's
   * call the walk entered first. Taking the first callee with a generator, a result read the base
   * function of whichever function the walk cut, and dropped the other.
   */
  @Test
  public void testCalleeCycle() throws ClassHierarchyException, CancelException, IOException {
    test(
        CALLEE_CYCLE, "consume", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32, TENSOR_3_INT32)));
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for the functions whose call site chooses among
   * callees.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testCalleeCycleDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(CALLEE_CYCLE);
  }

  /**
   * A subscript of either result reads a row of the recursion's tensor alone, whichever value the
   * walk entered first. Counting a cut inside the recursion as the call's own, the call joined the
   * base function's tensor when the walk entered the call first, and not when it entered the
   * recursion first.
   *
   * <p>TODO: wala/ML#1356, expecting {@code {SCALAR_TENSOR_OF_FLOAT32, TENSOR_3_INT32}}.
   */
  @Test
  public void testNestedCycleCallee() throws ClassHierarchyException, CancelException, IOException {
    test(NESTED_CYCLE_CALLEE, "consume", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for the call whose first callee holds a cycle of
   * its own.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testNestedCycleCalleeDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(NESTED_CYCLE_CALLEE);
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for the callees that reach their caller's cycle
   * through a shared helper.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testSharedHelperCycleDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(SHARED_HELPER_CYCLE);
  }

  /** The result is the argument's tensor. */
  @Test
  public void testIndexCycle() throws ClassHierarchyException, CancelException, IOException {
    test(INDEX_CYCLE, "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * As {@link #testReturnCycleDispatchOrder()}, for the read at a constant index whose candidates
   * reach the cycle and are joined with the rest of the property-read arm.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testIndexCycleDispatchOrder() throws Exception {
    this.assertSameReadingsInEitherOrder(INDEX_CYCLE);
  }

  /**
   * The call site joins the callee that reaches the cycle rather than taking it, while a fixture
   * with no choice among candidates in its cycle joins none.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testCycleJoins() throws Exception {
    long callee = this.analyze(CALLEE_CYCLE, TensorGeneratorFactory::cycleJoins);
    assertTrue(callee + " joins", callee > 0);
    assertEquals(0, this.analyze(BINOP_LOOP, TensorGeneratorFactory::cycleJoins));
  }

  /**
   * No round of a solve retracts a part of an entry an earlier round gave, which an arm that is not
   * monotone in the entries it reads would.
   *
   * @throws Exception On analysis failure.
   */
  @Test
  public void testNoRetractions() throws Exception {
    for (String fixture :
        List.of(
            RETURN_CYCLE,
            SMALL_RETURN_CYCLE,
            BINOP_LOOP,
            MUTUAL_RECURSION,
            CALLEE_CYCLE,
            NESTED_CYCLE_CALLEE,
            SHARED_HELPER_CYCLE,
            INDEX_CYCLE))
      assertEquals(
          fixture, 0, this.analyze(fixture, builder -> TensorGeneratorFactory.solves(builder)[2]));
  }

  /**
   * How many dispatches a fixture's analysis computes.
   *
   * @param fixture The fixture.
   * @return The count.
   */
  private long dispatchComputations(String fixture) throws Exception {
    return this.analyze(fixture, TensorGeneratorFactory::dispatchComputations);
  }

  /**
   * Analyzes a fixture and reads a count off its builder.
   *
   * @param fixture The fixture.
   * @param count The count's reader.
   * @return The count.
   */
  private long analyze(String fixture, ToLongFunction<PythonSSAPropagationCallGraphBuilder> count)
      throws Exception {
    PythonTensorAnalysisEngine engine = makeEngine(Collections.<File>emptyList(), fixture);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    builder.makeCallGraph(builder.getOptions());
    engine.performAnalysis(builder);
    return count.applyAsLong(builder);
  }

  /**
   * Asserts that every value of a fixture with a generator reads the same types when the values are
   * dispatched in the pointer analysis's order as when they are dispatched in its reverse or in
   * {@link #SHUFFLES shuffled} orders, so a value in a cycle is reached first from different
   * values.
   *
   * @param fixture The fixture.
   */
  private void assertSameReadingsInEitherOrder(String fixture) throws Exception {
    Map<String, Set<TensorType>> forward = this.readings(fixture, -1);
    assertFalse(fixture + " dispatched no generator", forward.isEmpty());
    assertEquals(forward, this.readings(fixture, 0));
    for (int seed : SHUFFLES) assertEquals("seed " + seed, forward, this.readings(fixture, seed));
  }

  /**
   * Dispatches every value of a fixture, as an analysis does, with the resolver installed so the
   * dispatches are memoized, and reads each generator's types.
   *
   * @param fixture The fixture.
   * @param order {@code -1} to dispatch the values in the pointer analysis's order, {@code 0} in
   *     its reverse, and otherwise the seed of a shuffle of it.
   * @return The types each value with a generator reads, by the value's pointer key.
   */
  private Map<String, Set<TensorType>> readings(String fixture, int order) throws Exception {
    PythonTensorAnalysisEngine engine = makeEngine(Collections.<File>emptyList(), fixture);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    builder.makeCallGraph(builder.getOptions());
    WorklistTypeResolver.install(builder);
    try {
      // A snapshot: dispatch creates points-to set variables for keys it reads.
      List<PointerKey> keys = new ArrayList<>();
      builder.getPointerAnalysis().getPointerKeys().forEach(keys::add);
      if (order == 0) Collections.reverse(keys);
      else if (order > 0) Collections.shuffle(keys, new Random(order));
      Map<String, Set<TensorType>> ret = new TreeMap<>();
      for (PointerKey key : keys) {
        if (builder.getPropagationSystem().isImplicit(key)) continue;
        PointsToSetVariable variable = builder.getPropagationSystem().findOrCreatePointsToSet(key);
        TensorGenerator generator;
        try {
          generator = TensorGeneratorFactory.getGenerator(variable, builder);
        } catch (IllegalArgumentException e) {
          continue;
        }
        if (generator == null) continue;
        Set<TensorType> other = ret.put(key + "", generator.getTensorTypes(builder));
        assertTrue(key + " names two values", other == null);
      }
      assertEquals("parts a round retracted", 0, TensorGeneratorFactory.solves(builder)[2]);
      return ret;
    } finally {
      WorklistTypeResolver.uninstall(builder, false);
      TensorGenerator.clearCaches(builder);
    }
  }
}
