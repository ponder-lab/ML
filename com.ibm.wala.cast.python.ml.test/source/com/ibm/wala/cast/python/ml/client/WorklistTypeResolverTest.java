package com.ibm.wala.cast.python.ml.client;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;
import static org.junit.Assume.assumeFalse;

import com.ibm.wala.cast.python.ml.client.WorklistTypeResolver.RecomputationCause;
import com.ibm.wala.cast.python.ml.client.WorklistTypeResolver.RecomputationOutcome;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.CompoundDim;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Supplier;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.After;
import org.junit.Test;

/**
 * Unit tests for the wala/ML#365 Phase 2 engine's value semantics, driven directly with synthetic
 * queries so the corners the integration tests cannot force are pinned: the legacy null-dtype
 * translation, the {@code IllegalArgumentException} fallback, and the pure-cycle promotion.
 *
 * <p>Lives in the {@code client} package (split-package, like {@link LoggablesTest}) for the
 * engine's package-private API.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class WorklistTypeResolverTest {

  @After
  public void uninstall() {
    WorklistTypeResolver.uninstall(null, true);
  }

  /** An acyclic chain evaluates inline and the demanded root sees its dependency's final value. */
  @Test
  public void testAcyclicChain() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    Object result = engine.demand("A", () -> engine.read("B", () -> scalar, true), true);

    assertEquals(scalar, result);
  }

  /**
   * A value past the member cap keeps its ranks: its vectors widen to one vector of an unresolved
   * size, and its one matrix stands (wala/ML#1522).
   */
  @Test
  public void testMemberCapKeepsRanks() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Set<List<Dimension<?>>> members = new HashSet<>();
    for (int size = 1; size <= 20; size++) members.add(List.of(new NumericDim(size)));
    members.add(List.of(new NumericDim(2), new NumericDim(2)));
    Object result = engine.demand("WIDE", () -> ShapeResult.of(members), true);

    assertEquals(
        ShapeResult.of(
            Set.of(List.of(UnresolvedDim.INSTANCE), List.of(new NumericDim(2), new NumericDim(2)))),
        result);
  }

  /**
   * A cycle whose one query adds a vector of a new size at each evaluation stops at the widened
   * vector once it passes the member cap: no later value of the cycle holds the widened vector
   * beside another, as it would climbing back toward the cap (wala/ML#1522).
   */
  @Test
  public void testWidenedQueryStaysWidened() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    boolean[] climbedBack = {false};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // GROW_A passes GROW_B through, and GROW_B adds to GROW_A a vector one longer than its count.
    transfers.add(() -> engine.read("GROW_B", transfers.get(1), true));
    transfers.add(
        () -> {
          ShapeResult a = (ShapeResult) engine.read("GROW_A", transfers.get(0), true);

          if (a.members().size() > 1 && a.members().contains(List.of(UnresolvedDim.INSTANCE)))
            climbedBack[0] = true;
          int size = a.members().size() + 1;
          return a.union(ShapeResult.of(Set.of(List.of(new NumericDim(size)))));
        });
    Object result = engine.demand("GROW_A", transfers.get(0), true);

    assertEquals(ShapeResult.of(Set.of(List.of(UnresolvedDim.INSTANCE))), result);
    assertFalse(climbedBack[0]);
  }

  /**
   * Two shapes join axis by axis: an axis they agree on stands, and two differing sizes join to the
   * more unknown of them, ragged before unknown at run time before unresolved. A symbolic size
   * joins as an unresolved one, and so does a product with no ragged or dynamic factor
   * (wala/ML#1522).
   */
  @Test
  public void testJoinAxes() {
    Dimension<?> three = new NumericDim(3);
    Dimension<?> four = new NumericDim(4);
    Dimension<?> placeholder = new SymbolicDim("?");
    Dimension<?> dynamicProduct = new CompoundDim(List.of(DynamicDim.INSTANCE, three));
    Dimension<?> fixedProduct = new CompoundDim(List.of(three, four));

    assertEquals(
        List.of(three, UnresolvedDim.INSTANCE, DynamicDim.INSTANCE, RaggedDim.INSTANCE),
        WorklistTypeResolver.joinAxes(
            List.of(three, three, DynamicDim.INSTANCE, RaggedDim.INSTANCE),
            List.of(three, four, four, DynamicDim.INSTANCE)));
    assertEquals(
        List.of(
            placeholder,
            UnresolvedDim.INSTANCE,
            DynamicDim.INSTANCE,
            UnresolvedDim.INSTANCE,
            UnresolvedDim.INSTANCE),
        WorklistTypeResolver.joinAxes(
            List.of(
                placeholder, placeholder, dynamicProduct, new SymbolicDim("batch"), fixedProduct),
            List.of(placeholder, four, four, four, four)));
  }

  /**
   * A value's members of one rank widen to the same shape in whichever order the fold meets them
   * (wala/ML#1522): the sizes 5 and 7 and the placeholder join to one unresolved size either way.
   */
  @Test
  public void testKeepRanksIsOrderInvariant() {
    List<Dimension<?>> five = List.of(new NumericDim(5));
    List<Dimension<?>> seven = List.of(new NumericDim(7));
    List<Dimension<?>> placeholder = List.of(new SymbolicDim("?"));
    Set<List<Dimension<?>>> placeholderSecond =
        new LinkedHashSet<>(List.of(five, placeholder, seven));
    Set<List<Dimension<?>>> placeholderLast =
        new LinkedHashSet<>(List.of(five, seven, placeholder));

    ShapeResult widened = WorklistTypeResolver.keepRanks(ShapeResult.of(placeholderSecond));

    assertEquals(widened, WorklistTypeResolver.keepRanks(ShapeResult.of(placeholderLast)));
    assertEquals(ShapeResult.of(Set.of(List.of(UnresolvedDim.INSTANCE))), widened);
  }

  /**
   * The legacy dtype convention returns {@code null} for ⊤ and callers null-check it to run
   * fallback arms; the engine must hand the reader back {@code null}, not a normalized set.
   */
  @Test
  public void testNullDtypeSurvives() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    assertNull(engine.demand("D", () -> null, false));
  }

  /**
   * A transfer that throws {@code IllegalArgumentException} reads as the unknown value of the
   * query's kind.
   */
  @Test
  public void testIllegalArgumentReadsAsUnknown() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Object result =
        engine.demand(
            "E",
            () -> {
              throw new IllegalArgumentException("synthetic");
            },
            true);

    assertEquals(ShapeResult.unknown(), result);
  }

  /**
   * A transfer that throws is counted (wala/ML#925). The census's caught-exception count is the
   * instrument the integration witnesses read as 0, and a 0 means nothing unless a throw reads as 1
   * somewhere: this is that control.
   */
  @Test
  public void testCaughtExceptionIsCounted() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    engine.demand(
        "E",
        () -> {
          throw new IllegalArgumentException("synthetic");
        },
        true);
    engine.demand("F", () -> EnumSet.of(DType.FLOAT32), false);

    PythonTensorAnalysisEngine.ResolverCensus census = WorklistTypeResolver.uninstall(null, true);
    assertEquals(1, census.caughtQueryExceptions());
    assertNull("uninstalled once", WorklistTypeResolver.uninstall(null, true));
  }

  /**
   * The catch's fine line names the throwing frame and the first frame outside the throwing class
   * (wala/ML#925): a shared helper's own line names the mechanism, the caller is the site that has
   * to change. Here the transfer throws from this class and is called from the resolver.
   */
  @Test
  public void testCaughtExceptionNamesItsCaller() {
    Logger logger = Logger.getLogger(WorklistTypeResolver.class.getName());
    List<String> messages = new ArrayList<>();
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            messages.add(record.getMessage());
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    Level old = logger.getLevel();
    logger.setLevel(Level.FINE);
    logger.addHandler(handler);
    try {
      WorklistTypeResolver engine = WorklistTypeResolver.install(null);
      engine.demand(
          "E",
          () -> {
            throw new IllegalArgumentException("synthetic");
          },
          true);
    } finally {
      logger.removeHandler(handler);
      logger.setLevel(old);
    }

    String line =
        messages.stream()
            .filter(m -> m != null && m.startsWith("Worklist transfer IAE"))
            .findFirst()
            .orElse("");
    assertTrue(line, line.contains(WorklistTypeResolverTest.class.getName() + ".lambda$"));
    assertTrue(line, line.contains(" called from " + WorklistTypeResolver.class.getName() + "."));
    assertTrue(line, line.endsWith("treating as ⊤."));
  }

  /**
   * A dependency chain longer than the Java stack can hold as nested evaluations still resolves:
   * each query reads the next, and only the last has a value of its own. Evaluating every
   * first-sighted read inline made the chain's length the stack's depth, which overflowed on a
   * whole-program analysis.
   */
  @Test
  public void testDeepAcyclicChain() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Object result = engine.demand(0, chainLink(engine, 0, false), false);

    assertEquals(EnumSet.of(DType.FLOAT32), result);
  }

  /**
   * A deep chain whose links read an empty dependency as unknown, as a generator's fallback arm
   * does, settles at the base's value: a link that ran before its dependency was evaluated must not
   * keep the unknown it read then.
   */
  @Test
  public void testDeepChainRetractsInterimUnknown() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Object result = engine.demand(0, chainLink(engine, 0, true), false);

    assertEquals(EnumSet.of(DType.FLOAT32), result);
  }

  /**
   * A dependency cycle longer than the inline depth bound, entered from a member with a base value,
   * settles at that value at every member: the cycle closes at the member it was entered from, as
   * it does on an unbounded stack, rather than being re-entered from a later member on each retry.
   */
  @Test(timeout = 60_000)
  public void testCycleLongerThanInlineBound() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Object result = engine.demand(0, ringLink(engine, 0), false);

    assertEquals(EnumSet.of(DType.FLOAT32), result);
    assertEquals(
        EnumSet.of(DType.FLOAT32),
        engine.demand(RING_LENGTH / 2, ringLink(engine, RING_LENGTH / 2), false));
  }

  /** The length of the ring in the long-cycle test, beyond the inline depth bound. */
  private static final int RING_LENGTH = 1_000;

  /**
   * The transfer of one link of a dtype ring: link {@code i} reads link {@code (i + 1) mod n}, and
   * link 0 also contributes float32.
   *
   * @param engine The engine.
   * @param i The link's index, which is also its key.
   * @return The link's transfer.
   */
  private static Supplier<Object> ringLink(WorklistTypeResolver engine, int i) {
    return () -> {
      Object next =
          engine.read((i + 1) % RING_LENGTH, ringLink(engine, (i + 1) % RING_LENGTH), false);
      if (i != 0) return next;
      Set<DType> joined = EnumSet.of(DType.FLOAT32);
      if (next instanceof Set<?> set) for (Object o : set) joined.add((DType) o);
      return joined;
    };
  }

  /** The length of the chains in the deep-chain tests, far beyond a default thread stack. */
  private static final int DEEP_CHAIN_LENGTH = 100_000;

  /**
   * The transfer of one link of a deep dtype chain: link {@code i} reads link {@code i + 1}, and
   * the last link is float32.
   *
   * @param engine The engine.
   * @param i The link's index, which is also its key.
   * @param emptyIsUnknown Whether an empty dependency reads as unknown ({@code null}).
   * @return The link's transfer.
   */
  private static Supplier<Object> chainLink(
      WorklistTypeResolver engine, int i, boolean emptyIsUnknown) {
    return () -> {
      if (i == DEEP_CHAIN_LENGTH) return EnumSet.of(DType.FLOAT32);
      Object next = engine.read(i + 1, chainLink(engine, i + 1, emptyIsUnknown), false);
      if (emptyIsUnknown && next instanceof Set<?> set && set.isEmpty()) return null;
      return next;
    };
  }

  /** A dtype query's value passes through unchanged. */
  @Test
  public void testDtypeValue() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    Object result = engine.demand("F", () -> EnumSet.of(DType.FLOAT32), false);

    assertEquals(EnumSet.of(DType.FLOAT32), result);
  }

  /**
   * A dependency cycle with no external base stabilizes at the iteration bottom, which would read
   * as "not a tensor"; the promotion pass must lift it to the unknown-marked element instead.
   */
  @Test
  public void testPureCyclePromotesToUnknown() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    // Mutually recursive transfers: each reads the other and contributes nothing of its own.
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          engine.read("CYCLE_B", transfers.get(1), true);
          return ShapeResult.bottom();
        });
    transfers.add(
        () -> {
          engine.read("CYCLE_A", transfers.get(0), true);
          return ShapeResult.bottom();
        });

    Object result = engine.demand("CYCLE_A", transfers.get(0), true);

    assertEquals(ShapeResult.unknown(), result);
  }

  /**
   * The wala/ML#753 join-history class in vitro: a transfer that collapsed to the unknown-marked
   * element because it consumed an interim (still-bottom) cycle read joins the mark permanently,
   * even though its recomputation against the settled value is precise. The post-fixpoint
   * canonicalization must replace the marked value with the precise recomputation.
   */
  @Test
  public void testCanonicalizationRetractsStaleCollapse() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // STALE_C collapses to ⊤ while its partner is interim and is precise once it settles.
    transfers.add(
        () -> {
          ShapeResult d = (ShapeResult) engine.read("STALE_D", transfers.get(1), true);
          return d.members().isEmpty() ? ShapeResult.unknown() : d;
        });
    // STALE_D reads its partner (recording the cycle) but has its own external base.
    transfers.add(
        () -> {
          engine.read("STALE_C", transfers.get(0), true);
          return scalar;
        });

    assertEquals(scalar, engine.demand("STALE_D", transfers.get(1), true));
    assertEquals(scalar, engine.demand("STALE_C", transfers.get(0), true));
  }

  /**
   * The canonicalization recomputes with the settled state, and a non-monotone transfer may then
   * yield ⊥ where the iteration had settled a real value; the replacement must keep the settled
   * value, since the evidence that the value is a tensor stands and the pure-cycle promotion's ⊤
   * would otherwise be reclassified as "not a tensor."
   */
  @Test
  public void testCanonicalizationKeepsSettledOverBottom() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] evaluations = {0};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // GUARD_G contributes its base only on the first evaluation and ⊥ afterwards.
    transfers.add(
        () -> {
          engine.read("GUARD_H", transfers.get(1), true);
          return evaluations[0]++ == 0 ? scalar : ShapeResult.bottom();
        });
    transfers.add(
        () -> {
          engine.read("GUARD_G", transfers.get(0), true);
          return ShapeResult.bottom();
        });

    assertEquals(scalar, engine.demand("GUARD_G", transfers.get(0), true));
    assertEquals(
        engine.settlementCensus(),
        2,
        engine.recomputations(RecomputationCause.STALE, RecomputationOutcome.KEPT));
  }

  /**
   * A settled cyclic query whose reads have not changed since its last settled recomputation is not
   * recomputed by a later settlement pass: the recomputation would return the value it settled at.
   * The second demand's own cycle runs that pass.
   */
  @Test
  public void testSettledCycleNotRecomputedWhenUnchanged() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    // The check mode recomputes what the pass skips; this test counts recomputations.
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          runs[0]++;
          engine.read("SKIP_Q", transfers.get(1), true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read("SKIP_P", transfers.get(0), true);
          return scalar;
        });
    assertEquals(scalar, engine.demand("SKIP_P", transfers.get(0), true));
    int afterFirstDemand = runs[0];

    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("SKIP_S", others.get(1), true);
          return scalar;
        });
    others.add(
        () -> {
          engine.read("SKIP_R", others.get(0), true);
          return scalar;
        });
    assertEquals(scalar, engine.demand("SKIP_R", others.get(0), true));

    assertEquals(afterFirstDemand, runs[0]);
    assertEquals(scalar, engine.demand("SKIP_P", transfers.get(0), true));
  }

  /**
   * A settled cyclic query whose partner the settlement pass rewrote is recomputed by the next
   * pass, as before: the partner's settled-arm value is a read that changed after the query's own
   * settled recomputation began.
   */
  @Test
  public void testSettledCycleRecomputedWhenPartnerRewritten() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // REWRITE_A passes its partner through and adds a scalar.
    transfers.add(
        () -> ((ShapeResult) engine.read("REWRITE_B", transfers.get(1), true)).union(scalar));
    // REWRITE_B passes REWRITE_A through, and adds a vector only once the state is settled, as a
    // finality-dependent arm does.
    transfers.add(
        () -> {
          ShapeResult a = (ShapeResult) engine.read("REWRITE_A", transfers.get(0), true);
          return engine.isSettling() ? a.union(vector) : a;
        });
    assertEquals(scalar, engine.demand("REWRITE_A", transfers.get(0), true));

    // An unrelated cycle runs another settlement pass, in which REWRITE_A reads the rewritten
    // REWRITE_B.
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("REWRITE_D", others.get(1), true);
          return scalar;
        });
    others.add(
        () -> {
          engine.read("REWRITE_C", others.get(0), true);
          return scalar;
        });
    engine.demand("REWRITE_C", others.get(0), true);

    assertEquals(scalar.union(vector), engine.demand("REWRITE_A", transfers.get(0), true));
  }

  /**
   * A settled recomputation a transfer requested reaches the rest of its cycle in the same pass (<a
   * href="https://github.com/wala/ML/issues/1414">wala/ML#1414</a>): the requesting query's arm
   * fires at settlement and replaces its value, and its partner, which the pass recomputed against
   * the value replaced, is recomputed again against the new one.
   */
  @Test
  public void testRequestedSettlementReachesItsCycle() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // REQUEST_A adds a scalar, and a vector only once its observation is final, as an arm deferred
    // until then does.
    transfers.add(
        () -> {
          ShapeResult b = (ShapeResult) engine.read("REQUEST_B", transfers.get(1), true);
          if (engine.isSettling()) return b.union(scalar).union(vector);
          engine.requestSettledRecomputation();
          return b.union(scalar);
        });
    // REQUEST_B passes REQUEST_A through.
    transfers.add(() -> engine.read("REQUEST_A", transfers.get(0), true));

    assertEquals(scalar.union(vector), engine.demand("REQUEST_A", transfers.get(0), true));
    assertEquals(scalar.union(vector), engine.demand("REQUEST_B", transfers.get(1), true));
  }

  /**
   * The repeated recomputation of a requested settled value settles on a union where its cycle's
   * members would trade values (<a href="https://github.com/wala/ML/issues/1414">wala/ML#1414</a>):
   * the requesting query flips its partner's value at settlement, and the partner passes the
   * query's value through, so a replacing round would trade them forever. The rounds join, so the
   * partner holds both values and the rounds stop short of the cap.
   */
  @Test
  public void testRequestedSettlementOnOscillatorSettlesOnUnion() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // FLIP_A reads a vector until settlement, and there the value FLIP_B does not have.
    transfers.add(
        () -> {
          Object b = engine.read("FLIP_B", transfers.get(1), true);
          if (engine.isSettling()) return scalar.equals(b) ? vector : scalar;
          engine.requestSettledRecomputation();
          return vector;
        });
    // FLIP_B reads a vector until settlement, and there FLIP_A's value.
    transfers.add(
        () -> {
          Object a = engine.read("FLIP_A", transfers.get(0), true);
          return engine.isSettling() ? a : vector;
        });

    assertEquals(scalar, engine.demand("FLIP_A", transfers.get(0), true));
    assertEquals(scalar.union(vector), engine.demand("FLIP_B", transfers.get(1), true));
    String census = engine.settlementCensus();
    assertTrue(census, census.contains("cyclic components stopped at the round cap: 0;"));
  }

  /**
   * The repeated recomputation of a requested settled value stops at the round cap when its cycle
   * keeps growing (<a href="https://github.com/wala/ML/issues/1414">wala/ML#1414</a>): the
   * requesting query adds a member its earlier rounds did not have each time it is recomputed, so
   * the joins ascend for longer than the cap allows before the member widening would end them. The
   * demand returns, the census counts the component, and every member of the cycle, the one two
   * steps from the last round's replacement included, takes the unknown element rather than a value
   * below the fixpoint.
   */
  @Test
  public void testRequestedSettlementOnGrowingCycleStopsAtCap() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] size = {0};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // GROW_A reads GROW_C, and adds a vector of a new size each time it is recomputed at
    // settlement.
    transfers.add(
        () -> {
          ShapeResult c = (ShapeResult) engine.read("GROW_C", transfers.get(2), true);
          if (!engine.isSettling()) {
            engine.requestSettledRecomputation();
            return c.union(scalar);
          }
          return c.union(ShapeResult.of(Set.of(List.of(new NumericDim(++size[0])))));
        });
    // GROW_B passes GROW_A through, and GROW_C passes GROW_B through.
    transfers.add(() -> engine.read("GROW_A", transfers.get(0), true));
    transfers.add(() -> engine.read("GROW_B", transfers.get(1), true));

    assertNotNull(engine.demand("GROW_A", transfers.get(0), true));
    String census = engine.settlementCensus();
    assertTrue(census, census.contains("cyclic components stopped at the round cap: 1;"));
    assertTrue(((ShapeResult) engine.demand("GROW_A", transfers.get(0), true)).hasUnknown());
    assertTrue(((ShapeResult) engine.demand("GROW_B", transfers.get(1), true)).hasUnknown());
    assertTrue(((ShapeResult) engine.demand("GROW_C", transfers.get(2), true)).hasUnknown());
  }

  /**
   * A settled cyclic query that reads itself is recomputed by the next pass after the pass wrote it
   * back, as before: its own written value is an input of its recomputation, though the engine
   * records no read edge from a query to itself.
   */
  @Test
  public void testSelfReadingCycleRecomputedAfterOwnWriteBack() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    ShapeResult matrix = ShapeResult.of(Set.of(List.of(new NumericDim(2), new NumericDim(2))));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // SELF_A reads itself and SELF_B. Once settled, it adds a vector, and a matrix once it holds
    // the
    // vector, so one settled recomputation does not reach its own fixpoint.
    transfers.add(
        () -> {
          ShapeResult self = (ShapeResult) engine.read("SELF_A", transfers.get(0), true);
          ShapeResult b = (ShapeResult) engine.read("SELF_B", transfers.get(1), true);
          if (!engine.isSettling()) return b.union(scalar);
          return self.members().containsAll(vector.members())
              ? self.union(matrix)
              : self.union(vector);
        });
    transfers.add(
        () -> {
          engine.read("SELF_A", transfers.get(0), true);
          return scalar;
        });
    engine.demand("SELF_A", transfers.get(0), true);

    // An unrelated cycle runs another settlement pass.
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("SELF_D", others.get(1), true);
          return scalar;
        });
    others.add(
        () -> {
          engine.read("SELF_C", others.get(0), true);
          return scalar;
        });
    engine.demand("SELF_C", others.get(0), true);

    assertEquals(
        scalar.union(vector).union(matrix), engine.demand("SELF_A", transfers.get(0), true));
    assertEquals(
        engine.settlementCensus(),
        1,
        engine.recomputations(RecomputationCause.OWN_WRITE, RecomputationOutcome.REPLACED));
  }

  /**
   * Runs one more settlement pass, by demanding a cycle of two new queries that each hold a scalar.
   *
   * @param engine The engine.
   * @param name The name the two queries start with.
   */
  private static void settleAnotherCycle(WorklistTypeResolver engine, String name) {
    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          engine.read(name + "_2", transfers.get(1), true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read(name + "_1", transfers.get(0), true);
          return scalar;
        });
    engine.demand(name + "_1", transfers.get(0), true);
  }

  /**
   * The settlement census counts a value that moves back and forth between passes (wala/ML#1293).
   * Two queries on a cycle each take the other's settled value, and a pass recomputes both against
   * the state it found, so each pass swaps the two values. In the first swap, one query has no
   * settled recomputation standing, and the other is stale: it consumed its partner's value before
   * the partner had one. Each later swap is caused by the partner's write-back alone, and gives
   * each query back the value its previous replacement replaced.
   */
  @Test
  public void testCensusCountsValuesMovingBackAndForth() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();
    engine.countRestoredValues(true);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          Object partner = engine.read("SWAP_B", transfers.get(1), true);
          return engine.isSettling() ? partner : scalar;
        });
    transfers.add(
        () -> {
          Object partner = engine.read("SWAP_A", transfers.get(0), true);
          return engine.isSettling() ? partner : vector;
        });

    assertEquals(vector, engine.demand("SWAP_A", transfers.get(0), true));
    String first = engine.settlementCensus();
    assertTrue(
        first,
        first.endsWith(
            "recomputations by cause: stale: 0 the same, 1 replaced (0 restored), 0 kept; on a"
                + " cycle with no settled recomputation standing: 0 the same, 1 replaced (0"
                + " restored), 0 kept"));

    settleAnotherCycle(engine, "SWAP_C");
    assertEquals(scalar, engine.demand("SWAP_A", transfers.get(0), true));
    assertEquals(vector, engine.demand("SWAP_B", transfers.get(1), true));
    settleAnotherCycle(engine, "SWAP_D");
    assertEquals(vector, engine.demand("SWAP_A", transfers.get(0), true));

    String census = engine.settlementCensus();
    // The two later passes replaced both queries, and each replacement restored a value.
    assertEquals(
        census,
        4,
        engine.recomputations(RecomputationCause.READ_SETTLED, RecomputationOutcome.REPLACED));
    assertEquals(census, 4, engine.restored(RecomputationCause.READ_SETTLED));
    // Each of the other two cycles has one query with no settled recomputation standing and one
    // stale query, and both kept their values.
    assertEquals(
        census, 2, engine.recomputations(RecomputationCause.NO_RECORD, RecomputationOutcome.SAME));
    assertEquals(
        census, 2, engine.recomputations(RecomputationCause.STALE, RecomputationOutcome.SAME));
    assertEquals(census, 0, engine.restored(RecomputationCause.NO_RECORD));
    assertEquals(census, 0, engine.restored(RecomputationCause.STALE));
    assertTrue(census, census.contains("; 0 passes replaced nothing; "));
    assertTrue(
        census,
        census.endsWith(
            "recomputations by cause: stale: 2 the same, 1 replaced (0 restored), 0 kept; on a"
                + " cycle with no settled recomputation standing: 2 the same, 1 replaced (0"
                + " restored), 0 kept; on a cycle with reads only settlement passes wrote since: 0"
                + " the same, 4 replaced (4 restored), 0 kept"));
  }

  /**
   * The settlement census tells a query the pass recomputes at its transfer's request from a reader
   * the pass recomputes because the first one's value changed (wala/ML#1293). Neither is on a
   * cycle.
   */
  @Test
  public void testCensusCountsRequestedAndChangedReads() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.countRestoredValues(false);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(2))));
    Supplier<Object> leaf =
        () -> {
          engine.requestSettledRecomputation();
          return engine.isSettling() ? vector : scalar;
        };
    Supplier<Object> reader = () -> engine.read("CAUSE_LEAF", leaf, true);

    assertEquals(vector, engine.demand("CAUSE_READER", reader, true));
    String census = engine.settlementCensus();
    // An engine that does not count restored values leaves them out of the line.
    assertTrue(
        census,
        census.endsWith(
            "recomputations by cause: requested: 0 the same, 1 replaced, 0 kept; reading a query"
                + " the pass changed: 0 the same, 1 replaced, 0 kept"));
    for (RecomputationCause cause : RecomputationCause.values())
      for (RecomputationOutcome outcome : RecomputationOutcome.values())
        assertEquals(
            census,
            outcome == RecomputationOutcome.REPLACED
                    && (cause == RecomputationCause.REQUESTED
                        || cause == RecomputationCause.CHANGED_READ)
                ? 1
                : 0,
            engine.recomputations(cause, outcome));
  }

  /** The settlement census of an engine that recomputed nothing names no cause (wala/ML#1293). */
  @Test
  public void testCensusOfNoRecomputationNamesNoCause() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    assertEquals(scalar, engine.demand("NONE_Q", () -> scalar, true));

    String census = engine.settlementCensus();
    assertTrue(census, census.endsWith("recomputations by cause: none"));
  }

  /**
   * The settlement census counts the reader of a query the closing step of a pass promotes
   * (wala/ML#1021, wala/ML#1293). The query's recomputation defers under a re-entry and stands at
   * ⊥, so the step gives it the unknown-marked element and sweeps its readers. That sweep is not a
   * full one: it targets no query for a request or for its cycle, so the promoted query is not
   * recomputed again and its reader is, as one reading a query the pass changed.
   */
  @Test
  public void testCensusCountsReaderOfPromotedDeferral() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();
    engine.countRestoredValues(false);

    int[] runs = {0};
    Supplier<Object> leaf =
        () -> {
          runs[0]++;
          engine.requestSettledRecomputation();
          engine.noteReentryDeferralAtSettlement();
          return ShapeResult.bottom();
        };
    Supplier<Object> reader = () -> engine.read("DEFER_LEAF", leaf, true);

    assertEquals(ShapeResult.unknown(), engine.demand("DEFER_READER", reader, true));
    // The evaluation and the full sweep's recomputation, and none by the closing step's sweep.
    assertEquals(2, runs[0]);
    String census = engine.settlementCensus();
    assertTrue(
        census,
        census.endsWith(
            "recomputations by cause: requested: 1 the same, 0 replaced, 0 kept; reading a query"
                + " the pass changed: 0 the same, 1 replaced, 0 kept"));
  }

  /**
   * The settlement census counts a recomputation of a query that has no settled value yet
   * (wala/ML#1293). A query whose evaluation demands another one runs a settlement pass before its
   * own value is written, and the pass recomputes it at its request. A recomputation to ⊥ replaces
   * the missing value, since no settled value stands to be kept over it.
   */
  @Test
  public void testCensusCountsBottomOverNoSettledValue() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();
    engine.countRestoredValues(false);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          if (engine.isSettling()) return ShapeResult.bottom();
          engine.requestSettledRecomputation();
          engine.demand("UNSET_INNER", transfers.get(1), true);
          return scalar;
        });
    transfers.add(() -> scalar);

    assertEquals(scalar, engine.demand("UNSET_OUTER", transfers.get(0), true));
    String census = engine.settlementCensus();
    assertEquals(
        census,
        1,
        engine.recomputations(RecomputationCause.REQUESTED, RecomputationOutcome.REPLACED));
    assertEquals(
        census, 0, engine.recomputations(RecomputationCause.REQUESTED, RecomputationOutcome.KEPT));
  }

  /**
   * The settlement census counts a recomputation that throws for a query with no settled value yet
   * as one to the same value (wala/ML#1293): the recomputation keeps the settled value, and there
   * is none.
   */
  @Test
  public void testCensusCountsThrowOverNoSettledValue() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();
    engine.countRestoredValues(false);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          if (engine.isSettling()) throw new IllegalArgumentException("No value at settlement.");
          engine.requestSettledRecomputation();
          engine.demand("THROW_INNER", transfers.get(1), true);
          return scalar;
        });
    transfers.add(() -> scalar);

    assertEquals(scalar, engine.demand("THROW_OUTER", transfers.get(0), true));
    String census = engine.settlementCensus();
    assertEquals(
        census, 1, engine.recomputations(RecomputationCause.REQUESTED, RecomputationOutcome.SAME));
    assertEquals(
        census,
        0,
        engine.recomputations(RecomputationCause.REQUESTED, RecomputationOutcome.REPLACED));
  }

  /**
   * The settlement census tells a read an evaluation wrote from a read only settlement passes wrote
   * (wala/ML#1293). A query on a cycle reads a third query only when it is recomputed at
   * settlement, so the third query is first evaluated inside that recomputation, after the clock
   * the recomputation's record holds. The next pass finds the record older than an evaluation's
   * write and recomputes the query, to the same value. The pass after that skips it.
   *
   * <p>That one recomputation is a skip the engine misses, and not a value it needs: the record
   * holds the clock at the recomputation's entry, and the read is evaluated after it but before it
   * is consumed. A change that skips it moves this test's second-pass counts, and is an
   * improvement.
   */
  @Test
  public void testCensusCountsReadFirstEvaluatedAtSettlement() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();
    engine.countRestoredValues(true);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    Supplier<Object> late = () -> scalar;
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          runs[0]++;
          engine.read("LATE_B", transfers.get(1), true);
          if (engine.isSettling()) engine.read("LATE_READ", late, true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read("LATE_A", transfers.get(0), true);
          return scalar;
        });

    assertEquals(scalar, engine.demand("LATE_A", transfers.get(0), true));
    assertEquals(
        engine.settlementCensus(),
        0,
        engine.recomputations(RecomputationCause.READ_EVALUATED, RecomputationOutcome.SAME));

    settleAnotherCycle(engine, "LATE_C");
    int afterSecondPass = runs[0];
    String census = engine.settlementCensus();
    assertEquals(
        census,
        1,
        engine.recomputations(RecomputationCause.READ_EVALUATED, RecomputationOutcome.SAME));
    assertTrue(
        census,
        census.contains(
            "on a cycle with a read an evaluation or a promotion wrote since: 1 the same, 0"
                + " replaced (0 restored), 0 kept"));

    settleAnotherCycle(engine, "LATE_D");
    assertEquals(afterSecondPass, runs[0]);
    census = engine.settlementCensus();
    assertEquals(
        census,
        1,
        engine.recomputations(RecomputationCause.READ_EVALUATED, RecomputationOutcome.SAME));
    assertEquals(
        census,
        0,
        engine.recomputations(RecomputationCause.READ_SETTLED, RecomputationOutcome.SAME));
    assertTrue(census, census.contains("; 3 passes replaced nothing; "));
  }

  /** With the skip off, a later settlement pass recomputes a settled cycle, as before the skip. */
  @Test
  public void testSettlementSkipCanBeTurnedOff() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkip();
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          runs[0]++;
          engine.read("OFF_Q", transfers.get(1), true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read("OFF_P", transfers.get(0), true);
          return scalar;
        });
    engine.demand("OFF_P", transfers.get(0), true);
    int afterFirstDemand = runs[0];
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("OFF_S", others.get(1), true);
          return scalar;
        });
    others.add(
        () -> {
          engine.read("OFF_R", others.get(0), true);
          return scalar;
        });
    engine.demand("OFF_R", others.get(0), true);

    assertTrue(runs[0] > afterFirstDemand);
    // The first pass recomputed the cycle for other causes, and the second for the skip being off.
    assertEquals(
        engine.settlementCensus(),
        4,
        engine.recomputations(RecomputationCause.SKIP_OFF, RecomputationOutcome.SAME));
  }

  /**
   * The reads a skip decision compares are those of the query's last settled recomputation, which a
   * later fixpoint evaluation of the query, taking its non-final arm, does not replace.
   */
  @Test
  public void testSettledReadsSurviveFixpointEvaluation() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    // SNAP_K reads SNAP_S on its settled arm and SNAP_T otherwise, and is in a cycle with SNAP_J.
    transfers.add(
        () -> {
          engine.read("SNAP_J", transfers.get(1), true);
          engine.read(engine.isSettling() ? "SNAP_S" : "SNAP_T", () -> scalar, true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read("SNAP_K", transfers.get(0), true);
          return scalar;
        });
    engine.demand("SNAP_K", transfers.get(0), true);
    assertTrue(engine.settledReadsOf("SNAP_K").contains("SNAP_S"));

    engine.evaluateForTest("SNAP_K");

    assertTrue(engine.settledReadsOf("SNAP_K").contains("SNAP_S"));
  }

  /**
   * The check mode recomputes each query a settlement pass skips, without writing the result back,
   * and passes when the recomputation matches the settled value.
   */
  @Test
  public void testSkipCheckModeVerifiesSkips() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          engine.read("CHECK_Q", transfers.get(1), true);
          return scalar;
        });
    transfers.add(
        () -> {
          engine.read("CHECK_P", transfers.get(0), true);
          return scalar;
        });
    engine.demand("CHECK_P", transfers.get(0), true);
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("CHECK_S", others.get(1), true);
          return scalar;
        });
    others.add(
        () -> {
          engine.read("CHECK_R", others.get(0), true);
          return scalar;
        });
    engine.demand("CHECK_R", others.get(0), true);

    assertTrue(engine.checkedSkips() > 0);
  }

  /**
   * The skip's check mode finds no settlement target outside the region a pass is restricted to
   * (wala/ML#1176). The pass after a cycle settles skips it and drops it from the queries whose
   * records may not stand, so the pass after that leaves it outside the region. The check mode
   * walks it there, verifies its skip again, and finds no cause to recompute it.
   */
  @Test
  public void testSkipCheckModeWalksSettledCycleOutsideRegion() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();

    settleAnotherCycle(engine, "OUTSIDE_FIRST");
    settleAnotherCycle(engine, "OUTSIDE_SECOND");
    long checked = engine.checkedSkips();
    settleAnotherCycle(engine, "OUTSIDE_THIRD");

    // The first cycle's two queries and the second's.
    assertEquals(checked + 4, engine.checkedSkips());
  }

  /**
   * The skip's check mode fails when a query with a cause to recompute lies outside the region a
   * pass is restricted to (wala/ML#1176): the restricted pass alone would let its settled value
   * stand. The test hook stamps a query of a settled cycle as written without marking it, so the
   * cycle is not among the queries the region is seeded with. Both of its queries are then targets,
   * the one written and its reader, and the failure names the first in the component.
   */
  @Test
  public void testSkipCheckModeFailsOnTargetOutsideRegion() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();
    settleAnotherCycle(engine, "LEFT_FIRST");
    settleAnotherCycle(engine, "LEFT_SECOND");
    engine.stampUnmarkedForTest("LEFT_FIRST_1");

    AssertionError error =
        assertThrows(AssertionError.class, () -> settleAnotherCycle(engine, "LEFT_THIRD"));

    assertEquals("A settlement target lies outside the region: LEFT_FIRST_2.", error.getMessage());
  }

  /**
   * The wala/ML#756 perturbation knob end to end: the seed parses defensively (an unparsable value
   * disables the knob instead of aborting the analysis), and a perturbed engine converges cycles to
   * the same values as the unperturbed one, exercising the shuffle's enqueue and re-enqueue arms.
   * One method rather than one per property scenario: the suite runs test methods in parallel and
   * the knob is a shared system property, so split methods race on it.
   */
  @Test
  public void testShuffleSeedKnob() {
    assertNull(WorklistTypeResolver.parseCycleShuffleSeed(null));
    assertNull(WorklistTypeResolver.parseCycleShuffleSeed("bogus"));
    assertEquals(Long.valueOf(42), WorklistTypeResolver.parseCycleShuffleSeed("42"));
    String oldShuffleCyclesProperty =
        System.getProperty(PythonTensorAnalysisEngine.SHUFFLE_CYCLES_PROPERTY);
    System.setProperty(PythonTensorAnalysisEngine.SHUFFLE_CYCLES_PROPERTY, "11");
    try {
      testCanonicalizationRetractsStaleCollapse();
    } finally {
      restore(PythonTensorAnalysisEngine.SHUFFLE_CYCLES_PROPERTY, oldShuffleCyclesProperty);
    }
  }

  /**
   * A binding check that fails at convergence declines a bound root that already settled typed
   * (wala/ML#1071): the root re-evaluates to the unknown-marked element, which the join keeps as an
   * unknown remainder beside the typed members, so the root's legacy view collapses to ⊤, and a
   * query reading the root takes the change. The decline must not keep the prior answer.
   */
  @Test
  public void testFailedBindingCheckDeclinesSettledShapes() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    ShapeResult typed = ShapeResult.of(Set.of(List.of(new NumericDim(2), new NumericDim(3))));
    Supplier<Object> root =
        () -> {
          engine.registerBindingCheck("binding", resolver -> false, "root");
          return engine.isBindingDeclined("binding") ? ShapeResult.unknown() : typed;
        };

    ShapeResult reader =
        (ShapeResult) engine.demand("reader", () -> engine.read("root", root, true), true);

    assertTrue("The binding was not declined.", engine.isBindingDeclined("binding"));
    ShapeResult settled = (ShapeResult) engine.demand("root", root, true);
    assertEquals(typed.members(), settled.members());
    assertTrue("The decline left no unknown remainder.", settled.hasUnknown());
    assertNull("The declined root's legacy view is not ⊤.", settled.toLegacy());
    assertEquals("The root's reader did not take the decline.", settled, reader);
  }

  /**
   * The dtype counterpart: a root that settled {@code float32} and then declines joins in {@link
   * DType#UNKNOWN}, which the engine's dtype join keeps as a member beside {@code float32}, so the
   * root and its reader read the partial union rather than the prior set (wala/ML#1071), as the
   * shape twin reads its typed members with an unknown remainder (wala/ML#862).
   */
  @Test
  public void testFailedBindingCheckDeclinesSettledDTypes() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    Supplier<Object> root =
        () -> {
          engine.registerBindingCheck("binding", resolver -> false, "root");
          return engine.isBindingDeclined("binding")
              ? EnumSet.of(DType.UNKNOWN)
              : EnumSet.of(DType.FLOAT32);
        };

    Object reader = engine.demand("reader", () -> engine.read("root", root, false), false);

    assertTrue("The binding was not declined.", engine.isBindingDeclined("binding"));
    assertEquals(EnumSet.of(DType.FLOAT32, DType.UNKNOWN), engine.demand("root", root, false));
    assertEquals(EnumSet.of(DType.FLOAT32, DType.UNKNOWN), reader);
  }

  /** A binding check that passes declines nothing, and the root keeps its typed answer. */
  @Test
  public void testPassingBindingCheckKeepsShapes() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    ShapeResult typed = ShapeResult.of(Set.of(List.of(new NumericDim(2), new NumericDim(3))));
    Supplier<Object> root =
        () -> {
          engine.registerBindingCheck("binding", resolver -> true, "root");
          return engine.isBindingDeclined("binding") ? ShapeResult.unknown() : typed;
        };

    assertEquals(typed, engine.demand("reader", () -> engine.read("root", root, true), true));
    assertTrue("The binding was declined.", !engine.isBindingDeclined("binding"));
  }

  /**
   * A binding declined after a cyclic bound root settled is a change of the root's input, though
   * not of a query it reads: the next settlement pass recomputes the root to the declined answer,
   * as it does with the skip off, instead of skipping it as unchanged. Here the root already holds
   * an unknown remainder, so the declined evaluation's join leaves its state, and so its stamps, as
   * they were. The second demand's unrelated cycle runs the validation that declines the binding
   * and then the settlement pass.
   */
  @Test
  public void testBindingDeclinedAfterSettlementIsNotSkipped() {
    assertEquals(ShapeResult.unknown(), declineAfterSettlement(true));
  }

  /** The control: with the skip off, the declined root recomputes to the declined answer. */
  @Test
  public void testBindingDeclinedAfterSettlementWithoutSkip() {
    assertEquals(ShapeResult.unknown(), declineAfterSettlement(false));
  }

  /**
   * Settles a cyclic root whose binding check passes, then fails the check and runs a second
   * settlement pass.
   *
   * @param skip Whether the settlement skip is on.
   * @return The root's value after the second pass.
   */
  private static Object declineAfterSettlement(boolean skip) {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    if (!skip) engine.disableSkip();
    // The check mode recomputes what the pass skips; this test reads the value the skip leaves.
    engine.disableSkipCheck();
    ShapeResult typed =
        ShapeResult.of(Set.of(List.of(new NumericDim(2)))).union(ShapeResult.unknown());
    boolean[] applies = {true};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // DECLINE_ROOT is bound, and in a cycle with DECLINE_PARTNER.
    transfers.add(
        () -> {
          engine.registerBindingCheck("binding", resolver -> applies[0], "DECLINE_ROOT");
          engine.read("DECLINE_PARTNER", transfers.get(1), true);
          return engine.isBindingDeclined("binding") ? ShapeResult.unknown() : typed;
        });
    transfers.add(
        () -> {
          engine.read("DECLINE_ROOT", transfers.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    assertEquals(typed, engine.demand("DECLINE_ROOT", transfers.get(0), true));

    // An unrelated settlement pass in which the root's skip is observed to hold, so the root is no
    // longer marked for the restricted pass by its own settled recomputation.
    List<Supplier<Object>> before = new ArrayList<>();
    before.add(
        () -> {
          engine.read("DECLINE_Q", before.get(1), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    before.add(
        () -> {
          engine.read("DECLINE_P", before.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    engine.demand("DECLINE_P", before.get(0), true);

    applies[0] = false;
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("DECLINE_S", others.get(1), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    others.add(
        () -> {
          engine.read("DECLINE_R", others.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    engine.demand("DECLINE_R", others.get(0), true);

    assertTrue("The binding was not declined.", engine.isBindingDeclined("binding"));
    return engine.demand("DECLINE_ROOT", transfers.get(0), true);
  }

  /**
   * The check mode verifies the settlement restriction against the whole graph: each restricted
   * pass's components are the whole condensation's that meet the region, in its order, and no query
   * outside the region is targeted, promoted or evaluated. The scenarios are the settlement tests
   * that leave the check mode on. One method, as for {@link #testShuffleSeedKnob}: the check mode
   * is a shared system property.
   */
  @Test
  public void testRestrictedSettlementMatchesWholeGraph() {
    String oldCheckSkipsProperty = System.getProperty(WorklistTypeResolver.CHECK_SKIPS_PROPERTY);
    System.setProperty(WorklistTypeResolver.CHECK_SKIPS_PROPERTY, "true");
    try {
      testPureCyclePromotesToUnknown();
      uninstall();
      testCanonicalizationRetractsStaleCollapse();
      uninstall();
      testCanonicalizationKeepsSettledOverBottom();
      uninstall();
      testSettledCycleRecomputedWhenPartnerRewritten();
      uninstall();
      testSettledReadsSurviveFixpointEvaluation();
    } finally {
      restore(WorklistTypeResolver.CHECK_SKIPS_PROPERTY, oldCheckSkipsProperty);
    }
  }

  /**
   * With the restriction off, a settled cycle that a rewritten partner makes stale is recomputed
   * all the same: the restriction changes which queries a pass walks, not what it computes.
   */
  @Test
  public void testSettlementRestrictionCanBeTurnedOff() {
    String oldRestrictSettlementProperty =
        System.getProperty(WorklistTypeResolver.RESTRICT_SETTLEMENT_PROPERTY);
    System.setProperty(WorklistTypeResolver.RESTRICT_SETTLEMENT_PROPERTY, "false");
    try {
      testSettledCycleRecomputedWhenPartnerRewritten();
    } finally {
      restore(WorklistTypeResolver.RESTRICT_SETTLEMENT_PROPERTY, oldRestrictSettlementProperty);
    }
  }

  /**
   * A cycle that forms without any query's value changing is settled all the same. A declined
   * binding re-evaluates its root, which now reads a partner that reads the root back, and the
   * declined evaluation's join leaves the root's state as it was. So no query in the new cycle is
   * changed, stale, requested or a shape bottom, and only the read edges that formed it put it in
   * the restricted pass's region.
   */
  @Test
  public void testCycleFormedWithoutChangeIsSettled() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    // The check mode recomputes what the pass skips; this test reads the value the pass leaves.
    engine.disableSkipCheck();
    ShapeResult typed =
        ShapeResult.of(Set.of(List.of(new NumericDim(2)))).union(ShapeResult.unknown());
    boolean[] applies = {true};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // EDGE_ROOT is bound, and reads EDGE_PARTNER only once its binding is declined.
    transfers.add(
        () -> {
          engine.registerBindingCheck("edge", resolver -> applies[0], "EDGE_ROOT");
          if (!engine.isBindingDeclined("edge")) return typed;
          engine.read("EDGE_PARTNER", transfers.get(1), true);
          return ShapeResult.unknown();
        });
    transfers.add(
        () -> {
          engine.read("EDGE_ROOT", transfers.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    assertEquals(typed, engine.demand("EDGE_ROOT", transfers.get(0), true));

    applies[0] = false;
    List<Supplier<Object>> others = new ArrayList<>();
    others.add(
        () -> {
          engine.read("EDGE_S", others.get(1), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    others.add(
        () -> {
          engine.read("EDGE_R", others.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    engine.demand("EDGE_R", others.get(0), true);

    assertTrue("The binding was not declined.", engine.isBindingDeclined("edge"));
    assertEquals(ShapeResult.unknown(), engine.demand("EDGE_ROOT", transfers.get(0), true));
  }

  /**
   * The staleness scan's check mode fails when a stale reader is not a candidate (wala/ML#1176):
   * the scan checks only candidates, and the check compares it against the whole scan.
   */
  @Test
  public void testStaleNonCandidateFailsCheck() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();
    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    engine.demand("LAG_A", () -> engine.read("LAG_B", () -> scalar, true), true);
    // A first scan finds the reader current and drops it from the candidates.
    demandPureCycle(engine, "LAG_E", "LAG_F");
    engine.lagRecordForTest("LAG_A", "LAG_B");

    try {
      demandPureCycle(engine, "LAG_C", "LAG_D");
    } catch (AssertionError e) {
      assertEquals("A reader outside the staleness candidates is stale.", e.getMessage());
      return;
    }
    fail("The check mode missed a stale reader outside the candidates.");
  }

  /**
   * A reader whose read value changes while it cannot be re-enqueued is a staleness candidate, so
   * the scan finds and re-enqueues it, and the check mode agrees (wala/ML#1176).
   */
  @Test
  public void testStaleCandidateFoundByScan() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();
    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    engine.demand("BUMP_A", () -> engine.read("BUMP_B", () -> scalar, true), true);
    // A first scan finds the reader current and drops it from the candidates.
    demandPureCycle(engine, "BUMP_E", "BUMP_F");
    engine.bumpVersionForTest("BUMP_B");

    demandPureCycle(engine, "BUMP_C", "BUMP_D");

    assertEquals(1, engine.staleScanHits());
    assertEquals(scalar, engine.demand("BUMP_A", () -> scalar, true));
  }

  /**
   * The walk census counts a pure cycle's promotion walks and settlement sweep, and the queries the
   * graph held at each walk, their closures held and their condensations emitted (wala/ML#1176).
   */
  @Test
  public void testWalkCensusCountsCycleWalks() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    demandPureCycle(engine, "WALK_A", "WALK_B");

    // Two promotion walks, the second over an empty closure once the cycle is promoted, then one
    // restricted sweep, all in one outermost solve.
    assertArrayEquals(new long[] {2, 0, 4, 2, 2, 1, 0, 0, 2, 2, 2, 1}, engine.walkCounts());
    assertTrue(
        engine.walkCensus().startsWith("2 queries and 2 dependency edges; 1 outermost solves in "));
  }

  /**
   * With the settlement skip off, the census counts the full sweep as a whole-graph walk, which has
   * no closure (wala/ML#1176).
   */
  @Test
  public void testWalkCensusCountsWholeGraphSweep() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkip();

    demandPureCycle(engine, "WHOLE_A", "WHOLE_B");

    assertArrayEquals(new long[] {2, 0, 4, 2, 2, 1, 1, 0, 2, 0, 2, 1}, engine.walkCounts());
  }

  /**
   * A promotion pass walks only the reader closure of what changed since the previous pass, not of
   * every bottom-valued query (wala/ML#1176): a bottom-valued pair that is on no cycle, and an
   * already promoted cycle, are outside the closure of a later pass that promotes a new cycle.
   */
  @Test
  public void testPromotionWalksOnlyWhatChanged() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    // An acyclic bottom-valued pair stays in the bottoms, and its solve runs no promotion pass.
    engine.demand("SEED_X", () -> engine.read("SEED_Y", () -> ShapeResult.bottom(), true), true);
    demandPureCycle(engine, "SEED_A", "SEED_B");
    long[] first = engine.walkCounts();
    demandPureCycle(engine, "SEED_C", "SEED_D");
    long[] second = engine.walkCounts();

    // The first cycle's passes walk the pair and the cycle, then nothing once the cycle is
    // promoted; the second cycle's passes walk the second cycle alone, then nothing.
    assertEquals(2, first[0]);
    assertEquals(4, first[3]);
    assertEquals(4, second[0]);
    assertEquals(2, second[3] - first[3]);
  }

  /**
   * A promotion pass sees a cycle that a new edge closes between two queries that were already
   * bottom-valued at the previous pass (wala/ML#1176). Neither query enters the bottoms again, so
   * only the edge's reader seeds the pass, and the pass promotes both.
   */
  @Test
  public void testPromotionSeesCycleClosedByNewEdge() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    boolean[] applies = {true};
    List<Supplier<Object>> transfers = new ArrayList<>();
    // CLOSE_ROOT reads CLOSE_PARTNER, which is bound and reads CLOSE_ROOT back only once its
    // binding is declined.
    transfers.add(
        () -> {
          engine.read("CLOSE_PARTNER", transfers.get(1), true);
          return ShapeResult.bottom();
        });
    transfers.add(
        () -> {
          engine.registerBindingCheck("close", resolver -> applies[0], "CLOSE_PARTNER");
          if (engine.isBindingDeclined("close")) engine.read("CLOSE_ROOT", transfers.get(0), true);
          return ShapeResult.bottom();
        });
    assertEquals(ShapeResult.bottom(), engine.demand("CLOSE_ROOT", transfers.get(0), true));
    // A promotion pass runs while the pair is acyclic and bottom-valued.
    demandPureCycle(engine, "CLOSE_A", "CLOSE_B");

    applies[0] = false;
    demandPureCycle(engine, "CLOSE_C", "CLOSE_D");

    assertTrue("The binding was not declined.", engine.isBindingDeclined("close"));
    assertEquals(ShapeResult.unknown(), engine.demand("CLOSE_ROOT", transfers.get(0), true));
  }

  /**
   * The sweep's set intersection iterates the smaller set, whichever argument it is, so a query's
   * few reads tested against a large changed set cost the reads, not the changed set
   * (wala/ML#1176): {@link java.util.Collections#disjoint} iterates its second argument whenever
   * its first is a set.
   */
  @Test
  public void testIntersectionIteratesTheSmallerSet() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    Set<Object> changed = new HashSet<>();
    for (int i = 0; i < 4096; i++) changed.add("CHANGED" + i);

    assertFalse(engine.intersects(Set.of("READ"), changed));
    assertEquals(1, engine.readTestCounts()[3]);
    assertFalse(engine.intersects(changed, Set.of("READ")));
    assertEquals(2, engine.readTestCounts()[3]);

    // A shared element is found, from either side.
    assertTrue(engine.intersects(Set.of("CHANGED7"), changed));
    assertTrue(engine.intersects(changed, Set.of("READ", "CHANGED7")));
    assertTrue(engine.readTestCounts()[3] <= 5);

    // An empty set shares nothing and costs no probe.
    assertFalse(engine.intersects(Set.of(), changed));
    assertFalse(engine.intersects(changed, Set.of()));
    assertTrue(engine.readTestCounts()[3] <= 5);
  }

  /**
   * A star in one settlement sweep: leaves whose settled recomputation differs fill the changed
   * set, and readers that read none of them are tested against it, so with the changed set iterated
   * the probes would grow with the readers times the leaves (wala/ML#1176). The readers each read
   * only a gate over the leaves, which orders every reader after every leaf.
   */
  @Test
  public void testSweepReadTestsGrowWithTheReads() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    int leaves = 64;
    int readers = 64;
    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(3))));

    // Each leaf asks for a settled recomputation and recomputes, settling, to another value.
    List<Supplier<Object>> leafTransfers = new ArrayList<>();
    for (int i = 0; i < leaves; i++)
      leafTransfers.add(
          () -> {
            engine.requestSettledRecomputation();
            return engine.isSettling() ? vector : scalar;
          });
    Supplier<Object> gate =
        () -> {
          for (int i = 0; i < leaves; i++) engine.read("LEAF" + i, leafTransfers.get(i), true);
          return scalar;
        };
    Supplier<Object> reader =
        () -> {
          engine.read("GATE", gate, true);
          return scalar;
        };

    Object result =
        engine.demand(
            "STAR",
            () -> {
              engine.read("GATE", gate, true);
              for (int j = 0; j < readers; j++) engine.read("READER" + j, reader, true);
              return scalar;
            },
            true);

    assertEquals(scalar, result);
    for (int i = 0; i < leaves; i++)
      assertEquals(vector, engine.demand("LEAF" + i, leafTransfers.get(i), true));
    long[] counts = engine.readTestCounts();
    // The readers' tests alone would make leaves × readers probes with the changed set iterated.
    assertTrue(counts[2] >= (long) leaves * readers);
    assertTrue(counts[3] < (long) leaves * readers / 2);
  }

  /**
   * The settlement sweep selects its targets through the read test, so the read-set census counts
   * the tests, their reads and their probes, and the probes stay within the reads (wala/ML#1176).
   */
  @Test
  public void testSweepCountsItsReadTests() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    for (int i = 0; i < 4; i++) demandPureCycle(engine, "READS_A" + i, "READS_B" + i);

    long[] counts = engine.readTestCounts();
    assertTrue(counts[0] > 0);
    assertTrue(counts[1] >= counts[0]);
    assertTrue(counts[3] <= counts[1]);
    assertTrue(engine.walkCensus().contains(" read tests over "));
    assertTrue(engine.walkCensus().contains(" queries in buckets of 8 or more"));
  }

  /**
   * A tracked computation's value is kept and returned without recomputing while the query it read
   * keeps its value, and is recomputed once the query is written again (wala/ML#1272).
   */
  @Test
  public void testTrackedValueKeptUntilAReadIsWritten() {
    // The check mode computes a kept value again at every read of it, and this counts the runs.
    assumeFalse(Boolean.getBoolean(WorklistTypeResolver.CHECK_TRACKED_PROPERTY));
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult both = ShapeResult.of(Set.of(List.of(), List.of(new NumericDim(2))));
    Object[] value = {scalar};
    int[] runs = new int[1];
    Supplier<Object> computation =
        () -> {
          runs[0]++;
          return engine.demand("TRACK_K", () -> value[0], true);
        };

    assertEquals(scalar, engine.tracked("TRACK_T", computation, () -> true));
    assertEquals(scalar, engine.tracked("TRACK_T", computation, () -> true));
    assertEquals(1, runs[0]);
    assertEquals(1, engine.trackedHits());

    value[0] = both;
    engine.evaluateForTest("TRACK_K");

    assertEquals(both, engine.tracked("TRACK_T", computation, () -> true));
    assertEquals(2, runs[0]);
    assertEquals(2, engine.trackedComputations());
  }

  /**
   * A kept value returned inside an evaluation replays the reads it stands for, so the evaluating
   * query is evaluated again when a query the value was computed from changes. Without the replay
   * the query would keep the value it read, since nothing would tie it to the changed query.
   */
  @Test
  public void testTrackedHitReplaysItsReads() {
    // The check mode computes a kept value again at every read of it, and this counts the runs.
    assumeFalse(Boolean.getBoolean(WorklistTypeResolver.CHECK_TRACKED_PROPERTY));
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult both = ShapeResult.of(Set.of(List.of(), List.of(new NumericDim(2))));
    Object[] value = {scalar};
    int[] runs = new int[1];
    Supplier<Object> computation =
        () -> {
          runs[0]++;
          return engine.isEvaluating()
              ? engine.read("REPLAY_K", () -> value[0], true)
              : engine.demand("REPLAY_K", () -> value[0], true);
        };
    Supplier<Object> reader = () -> engine.tracked("REPLAY_T", computation, () -> true);
    engine.tracked("REPLAY_T", computation, () -> true);

    assertEquals(scalar, engine.demand("REPLAY_R", reader, true));
    assertEquals("The reader is answered from the kept value.", 1, runs[0]);

    value[0] = both;
    engine.evaluateForTest("REPLAY_K");

    assertEquals(both, engine.demand("REPLAY_R", reader, true));
  }

  /**
   * A tracked computation inside another hands its reads on, also when it is answered from a kept
   * value, so the outer value is recomputed once a query the inner one read is written again.
   */
  @Test
  public void testNestedTrackedValueHandsItsReadsOn() {
    // The check mode computes a kept value again at every read of it, and this counts the runs.
    assumeFalse(Boolean.getBoolean(WorklistTypeResolver.CHECK_TRACKED_PROPERTY));
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult both = ShapeResult.of(Set.of(List.of(), List.of(new NumericDim(2))));
    Object[] value = {scalar};
    int[] runs = new int[1];
    Supplier<Object> inner = () -> engine.demand("NEST_K", () -> value[0], true);
    Supplier<Object> outer =
        () -> {
          runs[0]++;
          return engine.tracked("NEST_INNER", inner, () -> true);
        };
    engine.tracked("NEST_INNER", inner, () -> true);

    assertEquals(scalar, engine.tracked("NEST_OUTER", outer, () -> true));
    assertEquals(scalar, engine.tracked("NEST_OUTER", outer, () -> true));
    assertEquals(1, runs[0]);

    value[0] = both;
    engine.evaluateForTest("NEST_K");

    assertEquals(both, engine.tracked("NEST_OUTER", outer, () -> true));
    assertEquals(2, runs[0]);
  }

  /**
   * A tracked computation's value is not kept when the computation deferred an arm for a settled
   * recomputation, or when its caller's own conditions do not hold after it.
   */
  @Test
  public void testTrackedValueNotKeptWhenDeferredOrRefused() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = new int[2];
    Supplier<Object> deferring =
        () -> {
          runs[0]++;
          engine.requestSettledRecomputation();
          return scalar;
        };
    Supplier<Object> refused =
        () -> {
          runs[1]++;
          return scalar;
        };

    engine.tracked("DEFER_T", deferring, () -> true);
    engine.tracked("DEFER_T", deferring, () -> true);
    engine.tracked("REFUSE_T", refused, () -> false);
    engine.tracked("REFUSE_T", refused, () -> false);

    assertEquals(2, runs[0]);
    assertEquals(2, runs[1]);
    assertEquals(0, engine.trackedHits());
  }

  /**
   * The check mode recomputes each kept value it returns: it passes when the recomputation gives
   * the kept value, and fails on a computation that is not a function of the queries it reads.
   */
  @Test
  public void testTrackedCheckMode() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableTrackedCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    Supplier<Object> stable = () -> engine.demand("CHECKED_K", () -> scalar, true);
    engine.tracked("CHECKED_T", stable, () -> true);
    assertEquals(scalar, engine.tracked("CHECKED_T", stable, () -> true));
    assertEquals(1, engine.checkedTracked());

    int[] runs = new int[1];
    Supplier<Object> counting = () -> ++runs[0];
    engine.tracked("COUNTING_T", counting, () -> true);
    AssertionError difference = null;
    try {
      engine.tracked("COUNTING_T", counting, () -> true);
    } catch (AssertionError e) {
      difference = e;
    }
    assertTrue(difference != null && difference.getMessage().contains("A kept value differs"));
  }

  /**
   * A settlement pass inside a generator guard skips a settled cycle whose inputs have not changed,
   * as a pass outside one does (wala/ML#1293).
   */
  @Test
  public void testGuardedPassSkipsSettledCycle() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    // The check mode recomputes what the pass skips; this test counts recomputations.
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    Supplier<Object> settled =
        readingCycle(
            engine,
            "GSKIP_P",
            "GSKIP_Q",
            () -> {
              runs[0]++;
              return scalar;
            });
    assertEquals(scalar, engine.demand("GSKIP_P", settled, true));
    int afterFirstDemand = runs[0];
    assertEquals(0, engine.guardedSettledSkips());

    Supplier<Object> other = readingCycle(engine, "GSKIP_R", "GSKIP_S", () -> scalar);
    assertEquals(
        scalar, TensorGenerator.underGuardForTest(() -> engine.demand("GSKIP_R", other, true)));

    assertEquals(afterFirstDemand, runs[0]);
    assertEquals(2, engine.guardedSettledSkips());
  }

  /**
   * A settled recomputation made inside a generator guard that no guard decided keeps its record,
   * so a later pass skips its query (wala/ML#1293).
   */
  @Test
  public void testGuardedRecomputationKeepsItsRecord() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    Supplier<Object> guarded =
        readingCycle(
            engine,
            "GKEEP_P",
            "GKEEP_Q",
            () -> {
              runs[0]++;
              return scalar;
            });
    assertEquals(
        scalar, TensorGenerator.underGuardForTest(() -> engine.demand("GKEEP_P", guarded, true)));
    int afterFirstDemand = runs[0];
    assertEquals(Set.of("GKEEP_Q"), engine.settledReadsOf("GKEEP_P"));

    Supplier<Object> other = readingCycle(engine, "GKEEP_R", "GKEEP_S", () -> scalar);
    assertEquals(scalar, engine.demand("GKEEP_R", other, true));

    assertEquals(afterFirstDemand, runs[0]);
  }

  /**
   * A settled recomputation that a guard decided, made inside a generator guard, leaves no record,
   * so the next pass recomputes its query. Outside every guard the same recomputation keeps its
   * record, as before: the frame it met was its own (wala/ML#1293).
   */
  @Test
  public void testGuardDecidedRecomputationLeavesNoRecord() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.disableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    int[] runs = {0};
    Supplier<Object> decided =
        readingCycle(
            engine,
            "GDEC_P",
            "GDEC_Q",
            () -> {
              runs[0]++;
              TensorGenerator.noteGuardDecision();
              return scalar;
            });
    assertEquals(
        scalar, TensorGenerator.underGuardForTest(() -> engine.demand("GDEC_P", decided, true)));
    int afterFirstDemand = runs[0];
    long decidedInGuard = engine.guardDecidedRecomputations();
    assertTrue(decidedInGuard > 0);
    assertEquals(Set.of(), engine.settledReadsOf("GDEC_P"));
    // Its partner, which no guard decided, keeps its record in the same pass.
    assertEquals(Set.of("GDEC_P"), engine.settledReadsOf("GDEC_Q"));

    Supplier<Object> unguarded =
        readingCycle(
            engine,
            "GDEC_R",
            "GDEC_S",
            () -> {
              TensorGenerator.noteGuardDecision();
              return scalar;
            });
    assertEquals(scalar, engine.demand("GDEC_R", unguarded, true));

    assertEquals(afterFirstDemand + 1, runs[0]);
    // Outside every guard a recomputation is not counted as one a guard decided.
    assertEquals(decidedInGuard, engine.guardDecidedRecomputations());
    assertEquals(Set.of("GDEC_Q"), engine.settledReadsOf("GDEC_P"));
    assertEquals(Set.of("GDEC_S"), engine.settledReadsOf("GDEC_R"));
  }

  /**
   * The check mode inside a generator guard: a check recomputation that a guard decided is not the
   * one the skip stands for, so its value is not compared, and one that no guard decided is
   * compared as outside a guard (wala/ML#1293).
   */
  @Test
  public void testSkipCheckModeInsideGuard() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    engine.enableSkipCheck();

    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    ShapeResult vector = ShapeResult.of(Set.of(List.of(new NumericDim(3))));
    // What the transfer does once the cycle has settled: 1 has a guard decide another value, and 2
    // returns another value with no guard deciding it.
    int[] mode = {0};
    Supplier<Object> settled =
        readingCycle(
            engine,
            "GCHECK_P",
            "GCHECK_Q",
            () -> {
              if (mode[0] == 1) TensorGenerator.noteGuardDecision();
              return mode[0] == 0 ? scalar : vector;
            });
    assertEquals(scalar, engine.demand("GCHECK_P", settled, true));

    mode[0] = 1;
    Supplier<Object> other = readingCycle(engine, "GCHECK_R", "GCHECK_S", () -> scalar);
    TensorGenerator.underGuardForTest(() -> engine.demand("GCHECK_R", other, true));
    assertEquals(1, engine.guardDecidedCheckedSkips());
    assertEquals(scalar, engine.demand("GCHECK_P", settled, true));

    mode[0] = 2;
    Supplier<Object> last = readingCycle(engine, "GCHECK_T", "GCHECK_U", () -> scalar);
    AssertionError difference = null;
    try {
      TensorGenerator.underGuardForTest(() -> engine.demand("GCHECK_T", last, true));
    } catch (AssertionError e) {
      difference = e;
    }
    assertTrue(
        difference != null
            && difference.getMessage().startsWith("A skipped settled recomputation differs"));
    assertEquals(1, engine.guardDecidedCheckedSkips());
  }

  /**
   * The walk census counts a settlement sweep inside a generator guard as a restricted walk, and as
   * a guarded whole-graph walk only with the settlement skip off (wala/ML#1293).
   */
  @Test
  public void testWalkCensusCountsGuardedSweep() {
    WorklistTypeResolver engine = WorklistTypeResolver.install(null);
    TensorGenerator.underGuardForTest(
        () -> {
          demandPureCycle(engine, "GWALK_A", "GWALK_B");
          return null;
        });
    // The counts of the same cycle demanded outside a guard.
    assertArrayEquals(new long[] {2, 0, 4, 2, 2, 1, 0, 0, 2, 2, 2, 1}, engine.walkCounts());
    WorklistTypeResolver.uninstall(null, true);

    WorklistTypeResolver whole = WorklistTypeResolver.install(null);
    whole.disableSkip();
    TensorGenerator.underGuardForTest(
        () -> {
          demandPureCycle(whole, "GWHOLE_A", "GWHOLE_B");
          return null;
        });
    assertArrayEquals(new long[] {2, 0, 4, 2, 2, 1, 1, 1, 2, 0, 2, 1}, whole.walkCounts());
  }

  /**
   * Makes a cycle of two queries that read each other, of which the second returns a scalar.
   *
   * @param engine The engine.
   * @param first The first query's key.
   * @param second The second query's key.
   * @param value What the first query's transfer returns after its read.
   * @return The first query's transfer.
   */
  private static Supplier<Object> readingCycle(
      WorklistTypeResolver engine, Object first, Object second, Supplier<Object> value) {
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          engine.read(second, transfers.get(1), true);
          return value.get();
        });
    transfers.add(
        () -> {
          engine.read(first, transfers.get(0), true);
          return ShapeResult.of(Set.of(List.of()));
        });
    return transfers.get(0);
  }

  /**
   * Demands a fresh two-query cycle, so the fixpoint runs past its early return and scans for stale
   * readers.
   *
   * @param engine The engine.
   * @param first The first query's key.
   * @param second The second query's key.
   */
  private static void demandPureCycle(WorklistTypeResolver engine, Object first, Object second) {
    List<Supplier<Object>> transfers = new ArrayList<>();
    transfers.add(
        () -> {
          engine.read(second, transfers.get(1), true);
          return ShapeResult.bottom();
        });
    transfers.add(
        () -> {
          engine.read(first, transfers.get(0), true);
          return ShapeResult.bottom();
        });
    engine.demand(first, transfers.get(0), true);
  }

  private static void restore(String property, String value) {
    if (value == null) System.clearProperty(property);
    else System.setProperty(property, value);
  }

  /**
   * A two-query ring in which {@code A} answers ⊤ for {@code B} while {@code B} is still ⊥, and
   * {@code B} joins a scalar base with {@code A} (wala/ML#680). Demanding {@code B} reads {@code A}
   * inline, which reads {@code B} on the stack.
   *
   * @param engine The engine.
   * @return {@code B}'s value.
   */
  private static Object interimUnknownRing(WorklistTypeResolver engine) {
    ShapeResult scalar = ShapeResult.of(Set.of(List.of()));
    Supplier<Object> a =
        () -> {
          ShapeResult b = (ShapeResult) engine.read("B", () -> scalar, true);
          return b.isBottom() ? ShapeResult.unknown() : b;
        };
    return engine.demand("B", () -> scalar.union((ShapeResult) engine.read("A", a, true)), true);
  }

  /**
   * Without the withholding, the interim ⊤ {@code A} answers joins into {@code B}, and the
   * settlement pass's recomputation from settled values, every one marked, keeps the mark.
   */
  @Test
  public void testInterimUnknownStaysWithoutWithholding() {
    String before = System.getProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
    System.setProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, "false");
    try {
      WorklistTypeResolver engine = WorklistTypeResolver.install(null);
      ShapeResult b = (ShapeResult) interimUnknownRing(engine);
      assertTrue("The interim mark stays: " + b, b.hasUnknown());
      assertEquals(0, engine.withheldResults());
    } finally {
      restore(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, before);
    }
  }

  /**
   * With the withholding, {@code A}'s interim ⊤ is withheld as ⊥, {@code B} settles to its base,
   * and the settled recomputation of {@code A} reads that base (wala/ML#680).
   */
  @Test
  public void testInterimUnknownWithheld() {
    String before = System.getProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY);
    System.setProperty(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, "true");
    try {
      WorklistTypeResolver engine = WorklistTypeResolver.install(null);
      ShapeResult b = (ShapeResult) interimUnknownRing(engine);
      assertEquals(ShapeResult.of(Set.of(List.of())), b);
      assertTrue(engine.withheldResults() > 0);
    } finally {
      restore(WorklistTypeResolver.WITHHOLD_INTERIM_UNKNOWN_PROPERTY, before);
    }
  }
}
