package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static java.util.Arrays.asList;

import com.ibm.wala.cast.python.ml.test.categories.WholeProjectFixtures;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import org.junit.Test;
import org.junit.experimental.categories.Category;

/**
 * In-vivo exact-set pin for the NLPGNN BERT encoder loop ({@code Transformer.call} in {@code
 * nlpgnn/layers/transformer.py}), the wala/ML#753 witness. Deliberately a single-test class: the
 * pinned unions are deterministic in a fresh JVM but can flip under same-JVM predecessor analyses,
 * whose {@code identityHashCode}/ASLR variance perturbs WALA-internal collection orders
 * (wala/ML#753) &mdash; so this module's Surefire configuration forks a fresh JVM per test class,
 * and the class gets its own wala/ML#755 CI shard. Do not add further tests to this class: a
 * same-JVM predecessor analysis would reintroduce the flake.
 */
@Category(WholeProjectFixtures.class)
public class TestNlpgnnTransformer extends AbstractTensorTest {

  /**
   * Pins the {@code Transformer.call} parameter unions the encoder loop settles on. PR
   * ponder-lab/ML#629 (wala/ML#706) had to drop this pin as order-flaky; the wala/ML#753 arc (PRs
   * ponder-lab/ML#650&ndash;659) made the analysis deterministic per configuration, leaving only
   * the JVM-history carrier the per-class fork removes.
   *
   * <p>The {@code input_tensor} (value number 3) union carries one {@code (batch, seq, U)} member
   * per entry pipeline reaching the encoder &mdash; the {@code (2, 4)}, {@code (2, 10)}, {@code (8,
   * 10)}, {@code (8, 100)}, {@code (6, 128)}, and {@code (16, 100)} leading pairs from the entry
   * scripts' {@code model.build} contracts (wala/ML#717) through the embedding's output reshape,
   * each trailing hidden dimension a config-derived {@link UnresolvedDim} (wala/ML#721). The
   * fully-unresolved rank-2 and rank-3 members, {@code (U, U)} and {@code (U, U, U)}, are gone with
   * wala/ML#1021: they were the pre-reshape dense output of the previous layer, delivered by the
   * {@code reshape_from_matrix} round trip's dead {@code return output_tensor} arm into the dense
   * layer's input points-to set, which the dense read as its argument's union; the dense input now
   * resolves through its callers when its union is rank-heterogeneous, and a call result whose
   * callees' returns are still converging defers instead of standing as the members its union
   * happens to hold. A reappearance of either member is a wala/ML#1021 regression. Each pair's
   * loop-carried rank-3 degraded siblings, {@code (batch, U, U)} and {@code (U, seq, U)}, which the
   * {@code reshape_to_matrix}/{@code reshape_from_matrix} round trip's non-entry contexts
   * contributed, are gone with wala/ML#1020: the round trip's {@code len(...)} guards fold, the
   * loop-carried value's rank-heterogeneous points-to union resolves through the callers'
   * arguments, the callees' feasible returns and the phi's arms, and a still-converging read defers
   * instead of freezing an unknown under the join. A reappearance of a {@code (batch, U, U)} or
   * {@code (U, seq, U)} member is a wala/ML#1020 regression. The unknown-rank {@code float32}
   * member the restored {@code reshape_from_matrix} opaque-operand pin contributed (wala/ML#765)
   * was already gone: that reshape's result is generator-⊥ here, so the pin was its only tensor
   * evidence. The rank-2 {@code (batch, U)} sibling this union formerly carried per entry pair
   * &mdash; the embedding guard-φ's pre-{@code expand_dims} phantom, reaching the encoder through
   * {@code reshape_from_matrix}'s {@code get_shape_list} &mdash; is gone with wala/ML#900, which
   * resolves that {@code get_shape_list} parameter through its caller argument so φ feasibility
   * prunes the pre-{@code expand_dims} arm; a reappearance of any {@code (batch, U)} member from
   * that phantom is a wala/ML#900 regression. A rank-1 {@code (8,)} or {@code (16,)} id, and the
   * {@code (8, U)}, {@code (16, U)} and {@code (U)} members it would make here, came from the
   * loader's label component packed with the ids in the CRF model's input list; the equal-shape
   * constraint at the packing operation (wala/ML#1016) keeps them out, as in {@code
   * testNlpgnnFullEmbeddingInput}. The unknown-rank member went when {@code reshape_from_matrix}'s
   * result resolved to the {@code (U, seq, U)} members, one per entry pipeline's sequence length
   * (wala/ML#1009), themselves gone now (above). The {@code mask} (value number 4) union is the
   * attention mask's {@code (batch, seq, seq)} broadcast per the same six entry pipelines.
   *
   * <p>A {@code (batch, U, U)} member per entry pipeline, a {@code (U, U, U)} one, a {@code (U, U)}
   * one and the unknown-rank one are back, for none of those reasons. {@code SegPosEmbedding.call}
   * reshapes its position embeddings by {@code position_broadcast_shape}, a list it builds from
   * {@code []} by {@code append} in a loop and an {@code extend}. The list's length, the reshape's
   * rank, is not known (wala/ML#1404), so the embedded output that reaches here has an unknown rank
   * where the list formerly read as a rank-0 shape, which broadcast without changing it. The new
   * members widen the union: the unknown-rank one covers every other.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1245; once a list built by {@code append} in a loop
   * over a range, and extended, has a length, the four kinds of member go again, leaving the six
   * above.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNlpgnnFullTransformerInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // LinkedHashMap fixes the assertion order (value number 3 before 4) so a regression names the
    // same value number on every run; Map.of iteration order varies per JVM.
    Map<Integer, Set<TensorType>> expected = new LinkedHashMap<>();

    expected.put(
        3,
        Set.of(
            new TensorType(
                FLOAT_32, asList(new NumericDim(2), new NumericDim(4), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32, asList(new NumericDim(2), new NumericDim(10), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32, asList(new NumericDim(6), new NumericDim(128), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32, asList(new NumericDim(8), new NumericDim(10), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32, asList(new NumericDim(8), new NumericDim(100), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32, asList(new NumericDim(16), new NumericDim(100), UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32,
                asList(new NumericDim(2), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32,
                asList(new NumericDim(6), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32,
                asList(new NumericDim(8), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32,
                asList(new NumericDim(16), UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(
                FLOAT_32,
                asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)),
            new TensorType(FLOAT_32, null)));

    expected.put(
        4,
        Set.of(
            new TensorType(
                FLOAT_32, asList(new NumericDim(2), new NumericDim(4), new NumericDim(4))),
            new TensorType(
                FLOAT_32, asList(new NumericDim(2), new NumericDim(10), new NumericDim(10))),
            new TensorType(
                FLOAT_32, asList(new NumericDim(6), new NumericDim(128), new NumericDim(128))),
            new TensorType(
                FLOAT_32, asList(new NumericDim(8), new NumericDim(10), new NumericDim(10))),
            new TensorType(
                FLOAT_32, asList(new NumericDim(8), new NumericDim(100), new NumericDim(100))),
            new TensorType(
                FLOAT_32, asList(new NumericDim(16), new NumericDim(100), new NumericDim(100)))));

    test(
        TestCorpusFixtures.NLPGNN_FULL_PROJECT_FILES,
        "nlpgnn/layers/transformer.py",
        "Transformer.call",
        "nlpgnn_full_proj",
        2,
        17,
        expected);
  }
}
