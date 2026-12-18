package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.MNIST_INPUT;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_10000_784_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_10000_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_10_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_10_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_28_28_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_28_28_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_5_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_64_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_20_7_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_256_10_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_256_784_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_256_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4096_32_32_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4096_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_4_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_8_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_2_FLOAT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_784_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
import static com.ibm.wala.cast.python.util.Util.addPytestEntrypoints;
import static java.util.Arrays.asList;
import static java.util.Collections.emptyList;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests of Keras model and layer call dataflow ({@code Model*}/{@code Neural*}/{@code Build*}),
 * carved from the {@code TestTensorflow2Model} monolith (wala/ML#635); the assertions are verbatim.
 */
public class TestModelCall extends AbstractTensorTest {

  /**
   * A {@code tf.keras.Sequential}-built model is framework-typed and its call yields a tensor (<a
   * href="https://github.com/wala/ML/issues/817">wala/ML#817</a>): the summary allocates the
   * distinct {@code Sequential} instance type, chained under the canonical {@code Model}, so the
   * call resolves and the result reaches the sink as a definite-dtype tensor rather than nothing.
   *
   * <p>The shape is now the composed {@code (3, 2)}, matching the fixture's runtime assert: the
   * layer-list fold applies the model's one {@code Dense(2)} to the called value's {@code (3, 5)}
   * (<a href="https://github.com/wala/ML/issues/832">wala/ML#832</a>). It was an unknown-shape
   * floor before the fold existed. The dtype expectation does not distinguish input-dtype recovery
   * from the model-call treatment's {@code float32} default; both produce it here.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialModelCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_sequential.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));

    // A downstream `tf.transpose` reading the call's result exercises the producer-delegation
    // route — the manual half of the tandem registration for `Sequential/__call__`. It also shows
    // the fold reaching a consumer through that route rather than only the seeded call result:
    // the transpose of the composed `(3, 2)` is `(2, 3)`, which needs the composition to have
    // happened on the manual anchoring too.
    test(
        "tf2_test_sequential.py",
        "consume_transposed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * The layer-list fold over chains of more than one layer, and its refusal (<a
   * href="https://github.com/wala/ML/issues/832">wala/ML#832</a>).
   *
   * <p>Two {@code Dense} layers in one model are the arm that measures the fold's independence from
   * the model call it is anchored at: both layers resolve through the same node, so a fold whose
   * per-layer reads were keyed on that node would answer the second layer with the first layer's
   * {@code units} and report {@code (3, 4)}. The convolutional stage composes three layer classes
   * of different kinds — a window that folds the spatial extents and sets the channel, then two
   * that preserve what it produced.
   *
   * <p>The third arm's user subclass now COMPOSES: its {@code call} body is a bare return of the
   * input, and the body fold derives the identity from the body itself rather than assuming it
   * (wala/ML#832), so the shape the earlier floor withheld for lack of evidence is now evidenced.
   * The refusal witness moved to the fourth arm, whose body hops through a function off the
   * witnessed pass-through set and therefore declines to the honest floor.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialFold()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_sequential_fold.py",
        "consume_two_dense",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));

    test(
        "tf2_test_sequential_fold.py",
        "consume_conv_stack",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_8_8_6_FLOAT32)));

    test(
        "tf2_test_sequential_fold.py",
        "consume_unmodeled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_5_FLOAT32)));

    test(
        "tf2_test_sequential_fold.py",
        "consume_unfoldable",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The two lists that reach the fold looking well-formed and are not, and the one nesting that
   * genuinely composes (<a href="https://github.com/wala/ML/issues/832">wala/ML#832</a>). All three
   * come from an adversarial pass built to compose a wrong shape without tripping a refusal; the
   * first two did exactly that before the refusals they now pin.
   *
   * <p>A sliced list is the harder of the two. The slice application's result aliases its receiver,
   * so the constructor's argument arrives as the FULL list's allocation, with a catalog that is
   * contiguous and single-valued at every position. No property of the container can tell it from a
   * literal, because it IS the receiver; the fold composed the removed layer and reported {@code
   * (3, 7)}. The refusal reads the argument's own definition instead.
   *
   * <p>An appended literal fails the other way: the appended layer lands under the synthetic
   * append-contents field rather than at an integer index, so the catalog holds one layer and reads
   * as a complete run. The fold stopped at the literal's layer and reported {@code (3, 4)}.
   * Appended contents are the positive evidence that the catalog undercounts.
   *
   * <p>The nested model composes, and is here because nothing else pins why: the inner model's
   * instance type dispatches back through the same table, and its fold reads the running shape
   * through the seam whose index matches the model call's {@code inputs} position. A change to
   * either alignment would break this arm and nothing else.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialFoldRefusals()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_sequential_fold.py",
        "consume_sliced",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));

    test(
        "tf2_test_sequential_fold.py",
        "consume_appended",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));

    test(
        "tf2_test_sequential_fold.py",
        "consume_nested",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_6_FLOAT32)));
  }

  /**
   * A {@code Sequential} grown one layer at a time by {@code .add()}, the remaining half of <a
   * href="https://github.com/wala/ML/issues/854">wala/ML#854</a> and the second spelling of <a
   * href="https://github.com/wala/ML/issues/832">wala/ML#832</a>.
   *
   * <p>This spelling holds the same information as a constructor list and holds it nowhere the
   * analysis can read as a container: the layers arrive one call at a time, and their order, which
   * the whole composition depends on, exists only as the order of the calls in the building code.
   *
   * <p>The straight-line arm repeats the same-class pair for the same reason the constructor-list
   * arm does. The conditional arms are the canonical downsampling stage, which adds a normalization
   * only when asked: those are two different models, so the result is the union over both paths
   * rather than a choice between them, and both paths agree here only because the conditional layer
   * preserves the shape.
   *
   * <p>The looped arm must decline. A loop that adds makes the chain's LENGTH a trip count rather
   * than a static list, so composing the body once would report a one-layer model where the program
   * builds two, which is the truncated chain the whole refusal set exists to stop.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialAddSpelling()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_sequential_add.py", "consume_plain", 1, 1, Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));

    test(
        "tf2_test_sequential_add.py",
        "consume_conditional_on",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_4_4_6_FLOAT32)));

    test(
        "tf2_test_sequential_add.py",
        "consume_conditional_off",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_4_4_6_FLOAT32)));

    test(
        "tf2_test_sequential_add.py",
        "consume_looped",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));

    // The arms above agree between the two paths, so they would pass a fold that composed only
    // one. Here the conditional layer changes the last axis, so the union has two members and a
    // single-path fold reports one of them.
    test(
        "tf2_test_sequential_add.py",
        "consume_union",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32, TENSOR_3_7_FLOAT32)));
  }

  /**
   * A chain whose LENGTH is unknown, over a layer the analysis does know (<a
   * href="https://github.com/wala/ML/issues/832">wala/ML#832</a>).
   *
   * <p>A list built only by appending in a loop names WHICH layer the chain repeats and not how
   * many times, because the iterations collapse to one allocation site. The rank of the result does
   * not depend on the count as long as the layer preserves rank, so refusing outright would discard
   * the part the program's text determines. The rule keeps the axes the transform maps to
   * themselves and degrades the rest.
   *
   * <p>The pooling arm is the one that measures the rule: every application halves the spatial
   * extents, so those axes depend on the count and degrade, while the batch and the channel are
   * fixed points and survive. The normalization arm is its control, where every axis is a fixed
   * point and the result is exact despite the same unknown count. Both of those measure the rule's
   * PRESENCE: without it the fold declines and neither shape resolves at all.
   *
   * <p>The flattening arm must decline, since a layer that changes the rank gives a chain of
   * unknown length no rank to name. Unlike the two above it would also pass with the rule absent,
   * because a decline and a missing feature reach the same floor; it guards against the rule being
   * loosened later rather than witnessing that it is here.
   *
   * <p>An axis is kept only when the input, ONE application and TWO agree on it. One application
   * would be unsound: a transform whose output axes are functions of several input axes can agree
   * with its input by coincidence and move the axis on the next iteration.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialRepeatedLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_sequential_repeat.py",
        "consume_repeated",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(1),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(3))))));

    test(
        "tf2_test_sequential_repeat.py",
        "consume_preserving",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_8_8_3_FLOAT32)));

    test(
        "tf2_test_sequential_repeat.py",
        "consume_rank_changing",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The two escapes that let a model change after the frame the walk reads, both found by an
   * adversarial pass and both producing a chain of the wrong length (<a
   * href="https://github.com/wala/ML/issues/832">wala/ML#832</a>).
   *
   * <p>A builder that returns its stage lets the CALLER add afterward. That is the same idiom the
   * composing arms above use, so declining on the return itself would give up the case worth
   * having; the walk follows the returned value through its callers instead, and declines only when
   * one of them modifies it. Before that, the constructing frame's one layer was reported as the
   * whole model.
   *
   * <p>{@code pop()} is the other direction, and it is why the use discipline is a LIST of members
   * known not to change the layer list rather than a rejection of the ones known to. An allowance
   * framed as "a member whose name is a constant" admits the one method whose purpose is to shrink
   * the chain, and the walk composed the layer the program had removed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSequentialAddEscapes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_sequential_add.py",
        "consume_returned_then_added",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));

    test(
        "tf2_test_sequential_add.py",
        "consume_popped",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));

    // The tolerated whole-model methods, exercised together. Each is an API claim that the member
    // leaves the layer list alone, and this arm is what falsifies a wrong one: a member that grew
    // or shrank the chain would make the composed shape disagree with the fixture's runtime
    // assert, rather than being caught by inspection of the list.
    test(
        "tf2_test_sequential_add.py",
        "consume_after_model_methods",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /**
   * Six tensor variables in {@code SequentialModel.__call__}: the {@code x} parameter (vn=3, shape
   * {@code (20, 28, 28) f32}) plus five intermediate SSA values produced by the {@code
   * self.flatten(x) → 100× Dense(64) → self.dropout(x) → self.dense_2(x)} chain. The {@code
   * Flatten} result is concrete {@code (20, 784)} via {@link
   * com.ibm.wala.cast.python.ml.client.FlattenCall} (vn=9); the loop's {@code Dense(64)} output is
   * concrete {@code (20, 64)} (vn=22); the loop-head phi (vn=17) and the {@code Dropout} output
   * (vn=26) union both reachable shapes {@code {(20, 784), (20, 64)}} (the pre-loop entry shape
   * survives because an empty {@code my_layers} would leave {@code x} at the {@code Flatten}
   * shape); the final {@code Dense(10)} output is concrete {@code (20, 10)} (vn=30).
   *
   * <p>The loop's {@code Dense(64)} narrows because {@code range(n)} now returns an iterable
   * (non-empty) list, so the {@code self.my_layers} comprehension populates the list and the {@code
   * self.my_layers[idx]} subscript read resolves to its {@code Dense(64)} elements (<a
   * href="https://github.com/wala/ML/issues/599">wala/ML#599</a>). The direct {@code Dense(10)}
   * narrows via the SSA-chain fallback in {@link
   * com.ibm.wala.cast.python.ml.client.DenseCall#getDefaultShapes} (<a
   * href="https://github.com/wala/ML/issues/358">wala/ML#358</a>).
   */
  @Test
  public void testModelCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call.py",
        "SequentialModel.__call__",
        1,
        6,
        Map.of(3, Set.of(TENSOR_20_28_28_FLOAT32)));
  }

  @Test
  public void testModelCall2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call2.py",
        "SequentialModel.call",
        1,
        6,
        Map.of(3, Set.of(TENSOR_20_28_28_FLOAT32)));
  }

  @Test
  public void testModelCall3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call3.py",
        "SequentialModel.call",
        1,
        6,
        Map.of(3, Set.of(TENSOR_20_28_28_FLOAT32)));
  }

  @Test
  public void testModelCall4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call4.py",
        "SequentialModel.__call__",
        1,
        6,
        Map.of(3, Set.of(TENSOR_20_28_28_FLOAT32)));
  }

  /**
   * Test call string imprecision as described in
   * https://github.com/wala/WALA/discussions/1417#discussioncomment-10085680. This should fail due
   * to https://github.com/wala/ML/issues/207.
   *
   * <p>TODO: https://github.com/wala/ML/issues/207; remove {@code expected = AssertionError.class}
   * once it is fixed.
   */
  @Test(expected = AssertionError.class)
  public void testModelCall5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "proj66/src/tf2_test_model_call5b.py",
          "proj66/tf2_test_model_call5.py",
          "proj66/tf2_test_model_call5a.py"
        },
        "tf2_test_model_call5.py",
        "SequentialModel.__call__",
        "proj66",
        1,
        1,
        Map.of(3, Set.of(MNIST_INPUT)));

    test(
        new String[] {
          "proj66/src/tf2_test_model_call5b.py",
          "proj66/tf2_test_model_call5.py",
          "proj66/tf2_test_model_call5a.py"
        },
        "tf2_test_model_call5a.py",
        "SequentialModel.__call__",
        "proj66",
        1,
        1,
        Map.of(3, Set.of(MNIST_INPUT)));
  }

  /**
   * Test https://github.com/wala/ML/issues/267.
   *
   * <p>Explicit dtype.
   */
  @Test
  public void testModelCall6()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call6.py",
        "SequentialModel.__call__",
        1,
        6,
        Map.of(3, Set.of(TENSOR_20_28_28_INT32)));
  }

  /**
   * Multi-Model separation on the {@code model(x)} call-output path: two distinct Models
   * constructed inside a {@code make_and_call(units, x)} helper that also performs the call. Each
   * user-side {@code make_and_call(...)} returns the model's output, with disjoint shapes (5 vs 7)
   * per call. Call strings alone collapsed both models into one context for {@code
   * Model.__call__}'s output allocation, unioning {@code {(20, 5), (20, 7)}} at every sink; the
   * receiver-keyed trampoline contexts of <a
   * href="https://github.com/wala/ML/issues/679">wala/ML#679</a> keep each model's dispatch chain
   * separate, so each sink now sees exactly its own model's output shape — same mechanism as {@link
   * #testModelAttributesMultiModelWrapped()}, on the call-output path instead of the
   * trainable-weights path.
   */
  @Test
  public void testModelCallMultiModelWrapped()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_model_call_multi_wrapped.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_20_5_FLOAT32)));
  }

  /**
   * Companion to {@link #testModelCallMultiModelWrapped()} — same fixture, second sink, pinned to
   * the second model's output shape only (wala/ML#679).
   */
  @Test
  public void testModelCallMultiModelWrapped2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_model_call_multi_wrapped.py", "g", 1, 1, Map.of(2, Set.of(TENSOR_20_7_FLOAT32)));
  }

  /**
   * The explicit {@code model.build(input_shape=...)} contract seed (wala/ML#717), NLPGNN's ALBERT
   * entry idiom in miniature: the runtime inputs are opaque, so the declared {@code (3, 8, 100)}
   * contract seeds the {@code call} input, and the {@code split}/{@code squeeze}/{@code cast} chain
   * carries it to the returned piece: {@code (8, 100) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBuildContract()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_contract.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 8, 100))));
  }

  /**
   * As {@link #testBuildContract()}, each input built from a list a loop grows with {@code append}:
   * the inputs resolve to sizes the analysis does not compute (wala/ML#1358), and the declared
   * contract supplies them, so the returned piece is still {@code (8, 100) int32} (wala/ML#717).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBuildContractAppended()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_contract_appended.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 8, 100))));
  }

  /**
   * As {@link #testBuildContractAppended()}, the contract declaring the batch axis {@code None}: a
   * declared {@code None} fixes no size, so the batch axis stays unresolved, and the declared
   * sequence length is supplied (wala/ML#1358).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBuildContractAppendedNone()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_contract_appended_none.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(100))))));
  }

  /**
   * Parameter {@code x} of {@code NeuralNet.call} receives tensors from <b>four</b> source-level
   * call sites of {@code neural_net}, with three distinct runtime shapes (all {@code float32},
   * verified by Python {@code assert} statements in {@code neural_network.py}):
   *
   * <ul>
   *   <li>line 136 ({@code neural_net(x, ...)} inside {@code run_optimization}) &mdash; {@code
   *       (256, 784)} via {@code batch_x} forwarded through {@code x};
   *   <li>line 167 ({@code neural_net(batch_x, ...)} in the training loop) &mdash; {@code (256,
   *       784)};
   *   <li>line 189 ({@code neural_net(x_test, ...)}) &mdash; {@code (10000, 784)};
   *   <li>line 207 ({@code neural_net(test_images)} in the visualization block) &mdash; {@code (5,
   *       784)} via {@code x_test[:n_images]}.
   * </ul>
   *
   * <p>The aspirational expected set for value 3 is therefore the union {@code {(256, 784), (10000,
   * 784), (5, 784) float32}}. A downstream {@code @tf.function(input_signature=...)} consumer would
   * merge these into a single {@code tf.TensorSpec(shape=(None, 784), dtype=tf.float32)} using a
   * wildcard for the varying first dimension, so the union &mdash; not any individual shape &mdash;
   * is the correct source-level specification.
   *
   * <p>Value 3 is currently partially resolved. Shape inference through {@code np.array(x_train,
   * np.float32).reshape([-1, 784]) / 255.0} recovers a partial {@code (?, 784)} (the {@code -1}
   * slot stays symbolic when the receiver's shape is implicit-PK), and the batched shape {@code
   * (256, 784)} follows from {@code from_tensor_slices}'s per-index slice + {@code .batch(256)}.
   * Under the now-union-across-contexts helper, the aggregated actual for vn=3 is {@code {(?, 784)
   * float32, (256, 784) float32}} &mdash; one element per flow family, roughly one per trampoline
   * context. The test fails on types because the concrete test-set shape {@code (10000, 784)} and
   * the visualization slice shape {@code (5, 784)} never fall out of the reshape-{@code -1} slot:
   * the {@code (?, 784)} actual is a coarse approximation that covers both call sites. The
   * remaining analyzer gaps are (a) resolve {@code -1} in {@code reshape([-1, 784])} against the
   * source's concrete mnist-test shape {@code (10000, 28, 28)} to yield {@code (10000, 784)}, and
   * (b) propagate the constant-step slice {@code x_test[:n_images]} so {@code (5, 784)} falls out
   * of {@code (10000, 784)}.
   *
   * <p>Rule-based tensor variable count is 5 (1 parameter {@code x} + 4 intermediate ops {@code
   * fc1}, {@code fc2}, {@code out}, {@code softmax}). With the fix for wala/ML#358, the full {@code
   * fc1 → fc2 → out → softmax} chain narrows along the {@code units} axis ({@code 128 → 256 → 10 →
   * 10}) and every intermediate is registered as a tensor variable. Counts are source-level &mdash;
   * one per distinct value number, deduplicated across calling contexts (wala/ML#371, Option 2)
   * &mdash; so the depth-4 per-caller analysis (train vs. test vs. visualization, wala/ML#379,
   * wala/ML#530) no longer multiplies the count by the number of contexts. The source-level total
   * is 6: parameter {@code x} plus the five registered intermediates of the narrowed chain (one
   * more than the rule-based 4, an extra SSA temporary in the {@code Dense} chain).
   */
  @Test
  public void testNeuralNetwork()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        PythonTensorAnalysisEngine.MODEL_FORWARD_CFA_DEPTH,
        "neural_network.py",
        "NeuralNet.call",
        1,
        6,
        Map.of(3, Set.of(TENSOR_256_784_FLOAT32, TENSOR_10000_784_FLOAT32, TENSOR_5_784_FLOAT32)));
  }

  /**
   * {@code cross_entropy_loss(x, y)} receives logits {@code x} (value 2) and labels {@code y}
   * (value 3). At runtime, {@code x} has shape {@code (256, 10)} dtype {@code float32} and {@code
   * y} has shape {@code (256,)} dtype {@code uint8} (verified by Python assert statements in {@code
   * neural_network.py}).
   *
   * <p>Value 2 flows from {@code pred = neural_net(batch_x, is_training=True)}, which dispatches
   * through {@code Model.__call__} into user-defined {@code NeuralNet.call}. After the fix for
   * wala/ML#358 (chained {@code Dense} shape propagation), value 2 is tracked as a tensor parameter
   * with shape {@code (256, 10) float32} &mdash; the final {@code Dense(num_classes=10)} in the
   * chain narrows to {@code (256, 10)} and that shape flows back through the caller chain.
   *
   * <p>The rule-based tensor variable count is 5 (2 parameters {@code x}, {@code y} + 3
   * intermediate ops {@code cast-to-int64}, {@code sparse_softmax_cross_entropy_with_logits},
   * {@code reduce_mean}). Counts are source-level &mdash; one per distinct value number,
   * deduplicated across calling contexts (wala/ML#371, Option 2) &mdash; so the count is 5, the
   * exact rule-based total, rather than the context-multiplied 10 (value 3 ({@code y}) reached
   * three contexts with a dtype that varies per context; that variation is now captured on the type
   * axis, which unions per vn across contexts, not on the count). The former count-axis duplication
   * tracked by wala/ML#388 is subsumed by this source-level counting.
   */
  @Test
  public void testNeuralNetwork2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        PythonTensorAnalysisEngine.MODEL_FORWARD_CFA_DEPTH,
        "neural_network.py",
        "cross_entropy_loss",
        2,
        5,
        Map.of(2, Set.of(TENSOR_256_10_FLOAT32), 3, Set.of(TENSOR_256_UINT8)));
  }

  /**
   * {@code run_optimization(x, y)} is called with {@code batch_x} and {@code batch_y} from the
   * dataset iteration chain. At runtime, {@code x} has shape {@code (256, 784)} dtype {@code
   * float32} and {@code y} has shape {@code (256,)} dtype {@code uint8} (verified by Python assert
   * statements in {@code neural_network.py}).
   *
   * <p>The test currently fails on value 2's shape only: actual {@code {? of float32}} vs. expected
   * {@code {(256, 784) of float32}}. Dtype routing for slot 0 of the tuple is correct (same state
   * as {@link #testNeuralNetwork()} &mdash; the labels-swap symptom originally reported under
   * wala/ML#396 appears to have been resolved by the per-index delegation work on this branch).
   * What remains is the same shape-propagation gap as {@link #testNeuralNetwork()}: the {@code
   * x_train} chain does not yield a concrete per-index shape through {@code from_tensor_slices} by
   * the time {@code batch_x} reaches {@code run_optimization}'s {@code x}.
   *
   * <p>Rule-based tensor variable count is 6 (2 parameters {@code x}, {@code y} + 4 intermediate
   * ops {@code pred}, {@code loss}, {@code trainable_variables}, {@code gradients}). With the fix
   * for wala/ML#358, {@code pred = neural_net(x, is_training=True)} is now tracked at {@code (256,
   * 10) float32}, bringing the registered count to 4. After wala/ML#430's {@code Gradient}
   * generator, {@code gradients} now registers as one fresh tensor variable (the generator
   * allocates fresh per call rather than aliasing {@code sources}), lifting the count from 4 to 5.
   * {@code trainable_variables} remains a list of tensors and still doesn't register; the residual
   * gap from 5 to 6 is tracked by wala/ML#391.
   */
  @Test
  public void testNeuralNetwork3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        PythonTensorAnalysisEngine.MODEL_FORWARD_CFA_DEPTH,
        "neural_network.py",
        "run_optimization",
        2,
        5,
        Map.of(2, Set.of(TENSOR_256_784_FLOAT32), 3, Set.of(TENSOR_256_UINT8)));
  }

  /**
   * {@code accuracy(y_pred, y_true)} is called from two sites: the training loop with {@code
   * accuracy(pred, batch_y)} where {@code pred} has shape {@code (256, 10)} dtype {@code float32}
   * and {@code batch_y} has shape {@code (256,)} dtype {@code uint8}; and the test-set evaluation
   * with {@code accuracy(pred, y_test)} where {@code pred} has shape {@code (10000, 10)} dtype
   * {@code float32} and {@code y_test} has shape {@code (10000,)} dtype {@code uint8} (verified by
   * Python assert statements in {@code neural_network.py}). The static analysis should union these
   * types for each parameter.
   *
   * <p>Rule-based tensor variable count is 7 (2 parameters {@code y_pred}, {@code y_true} + 5
   * intermediate ops {@code argmax}, {@code cast-to-int64}, {@code equal}, {@code cast-to-float32},
   * {@code reduce_mean}). Counts are source-level &mdash; one per distinct value number,
   * deduplicated across calling contexts (wala/ML#371, Option 2) &mdash; so the count is 7, the
   * exact rule-based total: all five intermediates now register ({@code argmax} via the {@code
   * ReadDataFallback} of wala/ML#437; {@code tf.equal}/{@code tf.cast} no longer drop out under
   * wala/ML#386/wala/ML#387), with the depth-4 per-caller contexts (wala/ML#379, wala/ML#530)
   * deduplicated rather than multiplying the count.
   *
   * <p>Value 2 ({@code y_pred}) is tracked as a tensor parameter after the fix for wala/ML#358
   * (chained {@code Dense} shape propagation): the final {@code Dense(num_classes=10)} in {@code
   * NeuralNet.call} narrows to {@code (256, 10)} and that shape propagates back into {@code
   * accuracy}'s {@code y_pred} parameter. This test runs at k-CFA depth 4 (wala/ML#379) so {@code
   * NeuralNet.call} is analyzed per caller and its layer-output ({@code pred}) no longer collapses
   * the training shape into the test context (wala/ML#530); value 2 is therefore the per-context
   * union {@code {(256, 10) float32, (10000, 10) float32}}. The test-context member narrowed from ⊤
   * shape when the SSA-chain walkers gained the parameter-to-caller-argument arm (wala/ML#796),
   * which resolves the {@code x_test} chain through {@code NeuralNet.call}'s first {@code Dense}
   * operand.
   */
  @Test
  public void testNeuralNetwork4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // Source-level count is 7 (wala/ML#371, Option 2): the 2 parameters plus the 5
    // intermediate ops, deduplicated across the depth-4 calling contexts. `accuracy()`'s
    // `tf.argmax(...)` is a legitimate tensor source per #380 and now registers via
    // `ReadDataFallback` (#437); under (CGNode, vn) counting its per-context call sites
    // inflated this to 14. Parameter-type expectations (`y_pred`, `y_true`) unchanged.
    test(
        PythonTensorAnalysisEngine.MODEL_FORWARD_CFA_DEPTH,
        "neural_network.py",
        "accuracy",
        2,
        7,
        Map.of(
            2,
            // Per-context union: training call site `accuracy(pred, batch_y)` gives `(256, 10)`;
            // the test-set call site `accuracy(pred, y_test)` gives `(10000, 10)`: the walkers'
            // parameter-to-caller-argument arm (wala/ML#796) resolves the `x_test` chain that
            // previously floored the test context to ⊤ shape. With the depth-4 context separation
            // (wala/ML#530), `argmax`'s result does not leak the training shape across contexts.
            Set.of(TENSOR_256_10_FLOAT32, TENSOR_10000_10_FLOAT32),
            3,
            Set.of(TENSOR_256_UINT8, TENSOR_10000_UINT8)));
  }

  /**
   * Regression guard for wala/ML#657: a {@code tf.keras.Model} subclass reached via {@code
   * model(x)} callable dispatch keeps its call-graph node even when another module defines a
   * same-named {@code class Model}. The subclass uses the ubiquitous bare-import idiom {@code from
   * tensorflow.keras import Model; class MyModel(Model)}; when a second module ({@code
   * tf2_657_collide.py}) also defines {@code class Model}, the bare base name previously
   * mis-resolved across modules, so {@code MyModel}'s superclass came back {@code null} and {@code
   * MyModel.call} was dropped from the call graph (which is the empty {@code getNodes(...)} that
   * fails Hybridize's side-effect, recursion, and primitive-parameter preconditions). The fix falls
   * back to {@code object} when the base name has no local resolution, matching the collision-free
   * case.
   */
  @Test
  public void testModelSubclassNameCollision()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(emptyList(), new String[] {"tf2_657_model_call.py", "tf2_657_collide.py"});
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    addPytestEntrypoints(builder);
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);
    assertTrue(
        "MyModel.call should have a call-graph node despite a colliding `class Model` in another"
            + " module (wala/ML#657).",
        CG.stream()
            .anyMatch(
                n ->
                    n.getMethod()
                        .getSignature()
                        .contains("tf2_657_model_call.py.MyModel.call.do")));
  }

  /**
   * Probe for the model-forward tuple-of-reshapes shape: a {@code tf.keras.Model} subclass whose
   * {@code call} returns a tuple of {@code tf.reshape} results, unpacked at the top-level call site
   * and passed to {@code consume}. Discriminates the reshape-producer axis against the passing
   * layer-tuple-return shape ({@link #testCollectionProbeLayerTupleReturn()}).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelForwardTupleReshapeReturn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_tuple_reshape_return.py",
        "consume",
        2,
        2,
        Map.of(2, Set.of(TENSOR_4_4_FLOAT32), 3, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Control for {@link #testModelForwardTupleReshapeReturn()}: identical shape but the returned
   * tuple's elements are elementwise results rather than {@code tf.reshape} results.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelForwardTupleAddReturn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_tuple_add_return.py",
        "consume",
        2,
        2,
        Map.of(2, Set.of(TENSOR_4_4_FLOAT32), 3, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Probe for the generator-fed model-forward shape: as {@link
   * #testModelForwardTupleReshapeReturn()} but the model input arrives via {@code next()} on a
   * generator function, tuple-unpacked at the call site. The generator transit drops the tensor
   * typing (<a href="https://github.com/wala/ML/issues/696">wala/ML#696</a>), so {@code consume}
   * previously saw zero tensor parameters; a regression guard for <a
   * href="https://github.com/wala/ML/issues/696">wala/ML#696</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelForwardTupleReshapeGenInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_tuple_reshape_gen_input.py",
        "consume",
        2,
        2,
        Map.of(2, Set.of(TENSOR_4_4_FLOAT32), 3, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Attribute-read arm of the {@code build} stored-attribute resolution (wala/ML#725): the stored
   * value is an attribute read off a same-body holder object whose attribute holds an {@code
   * input_shape} subscript (an empty-points-to-set chain), so the subscript resolver must classify
   * the non-numeric string member as an attribute read rather than an index. The chase is depth-one
   * by construction, so the holder's attribute does not resolve and the weight's leading dimension
   * soundly degrades.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredAttrRead()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_attr_read",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Numeric-string subscript arm of the {@code build} stored-attribute resolution (wala/ML#725):
   * the stored value is a dict subscript whose key is the numeric string {@code "2"} and whose held
   * value is an {@code input_shape} subscript (an empty-points-to-set chain), so the subscript
   * resolver's string-index parse succeeds and the dict is rejected as a shape vector (its rank
   * never resolves). The depth-one chase then leaves the attribute unresolved and the weight's
   * leading dimension soundly degrades.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredDictKey()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_dict_key",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Nested-class config idiom for the {@code build} stored-attribute resolution (wala/ML#725): a
   * class declared in the method body writes its member as a field-put on the class object's local,
   * so the receiver-class write scan must recognize the put's non-{@code self} receiver and skip it
   * rather than misattributing it; the depth-one chase then leaves the attribute unresolved and the
   * weight's leading dimension soundly degrades.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredNestedCfg()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_nested_cfg",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Direct companion of {@link #testBuildStoredNestedCfg()} (wala/ML#725): the nested config
   * class's member is read directly in the weight-shape literal, with no intermediate stored
   * attribute, exercising the read-side handling of the class-object member access.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredDirectNestedCfg()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_direct_nested_cfg",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Unresolvable-index arm of the {@code build} stored-attribute resolution (wala/ML#725): the
   * subscript index is a runtime int the analysis cannot resolve, so the constant-index sentinel
   * guard rejects the subscript and the weight's leading dimension degrades.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredOpaqueIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_opaque_index",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Out-of-bounds subscript arm of the {@code build} stored-attribute resolution (wala/ML#725): the
   * first write's index is beyond the resolved rank (a runtime-guarded {@code try}/{@code except}
   * read), so the bounds check rejects it and the unresolvable write makes the attribute
   * unresolvable, degrading the weight's leading dimension.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredOobIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_oob_index",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  /**
   * Negative out-of-bounds companion of {@link #testBuildStoredOobIndex()} (wala/ML#725): the
   * normalized index falls below zero.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testBuildStoredNegativeOobIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_build_stored_attr.py",
        "apply_negative_oob_index",
        2,
        3,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 2, 6)),
            3,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(5))))));
  }

  @Test
  public void testModelInit()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_model_init.py", "check_positional", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
    test("tf2_test_model_init.py", "check_keyword", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
    test("tf2_test_model_init.py", "check_mixed", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
    test("tf2_test_model_init.py", "check_subclass", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
    test(
        "tf2_test_model_init.py",
        "check_multiple",
        2,
        2,
        Map.of(2, Set.of(TENSOR_1_2_FLOAT32), 3, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Pins the output type of a functional {@code tf.keras.Model} call whose output shape <em>differs
   * from</em> its input shape: a {@code Dense(3)} model maps a {@code (1, 2)} call input to a
   * {@code (1, 3)} output. {@code ModelCall} recovers the model's output generator (the {@code
   * Dense(3)} call, reached via the {@code outputs} construction argument) and reports the
   * transformed {@code (1, 3)} shape — both for positional ({@code Model(in, out)}) and keyword
   * ({@code Model(outputs=...)}) construction. Before wala/ML#537, {@code ModelCall} fell back to
   * the call's input shape when the output generator wasn't reached, which would have reported the
   * unsound {@code (1, 2)} here (input shape, not output). Companion to {@link #testModelInit}
   * (whose {@code Dense(2)}-on-dim-2 models are shape-preserving, so they can't distinguish the two
   * behaviors) and to {@link #testGanTutorialGeneratorLoss} (whose deep convolutional chain leaves
   * the output generator shapeless, exercising the ⊤ path).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelCallOutputShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call_output_shape.py",
        "consume_positional",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_3_FLOAT32)));
    test(
        "tf2_test_model_call_output_shape.py",
        "consume_keyword",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_3_FLOAT32)));
  }

  /**
   * Regression guard for wala/ML#358.
   *
   * <p>Derived from {@link #testModelCall()} (see {@code tf2_test_model_call.py}) by adding a
   * {@code consume(x)} call inside {@code SequentialModel.__call__} immediately after {@code x =
   * self.dense_2(x)}. At that point {@code x} has shape {@code (20, 10)} and dtype {@code float32}:
   * the chain traces {@code (20, 28, 28)} input → {@code Flatten} → {@code (20, 784)} → 100× {@code
   * Dense(64)} → {@code Dropout} → {@code Dense(10)} → {@code (20, 10)}. {@link
   * com.ibm.wala.cast.python.ml.client.DenseCall#getDefaultShapes} recovers the input shape via an
   * SSA-chain fallback when the PTS walk's allocating-node dispatch can't identify the upstream
   * layer call (Flatten, Dropout, or another Dense).
   */
  @Test
  public void testModelCallConsume()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call_consume.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_20_10_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/599">wala/ML#599</a>.
   *
   * <p>Derived from {@link #testModelCall()} (see {@code tf2_test_model_call.py}) by adding a
   * {@code consume(x)} call <em>inside</em> the {@code for layer in self.my_layers} loop,
   * immediately after {@code x = layer(x)}. At that point {@code x} is the loop's {@code Dense(64)}
   * output, shape {@code (20, 64)} and dtype {@code float32}.
   *
   * <p>This pins the loop-iterated layer call's output, which is the gap wala/ML#599 closes:
   * because {@code range(n)} now returns an iterable (non-empty) list, the {@code self.my_layers}
   * comprehension populates the list, the {@code self.my_layers[idx]} subscript read resolves to
   * its {@code Dense(64)} elements, and the loop call's output narrows to {@code (20, 64)} rather
   * than carrying the upstream {@code Flatten} shape {@code (20, 784)} unchanged. {@link
   * com.ibm.wala.cast.python.ml.client.DenseCall} breaks the resulting input-shape self-recursion
   * (the loop's collapsed 1-CFA node feeds its own output back in) via a per-thread cycle guard.
   */
  @Test
  public void testModelCallLoopConsume()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call_loop_consume.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_20_64_FLOAT32)));
  }

  /**
   * {@code replica_fn(input)} body: {@code return input * 2.0}. Both {@code input} (parameter) and
   * the binop result are tensors, so the expected count is 2 (1 param + 1 binop-result SSA value).
   * Prior to wala/ML#395's scalar-literal-broadcast fix, the binop result was under-classified
   * (null shape) and didn't register, producing a count of 1. The updated count reflects the
   * corrected identification.
   */
  @Test
  public void testCallbacks()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_callbacks.py", "replica_fn", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /** See {@link #testCallbacks()} for the count rationale. */
  @Test
  public void testCallbacks2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_callbacks2.py", "replica_fn", 1, 2, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Regression guard for {@code tf.distribute.MirroredStrategy.distribute_datasets_from_function}'s
   * callback registration (wala/ML#113). The fixture registers {@code dataset_fn} only via {@code
   * strategy.distribute_datasets_from_function(dataset_fn)} &mdash; no other call site. The {@code
   * test(...)} helper's "function must exist in call graph" assertion fails pre-fix because {@code
   * dataset_fn} never gets traced. After this PR's `tensorflow.xml` fix (synthetic-method body on
   * {@code tensorflow/distribute/run/distribute_datasets_from_function} that allocates a stub
   * {@code InputContext} and invokes {@code dataset_fn(ctx)}), the callback enters the call graph
   * and the helper finds it. {@code input_context} is non-tensor, hence 0 tensor parameters; the 11
   * tensor variables in the body come from the chained {@code tf.data.Dataset} calls, the {@code
   * shard} call's dataset and the {@code batch} and {@code prefetch} after it among them, since
   * {@code shard} hands on its receiver's element (wala/ML#1214).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testCallbacks3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_callbacks3.py", "dataset_fn", 0, 11, Map.of());
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>: a custom
   * {@code fit} iterates an {@code experimental_distribute_dataset}-wrapped {@code tf.data} dataset
   * and threads the yielded {@code (inputs, targets)} tuple into {@code train_step}. The strategy's
   * {@code experimental_distribute_dataset} is a pass-through of its dataset argument, so the
   * distributed dataset stays a recognized tensor iterable and {@code train_step}'s {@code inputs}
   * and {@code targets} parameters type to {@code (2,)} float32 rather than being dropped (which
   * cascaded to every downstream consumer).
   */
  @Test
  public void testDistributeFitTupleParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_distribute_fit_tuple_param.py",
        "Model.train_step",
        2,
        3,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2)), 4, Set.of(TensorType.of(FLOAT_32, 2))));
  }

  /**
   * The gpt-2 {@code fit}-side shape for wala/ML#618, end to end: a mapped dataset passed in a list
   * ({@code fit([ds, ds])}), list-unpacked, iterated with {@code enumerate} and nested unpacking,
   * then forwarded through an indirected callback into {@code get_loss}. {@code real} (the second
   * mapped tuple component) types to {@code (4,)} int64, exercising wala/ML#648 (dataset through a
   * list) together with wala/ML#506 (the {@code map} tuple element). The full vendored subject
   * ({@link #testGpt2GetLossVendored()}) additionally chains {@code padded_batch}/{@code repeat}/
   * {@code prefetch} behind an {@code input_fn} return, which still loses the transformation chain.
   */
  @Test
  public void testFitLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_fit_loop.py", "consume", 1, 1, Map.of(2, Set.of(TensorType.of(INT_64, 4))));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>: {@code
   * strategy.run(fn, (a, b))} forwards both elements of the positional {@code args} tuple into the
   * two-parameter callback {@code step_fn(inp, tar)}, not just the first. Both {@code
   * consume_inp}'s and {@code consume_tar}'s parameters type to {@code (2,)} int32; previously the
   * {@code tensorflow/distribute/run/run} model forwarded only {@code args[0]}, so {@code tar} (and
   * {@code consume_tar}'s parameter) stayed untyped.
   */
  @Test
  public void testStrategyRunTwoArgsInp()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_strategy_run_two_args.py",
        "consume_inp",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /**
   * Companion to {@link #testStrategyRunTwoArgsInp()} pinning the <em>second</em> forwarded
   * element: {@code consume_tar}'s parameter types to {@code (2,)} int32, confirming {@code
   * strategy.run} forwards {@code args[1]}. See <a
   * href="https://github.com/wala/ML/issues/618">wala/ML#618</a>.
   */
  @Test
  public void testStrategyRunTwoArgsTar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_strategy_run_two_args.py",
        "consume_tar",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2))));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>: a tensor
   * passed to a Keras {@code call} method types its parameter. {@code BiLSTM.call}'s {@code inputs}
   * receives a token-id tensor (which then feeds an {@code Embedding}), so it types to {@code (1,
   * 3)} int32 rather than being missed.
   */
  @Test
  public void testKerasCallEmbeddingParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_keras_call_embedding_param.py",
        "BiLSTM.call",
        1,
        2,
        Map.of(3, Set.of(TensorType.of(INT_32, 1, 3))));
  }

  /**
   * {@code run_optimization(x, y)} receives batched CIFAR-10 data (not MNIST despite the file's
   * docstring). At runtime {@code x} has shape {@code (4096, 32, 32, 3)} dtype {@code float32} and
   * {@code y} has shape {@code (4096,)} dtype {@code uint8} (verified by Python assert statements
   * in {@code multigpu_training.py}).
   *
   * <p>Master's types for values 2 and 3 are {@code MNIST_INPUT} &mdash; the MNIST shape {@code (n,
   * 28, 28)} &mdash; which is <em>confidently wrong</em> for CIFAR-10 data (wala/ML#393: {@code
   * keras.datasets.X.load_data()} is seeded uniformly as MNIST-shaped regardless of which dataset
   * module {@code X} is). Branch now hardcodes {@code tf.keras.datasets.cifar10.load_data()} as an
   * intrinsic (paralleling the MNIST modeling), so value 2 correctly reports {@code (4096, 32, 32,
   * 3) float32}. Value 3 (labels) now correctly reports {@code (4096,) uint8} after wala/ML#410
   * landed the top-level {@code np.reshape(x, shape)} modeling: {@code y_train =
   * np.reshape(y_train, (-1))} at line 66 of the source is the function form of reshape (as opposed
   * to the method form {@code x.reshape(...)} which was already handled by {@link NdarrayReshape}).
   * The fix added a {@code numpy/reshape} class to {@code numpy.xml} paired with an {@link
   * NpReshape} generator that reuses {@link Reshape}'s {@code -1}-inference logic and also accepts
   * a bare integer as the shape argument (the parenthesised {@code (-1)} parses as {@code -1}, not
   * a 1-tuple).
   *
   * <p>Expected tensor variable count: 5. The historical trajectory is: pre-wala/ML#451 the count
   * was 5 because of a spurious classification at {@code vn=44} ({@code gpu_batch_size =
   * int(batch_size / num_gpus)} at line 222) where {@code batch_size / num_gpus} is a binop on
   * Python ints, dispatched to {@link ElementWiseOperation} and typed {@code [] of int32} via
   * {@link TensorGenerator#getDTypesOfValue}'s Integer-constant → INT32 path. wala/ML#451's binop
   * operand-tensor gate rejected that classification, dropping the count to the master baseline of
   * 4. wala/ML#430's {@code Gradient} generator then added one fresh tensor per {@code
   * tape.gradient(...)} call (one such call here), bringing the count back to 5 — but now backed by
   * the legitimate registration of the gradient result rather than the spurious binop pickup. See
   * also wala/ML#361 (MNIST modeling) and wala/ML#393 (CIFAR-10 modeling, closed by the commit that
   * landed this test's partial pass).
   */
  @Test
  public void testMultiGPUTraining()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "multigpu_training.py",
        "run_optimization",
        2,
        5,
        Map.of(2, Set.of(TENSOR_4096_32_32_3_FLOAT32), 3, Set.of(TENSOR_4096_UINT8)));
  }

  /**
   * Companion to {@link #testMultiGPUTraining()} on the {@code average_gradients} function in the
   * same fixture. Exercises tensor classification through a per-tower gradient-averaging loop: for
   * each gradient {@code g} in the input tower-gradient list, the body computes {@code
   * tf.expand_dims(g, 0)}, collects the results into a list, and reduces them with {@code
   * tf.concat(axis=0, values=grads)}. Verifies the analyzer detects the 3 internal tensor variables
   * this loop produces: {@code tf.expand_dims(g, 0)}'s dedicated {@code <new>} allocation, the
   * post-allocation receiver, and {@code tf.concat(...)} flowing through <a
   * href="https://github.com/wala/ML/issues/196">wala/ML#196</a>'s {@link
   * com.ibm.wala.cast.python.ml.client.ReadDataFallback}.
   *
   * <p>With `list.append` modeled (<a
   * href="https://github.com/wala/ML/issues/136">wala/ML#136</a>), the loop's element values reach
   * classification and the local-tensor count is 5 (the loop variable {@code g}, the per-iteration
   * {@code expand_dims} results, and the {@code concat} chain). The parameter count stays 0: {@code
   * tower_grads} is the list <em>container</em>, which is not itself a tensor; its elements are
   * classified where they are read. Neither is the outer loop's element {@code tgrads}, a tuple of
   * tensors: it and the outer loop's iterable were 3 more values of the count while the inner
   * loop's temporaries shared the outer loop's names (wala/ML#1106).
   *
   * <p>The count is now 3, the {@code expand_dims}, {@code concat} and {@code reduce_mean} results.
   * {@code zip(*tower_grads)} used to bind {@code tower_grads} whole to {@code zip}'s first
   * argument, so {@code g} was a tower's whole gradient value rather than one of its gradients. The
   * starred argument is now unpacked, so {@code g} points to the gradient tensor a tower's gradient
   * list holds. But a gradient read out of that list through another container carries no type, as
   * in {@code for g, v in zip(grads, variables)}, so {@code g} and its loop phi are no longer
   * counted.
   */
  @Test
  public void testMultiGPUTraining2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("multigpu_training.py", "average_gradients", 0, 3);
  }

  /**
   * Companion to {@link #testMultiGPUTraining()} on {@code cross_entropy_loss}, which two callers
   * reach: the display step, on the whole batch's logits ({@code (4096, 10)}), and {@code
   * backprop}, on the logits of one GPU's share, {@code x[i * gpu_batch_size : (i + 1) *
   * gpu_batch_size]} in {@code run_optimization} ({@code (1024, 10)} at runtime, a size the
   * analysis does not fold, so {@code Unresolved}). The labels arrive the same two ways.
   *
   * <p>The batch is a component of the element the dataset iterator allocates, whose class records
   * its index rather than its kind, so a slice of it aliased the whole batch: the model call on one
   * GPU's share read the full extent, and the share's logits lost their own member (wala/ML#1010).
   */
  @Test
  public void testMultiGPUTraining3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "multigpu_training.py",
        "cross_entropy_loss",
        2,
        5,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 4096, 10),
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(10)))),
            3,
            Set.of(TENSOR_4096_UINT8, new TensorType(UINT_8, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * Verifies that {@code tf.estimator.EstimatorSpec(...)} produces a fresh allocation with each
   * named parameter stored as a field on the result. The test reads {@code spec.loss} and asserts
   * that it round-trips back to the original {@code loss_tensor} (a scalar float32). If
   * EstimatorSpec is mis-modeled as "return one of the inputs" instead of "fresh allocation with
   * field sets," the read would either return the wrong dtype or fail to resolve. Exercises the
   * binding + body fix from wala/ML#429.
   */
  @Test
  public void testEstimatorSpec()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_estimator_spec.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  /**
   * Regression test for <a href="https://github.com/wala/ML/issues/523">wala/ML#523</a>: the {@code
   * EstimatorSpec.do()} constructor's fresh allocation must be a {@code
   * Ltensorflow/estimator/EstimatorSpec} (a namedtuple-like spec object) rather than a {@code
   * Ltensorflow/python/framework/ops/Tensor}. The fixture passes the {@code spec} directly to
   * {@code f}; if {@code spec} is misclassified as a tensor allocation, {@code f}'s parameter would
   * be a tensor (and the expected count would be 1 / 1). With the correct non-tensor class, {@code
   * f} has 0 tensor parameters and 0 tensor variables.
   */
  @Test
  public void testEstimatorSpecNotTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_estimator_spec_not_tensor.py", "f", 0, 0, Map.of());
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/683">wala/ML#683</a>: {@code
   * self._distribution_strategy} is Keras-internal state assigned by {@code Model.__init__}, never
   * in user code. With the shell {@code Model.__init__} modeling the attribute, the receiver of
   * {@code self._distribution_strategy.run(self.__train_step, args=(x, y))} resolves to the
   * strategy instance and the {@code run} summary materializes the invoke edge, typing both
   * callback parameters through the args-tuple forwarding (wala/ML#618).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDistTrainStep()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dist_train_step.py",
        "MyModel.__train_step",
        2,
        3,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3)), 4, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/683">wala/ML#683</a> at subject shape
   * (MusicTransformer-tensorflow2.0): the model base is {@code keras.Model} bound by {@code from
   * tensorflow.python import keras}, so the summary {@code Model} must be reachable through the
   * {@code tensorflow.python} module object for the class shell to carry {@code Model.__init__}'s
   * {@code _distribution_strategy} assignment; and the callback args tuple has four elements, so
   * the strategy {@code run} summary must forward past the first two.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDistTrainStep2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dist_train_step2.py",
        "MyModel.__train_step",
        3,
        4,
        Map.of(
            3,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            4,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            5,
            Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/683">wala/ML#683</a> at the
   * MusicTransformer-tensorflow2.0 encoder-decoder shape: the callback args tuple has seven
   * elements, the widest the subject passes to the strategy, so the {@code run} summary's tuple
   * forwarding must reach fields 2 through 6. The fixture's callback computes from the tuple's
   * fifth and sixth elements specifically, so the pinned result only types if the later fields
   * flow.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDistTrainStep3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dist_train_step3.py",
        "MyModel.__train_step",
        6,
        7,
        Map.of(
            3,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            4,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            5,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            6,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            7,
            Set.of(TensorType.of(FLOAT_32, 2, 3)),
            8,
            Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * Pins the forward result of a nested layer call ({@code self.inner(...)} inside another layer's
   * {@code call}): the inner layer's return is tensor-typed at the nested call site and flows into
   * a sink (<a href="https://github.com/wala/ML/issues/570">wala/ML#570</a>; enabled by the
   * wala/ML#595 forward-result machinery).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNestedLayerCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nested_layer_call.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Pins the forward result of a nested layer call whose argument is a {@code NamedTuple} and whose
   * inner {@code call} computes through a field read, a matmul, and an {@code unsorted_segment_sum}
   * (<a href="https://github.com/wala/ML/issues/570">wala/ML#570</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNestedLayerCallNamedTuple()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nested_layer_call2.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Pins the forward result of a nested layer call whose inner {@code call} returns through a
   * second method hop ({@code self.propagate(...)} on the same class), the single-class form of
   * {@code gcn_proj}'s return chain (<a href="https://github.com/wala/ML/issues/570">
   * wala/ML#570</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNestedLayerCallPropagate()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nested_layer_call3.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Pins the forward result of a nested layer call whose inner {@code call} returns through an
   * <em>inherited</em> method ({@code self.propagate(...)} defined on a same-module base class),
   * mirroring {@code gcn_proj}'s {@code GraphConvolution(MessagePassing)} shape (<a
   * href="https://github.com/wala/ML/issues/570">wala/ML#570</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNestedLayerCallInheritedPropagate()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_nested_layer_call4.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Pins the forward result of a nested layer call whose inner {@code call} returns through a
   * method inherited from a <em>cross-module</em> base ({@code Inner(MessagePassing)} with {@code
   * MessagePassing} in another file), the deepest structural form of the {@code gcn_proj} chain (<a
   * href="https://github.com/wala/ML/issues/570">wala/ML#570</a>). {@code consume(x)} inside {@code
   * Outer.call} recovers the concrete {@code (4, 8) float32}, so the frame/inheritance mechanism is
   * not the {@code gcn_proj} residual; the remaining gap is the list-mediated aggregation inside
   * the vendored {@code propagate} (gathers/slices/appends over the adjacency-list collection).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNestedLayerCallCrossModule()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {
          "nested_proj/messagepassing.py",
          "nested_proj/inner.py",
          "nested_proj/tf2_test_nested_cross_module.py"
        },
        "tf2_test_nested_cross_module.py",
        "consume",
        "nested_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Pins the {@code add_weight} result itself (wala/ML#667): the weight's shape comes from the
   * {@code shape} list argument and its dtype from a {@code tf.float32} module-constant argument
   * (the string form is covered by {@link #testCollectionProbeAddWeight()}).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightArguments()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_add_weight2.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/672">wala/ML#672</a>: {@code add_weight}
   * without a {@code dtype} argument follows Keras's documented default and types float32 (the
   * layer variable dtype under the default global policy), via the allocator's float32 default.
   * Completes the dtype-form trio with {@link #testCollectionProbeAddWeight()} (string) and {@link
   * #testAddWeightArguments()} (module constant).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightDefaultDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight3.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4))));
  }

  /**
   * A {@code tf.keras.Model} subclass's {@code build} creates the weight from the input's last axis
   * with no {@code dtype}: the weight read in {@code call} is {@code (4, 2)} float32, the Keras
   * default. See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelBuild()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_build",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelBuild()} as {@code tf.matmul}'s second operand:
   * the product of the {@code (5, 4)} float32 input is {@code (5, 2)} float32. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelBuildMatmul()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "matmul_build",
        1,
        1,
        Map.of(2, Set.of(TENSOR_5_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelBuild()} as {@code @}'s right operand: the
   * product is float32. The shape is unknown because the front end translates {@code @} as an
   * elementwise multiply, whose broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape;
   * the dtype is the subject here. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelBuildAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_build",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model creates the weight in {@code __init__} instead of {@code build}. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelInit()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_init",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelInit()} as {@code @}'s right operand. The shape
   * is unknown because the front end translates {@code @} as an elementwise multiply, whose
   * broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject here.
   * See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelInitAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_init",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model passes an explicit {@code dtype=tf.float64}: the weight takes the argument's dtype,
   * not the default. See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelFloat64()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_float64",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 4, 2))));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelFloat64()} as {@code tf.matmul}'s second operand,
   * against a float64 first operand. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelFloat64Matmul()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "matmul_float64",
        1,
        1,
        Map.of(2, Set.of(TENSOR_5_2_FLOAT64)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelFloat64()} as {@code @}'s right operand, against
   * a float64 left operand. The shape is unknown because the front end translates {@code @} as an
   * elementwise multiply, whose broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape;
   * the dtype is the subject here. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelFloat64At()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_float64",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, null))));
  }

  /**
   * The model passes an initializer that a call returns ({@code
   * tf.random_normal_initializer(stddev=...)}). See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelInitializerCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_initializer_call",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelInitializerCall()} as {@code @}'s right operand.
   * The shape is unknown because the front end translates {@code @} as an elementwise multiply,
   * whose broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject
   * here. See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelInitializerCallAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_initializer_call",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model passes no initializer. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelNoInitializer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_no_initializer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelNoInitializer()} as {@code @}'s right operand.
   * The shape is unknown because the front end translates {@code @} as an elementwise multiply,
   * whose broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject
   * here. See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelNoInitializerAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_no_initializer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model passes the weight's name by keyword rather than by position. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelKeywordName()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_keyword_name",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelKeywordName()} as {@code @}'s right operand. The
   * shape is unknown because the front end translates {@code @} as an elementwise multiply, whose
   * broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject here.
   * See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelKeywordNameAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_keyword_name",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model passes a {@code regularizer}. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelRegularizer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_regularizer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelRegularizer()} as {@code @}'s right operand. The
   * shape is unknown because the front end translates {@code @} as an elementwise multiply, whose
   * broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject here.
   * See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelRegularizerAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_regularizer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The model is constructed inside another layer's {@code __init__} and called from that layer's
   * {@code call}. See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelNested()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_nested",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The weight of {@link #testAddWeightKernelModelNested()} as {@code @}'s right operand. The shape
   * is unknown because the front end translates {@code @} as an elementwise multiply, whose
   * broadcast of {@code (5, 4)} against {@code (4, 2)} has no shape; the dtype is the subject here.
   * See <a href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelModelNestedAt()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "at_nested",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The control: a {@code tf.keras.layers.Layer} subclass creating its weight the same way, which
   * resolved before the model's {@code add_weight} was modeled. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "kernel_layer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_2_FLOAT32)));
  }

  /**
   * The control's weight as {@code tf.matmul}'s second operand. See <a
   * href="https://github.com/wala/ML/issues/938">wala/ML#938</a>.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAddWeightKernelLayerMatmul()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_add_weight_kernel.py",
        "matmul_layer",
        1,
        1,
        Map.of(2, Set.of(TENSOR_5_2_FLOAT32)));
  }

  /**
   * Pins wala/ML#670's fixes directly: {@code GlobalAveragePooling1D} is modeled (rank-3 input,
   * temporal axis dropped), so the functional model's weight walk resolves the downstream {@code
   * Dense} kernel {@code (8, 5)} and bias {@code (5,)} concretely.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGap1dWeights()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gap1d_weights.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 5), TENSOR_5_FLOAT32)));
  }

  /**
   * Probes wala/ML#666's dotted-alias case ({@code import tensorflow.keras.backend as K} read
   * inside a method).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBackendAliasCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_backend_alias.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Test two call sites of the same method with equal total arity but different positional/keyword
   * splits. The trampoline cache must not collide them; see <a
   * href="https://github.com/wala/ML/issues/740">wala/ML#740</a>. The parameter {@code x} receives
   * a tensor positionally at one call site and by keyword at the other, so its type must be the
   * union of both.
   */
  @Test
  public void testTrampolineSplit() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_trampoline_split.py",
        "C.f",
        1,
        1,
        Map.of(3, Set.of(TENSOR_1_2_FLOAT32, TENSOR_1_3_FLOAT32)));
  }

  /**
   * Regression guard for the "layer-output flows into script-level consumer" pattern: a downstream
   * function whose tensor parameter comes from a layer call's output. Companion to {@link
   * #testModelCallConsume()}, which calls {@code consume(x)} <em>inside</em> {@code
   * SequentialModel.__call__}; this fixture calls {@code consume(pred)} at script-level after the
   * layer call — the same surface shape, but a different caller. The existing {@code
   * DenseCall.getDefaultShapes} SSA-chain fallback recovers the result type when the direct PTS
   * walk doesn't carry the synthetic {@code <new>} alloc through.
   */
  @Test
  public void testLayerOutputParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_layer_output_param.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_1_10_FLOAT32)));
  }

  /**
   * Variant of {@link #testLayerOutputParam()} that interposes a user-defined {@code
   * tf.keras.Model} subclass between the {@code Dense} layers and the script-level consumer —
   * exercises the same fallback through one extra level of call indirection.
   */
  @Test
  public void testLayerOutputParamViaModel()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_output_param_via_model.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_10_FLOAT32)));
  }

  /**
   * Control for {@link #testModelCallResultConsumerConv()}: a model whose {@code call} chains only
   * {@code Flatten} and {@code Dense} keeps its output shape all the way to a sibling function that
   * consumes the call result.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelCallResultConsumer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call_result_consumer.py",
        "consume_plain",
        1,
        1,
        Map.of(2, Set.of(TENSOR_128_10_FLOAT32)));
  }

  /**
   * The same chain with a {@code Conv2D} layer call in front loses the output shape entirely, so
   * the consumer of the model call's result gets no rank. Minimal form of what {@code
   * aymericdamien/TensorFlow-Examples}'s {@code ConvNet} does before handing {@code pred} to {@code
   * accuracy} and {@code cross_entropy_loss}, which is the dominant shape behind the unknown-rank
   * parameters observed on real subjects.
   *
   * <p>Before wala/ML#820, the dtype survived and the shape was lost entirely, because the model
   * file described {@code conv2d}, the function, and nothing described {@code Conv2D}, the layer.
   * The convolution's spatial extents remain unresolved, which does not matter here: {@code Dense}
   * rewrites only the last axis, so the final shape is reached from a rank-4 input regardless.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModelCallResultConsumerConv()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_model_call_result_consumer.py",
        "consume_conv",
        1,
        1,
        Map.of(2, Set.of(TENSOR_128_10_FLOAT32)));
  }

  /**
   * A Keras layer casts its first floating-point argument to the layer's compute dtype before the
   * body runs, so {@code call}'s parameter is {@code float32} where the caller holds {@code
   * float64}. The caller's dtype used to flow through unchanged, which named a dtype no call ever
   * passes (<a href="https://github.com/wala/ML/issues/821">wala/ML#821</a>).
   *
   * <p>The cast is the one Keras performs in {@code Layer.__call__}, so it applies to {@code call}
   * and not to a user-written {@code __call__}, which replaces that entry rather than passing
   * through it. {@link #testModelCall()} pins the untouched case.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKerasAutocast()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_keras_autocast.py",
        "MyModel.call",
        1,
        2,
        Map.of(3, Set.of(TENSOR_20_28_FLOAT32)));
  }

  /**
   * The caller's side of {@link #testKerasAutocast()}: the value handed to the model really is
   * {@code float64}, so the cast is the parameter's own semantics rather than a repair of a
   * mis-typed argument. Without this the test above would still pass if the caller stopped
   * resolving.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKerasAutocastCaller()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_keras_autocast.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_20_28_FLOAT64)));
  }

  /**
   * A {@code BatchNormalization} layer call carries its input's shape and dtype through
   * (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapePreservingBatchNorm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_preserving_layers.py",
        "consume_batchnorm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * An activation applied as a layer likewise preserves the type (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapePreservingRelu()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_preserving_layers.py",
        "consume_relu",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * The case the issue is actually about: a shape-preserving layer sitting between a {@code Dense}
   * and its consumer. The declared width must survive the layers in between rather than the chain
   * degrading to an unknown rank at the first unmodeled class (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapePreservingChain()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_preserving_layers.py",
        "consume_chain",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * A model-call result consumed in a single calling context carries its shape (wala/ML#840). This
   * is a control: it rules out the model-call result itself being the thing that loses the shape,
   * which is what an unmodeled layer in the chain does instead.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLayerCallResultDirect()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_call_result_rank.py",
        "consume_direct",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * Two calling contexts differing in batch size resolve to the UNION rather than collapsing to one
   * (wala/ML#840). A second control, ruling out the per-context allocation collapse that
   * wala/ML#530 describes: that path works, so it is not what erases the shape here.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLayerCallResultTwoContext()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_call_result_rank.py",
        "consume_two_context",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10), TensorType.of(FLOAT_32, 10000, 10))));
  }

  /**
   * A {@code MaxPool2D} between a convolution and its flatten carries the shape through to the rest
   * of the chain (wala/ML#840). {@link #testLayerCallResultConvNoPool()} is the control that
   * isolated the pooling layer as what used to lose it.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLayerCallResultConv()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_call_result_rank.py",
        "consume_conv",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * A recurrent layer carries its declared width through to the rest of its chain (wala/ML#840).
   * Its presence here is what made this a layer-class family rather than a convolution-specific
   * defect: the same mechanism that lost the shape at the pooling layer lost it here.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLayerCallResultLstm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_call_result_rank.py",
        "consume_lstm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * A convolutional chain with NO pooling layer resolves (wala/ML#840). The third control, and the
   * one that corrected the diagnosis: the convolution is modeled and works, so a chain that loses
   * its shape loses it at the pooling layer beside the convolution rather than at the convolution.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testLayerCallResultConvNoPool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_call_result_rank.py",
        "consume_conv_nopool",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 10))));
  }

  /**
   * A {@code MaxPool2D} applied directly folds its spatial extents from the pool size and strides
   * stored on the layer (wala/ML#840): a pool of 2 at stride 2 over 28 gives 14 under the default
   * {@code valid} padding.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPooling2DMaxPool()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_maxpool",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 14, 14, 1))));
  }

  /**
   * Unsupplied strides follow the pool size, Keras's default (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPooling2DDefaultStrides()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_maxpool_defaults",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 14, 14, 1))));
  }

  /**
   * The {@code MaxPooling2D} alias spelling resolves to the same class and the same generator
   * (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPooling2DAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_maxpool_alias",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 14, 14, 1))));
  }

  /**
   * The {@code Convolution1D} alias spelling resolves to {@code Conv1D}'s class, so its call reads
   * as {@code Conv1D}'s does (wala/ML#1236).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConvolution1DAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_convolution1d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 4))));
  }

  /**
   * The {@code Conv1D} spelling the {@code Convolution1D} alias stands for, as a control for {@link
   * #testConvolution1DAlias()}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv1DBesideAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_conv1d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 4))));
  }

  /**
   * The {@code Convolution2D} alias spelling resolves to {@code Conv2D}'s class, so its call reads
   * as {@code Conv2D}'s does (wala/ML#1236).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConvolution2DAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_convolution2d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 8, 4))));
  }

  /**
   * The {@code Conv2D} spelling the {@code Convolution2D} alias stands for, as a control for {@link
   * #testConvolution2DAlias()}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DBesideAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_conv2d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 8, 4))));
  }

  /**
   * The {@code Convolution2DTranspose} alias spelling resolves to {@code Conv2DTranspose}'s class,
   * so its call reads as {@code Conv2DTranspose}'s does (wala/ML#1236).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConvolution2DTransposeAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_convolution2d_transpose",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 8, 4))));
  }

  /**
   * The {@code Conv2DTranspose} spelling the {@code Convolution2DTranspose} alias stands for, as a
   * control for {@link #testConvolution2DTransposeAlias()}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTransposeBesideAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_conv2d_transpose",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 8, 4))));
  }

  /**
   * A {@code Convolution2D} layer a custom layer's constructor stores in a field and its {@code
   * call} applies reads as a {@code Conv2D} would (wala/ML#1236).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConvolution2DAliasField()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_aliases.py",
        "consume_convolution2d_field",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 8, 8, 4))));
  }

  /**
   * Average pooling under {@code same} padding: the spatial extent is ⌈size / stride⌉, where {@code
   * valid} would give 13 for a pool of 3 over 28 at stride 2 — so this pins the padding mode
   * actually being read (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPooling2DAverageSamePadding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_avgpool",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 14, 14, 1))));
  }

  /**
   * {@code GlobalMaxPooling1D} drops the temporal axis, keeping batch and features (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGlobalMaxPooling1D()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_globalmax1d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 64))));
  }

  /**
   * The {@code GlobalAvgPool1D} alias spelling resolves to the modeled {@code
   * GlobalAveragePooling1D} class (wala/ML#840): an unwired alias has the same symptom as a missing
   * generator, a chain that stays at the top shape.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGlobalAvgPool1DAlias()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_globalavg1d_alias",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 64))));
  }

  /**
   * {@code GlobalMaxPooling2D} drops both spatial axes, keeping batch and channels (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testGlobalMaxPooling2D()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pooling_layers.py",
        "consume_globalmax2d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 3))));
  }

  /**
   * An {@code LSTM} without {@code return_sequences} keeps the batch axis and replaces the rest
   * with its declared width (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRecurrentLstm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recurrent_layers.py",
        "consume_lstm_last",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 32))));
  }

  /**
   * {@code return_sequences=True} keeps the temporal axis (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRecurrentLstmSequences()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recurrent_layers.py",
        "consume_lstm_seq",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 32))));
  }

  /**
   * {@code GRU} transforms the type exactly as {@code LSTM} does (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRecurrentGru()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recurrent_layers.py",
        "consume_gru",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 16))));
  }

  /**
   * {@code SimpleRNN} transforms the type exactly as {@code LSTM} does (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRecurrentSimpleRnn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recurrent_layers.py",
        "consume_rnn",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 8))));
  }

  /**
   * {@code Bidirectional} under the default {@code concat} merge mode doubles the wrapped layer's
   * width, read through the wrapper's {@code layer} field (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testRecurrentBidirectional()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recurrent_layers.py",
        "consume_bidi",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 64))));
  }

  /**
   * A {@code Concatenate} layer under its default axis of -1 sums the widths and keeps the batch
   * axis (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConcatenateLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concatenate_layer.py",
        "consume_layer",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 16))));
  }

  /**
   * An explicit axis stored at construction is read back at the call: axis 0 sums the batch extents
   * and keeps the width (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConcatenateLayerAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concatenate_layer.py",
        "consume_layer_axis",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 40, 10))));
  }

  /**
   * The functional {@code layers.concatenate} spelling shares the computation but not the default:
   * its unsupplied axis is -1 where {@code tf.concat}'s is 0, and this pins the -1 actually being
   * used (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConcatenateFunctional()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concatenate_layer.py",
        "consume_functional",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 32, 16))));
  }

  /**
   * More than two inputs sum every entry's axis extent (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConcatenateThreeInputs()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concatenate_layer.py",
        "consume_three",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 10))));
  }

  /**
   * A {@code Conv2DTranspose} under {@code same} padding scales each spatial extent by the stride
   * and takes its channel axis from the declared filter count (wala/ML#840): 7 at stride 2 gives
   * 14, and 256 channels become the declared 128.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTransposeSamePadding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_layers.py",
        "consume_upsampled",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 14, 14, 128))));
  }

  /**
   * An unsupplied {@code padding} takes Keras's default of one, growing each spatial extent by two
   * (wala/ML#840). The channel axis is untouched, which is what separates this layer from the
   * transposed convolution above.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testZeroPadding2DDefaultPadding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_layers.py",
        "consume_padded",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 9, 9, 256))));
  }

  /**
   * The two layers chained (wala/ML#840). This is the witness that matters: before this modeling
   * the first unmodeled layer dropped the shape for everything downstream of it, so a chain is what
   * a per-layer test cannot show.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTransposeConvChain()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_layers.py",
        "consume_chained",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 32, 32, 64))));
  }

  /**
   * A tuple {@code kernel_size} and {@code strides} name the two spatial axes separately and are
   * not proven single-valued, so those extents degrade while the channel axis still resolves from
   * {@code filters} (wala/ML#840). This is the spelling ordinary generator code uses, so it is the
   * common case rather than an edge one, and it is why the two axes are resolved independently.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTransposeTupleWindowDegrades()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_degrade.py",
        "consume_tuple_window",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(128))))));
  }

  /**
   * A tuple {@code padding} names the two axes separately and does not resolve, so the spatial
   * extents degrade while the batch and channel axes pass through untouched (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testZeroPadding2DTuplePaddingDegrades()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_degrade.py",
        "consume_tuple_padding",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(256))))));
  }

  /**
   * A supplied {@code output_padding} shifts the spatial extents by an amount the generator does
   * not read, so they degrade rather than being reported from arithmetic that no longer describes
   * them (wala/ML#840). Ignoring the argument would produce a confident wrong extent, which is
   * worse than an unresolved one.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTransposeOutputPaddingDegrades()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_degrade.py",
        "consume_output_padding",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(2),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(64))))));
  }

  /**
   * A feed-dependent spatial extent stays feed-dependent through the transposed convolution
   * (wala/ML#840). It must not degrade to {@link UnresolvedDim}: the runtime shape still reports
   * {@code None} there, and the two carry different evidence. This is the input shape ordinary
   * generator and discriminator code declares.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTransposeKeepsDynamicExtents()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_degrade.py",
        "consume_dynamic_upsample",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        DynamicDim.INSTANCE,
                        DynamicDim.INSTANCE,
                        new NumericDim(32))))));
  }

  /**
   * The same for the padding layer: padding a feed-dependent axis yields a feed-dependent axis
   * (wala/ML#840).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testZeroPadding2DKeepsDynamicExtents()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_conv_degrade.py",
        "consume_dynamic_pad",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        DynamicDim.INSTANCE,
                        DynamicDim.INSTANCE,
                        DynamicDim.INSTANCE,
                        new NumericDim(3))))));
  }

  /**
   * A {@code Conv1D} rewrites its temporal axis through the convolution window and takes its
   * channel axis from the filter count (wala/ML#840): a kernel of 5 under the default {@code valid}
   * padding takes 20 steps to 16.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv1DValidPadding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_conv1d",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 16, 16))));
  }

  /**
   * A {@code Conv2D} folds its spatial extents rather than reporting them unresolved (wala/ML#840):
   * a kernel of 4 at stride 2 under {@code valid} padding takes 32 to 15.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DFoldsValidExtents()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_conv2d_valid",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 15, 15, 64))));
  }

  /**
   * The {@code same} padding mode scales the extent by the stride instead of shrinking it by the
   * kernel (wala/ML#840), which is the arm that distinguishes this arithmetic from pooling's.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DFoldsSameExtents()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_conv2d_same",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 16, 16, 32))));
  }

  /**
   * A padding layer's resolved extent survives the convolution that follows it (wala/ML#840). This
   * is the witness that motivated folding the arithmetic: an unfolded convolution reported both
   * spatial axes unresolved whatever it was given, so it discarded whatever the layer above it had
   * recovered.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testPaddingExtentSurvivesConvolution()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_padded_then_conv",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 31, 31, 8))));
  }

  /**
   * A tuple {@code kernel_size} names each spatial axis separately and is not proven single-valued,
   * so the spatial extents degrade while the channel axis still resolves from {@code filters}
   * (wala/ML#840). This is the spelling most generator code writes, so it is the common case.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv2DTupleKernelDegrades()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_tuple_kernel",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        new NumericDim(4),
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        new NumericDim(16))))));
  }

  /**
   * Dilation widens the kernel's span, so it is read rather than assumed (wala/ML#840): a kernel of
   * 3 dilated by 2 spans 5, and {@code valid} padding loses that span rather than the kernel size.
   * Assuming the undilated size would report 18 steps where the runtime gives 16.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testConv1DDilationWidensTheSpan()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_convolution_extents.py",
        "consume_dilated",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 16, 12))));
  }

  /**
   * The head of the chained user-layer idiom: integer token IDs through an {@code Embedding},
   * inside the producing layer's own body. Pins the first hop of the sequence the two guards below
   * continue.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testEmbeddingOutputInProducingLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_embedding_forward.py",
        "consume_embed",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5, 6))));
  }

  /**
   * The recurrent hop, still inside the producing layer: the {@code Embedding} output through a
   * {@code Bidirectional} wrapper, which doubles the feature axis and keeps the temporal one.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testRecurrentOutputInProducingLayer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_embedding_forward.py",
        "consume_rnn",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5, 8))));
  }

  /**
   * The hop this sequence exists for: the producing layer's result arriving at a DOWNSTREAM
   * user-defined layer's {@code call} parameter, having crossed a layer-call boundary, a {@code
   * Model} hop, a second positional argument, and a destructured tuple return.
   *
   * <p>A value produced by a user layer call is unseeded by design, so its type has to arrive over
   * the analysis's own edges from the callee's return rather than from any generator. That
   * machinery had no guard on this chain, and a subject exhibiting an absent shape at exactly this
   * position (<a href="https://github.com/wala/ML/issues/845">wala/ML#845</a>) made it worth
   * establishing whether the chain works at all. It does, on every hop, which is what rules the
   * mechanism out as that subject's cause and is the reason these are guards rather than suppressed
   * failures.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testChainedUserLayerParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_embedding_forward.py",
        "consume_downstream",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5, 8))));
  }

  /**
   * The return side of the same chain: the destructured tuple's first element travelling back out
   * through the model's own call to a script-level consumer. The three guards above pin the value
   * on its way IN; without this one that half is pinned only by the fixture's runtime assertion,
   * which the analysis never reads.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testChainedUserLayerReturn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_embedding_forward.py",
        "consume_returned",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 5, 8))));
  }

  /**
   * A layer called in a loop over a list of layers receives its own output: the loop variable
   * points to every layer at once, so the carried value takes each call's result and passes it to
   * the next iteration's call, which may dispatch to the same layer. At run time {@code Pad.call}
   * receives only the activation's {@code (2, 5, 4) float32}; the analysis adds the pad's own
   * output, whose middle size grows by two with each pass the feedback allows, so past the member
   * cap it keeps its rank with an unresolved middle size (wala/ML#1522).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1073; expect {@code (2, 5, 4) float32} alone once it
   * is fixed.
   */
  @Test
  public void testLayerLoopFeedsLayerItsOwnOutput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_loop_feedback.py",
        "Pad.call",
        1,
        2,
        Map.of(
            3,
            Set.of(
                TensorType.of(FLOAT_32, 2, 5, 4),
                new TensorType(
                    FLOAT_32,
                    asList(new NumericDim(2), UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * The control for {@link #testLayerLoopFeedsLayerItsOwnOutput()}: the same two layers called in
   * sequence give the pad only the activation's output.
   */
  @Test
  public void testUnrolledLayersFeedPadOnlyTheActivation()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_loop_feedback.py",
        "UnrolledPad.call",
        1,
        2,
        Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 5, 4))));
  }
}
