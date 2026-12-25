package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_16_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_1_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_28_28_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_256_8_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_4_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_5_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_64_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_30_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_32_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_28_28_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_4_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_4_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_4_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_512_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_5_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_28_28_UINT8;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_5_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_6_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_6_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_6_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_FLOAT32;
import static java.util.Arrays.asList;
import static java.util.stream.Collectors.toSet;

import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.client.SliceBuiltinOperation;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import org.junit.Test;

/**
 * Tests of shape-manipulation ops ({@code .shape} reads, {@code reshape}, {@code squeeze}, {@code
 * split}, slicing, subscripting, and indexed layer lists), carved from the {@link
 * TestTensorflow2Model} monolith (wala/ML#635); the assertions are verbatim.
 */
public class TestShapeOps extends AbstractTensorTest {

  /**
   * Regression guard for wala/ML#548: a {@code tf.reshape} on the path to a {@code @tf.function}
   * parameter must not degrade the inferred parameter. Mirrors the cifar10 path in main.py ({@code
   * tf.reshape(labels)} feeding a {@code tf.data.Dataset} whose iteration binds {@code labels});
   * {@code consume(labels)} pins the type. The parameter is concrete and dtype-exact: {@code uint8}
   * (matching cifar10's label dtype), and the union carries both correct batch shapes &mdash;
   * {@code (32,)} for the full batches and {@code (16,)} for the final partial batch (cifar10's
   * 50000 train labels batched by 32 leave {@code 50000 % 32 == 16}, since {@code drop_remainder}
   * defaults to false). So the reshape not only fails to degrade the parameter, the parameter is
   * inferred precisely. See ponder-lab/Input-Signature-Inference-Paper#49.
   */
  @Test
  public void testReshapeToParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_to_param.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_32_UINT8, TENSOR_16_UINT8)));
  }

  /**
   * Pins a slice-subscript result flowing into a dataset (wala/ML#400). Python {@code a_sliced =
   * a[:2, ..., tf.newaxis]; from_tensor_slices((a_sliced, y))} over a {@code (3, 2)} tensor: the
   * subscript is {@code (2, 2, 1)} (slice, ellipsis-fill, newaxis), so each iterated element is
   * {@code (2, 1)}. Because the {@code slice} builtin returns its receiver ({@code
   * Either.forRight(2)}), {@code a_sliced} aliases {@code a}; {@link
   * DatasetFromTensorSlicesGenerator} recovers the slice's shape by dispatching {@link
   * com.ibm.wala.cast.python.ml.client.SliceBuiltinOperation} on the stored value rather than
   * reading the receiver-aliased field PTS.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceSubscriptThroughDataset()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_iso_slicesub_ds.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_1_FLOAT32)));
  }

  /**
   * Pins the {@code tf.slice} output shape derived from constant {@code begin}/{@code size}
   * arguments (wala/ML#569). {@code tf.slice(x, [0, 1], [2, 2])} over a {@code (3, 4)} input yields
   * {@code (2, 2)} — all {@code size} entries are non-negative, so the output shape is {@code size}
   * exactly, independent of the input shape.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSlice()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_slice.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_2_FLOAT32)));
  }

  /**
   * Pins the {@code tf.slice} output shape for the "all remaining" case (wala/ML#569). A {@code
   * size[i]} of {@code -1} resolves to {@code input.shape[i] - begin[i]}: {@code tf.slice(x, [1,
   * 0], [-1, 3])} over a {@code (3, 4)} input yields {@code (3 - 1, 3) = (2, 3)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceRemaining()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_slice.py", "consume_remaining", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A slice whose bounds are runtime tensors keeps its rank: {@code tf.slice} never changes the
   * rank at run time, so unresolvable {@code begin}/{@code size} degrade the extents and not the
   * shape. The receiver is the image-augmentation crop in miniature, whose bounds come from {@code
   * tf.image.sample_distorted_bounding_box}, and before the degradation the whole downstream
   * transform chain inherited ⊤ from this one call.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceRuntimeBoundsKeepsRank()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_crop",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * The recovered rank survives the shape-preserving image helpers: the flip's parameter is the
   * crop's result, one hop downstream.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceRuntimeBoundsChainFlip()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_flip",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * Two hops downstream, through the random flip: the contrast helper's parameter still carries the
   * crop's rank.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceRuntimeBoundsChainContrast()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_contrast",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * The subject-shaped two-call-site geometry: the same helper takes the full image directly and
   * the crop's result, so its parameter is the union of the concrete shape and the rank-3 degraded
   * one — two rank-3 members rather than a collapse to ⊤.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceRuntimeBoundsUnionWithDirect()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_union",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(UINT_8, 1332, 800, 3),
                new TensorType(
                    UINT_8,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * The narrowness pin for the wala/ML#844 contract arm: the same destructuring shape over a
   * DIFFERENT tuple producer must keep the all-degraded answer rather than borrowing the crop's
   * channel contract, since fabricating an extent is the unsafe direction.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceOtherBoundsProducerStaysDegraded()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_other_bounds",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(
                        UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * The cross-caller safety property of the wala/ML#844 arm, stated in its Javadoc and verified
   * here: evidence from one call site must never apply to another. One helper receives the
   * documented crop's bounds from one caller and a different producer's from the other; the slice
   * inside sees its bounds as parameters, the contract declines, and the result stays all-degraded
   * for both.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceMixedCallersStayDegraded()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_image_transform_chain.py",
        "consume_mixed_callers",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(
                        UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE)))));
  }

  /**
   * Pins the output shape of {@code tf.squeeze} with a named axis (wala/ML#513). {@code
   * tf.squeeze(x, [1])} over a {@code (2, 1, 3, 1)} tensor drops only axis 1: {@code (2, 3, 1)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSqueezeAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_squeeze.py", "consume_axis", 1, 1, Map.of(2, Set.of(TENSOR_2_3_1_FLOAT32)));
  }

  /**
   * Pins the output shape of {@code tf.split} with an integer count (wala/ML#717): {@code
   * tf.split(x, 3, 0)} over a {@code (3, 8, 100)} tensor unpacks to pieces of the quotient shape
   * {@code (1, 8, 100)}, NLPGNN's ALBERT entry idiom in miniature.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSplit()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_split.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new NumericDim(1), new NumericDim(8), new NumericDim(100))))));
  }

  /**
   * The absent-axis default of {@code tf.split} (wala/ML#717): {@code tf.split(x, 2)} over {@code
   * (4, 6)} splits on axis 0, giving pieces of {@code (2, 6)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSplitDefaultAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_split.py",
        "consume_default_axis",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 6))));
  }

  /**
   * {@code tf.unstack} over a {@code (2, 3, 4)} tensor with the default axis unpacks to two {@code
   * (3, 4)} pieces of the input's dtype. The summary used to return a list whose first element was
   * an unrelated constant and whose second was empty, so the first unpacked value read a fabricated
   * member and the second read nothing.
   */
  @Test
  public void testUnstack()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unstack.py",
        "consume",
        2,
        2,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32), 3, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /**
   * {@code tf.unstack(x, axis=1)} over {@code (2, 3, 4)} removes the middle axis: {@code (2, 4)}.
   */
  @Test
  public void testUnstackAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unstack.py",
        "consume_axis",
        3,
        3,
        Map.of(
            2,
            Set.of(TENSOR_2_4_FLOAT32),
            3,
            Set.of(TENSOR_2_4_FLOAT32),
            4,
            Set.of(TENSOR_2_4_FLOAT32)));
  }

  /**
   * A negative {@code axis} normalizes against the rank: {@code tf.unstack(y, axis=-1)} over {@code
   * (3, 2)} gives {@code (3,)}.
   */
  @Test
  public void testUnstackNegativeAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unstack.py",
        "consume_neg",
        2,
        2,
        Map.of(2, Set.of(TENSOR_3_FLOAT32), 3, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * A computed {@code axis} ({@code len(y.shape) - 1}) is not a constant the analysis reads, so the
   * pieces are tensors of unknown shape with the input's dtype: the degradation arm, not a fixed
   * answer.
   */
  @Test
  public void testUnstackComputedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unstack.py",
        "consume_computed",
        2,
        2,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32), 3, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * The size-list arm of {@code tf.split} (wala/ML#717, wala/ML#993): {@code tf.split(x, [1, 3],
   * 0)} produces differently-shaped pieces, which the single-piece model represents as any of the
   * listed extents at the axis, here {@code (1, 6)} or {@code (3, 6)} for the second piece, whose
   * run-time shape is {@code (3, 6)}; the other dimension still transfers.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSplitSizeList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_split.py",
        "consume_size_list",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 6), TensorType.of(FLOAT_32, 3, 6))));
  }

  /**
   * The non-constant-axis guard of {@code tf.split} (wala/ML#717): an opaque {@code axis} leaves
   * the output shape soundly unknown while the dtype still inherits from {@code value}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSplitOpaqueAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_split.py",
        "consume_opaque_axis",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A list of tensors that grows by {@code append}, split once along its packed axis, has a piece
   * whose extent there is not known, rather than the literal's length (wala/ML#1404).
   */
  @Test
  public void testSplitGrownList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_split_list_grown.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * A {@code tf.reshape} whose input is typed only by the dataflow keeps no unknown-dtype seed
   * member beside the dtype the dataflow delivers (<a
   * href="https://github.com/wala/ML/issues/940">wala/ML#940</a>). Python {@code Stack} calls two
   * instances of one {@code Block} layer in sequence; {@code Block.call} reshapes its input to
   * {@code [-1, 4]} and passes the result to {@code consume}. In the second instance's context the
   * input is the first instance's output, a layer-call result no generator types at seed time, so
   * the reshape's seed carried {@code (6, 4)} with an unknown dtype and the reshape node op added
   * {@code (6, 4)} float32 from the operand's dataflow state: two members of one shape, one
   * unknown. With the reshape declaring a feed over its input, the seed is suppressed and the dtype
   * composes from the operand, so {@code consume} reads the single member.
   */
  @Test
  public void testReshapeDataflowDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_dataflow_dtype.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(6), new NumericDim(4))))));
  }

  /**
   * Pins the output shape of {@code tf.squeeze} with no axis (wala/ML#513). {@code tf.squeeze(x)}
   * over a {@code (2, 1, 3, 1)} tensor drops every statically size-1 axis: {@code (2, 3)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSqueezeAll()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_squeeze.py", "consume_all", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Pins {@code tf.reverse_sequence} as shape- and dtype-preserving: reversing the leading {@code
   * seq_lengths[i]} elements of each slice of a {@code (2, 3)} int32 tensor yields a {@code (2, 3)}
   * int32 tensor. Before the op was modeled, its result had no tensor type at all.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReverseSequence()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reverse_sequence.py", "consume_int", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * Pins {@code tf.reverse_sequence} with {@code input} and both axes passed by keyword over a
   * {@code (3, 2)} float32 tensor: {@code (3, 2)} float32.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReverseSequenceKeywords()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reverse_sequence.py",
        "consume_float",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_2_FLOAT32)));
  }

  /**
   * Pins {@code tf.reverse_sequence} over int32 tags that a {@code tf.concat} assembles, the tail
   * of a CRF Viterbi decode: {@code (2, 3)} int32.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReverseSequenceOfConcat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_reverse_sequence.py", "consume_tags", 1, 1, Map.of(2, Set.of(TENSOR_2_3_INT32)));
  }

  /**
   * Pins that a sink fed float32 logits by one caller and reversed int32 tags by another reads both
   * arms. Before the op was modeled, the reversed arm had no tensor type, so the sink read the
   * float32 arm alone: a dtype narrower than the program's.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReverseSequenceJoinsOtherArm()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reverse_sequence.py",
        "consume_mixed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_2_3_INT32)));
  }

  /**
   * Pins {@code tf.squeeze} with a single (non-list) integer axis (wala/ML#513). {@code
   * tf.squeeze(x, 1)} over a {@code (2, 1, 3, 1)} tensor drops axis 1: {@code (2, 3, 1)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSqueezeSingleAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_squeeze.py", "consume_single", 1, 1, Map.of(2, Set.of(TENSOR_2_3_1_FLOAT32)));
  }

  /**
   * Pins {@code tf.squeeze} with multiple named axes (wala/ML#513). {@code tf.squeeze(x, [1, 3])}
   * over a {@code (2, 1, 3, 1)} tensor drops both size-1 axes: {@code (2, 3)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSqueezeMultiAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_squeeze.py", "consume_multi", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Pins the output shape of a non-zero-start slice on the first axis of a multi-dim subscript
   * (wala/ML#406). {@code x[1:3, :, :]} over a {@code (4, 5, 6)} tensor keeps 2 rows and the
   * trailing axes intact: {@code (2, 5, 6)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptMultidimRows()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_multidim.py",
        "consume_rows",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_5_6_FLOAT32)));
  }

  /**
   * Pins the output shape of a middle-axis slice in a multi-dim subscript (wala/ML#406). {@code
   * x[:, 1:, :]} over a {@code (4, 5, 6)} tensor drops the leading element of the middle axis:
   * {@code (4, 4, 6)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptMultidimCols()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_multidim.py",
        "consume_cols",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_4_6_FLOAT32)));
  }

  /**
   * A subscript of a value typed only by dataflow takes the subscript's shape and the receiver's
   * dtype, with no wholly unknown member beside it (wala/ML#953). {@code adj[:, 0]} over a Keras
   * layer's {@code (4, 2) int32} call result is {@code (4,) int32}: the layer-call result has an
   * empty points-to set, so the generator's own receiver read cannot see it, and only a feed from
   * the receiver's dataflow state can.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptDataflowReceiver()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_dataflow_receiver.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A constant integer subscript of a tensor parameter peels the receiver's leading axis: {@code
   * x[0]} over a {@code (3, 4) int32} argument is {@code (4,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterConstantIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_param.py", "consume_const", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * The loop-index counterpart of {@link #testSubscriptParameterConstantIndex()}: {@code x[i]} with
   * {@code i} ranging over {@code range(2)} peels the same leading axis.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterLoopIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_param.py", "consume_loop", 1, 1, Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A loop-index subscript of a component unpacked from a Keras model's tuple input, passed on as a
   * parameter: the {@code (2, 5) int32} component's row is {@code (5,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedTupleParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_param.py", "consume_labels", 1, 1, Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  /**
   * The row of {@link #testSubscriptUnpackedTupleParameter()} under {@code tf.boolean_mask} keeps
   * its dtype and takes a dynamic length: {@code (None,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedTupleParameterMasked()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_masked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_INT32)));
  }

  /**
   * A subscript of a parameter whose argument is either of two tensors, one per branch, is an
   * element of either (wala/ML#1009): {@code (4,) int32} from the {@code (3, 4) int32} arm and
   * {@code (5,) float32} from the {@code (2, 5) float32} arm, not the first arm alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterJoinsCreators()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_join",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT32, TENSOR_5_FLOAT32)));
  }

  /**
   * A component destructured from the element of a dataset parameter, where the parameter's
   * creators are two datasets of the same kind with different dtypes, is the component of either:
   * {@code (2,) int32} and {@code (2,) float32}. The destructuring read's receiver is the loop's
   * {@code next} result, not the parameter, so the dataset element arm still types it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterDatasetComponent()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_dataset_component",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT32, TENSOR_2_FLOAT32)));
  }

  /**
   * A constant subscript of a parameter whose creators are the elements of two datasets of the same
   * kind with different dtypes reads the component of either element: {@code (2,) int32} and {@code
   * (2,) float32}. Unlike {@link #testSubscriptParameterDatasetComponent()}, the subscript's
   * receiver is the parameter itself, so the receiver is the join of its creators.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterDatasetElements()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_element_component",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT32, TENSOR_2_FLOAT32)));
  }

  /**
   * The joined counterpart of {@link #testSubscriptParameterDatasetElements()}: one call passes
   * either of two dataset elements, one per branch, so the parameter has two creators in one node,
   * and its subscript reads the component of either element: {@code (2,) int32} and {@code (2,)
   * float32}. Each element is mirrored, so the component is a field read of either element's copy,
   * and the two join (wala/ML#1190).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterJoinedDatasetElements()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_joined_element_component",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_INT32, TENSOR_2_FLOAT32)));
  }

  /**
   * A subscript of a tensor parameter by the result of the {@code int} builtin is an integer index
   * and peels the leading axis: {@code x[int(k)]} over a {@code (3, 4) int32} argument is {@code
   * (4,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterIntIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_int_index",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A subscript of a tensor parameter by the result of the {@code len} builtin is an integer index
   * and peels the leading axis: {@code x[len(ys)]} over a {@code (3, 4) int32} argument is {@code
   * (4,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterLenIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_len_index",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A subscript of a tensor parameter by a {@code slice} object is not an integer index, so it is
   * not seeded as a peeled element: {@code x[s]} with {@code s = slice(0, 2)} is {@code (2, 4)
   * int32} at run time, and the analysis reaches the consumer without a tensor type rather than
   * reading {@code (4,) int32}. The slice's points-to set holds an integer constant, so only a
   * structural check of the index's definition tells it apart from an integer.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterSliceIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_param.py", "consume_slice", 0, 0, Map.of());
  }

  /**
   * A subscript of a tensor parameter by a tuple index is not an integer index, so it is not seeded
   * as a peeled element: {@code x[s]} with {@code s = (0, slice(None))} is {@code (4,) int32} at
   * run time, and the analysis reaches the consumer without a tensor type.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterTupleIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_param.py", "consume_tuple_index", 0, 0, Map.of());
  }

  /**
   * A constant subscript of a parameter holding a Python list of tensors reads the element stored
   * at that index, not a peeled tensor: {@code xs[1]} is the {@code (2, 3) float32} element.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptParameterListElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_param.py",
        "consume_list_element",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A constant integer subscript of a component unpacked from a tuple parameter in the same
   * function peels the component's leading axis: {@code a, gt = inputs} then {@code gt[0]} over a
   * {@code (3, 4) int32} component is {@code (4,) int32}. The subscript's receiver is the
   * unpacking's read, not a parameter, unlike {@link #testSubscriptUnpackedTupleParameter()}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalConstantIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_local.py",
        "consume_const",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A constant integer subscript of a tensor a function returns peels its leading axis: {@code
   * make()[0]} over a {@code (3, 4) float32} result is {@code (4,) float32}. The receiver is the
   * call's result, which no def-chain walk reaches a producer through (wala/ML#1478).
   */
  @Test
  public void testSubscriptReturnedConstantIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_returned.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT32)));
  }

  /**
   * A constant integer subscript of a tensor unpacked from the tuple a function returns peels its
   * leading axis: {@code _, y = make()} then {@code y[0]} over a {@code (3, 4) float32} component
   * is {@code (4,) float32} (wala/ML#1478).
   */
  @Test
  public void testSubscriptUnpackedReturnConstantIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_return.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_FLOAT32)));
  }

  /**
   * An element unpacked from a list a comprehension builds is the tensor the body produces, so a
   * constant integer subscript of it peels its leading axis: {@code (1, 3, 4) float32} elements
   * give {@code (3, 4) float32}. The list holds its elements without a position, so the read has no
   * def chain to their producer (wala/ML#1478).
   */
  @Test
  public void testSubscriptComprehensionElementConstantIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_comprehension_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /**
   * The loop-index counterpart of {@link #testSubscriptUnpackedLocalConstantIndex()}: {@code gt[i]}
   * with {@code i} ranging over {@code range(2)} is {@code (4,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalLoopIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_local.py",
        "consume_loop",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_INT32)));
  }

  /**
   * A loop-index subscript of a component unpacked from a Keras model's tuple input in {@code call}
   * itself: the {@code (2, 5) int32} component's row is {@code (5,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalModelCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_local.py",
        "consume_model",
        1,
        1,
        Map.of(2, Set.of(TENSOR_5_INT32)));
  }

  /**
   * The row of {@link #testSubscriptUnpackedLocalModelCall()} under {@code tf.boolean_mask} keeps
   * its dtype and takes a dynamic length: {@code (None,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalModelCallMasked()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_local.py",
        "consume_model_masked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_INT32)));
  }

  /**
   * A constant subscript of a component unpacked from a tuple parameter, where the component is a
   * Python list of tensors, reads the element stored at that index, not a peeled tensor: {@code
   * xs[1]} is the {@code (2, 3) float32} element.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalListComponent()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_unpacked_local.py",
        "consume_list_component",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A subscript of an unpacked component by a {@code slice} object is not an integer index, so it
   * is not seeded as a peeled element: {@code gt[s]} with {@code s = slice(0, 2)} is {@code (2, 4)
   * int32} at run time, and the analysis reaches the consumer without a tensor type rather than
   * reading {@code (4,) int32}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalSliceIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_unpacked_local.py", "consume_slice", 0, 0, Map.of());
  }

  /**
   * A subscript of an unpacked component by a tuple index is not an integer index, so it is not
   * seeded as a peeled element: {@code gt[s]} with {@code s = (0, slice(None))} is {@code (4,)
   * int32} at run time, and the analysis reaches the consumer without a tensor type.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptUnpackedLocalTupleIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_unpacked_local.py", "consume_tuple_index", 0, 0, Map.of());
  }

  /**
   * The leading-axis counterpart of {@link #testSubscriptDataflowReceiver()} (wala/ML#953): {@code
   * adj[:2]} over the same dataflow-typed {@code (4, 2) int32} receiver takes the {@code [:k]}
   * form's bound, {@code (2, 2) int32}, through the feed's rule.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptDataflowReceiverLeadingAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_dataflow_receiver.py", "h", 1, 1, Map.of(2, Set.of(TENSOR_2_2_INT32)));
  }

  /**
   * Pins the output shape of an integer index on the middle axis of a multi-dim subscript
   * (wala/ML#406). {@code x[:, 0, :]} over a {@code (4, 5, 6)} tensor drops the middle axis
   * entirely: {@code (4, 6)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptMultidimIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_multidim.py",
        "consume_index",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_6_FLOAT32)));
  }

  /**
   * Pins the output shape of a trailing integer index with no following slice (wala/ML#813). {@code
   * x[:, 0]} over a {@code (4, 5)} tensor drops the last axis entirely: {@code (4,)}. This differs
   * from {@link #testSubscriptMultidimIndex} in that the indexed axis is the last one, so the
   * subscript has no trailing slice component to mark the axes it keeps.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testColumnSliceRankConstant()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_column_slice_rank.py",
        "consume_const_col",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_FLOAT32)));
  }

  /**
   * Pins the output shape of a trailing integer index applied to a batched dataset element
   * (wala/ML#813), which is how such a column arrives in practice. {@code batch[:, 0]} over a
   * {@code (2, 5)} batch leaves rank 1.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testColumnSliceRankBatched()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_column_slice_rank.py",
        "consume_batch_col",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * Pins the shape of a dict-valued padded batch before any column is taken (wala/ML#813). The
   * value declared with {@code padded_shapes={"h_r": [None]}} is rank 2: the batch axis, and the
   * padded axis that {@code None} leaves dynamic. The batch axis is the single full batch: {@code
   * drop_remainder=True} discards the partial one, so it never reaches the consumer (wala/ML#812).
   * {@link TestCorpusFixtures#testGpt2GetLossVendored} keeps the partial-batch sibling because its
   * pipeline batches without the flag.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDictColumnSliceRow()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_column_slice.py",
        "consume_row",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * Pins the rank of a column indexed out of a dict-valued padded batch (wala/ML#813). {@code
   * data["h_r"][:, 0]} drops the last axis, so every member of the column's union is rank 1, each
   * one the batch axis of the corresponding member in {@link #testDictColumnSliceRow}.
   *
   * <p>The generator computed those rank-1 members all along; what leaked was the receiver. The
   * reroute that blocks a container's shape from reaching its subscript result used to install its
   * pin only for a single-member result, so a subscript resolving to one member per calling context
   * went unpinned and carried its rank-2 container alongside itself. Over-ranking is the more
   * damaging direction: a rank-1 argument is not a subtype of a rank-2 specification, so a
   * signature written from the leaked union rejects every call the function actually receives,
   * where a signature that is merely too loose still admits them all.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDictColumnSliceColumn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_dict_column_slice.py",
        "consume_col",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(new NumericDim(2))))));
  }

  /**
   * Pins the output shape of a multi-dim subscript that mixes a slice, an ellipsis, and a newaxis
   * (wala/ML#406). {@code a[:2, ..., tf.newaxis]} over a {@code (3, 2)} tensor slices the first
   * axis to 2, lets the ellipsis fill the remaining axis (2), and appends a size-1 axis for the
   * newaxis: {@code (2, 2, 1)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSubscriptNewaxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_subscript_newaxis.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_2_1_FLOAT32)));
  }

  @Test
  public void testSliceOpaque()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_slice_opaque.py", "consume", 0, 0);
  }

  @Test
  public void testSliceOpaqueIter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_slice_opaque_iter.py", "consume", 0, 0);
  }

  /**
   * Probe for the indexed sub-layer dispatch shape of <a
   * href="https://github.com/wala/ML/issues/661">wala/ML#661</a>: a plain list of sublayers
   * populated by {@code append} in {@code build}, dispatched through a dynamic subscript ({@code
   * self.sub_layers[i](out, training)}) in {@code call} — the miniature of NLPGNN's {@code
   * GAAELayer.encoder}. The inner layer's {@code call} must exist in the call graph with its {@code
   * inputs} parameter tensor-typed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIndexedLayerListCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_layer_list.py", "Inner.call", 1, 1, Map.of(3, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Constant-index variant of {@link #testIndexedLayerListCall()} (wala/ML#661): {@code
   * self.sub_layers[0](out, training)} over an append-built list. Pins that the fix does not depend
   * on the subscript being dynamic.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIndexedLayerListCallConst()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_layer_list_const.py", "Inner.call", 1, 1, Map.of(3, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * List-literal variant of {@link #testIndexedLayerListCall()} (wala/ML#661): the sublayer list is
   * built as a literal instead of by {@code append}, so the subscript read resolves through the
   * ordinary numeric field. This passed before the fix and pins the discriminator that localized
   * the gap to the append-contents property.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIndexedLayerListCallLiteral()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_layer_list_lit.py", "Inner.call", 1, 1, Map.of(3, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Indexed dispatch over a comprehension-built sublayer list (wala/ML#661 shape 3, wala/ML#694):
   * {@code self.sub_layers = [Inner() for _ in range(n)]} dispatched through {@code
   * self.sub_layers[i](out)} in a loop. The comprehension trampoline stores its elements under the
   * append-contents property (<a href="https://github.com/wala/ML/issues/773">wala/ML#773</a>), so
   * the indexed call materializes {@code Inner.call} and the sub-layer's distinctly-shaped {@code
   * (6, 1)} forward result (the Python runtime shape) reaches {@code consume}; the pre-loop input's
   * {@code (2, 3)} rides along in the union through the loop phi.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testIndexedComprehensionLayerListCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_layer_list_compr.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_6_1_FLOAT32)));
  }

  /**
   * Probes wala/ML#661's indexed sub-layer call shape ({@code self.container[i](x)}). The
   * comprehension-built {@code inner_layers} dispatch materializes {@code Inner.call} (<a
   * href="https://github.com/wala/ML/issues/773">wala/ML#773</a>); the runtime {@code (4, 4)}
   * matmul result resolves. The matmul over the loop-phi's union previously left an unknown-shape
   * member, since its operand's type lived only in dataflow state the PTS-based walk could not see;
   * the {@code MatMul} type feed (<a href="https://github.com/wala/ML/issues/877">wala/ML#877</a>)
   * now composes it from that state, so the union collapses to the resolved {@code (4, 4)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIndexedLayerCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_indexed_layer_call.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/581">wala/ML#581</a>: a {@code
   * tf.reshape} whose dim is arithmetic over instance attributes ({@code self.heads *
   * self.out_features}) infers the precise {@code (4, 512)}. Both shape-argument extraction paths
   * now fold the binary op over constant-valued field reads through the points-to analysis (the
   * shared {@link com.ibm.wala.cast.python.ml.types.TensorType#foldArithmeticDim}): the
   * generator-side {@code getShapesFromShapeArgument} and the interpreter-based {@code
   * TensorType.shapeArg}, which previously degraded to {@code DynamicDim} / {@code SymbolicDim}
   * respectively since {@code interpretAsInt} cannot evaluate {@code self.X} as source text.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReshapeSelfArith()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_self_arith.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_512_FLOAT32)));
  }

  /**
   * Coverage companion to {@link #testReshapeSelfArith()} for <a
   * href="https://github.com/wala/ML/issues/581">wala/ML#581</a>: a {@code tf.reshape} dim of
   * {@code self.base + 4} infers the precise {@code (2, 64)}. Exercises the {@code ADD} operator
   * and a literal operand of the arithmetic fold (the sibling fixture covers {@code MUL} over two
   * field reads), so {@link com.ibm.wala.cast.python.ml.types.TensorType#resolveConstantInt}
   * resolves one operand via the symbol table ({@code 4}) and the other via the points-to analysis
   * ({@code self.base}).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReshapeSelfArithAdd()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_self_arith_add.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_64_FLOAT32)));
  }

  /** Test https://github.com/wala/ML/issues/195. */
  @Test
  public void testReshape() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_reshape.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_6_FLOAT32)));
  }

  /** Test https://github.com/wala/ML/issues/195. */
  @Test
  public void testReshape2() throws ClassHierarchyException, CancelException, IOException {
    TensorType expectedType =
        new TensorType(
            FLOAT_32,
            asList(
                new SymbolicDim("?"), new NumericDim(28), new NumericDim(28), new NumericDim(1)));

    test("tf2_test_reshape2.py", "f", 1, 1, Map.of(2, Set.of(expectedType)));
  }

  /** Test https://github.com/wala/ML/issues/195. */
  @Test
  public void testReshape3() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_reshape3.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_6_INT32)));
  }

  /** Test https://github.com/wala/ML/issues/195. */
  @Test
  public void testReshape4() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_reshape4.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_1_28_28_1_FLOAT32)));
  }

  /** Test https://github.com/wala/ML/issues/195. */
  @Test
  public void testReshape5() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_reshape5.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_1_28_28_1_FLOAT32)));
  }

  /**
   * Regression guard from the <a href="https://github.com/wala/ML/issues/875">wala/ML#875</a>
   * diagnosis: a local name bound first by a {@code Dense} call and then by a {@code tf.reshape}
   * carrying a {@code -1}, passed to a helper after the rebind. The argument feed carries the live
   * binding alone &mdash; the overwritten {@code Dense} result does not arrive alongside it &mdash;
   * and the {@code -1} folds exactly, so the parameter is a single concrete member. Two members
   * here would mean the feed had unioned both bindings of the name.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReshapeRebindTwin()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_rebind_twin.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new NumericDim(8), new NumericDim(10), new NumericDim(46))))));
  }

  /**
   * Regression guard from the <a href="https://github.com/wala/ML/issues/875">wala/ML#875</a>
   * diagnosis: {@link com.ibm.wala.cast.python.ml.client.Reshape} resolves a {@code -1} once per
   * input member, and the target vector's other axes pass through literally, so the leading axes
   * come from the target rather than from the input. Both call sites reach the fold with a
   * fully-numeric input &mdash; the second through a {@code tf.shape}-derived extent, which the
   * analysis folds &mdash; so the parameter carries one exact member. A {@code SymbolicDim} here
   * would mean the fold lost an input it could have divided.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReshapeMixedInputMembers()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_mixed_input_members.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(new NumericDim(8), new NumericDim(10), new NumericDim(46))))));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/899">wala/ML#899</a>: a full-axis slice ({@code
   * begin} 0, {@code size} -1) is the identity on shape, so every input dimension carries through
   * verbatim and the {@code SymbolicDim} on axis 1 survives.
   *
   * <p>Degrading it asserted a fixed runtime size the reshape placeholder never claimed, and did so
   * on an operation that computed nothing. It also handed {@link
   * com.ibm.wala.cast.python.ml.client.Slice} a kind that {@code mergeAnnotationDims} accepts as a
   * fillable extent, so an annotation could tighten an axis the analysis had not resolved. {@code
   * SliceBuiltinOperation.sliceExtent} already returns the receiver's dimension untouched for the
   * equivalent bare {@code :}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceFullAxisSymbolic()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_full_axis_symbolic.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, new SymbolicDim("?"), new NumericDim(8))))));
  }

  /**
   * Pins <a href="https://github.com/wala/ML/issues/741">wala/ML#741</a>: a reshape target mixing
   * an {@code Unresolved} leading element with the literal {@code -1} placeholder surfaces the
   * placeholder as the symbolic unknown-size dimension rather than a fixed size of {@code -1}, so
   * the follow-on broadcast against a fully concrete operand composes instead of flooring to ⊤ on
   * the impossible {@code -1} extent. The markers dominate the concrete sides in the broadcast
   * join, so the sum carries the reshape's {@code (Unresolved, ?, 8)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testReshapeMixedPlaceholder()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_mixed_placeholder.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, new SymbolicDim("?"), new NumericDim(8))))));
  }

  /**
   * Regression guard for {@code tf.reshape(x, tf.shape(y))} shape inference. Runtime answer is
   * {@code (2, 3)} of {@code float32}. Post wala/ML#538's graceful-degradation fix in {@link
   * com.ibm.wala.cast.python.ml.client.Reshape} (mirroring {@link
   * com.ibm.wala.cast.python.ml.client.BroadcastTo}'s localized try/catch), the analysis no longer
   * throws on the {@code tf.shape(...)} shape arg. The inferred parameter type for {@code x} (vn=2)
   * is currently the imprecise {@code (⊤) of float32} (the opaque-shape-operand unknown-rank pin,
   * wala/ML#703) rather than the precise {@code (2, 3) float32}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/473; tighten the parameter type to {@link
   * #TENSOR_2_3_FLOAT32} when the helper learns to resolve {@code tf.shape(y)}'s shape leaves
   * precisely.
   */
  @Test
  public void testReshapeRuntimeShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_runtime_shape.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Shape-vector provenance (wala/ML#703): {@code tf.reshape(x, t.shape.as_list()[-2:])} resolves
   * to the source tensor's trailing sub-shape. The shape argument's points-to set is empty (the
   * {@code shape} member, {@code as_list}, and the slice are unmodeled in the heap), so {@code
   * Reshape} recovers it by def-use provenance: the slice of the {@code as_list()} of the {@code
   * .shape} of {@code t} of shape {@code (4, 5, 6)}, sliced with {@code [-2:]}, is {@code (5, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeAsListSlice()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_as_list_slice.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_6_FLOAT32)));
  }

  /**
   * Unsliced companion of {@link #testShapeAsListSlice()} (wala/ML#703): {@code tf.reshape(x,
   * t.shape.as_list())} resolves to the source tensor's full shape.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeAsList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_as_list.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_5_6_FLOAT32)));
  }

  /**
   * Variable-bound companion of {@link #testShapeAsListSlice()} (wala/ML#703, wala/ML#704): the
   * slice bound is a negated local ({@code shape[-k:]} with a constant {@code k}), mirroring
   * NLPGNN's {@code einsum_via_matmul} idiom ({@code input_shape[-num_inner_dims:]}). The unary
   * negation is constant-folded by the slice-bound resolver, so the trailing sub-shape resolves to
   * the precise {@code (5, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeAsListSliceVar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_as_list_slice_var.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_6_FLOAT32)));
  }

  /**
   * Interprocedural shape-vector provenance (wala/ML#706): the shape list is produced by a user
   * helper ({@code def get_shape(t): return t.shape.as_list()}, the BERT/ALBERT {@code
   * get_shape_list} pattern), so the def-use walk follows the helper invoke to its returned {@code
   * .shape.as_list()} chain; the callee parameter's interprocedural points-to set resolves the
   * source tensor. The {@code [-2:]} slice of {@code (4, 5, 6)} is the precise {@code (5, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeHelperSlice()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_helper_slice.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_6_FLOAT32)));
  }

  /**
   * Combines {@link #testShapeHelperSlice()}'s interprocedural hop with {@link
   * #testShapeAsListSliceVar()}'s negated variable bound: {@code get_shape(t)[-k:]} with a constant
   * {@code k} is structurally NLPGNN's {@code einsum_via_matmul} shape read ({@code
   * get_shape_list(input_tensor)[-num_inner_dims:]}). See wala/ML#706 and wala/ML#704.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeHelperSliceVar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_helper_slice_var.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_6_FLOAT32)));
  }

  /**
   * The real BERT/ALBERT {@code get_shape_list} vendored verbatim from NLPGNN's {@code
   * nlpgnn/tools.py} (wala/ML#706): unlike {@link #testShapeHelperSliceVar()}'s simplified
   * single-return helper, it patches {@code None} entries after the {@code as_list()} read
   * (subscript writes on the returned list), returns on two paths, and takes default parameters.
   * The def-use walk follows the helper invoke to its {@code .shape.as_list()} chain; the source
   * tensor's static {@code (4, 5, 6)} has no {@code None} axes, so the unpatched chain is the
   * runtime value and the {@code [-k:]} slice is the precise {@code (5, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeHelperFull()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_helper_full.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_5_6_FLOAT32)));
  }

  /**
   * Parameter-rooted shape-vector provenance (wala/ML#706): the BERT matrix-reshape round trip
   * ({@code reshape_to_matrix}/{@code reshape_from_matrix}, vendored from NLPGNN's {@code
   * nlpgnn/tools.py}). {@code reshape_from_matrix}'s reshape target is {@code orig_dims + [width]},
   * where {@code orig_dims} slices the {@code orig_shape_list} <em>parameter</em> — the def-use
   * walk roots at a parameter and maps it back to the corresponding argument at the caller's invoke
   * (the {@code get_shape_list(t)} chain), continuing in the caller's frame. The reshape resolves
   * to the precise runtime {@code (4, 5, 6)} alone: the {@code (20, 6)} member this pin formerly
   * carried was the rank-2 early-return arm's phantom, which the {@code len(orig_shape_list) == 2}
   * guard fold now decides against, since the list has three elements (wala/ML#1020).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeHelperParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_helper_param.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_5_6_FLOAT32)));
  }

  /**
   * {@code np.prod} over a shape-derived list (wala/ML#707): {@code [np.prod(get_shape(t)[-2:])]}
   * folds the product of the static trailing dimensions ({@code 5 * 6}) into the reshape target, so
   * the result is the precise {@code (30,)}. Mirrors NLPGNN's {@code einsum_via_matmul} ({@code
   * inner_dim = np.prod(input_shape[-num_inner_dims:])}).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeProd()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_prod.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_30_FLOAT32)));
  }

  /**
   * Distilled guard for the {@code tf.shape} arm of the shape-vector walk (wala/ML#722): a reshape
   * target built from {@code tf.shape(x)[i]} extractions classifies each element by {@code x}'s own
   * axis {@code i} — the {@code None} batch axis contributes its {@link DynamicDim} (the dynamic
   * evidence the wala/ML#721 degradation over-captured as {@link UnresolvedDim}), and the
   * statically known sequence axis folds to its constant, as TensorFlow itself does over static
   * axes.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReshapeTfShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_tf_shape.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(4), new NumericDim(3))))));
  }

  /**
   * Evidence-free twin of {@link #testReshapeTfShape()} (wala/ML#722): when the input's leading
   * axes are fixed runtime sizes the analysis cannot compute, {@code tf.shape(x)[i]} carries no
   * {@code None}-evidence and the reshape target's leading elements classify {@link UnresolvedDim}
   * per the wala/ML#721 criterion, with the trailing constant exact. The pair pins the arm's
   * discriminating variable: the input's own axis evidence, not the target's syntactic pattern.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReshapeTfShapeUnresolved()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_tf_shape_unresolved.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(10))))));
  }

  /**
   * Fold-granularity guard for wala/ML#748: {@code f}'s parameter carries a two-member shape union
   * (the concrete {@code (2, 3, 8)} constant and the dynamic-batch Keras input) through a
   * conditional's φ, so the {@code tf.shape(x)[i]} extractions fold against a multi-member source.
   * Each member keeps its own axis classification &mdash; the concrete-sourced member folds to its
   * constants, the dynamic-sourced one to {@link DynamicDim} on the batch axis &mdash; instead of
   * the ambiguity joining every member to the wider marker.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReshapeTfShapeUnion()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_tf_shape_union.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 3, 8),
                new TensorType(
                    FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(3), new NumericDim(8))))));
  }

  /**
   * A configuration attribute as a literal concat element (wala/ML#712): the reshape target
   * concatenates a shape-vector slice with {@code [self.units]}, whose stored value is the
   * constructor argument, exercising the constant fallback of the attribute chase.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeConcatAttr()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_concat_attr.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4, 6))));
  }

  /**
   * A reshape whose target is a shape-vector slice with an opaque bound (wala/ML#711): the walk
   * cannot resolve {@code k}, so the output shape is soundly unknown, but the input's {@code
   * float32} dtype must survive rather than degrading to full ⊤.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReshapeOpaqueBound()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_opaque_bound.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Single-member counterpart of {@link #testEmbeddingDynamicSize()} (wala/ML#717): dimension
   * arithmetic over a plain (non-φ) shape-vector subscript with a factor computed from the number
   * of command-line arguments, a runtime-only count (a dictionary read by a constant key now
   * resolves, so the fixture no longer uses one), exercises the singleton fold's degradation, so
   * that element's value is dynamic while the rank and the literal element survive.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testReshapeDynamicFactor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_dynamic_factor.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(6))))));
  }

  /**
   * Guard companion of {@link #testShapeProd()} (wala/ML#707): {@code np.prod} with an extra
   * argument ({@code axis=0}) can change the result's rank, so the fold refuses it and the shape
   * position degrades to a dynamic dimension in the walk-side contexts. The interpreter path
   * evaluates the call concretely and contributes the precise {@code (30,)} in its context, so the
   * union carries both.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeProdAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_prod_axis.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(TENSOR_30_FLOAT32, new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * Concatenation of two shape vectors (wala/ML#708): {@code get_shape(t)[:1] + get_shape(t)[-2:]}
   * over {@code (4, 5, 6)} composes the reshape target {@code (4, 5, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeConcat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_concat.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_5_6_FLOAT32)));
  }

  /**
   * Strided companion of {@link #testShapeAsListSlice()} (wala/ML#703, wala/ML#709): a constant
   * positive step over a shape list ({@code [::2]}) strides the resolved dimensions, composing the
   * precise {@code (4, 6)}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeSliceStep()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_slice_step.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_4_6_FLOAT32)));
  }

  /**
   * Negative-step companion of {@link #testShapeSliceStep()} (wala/ML#709): a constant negative
   * step reverses and strides the shape list under Python's adjusted-indices semantics ({@code
   * [::-2]} of {@code (4, 5, 6)} composes {@code (6, 4)}).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeSliceNegativeStep()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_slice_step_negative.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 6, 4))));
  }

  /**
   * Guard companion of {@link #testShapeAsListSlice()} (wala/ML#703, wala/ML#710): the slice bound
   * is a φ of two constants, so within one context its points-to set is ambiguous and the bound
   * resolver must not assert either slicing alone. The candidate bounds enumerate and the result
   * unions the slicings under each ({@code {(1, 30), (30)}}), which the set-carrying type lattice
   * expresses soundly and more precisely than the ⊤ the ambiguity previously forced.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeSliceAmbiguous()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_slice_ambiguous.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 30), TensorType.of(FLOAT_32, 30))));
  }

  /**
   * Degradation arms of the candidate-bound enumeration (wala/ML#710): a combination count past the
   * cap, a zero step candidate, a non-numeric constant candidate, more candidates on a single bound
   * than the cap, and a non-constant bound in each of the three positions all keep the sound ⊤
   * fallback rather than asserting any particular slicing.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeSliceAmbiguousDegrade()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_slice_ambiguous2.py",
        "top",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Precision arms of the candidate-bound enumeration (wala/ML#710): a propagated {@code None}
   * alongside a numeric candidate unions both slicings ({@code (4, 5, 1)} and {@code (4, 5)}), and
   * numerically equal {@code int} and {@code float} candidates deduplicate to one slicing ({@code
   * (5,)}).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testShapeSliceAmbiguousPrecise()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_slice_ambiguous2.py",
        "precise",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 4, 5, 1),
                TensorType.of(FLOAT_32, 4, 5),
                TensorType.of(FLOAT_32, 5))));
  }

  /**
   * Guards slice-receiver dtype recovery through a chained slice (<a
   * href="https://github.com/wala/ML/issues/602">wala/ML#602</a>): {@code x_train[:5][:3]} on a
   * {@code (60000, 28, 28) uint8} ndarray yields a {@code (3, 28, 28) uint8} tensor. The outer
   * slice's receiver is the inner slice's result, whose dtype the PTS walk can't see; {@link
   * com.ibm.wala.cast.python.ml.client.TensorGenerator#dtypesFromSSAChain} recovers it by recursing
   * through the dtype-preserving slice op rather than falling back to {@code DType.UNKNOWN}.
   */
  @Test
  public void testSliceChainedDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_chained_dtype.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_28_28_UINT8)));
  }

  /**
   * Guards slice-receiver dtype recovery through a {@code reshape(pad(x))} chain (<a
   * href="https://github.com/wala/ML/issues/602">wala/ML#602</a>), the MRE distilled from
   * MusicTransformer's {@code RelativeGlobalAttention._skewing}. The slice receiver is {@code
   * tf.reshape} of {@code tf.pad}; neither op is itself dtype-modeled ({@code tf.pad} is unmodeled
   * entirely), so the receiver dtype lands at ⊤ unless {@link
   * com.ibm.wala.cast.python.ml.client.TensorGenerator#dtypesFromSSAChain} recurses through the
   * dtype-preserving chain to the concrete {@code float32} input.
   *
   * <p>The shape is now the reduced {@code (1, 1, 2, 2)} rather than the reshape result {@code (1,
   * 1, 3, 2)}: the {@code [:, :, 1:, :]} subscript reduces axis 2 from 3 to 2, which closes <a
   * href="https://github.com/wala/ML/issues/607">wala/ML#607</a>. That subscript sits in a method
   * body, so it was one of the subscripts left unparsed by the recognizer wala/ML#824 fixed, and
   * the unparsed fallback passed the receiver's own shape through unreduced.
   */
  @Test
  public void testSliceReshapePadDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_reshape_pad_dtype.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_1_2_2_FLOAT32)));
  }

  /**
   * A slice of a tensor is a tensor with an allocation of its own (wala/ML#916). Before, the slice
   * builtin returned its receiver, so the result's points-to set was the receiver's, and a
   * generator reading its operand through the points-to set saw the receiver's pre-slice window: an
   * {@code Embedding} over {@code data[:, :-1]} read {@code 2049} where the slice has {@code 2048},
   * while the parameter fed by the same value read the pinned {@code 2048} from dataflow state; the
   * two disagreed about one value. With the fresh allocation the generator's read resolves through
   * the slice's own operation.
   *
   * <p>Two outcomes were registered for the two windows before this ran, and only one proves the
   * mechanism: the sliced extent ({@code 2048}) means the wala/ML#405 pin is authoritative and
   * correct at the site; unknown rank would mean the receiver's window is gone (the fix worked) but
   * the pin is absent or wrong there, a smaller result with its own follow-on. The unsliced
   * embedding is the control; the list slice used as a shape vector is the container remainder,
   * which keeps the pass-through (pinned at the base engine's own reading, wrong member included),
   * and the ndarray slice is the array remainder: it keeps the pass-through too, because the array
   * model's methods are per-allocation fields and a fresh allocation would lose them (four {@code
   * tolist} nodes vanished from a whole-program call graph when the array type was named), and it
   * already reads its own extent through the slice pin.
   *
   * <p>The list slice's rankless twin was the dataflow's reshape pin over the non-literal operand,
   * gone with wala/ML#987; the wrong pass-through member stays as read.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceResultHasItsOwnAllocation()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String file = "tf2_test_slice_result_allocation.py";
    Set<TensorType> window = Set.of(TensorType.of(FLOAT_32, 2, 2048, 8));
    test(file, "consume_first_window", 1, 1, Map.of(2, window));
    test(file, "consume_half_window", 1, 1, Map.of(2, window));
    test(file, "consume_unsliced", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2049, 8))));
    // The container remainder, pinned at what the base engine reads so it cannot move unnoticed: a
    // list slice used as a reshape target reads the WHOLE list beside unknown rank ({@code (4, 6,
    // 7)} where the program has {@code (4, 6)}), on the base engine and here alike, because the
    // list keeps the pass-through and the shape-vector walk reads the unsliced contents through
    // it. That is the parent defect surviving in the class the fix does not cover, tracked as
    // wala/ML#926 (a sub-issue of wala/ML#916); this line asserts only that the slice-result
    // allocation leaves it exactly as it was. When wala/ML#926 lands, this expectation becomes
    // TensorType.of(FLOAT_32, 4, 6) alone: follow the program, do not restore the wrong member.
    test(
        file,
        "consume_list_slice_shape",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 6, 7))));
    test(file, "consume_ndarray_slice", 1, 1, Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 6))));
  }

  /**
   * A loop-carried slice ({@code loop = loop[:, 1:]} inside a loop over a {@code (2, 10)} tensor,
   * wala/ML#916) puts the slice call's own result in its receiver's points-to set, so the slice
   * query depends on itself. The worklist resolver iterates it to a fixpoint, slicing once more per
   * pass until the extent floors at zero, so the value reads every extent the loop could leave,
   * from the receiver's own 10 down to 0, the runtime 7 among them: sound, eleven members, rather
   * than the once-sliced {@code (2, 9)} alone, which is what a ⊥ for the self-referential member
   * would have left standing (the wala/ML#921 class).
   *
   * <p>The pinned value is IMPRECISE: the loop runs three times, so the reachable set is {@code (2,
   * 7)} through {@code (2, 10)} and the runtime value is {@code (2, 7)}. An engine that folds the
   * trip count may narrow this set to those four, or to {@code (2, 7)} alone, and should replace
   * this pin rather than restore it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopCarriedSliceReadsEveryReachableExtent()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    Set<TensorType> loopExtents = HashSetFactory.make();
    for (int extent = 0; extent <= 10; extent++)
      loopExtents.add(TensorType.of(FLOAT_32, 2, extent));
    test("tf2_test_slice_result_allocation.py", "consume_loop_slice", 1, 1, Map.of(2, loopExtents));
  }

  /**
   * Guards constant-step subscript-slice shape propagation on ndarrays (wala/ML#405): {@code
   * x_train[:5]} on a {@code (60000, 28, 28) uint8} ndarray yields a {@code (5, 28, 28) uint8}
   * tensor. Implemented via {@link SliceBuiltinOperation}; the receiver-shape leak that previously
   * forced this suppression is closed by the set-shape edge-transfer pin on subscript-result
   * variables in {@link PythonTensorAnalysisEngine}.
   */
  @Test
  public void testSubscriptSlicePreservesShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_subscript_slice_preserves_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_5_28_28_UINT8)));
  }

  /**
   * Distilled regression guard for the scalar-expression broadcast (wala/ML#718): a tensor scaled
   * by a statically opaque scalar expression ({@code 1.0 / math.sqrt(4.0)}) keeps its shape, since
   * the expression's scalarness is structural even though its value never resolves. The analysis
   * previously erased the result to ⊥. Mirrors NLPGNN's attention-logit scaling.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testScalarExpressionScale()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_scalar_scale.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4))));
  }

  /**
   * Distilled guard for the dimension-provenance split (wala/ML#721): a configuration-sourced size
   * — here an environment read the analysis cannot fold — types as {@link UnresolvedDim}, a fixed
   * runtime size of unknown value, not {@link DynamicDim}, which is reserved for axes the runtime
   * {@code TensorShape} reports as {@code None}.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testUnresolvedDim()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unresolved_dim.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(100))))));
  }

  /**
   * Pins the fold taint of the dimension-provenance split (wala/ML#721): {@code np.prod} over a
   * shape list whose leading axis is {@code None} stays {@link DynamicDim} — arithmetic over a
   * {@code None} axis is itself {@code None} at run time — rather than degrading to {@link
   * UnresolvedDim}. The runtime guards the {@code None} away before folding (the BERT {@code
   * get_shape_list} idiom), but the static walk sees the unguarded shape. The {@code (24)} member
   * is the guarded arm — the runtime-true fold over the patched {@code [1, 4, 6]} — flowing
   * alongside per the guard-φ.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testProdOverDynamic()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_prod_over_dynamic.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE)),
                TensorType.of(FLOAT_32, 24))));
  }

  /**
   * Probes <a href="https://github.com/wala/ML/issues/746">wala/ML#746</a>: a string-guarded
   * dispatch whose arms return different ranks. Each call site's {@code mode} constant (the keyword
   * at the second site, the materialized default at the first, wala/ML#743) decides its arm, so
   * neither sink sees the other site's member.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testModeGuardDispatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_mode_guard.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_1_FLOAT32)));
    test("tf2_test_mode_guard.py", "consume2", 1, 1, Map.of(2, Set.of(TENSOR_6_FLOAT32)));
  }

  /**
   * Probes <a href="https://github.com/wala/ML/issues/761">wala/ML#761</a>: a guard over a constant
   * instance attribute decides its arm, so the untaken arm's differently-ranked member never
   * reaches the sink.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAttrGuardDispatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_attr_guard.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_1_FLOAT32)));
  }

  /**
   * Probes <a href="https://github.com/wala/ML/issues/762">wala/ML#762</a> driving wala/ML#761: the
   * guard attribute takes its value from an unpassed constructor default, so the arm decision
   * requires the default to bind at the class-instantiation call.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAttrGuardDispatch2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_attr_guard2.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_1_FLOAT32)));
  }

  /**
   * Pins the output shape of {@code tf.gather} at its default axis (wala/ML#815). Gathering rows of
   * a {@code (5000, 8)} table with {@code (2, 256)} indices yields {@code (2, 256, 8)}: the
   * indices' shape indexes the result and each entry is a row of the table.
   *
   * <p>The operation was previously modeled as a pass-through, which reported the table's own
   * shape. That is a rank error rather than an imprecision, so a signature written from it rejects
   * every call.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGatherRank()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_rank.py",
        "consume_gathered",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_256_8_FLOAT32)));
  }

  /**
   * Companion to {@link #testGatherRank} through the Keras backend alias (wala/ML#815), which is
   * the form the corpus uses.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBackendGatherRank()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_rank.py",
        "consume_backend_gathered",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_256_8_FLOAT32)));
  }

  /**
   * Checks that a gathered value composes as an operand rather than only as a sink argument
   * (wala/ML#815). The elementwise consumer reads the gather result's shape and dtype, so the
   * lookup's rank has to survive one hop past the call that produced it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGatherRankThroughElementwiseConsumer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_rank.py",
        "consume_scaled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_256_8_FLOAT32)));
  }

  /**
   * A column sliced out of a parameter drops the indexed axis, so {@code adjacency[:, 0]} over a
   * rank-2 receiver is rank 1 (<a href="https://github.com/wala/ML/issues/824">wala/ML#824</a>).
   * The subscript is inside a function body, where the {@code slice} builtin arrives by lexical
   * read rather than by allocation; recognizing only the allocation left every subscript in a
   * method unparsed, and the unparsed fallback passed the receiver's own shape through.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSlicedIndicesOffParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_direct_indices",
        1,
        1,
        Map.of(2, Set.of(TENSOR_30_INT32)));
  }

  /**
   * The gather one hop past that slice composes the slice's rank-1 shape, giving {@code (30, 16)}
   * (<a href="https://github.com/wala/ML/issues/825">wala/ML#825</a>). The generator-side shape
   * query used to walk the points-to set, which still carries the receiver's allocation — the
   * aliasing the wala/ML#405 pin neutralizes for dataflow state — and composed {@code (30, 2, 16)};
   * a subscript-defined value (and a subscript-fed synthetic parameter, resolved through its
   * callers' frames) now decides before the points-to stage.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGatherOnSlicedIndicesOffParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_direct",
        1,
        1,
        Map.of(2, Set.of(TENSOR_30_16_FLOAT32)));
  }

  /**
   * The same slice one container hop further out, the message-passing idiom. The element of an
   * enumerated sequence now carries its tensor type to the slice, so the index resolves here as it
   * does in the direct form (<a href="https://github.com/wala/ML/issues/826">wala/ML#826</a>).
   * Before that, {@code enumerate} returned its argument, so iterating yielded the sequence's
   * elements and the destructuring read empty fields off one of them.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSlicedIndicesThroughEnumeratedSequence()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_listed_indices",
        1,
        1,
        Map.of(2, Set.of(TENSOR_30_INT32)));
  }

  /**
   * The gather downstream of the enumerated slice composes {@code (30, 16)} like the direct form
   * (<a href="https://github.com/wala/ML/issues/825">wala/ML#825</a>): the index resolves through
   * the enumerated element (wala/ML#826), and the subscript-before-points-to resolution carries it
   * into the gather. The ⊤ fall-through this test used to pin was the loss shape reported in <a
   * href="https://github.com/wala/ML/issues/823">wala/ML#823</a>, whose genuinely-unknown-indices
   * case remains open there.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGatherThroughEnumeratedSequence()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_listed",
        1,
        1,
        Map.of(2, Set.of(TENSOR_30_16_FLOAT32)));
  }

  /**
   * A gather whose table is only partially resolvable (one arm a concrete {@code tf.ones}, one an
   * opaque cast) keeps what the resolvable member proves: the crossed {@code (30, 16)} stands
   * instead of the unresolvable arm poisoning the whole result to ⊤ (<a
   * href="https://github.com/wala/ML/issues/823">wala/ML#823</a>). The opaque arm's own unknown
   * shape stands beside it: the table is read from both of its definitions, where it used to be
   * read from whichever one a walk reached first (<a
   * href="https://github.com/wala/ML/issues/1009">wala/ML#1009</a>). The gather reads its table
   * exactly, so the opaque arm is the read's unknown remainder (<a
   * href="https://github.com/wala/ML/issues/716">wala/ML#716</a>), which the seed carries as the
   * unknown-shape member.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testGatherOverPartialTable()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_partial",
        1,
        1,
        Map.of(2, Set.of(TENSOR_30_16_FLOAT32, TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A slice whose bounds are variables reduces its axis like any other. The discriminator
   * separating a slice construction from a two-dimensional application must not key on the bounds
   * being constants, or this form falls back to passing the receiver's shape through, which is the
   * rank error <a href="https://github.com/wala/ML/issues/824">wala/ML#824</a> removes.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSlicedVariableBoundsOffParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_gather_unresolved_indices.py",
        "consume_variable_bounds",
        1,
        1,
        Map.of(2, Set.of(TENSOR_10_INT32)));
  }

  /**
   * {@code np.transpose} permutes the input's dimensions by the constant {@code axes} and reverses
   * them when {@code axes} is absent; the method form rides the same generator through the
   * ndarray-method field (<a href="https://github.com/wala/ML/issues/835">wala/ML#835</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpTranspose()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType permuted =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(2), new NumericDim(3)));
    TensorType reversed =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(3), new NumericDim(2)));
    TensorType methodForm = new TensorType(FLOAT_32, asList(new NumericDim(3), new NumericDim(2)));

    test("tf2_test_np_transpose.py", "consume_permuted", 1, 1, Map.of(2, Set.of(permuted)));
    test("tf2_test_np_transpose.py", "consume_reversed", 1, 1, Map.of(2, Set.of(reversed)));
    test("tf2_test_np_transpose.py", "consume_method", 1, 1, Map.of(2, Set.of(methodForm)));
  }

  /**
   * The {@code axes} edge forms of {@code np.transpose} (<a
   * href="https://github.com/wala/ML/issues/835">wala/ML#835</a>): a negative entry counts from the
   * end, an explicit {@code None} selects the reversal default, and a permutation the analysis
   * cannot fold degrades to an unresolved size per axis while preserving the rank, since a
   * permutation preserves it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpTransposeAxesEdgeForms()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType negative =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(2), new NumericDim(3)));
    TensorType noneAxes =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(3), new NumericDim(2)));
    TensorType unresolved =
        new TensorType(
            FLOAT_32,
            asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE));

    test("tf2_test_np_transpose.py", "consume_negative", 1, 1, Map.of(2, Set.of(negative)));
    test("tf2_test_np_transpose.py", "consume_none_axes", 1, 1, Map.of(2, Set.of(noneAxes)));
    test("tf2_test_np_transpose.py", "consume_unresolved", 1, 1, Map.of(2, Set.of(unresolved)));

    // A non-literal entry inside the axes tuple is the OTHER unresolvable route: the tuple folds,
    // but not to integers, where `consume_unresolved`'s two-tuple branch never folds to one.
    test(
        "tf2_test_np_transpose.py", "consume_nonliteral_axes", 1, 1, Map.of(2, Set.of(unresolved)));
  }

  /**
   * A mixed {@code axes} points-to set ({@code None} on one branch, a constant permutation on the
   * other) keeps BOTH outcomes: the reversal member joins the permuted one rather than being
   * dropped by the tuple's resolution (<a
   * href="https://github.com/wala/ML/issues/835">wala/ML#835</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpTransposeMixedNoneAxes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType permuted =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(2), new NumericDim(3)));
    TensorType reversed =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(3), new NumericDim(2)));

    test("tf2_test_np_transpose.py", "consume_mixed", 1, 1, Map.of(2, Set.of(permuted, reversed)));
  }

  /**
   * The method form with a positional {@code axes} ({@code c.transpose((1, 0, 2))}): the argument
   * binds to {@code axes} while the input is the RECEIVER, so the result is the receiver's shape
   * permuted, not the axes tuple misread as the input (<a
   * href="https://github.com/wala/ML/issues/835">wala/ML#835</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNdarrayTransposeAxes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType permuted =
        new TensorType(FLOAT_32, asList(new NumericDim(3), new NumericDim(2), new NumericDim(4)));

    test("tf2_test_np_transpose.py", "consume_method_axes", 1, 1, Map.of(2, Set.of(permuted)));
  }

  /**
   * A transpose result consumed by an elementwise op: the op's operand resolution reaches the
   * summary's fresh allocation through producer delegation, so both forms must serve the
   * node-anchored dispatch route as well as the seeded one (the tandem-registration rule; <a
   * href="https://github.com/wala/ML/issues/835">wala/ML#835</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpTransposeChained()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType permuted =
        new TensorType(FLOAT_32, asList(new NumericDim(4), new NumericDim(2), new NumericDim(3)));
    TensorType methodForm = new TensorType(FLOAT_32, asList(new NumericDim(3), new NumericDim(2)));

    test("tf2_test_np_transpose.py", "consume_chained", 1, 1, Map.of(2, Set.of(permuted)));
    test("tf2_test_np_transpose.py", "consume_method_chained", 1, 1, Map.of(2, Set.of(methodForm)));
  }

  /**
   * A slice whose bounds are a constant expression rather than literals no longer reports the
   * SOURCE's extent (wala/ML#841). It previously answered {@code (4096,)} where the slice yields
   * {@code (1024,)}, and now answers an unresolved extent, which is the honest answer rather than
   * the correct one.
   *
   * <p>The distinction matters more than the precision does. A single concrete extent, asserted
   * confidently and wrong, gives a consumer nothing marking it uncertain to defend against, and a
   * declaration written from it rejects the calls the function actually receives. An unresolved
   * extent emits a {@code None} axis, which stays satisfiable.
   *
   * <p>{@link #testSliceLiteralBounds()} is the control and it computes {@code 1024} exactly,
   * shortening the same source to the same length with literal bounds. So the path that computes a
   * slice extent exists and works, and does not cover bounds that are a constant expression.
   * Computing this case rather than degrading it is the remaining half of wala/ML#841; the
   * degradation is the half that stops a program breaking.
   *
   * <p>The degradation target follows {@code sliceExtent}'s convention: slice bounds are Python
   * scalars, so an uncomputable extent over a fixed axis is a fixed runtime size the analysis could
   * not compute, hence {@code Unresolved} rather than {@code Dynamic} (wala/ML#721).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceComputedBounds()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_computed",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1024))));
  }

  /**
   * Control for {@link #testSliceComputedBounds()}: the same shortening written with literals.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceLiteralBounds()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_literal",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1024))));
  }

  /**
   * A full slice constrains nothing, so the source's extent is still the right answer and is
   * carried through rather than degraded (wala/ML#841). This is the arm the degradation must NOT
   * reach: if it does, every {@code x[:]} silently loses its extent.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceFullPreservesExtent()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_full",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 4096))));
  }

  /**
   * Slicing an axis that already carries {@code None}-evidence degrades to {@code Dynamic} rather
   * than {@code Unresolved}: the extent is genuinely {@code None} at run time, not a fixed size the
   * analysis failed to compute (wala/ML#721, wala/ML#841).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceDynamicAxisStaysDynamic()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_dynamic",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UINT_8, asList(DynamicDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * A negative bound counts from the end of the receiver's axis rather than clamping to zero
   * (wala/ML#841).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceNegativeBound()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_negative",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 3072))));
  }

  /**
   * A bound built by addition over configuration constants folds (wala/ML#841).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceAddedBound()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_added",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1024))));
  }

  /**
   * A bound written as {@code int(4096 / 3)} resolves to the truncated 1365 that Python computes
   * (wala/ML#841). The front end folds the quotient to its float, 1365.33..., and the bound reader
   * truncates it toward zero, as {@code int} does (<a
   * href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>).
   *
   * <p>The arithmetic fold's own conservatism, declining an inexact quotient because Python's
   * {@code /} is true division, is not exercised here, and no fixture here does, because forcing it
   * needs an inexact division whose operands the front end cannot fold.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceInexactQuotientTruncates()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_inexact",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1365))));
  }

  /**
   * A bound written as {@code int(-4096 / 3)} truncates toward zero, to -1365, so the slice keeps
   * 2731 elements; the floor -1366 would keep 2730 (<a
   * href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceNegativeInexactQuotientTruncates()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_negative_inexact",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 2731))));
  }

  /**
   * A quotient {@code 4096 / 3} that reaches a bound's {@code int} through a parameter, {@code
   * t[:int(n)]}, truncates to 1365 there (<a
   * href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceParameterInexactQuotientTruncates()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_parameter_inexact",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1365))));
  }

  /**
   * A quotient {@code 4096 / 3} stored in an attribute and read by a bound's {@code int}, {@code
   * t[:int(self.n)]}, truncates to 1365 there (<a
   * href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceAttributeInexactQuotientTruncates()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_slice_computed_bounds.py",
        "consume_attribute_inexact",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(UINT_8, 1365))));
  }

  /**
   * A defaulted parameter of a function that also declares {@code **kwargs} (wala/ML#843). Python's
   * positional defaults apply to the last parameters of the plain positional list, but the parser
   * appends the {@code **kwargs} formal to the same argument array, so locating the defaulted range
   * by counting back from that array's end binds each default to the parameter AFTER the one it
   * owns and leaves the first defaulted parameter with none. That is a wrong constant flowing
   * rather than no constant.
   *
   * <p>This one is the first defaulted parameter, the slot the shift left empty. The three probes
   * use three DIFFERENT shapes so a one-slot shift is visible; a fixture whose defaults shared a
   * value would pass under the defect.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKwargsDefaultsFirst()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_kwargs_defaults.py",
        "consume_first",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * The middle defaulted parameter of the wala/ML#843 witness, which under the defect received its
   * left neighbor's default. Its rank differs from both neighbors, so the shift shows up as a rank
   * change rather than only an extent change.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKwargsDefaultsMiddle()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_kwargs_defaults.py",
        "consume_middle",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 5, 6))));
  }

  /**
   * The last defaulted parameter of the wala/ML#843 witness, the slot immediately before the {@code
   * **kwargs} formal.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKwargsDefaultsLast()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_kwargs_defaults.py",
        "consume_last",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 7))));
  }

  /**
   * The {@code *args} spelling of the wala/ML#843 trap. A vararg formal is appended to the argument
   * array exactly as {@code **kwargs} is, so it inflates the same tally, but the issue left that
   * spelling presumed-equivalent and untested. This pins it instead of presuming it: the sole
   * defaulted parameter sits immediately before the vararg, which is the slot a one-formal
   * overshoot would skip.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testVarargDefaults()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_kwargs_defaults.py",
        "consume_vararg",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 9, 2))));
  }

  /**
   * {@code tf.shape} of a rank-3 tensor is a rank-1 {@code int32} vector of extent 3, the operand's
   * rank (wala/ML#943). Before the {@code Shape} generator the result was a fresh allocation the
   * factory refused, so the parameter read as not a tensor.
   */
  @Test
  public void testShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  /**
   * A subscript of the shape vector is a rank-0 {@code int32} scalar, through the existing
   * subscript pin, once the vector itself has a type (wala/ML#943).
   */
  @Test
  public void testShapeSubscript()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape.py", "g", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * A scalar operand has an empty shape vector: the extent is a concrete zero, which is a different
   * reading from an unknown rank (wala/ML#943). This arm and {@link #testShapeOfUnknownRank()} are
   * separate so that neither can pass for the other.
   */
  @Test
  public void testShapeOfScalar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_shape_scalar.py", "f", 1, 1, Map.of(2, Set.of(TensorType.of(INT_32, 0))));
  }

  /**
   * An operand of unknown rank yields a rank-1 vector whose extent is {@code Unresolved}: the rank
   * is a fixed runtime integer the analysis could not compute, not {@code None}-evidence
   * (wala/ML#721), and never a concrete zero (wala/ML#943).
   */
  @Test
  public void testShapeOfUnknownRank()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_shape_unknown_rank.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * {@code tf.pad} grows each extent by its {@code paddings} row and keeps the input's dtype; a row
   * whose widths are not constants leaves its extent unresolved (wala/ML#1009).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTfPad()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_pad.py",
        "consume_constant",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 5, 6))));
    test(
        "tf2_test_tf_pad.py",
        "consume_unresolved",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(INT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * A parameter fed by a starred subscript, {@code compute_loss(pred, *target[i], i)}: the unpack
   * spreads one {@code (label, bboxes)} pair over {@code label} and {@code bboxes}, so the slice
   * {@code label[:, :, :, :, 0:4]} is of the pair's first array. The caller walk that resolves a
   * subscript-fed parameter aligned {@code label} with the starred argument itself, read the whole
   * pair as a packed tensor, and gave the slice a leading pair axis and the wrong sliced axis.
   */
  @Test
  public void testStarredSubscriptArgument()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_starred_subscript_argument.py",
        "consume_boxes",
        2,
        2,
        Map.of(
            2,
            Set.of(TensorType.of(FLOAT_32, 6, 4, 4, 3, 4), TensorType.of(FLOAT_32, 6, 2, 2, 3, 4)),
            3,
            Set.of(
                TensorType.of(FLOAT_64, 6, 4, 4, 3, 4), TensorType.of(FLOAT_64, 6, 2, 2, 3, 4))));
  }

  /**
   * {@code tf.pad} on an input whose rank is not resolved: {@code paddings} holds one row per input
   * axis, so the result has four axes, the last widened by an unresolved width. An unknown-rank
   * result here reached a shape helper through a split of the padded tensor's last axis.
   */
  @Test
  public void testPadUnknownRankInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pad_unknown_rank.py",
        "consume_padded",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)))));
  }

  /** The same input padded by constant widths keeps the four axes, each extent unresolved. */
  @Test
  public void testPadUnknownRankInputConstantWidths()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pad_unknown_rank.py",
        "consume_padded_constant",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)))));
  }

  /**
   * An input of unresolved rank padded by {@code paddings} rows that grow by {@code append} has a
   * rank that is not known, rather than the literal's row count (wala/ML#1404).
   */
  @Test
  public void testPadUnknownRankInputGrownPaddings()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pad_paddings_grown.py",
        "f",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, null))));
  }

  /**
   * A parameter reached by an input of unresolved rank and by a {@code (2, 3, 4, 5)} one: each
   * member is padded, the unresolved one at the rank the {@code paddings} rows give.
   */
  @Test
  public void testPadMixedRankInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pad_unknown_rank.py",
        "consume_padded_mixed",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 3, 4, 7),
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)))));
  }

  /**
   * One context whose input unions an unresolved-rank member and a {@code (2, 3, 4, 5)} one, as a
   * branch joins them: the known member is padded as before and the unresolved one takes the rank
   * the {@code paddings} rows give, rather than the whole result losing its rank.
   */
  @Test
  public void testPadUnionRankInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_pad_unknown_rank.py",
        "consume_padded_union",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 3, 4, 7),
                new TensorType(
                    FLOAT_32,
                    asList(
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE,
                        UnresolvedDim.INSTANCE)))));
  }

  /**
   * A reshape whose shape is a constant over a list concatenation, {@code tf.constant([4] + [6])}
   * (wala/ML#1062): the constant's value is a list the concatenation model synthesizes, with no
   * literal dimension of its own, so the reader reads it as unresolvable rather than throwing, and
   * the analysis completes.
   */
  @Test
  public void testReshapeConstantConcatShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_constant_concat_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A reshape whose shape list holds an element that may be a list the concatenation model
   * synthesized, which has no literal dimension of its own (wala/ML#1062). The reader reads that
   * element as unresolvable rather than throwing, so the analysis completes: the result keeps the
   * input's dtype, and the shape list's length still fixes its rank, with neither dimension known.
   * Before, the type-feed pass asked for the reshape's rule outside the resolver and the throw
   * aborted the whole analysis.
   */
  @Test
  public void testReshapeNestedShapeElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_nested_shape_element.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, List.of(new SymbolicDim("?"), new SymbolicDim("?"))))));
  }

  /**
   * The matrix round trip of a transformer layer, {@code reshape_to_matrix} and {@code
   * reshape_from_matrix} over shape lists read by a {@code get_shape_list} helper: the layer
   * flattens its rank-3 input to a matrix and reshapes the dense output back with the input's
   * leading dims and the output's width, so the round trip is the identity on {@code (8, 10, 32)}.
   * The helpers' guards, {@code if len(tensor.shape) == 0: return tensor} and {@code if
   * len(orig_shape_list) == 2: return output_tensor}, are infeasible here; their arms returned the
   * matrix {@code (80, 32)} as a second member before the {@code len} fold decided them
   * (wala/ML#1020).
   */
  @Test
  public void testReshapeRoundTrip()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_round_trip.py",
        "consume_round_trip",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 32))));
  }

  /**
   * The same round trip in a layer loop, {@code for one in layers: h = one(h)}: the loop carries
   * each layer's output back as the next input, so the carried value keeps the input's shape at
   * every layer. Before, the matrix leaked through the infeasible arm reached the loop variable's
   * points-to set and every parameter and call result downstream of it, where no guard fold could
   * decide against the rank-heterogeneous union it had itself produced; the value reads now resolve
   * such a union through the callers' arguments, the callees' feasible returns and the phi's arms,
   * deferring to the engine's settlement pass while a read is still converging (wala/ML#1020).
   */
  @Test
  public void testReshapeRoundTripLayerLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_reshape_round_trip.py",
        "consume_layered",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 32))));
  }

  /**
   * The {@code len(...)} fold's operand domain (wala/ML#1020): {@code len(t)} of a tensor is its
   * first extent, {@code 3} for a {@code (3, 5)} tensor, not its rank, so the guard {@code if
   * len(t) == 3:} is taken at run time and its arm must be reached with the tensor. A fold reading
   * the operand as a shape vector would decide the guard against the arm and this pin would find no
   * tensor parameter.
   */
  @Test
  public void testLenGuardOverTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_len_guard_operands.py",
        "consume_a",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 5))));
  }

  /**
   * The same over a list of tensors, {@code len(xs) == 3} for {@code xs = [t, t, t]}: the list's
   * length, not an element's rank or a shape; the arm is taken and its element is reached.
   */
  @Test
  public void testLenGuardOverList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_len_guard_operands.py",
        "consume_b",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 5))));
  }

  /**
   * The same guard over {@code tf.shape(t)}, which IS a shape vector by construction: its {@code
   * len} is the rank, {@code 2}, so {@code if len(tf.shape(t)) == 3:} is decided against its arm
   * and the arm's sink is reached with no tensor. A {@code (0, 0)} pin asserts the sink is present
   * and untyped; it fails with one tensor parameter when the guard is left undecided.
   */
  @Test
  public void testLenGuardOverTfShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_len_guard_operands.py", "consume_d", 0, 0, Map.of());
  }

  /**
   * A dense layer over a stored encoder output (wala/ML#1021): the encoder's round trip returns the
   * exact {@code (8, 10, 32)}, but the dead {@code return output_tensor} arm leaves the flattened
   * {@code (80, 32)} matrix in the points-to set of the stored attribute, of its getter's result
   * and of the dense layer's argument, which the layer's generator read as its input. The dense
   * output is the exact {@code (8, 10, 7)} alone: the generator resolves a rank-heterogeneous
   * argument in the callers' frames, where the attribute read resolves through its writer's stored
   * value and that layer-call result through its callees' feasible returns.
   */
  @Test
  public void testDenseOverStoredEncoderOutput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_stored_output_dense.py",
        "consume_logits",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 7))));
  }

  /**
   * The stored encoder output written from outside the model's own methods too (wala/ML#1021): a
   * helper taking the model as its second parameter stores a rank-2 {@code (5, 32)} under the same
   * attribute that {@code call} stores the rank-3 encoder output under. Both stored values are
   * real, so the dense over the attribute reads both, {@code (8, 10, 7)} and {@code (5, 7)}, and
   * the round trip's dead-arm matrix {@code (80, 7)} still not. A reader resolving the attribute
   * through the writes it finds must find this writer, whose object is neither {@code self} nor the
   * writing function's first parameter, or decline; a reader that scans only first-parameter writes
   * drops the {@code (5, 7)}.
   */
  @Test
  public void testDenseOverStoredOutputWrittenOutside()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_stored_output_outside_writer.py",
        "consume_logits",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 7), TensorType.of(FLOAT_32, 5, 7))));
  }

  /**
   * An {@code np.concatenate} of a {@code float64} and an integral array, each of two elements: an
   * array of NumPy's promoted dtype, {@code float64}. Its extent, 4 at run time, reads as
   * unresolved, since the slices of the array that it joins do not resolve their extents.
   */
  @Test
  public void testNpConcatenatePromotes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate.py",
        "consume_concat",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /** The same arrays with the integral one first: the promotion does not depend on the order. */
  @Test
  public void testNpConcatenatePromotesIntegralFirst()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate.py",
        "consume_int_first",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * A {@code float64} concatenation scaled by a Python float keeps {@code float64}; with the
   * concatenation unmodeled, the float literal alone decided the dtype as {@code float32}.
   */
  @Test
  public void testNpConcatenateScaledByFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate.py",
        "consume_scaled",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * An {@code np.concatenate} of a {@code float32} and an {@code int64} array: NumPy promotes the
   * pair to {@code float64}, the dtype of neither element.
   */
  @Test
  public void testNpConcatenatePromotesToNeitherElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate.py",
        "consume_mixed_widths",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 4))));
  }

  /**
   * {@code np.concatenate} over a list built by {@code append} reads the appended elements' dtype
   * (wala/ML#1323). It read as unknown, which a caller saw when the result's other creator, a
   * {@code tf.cast}, made it join both producers' reads.
   */
  @Test
  public void testNpConcatenateAppendedList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate_appended.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 3), new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * {@code np.concatenate} over a comprehension of the arrays of a batch's picked objects, returned
   * by two return statements, reads the arrays' dtype at the caller (wala/ML#1323).
   */
  @Test
  public void testNpConcatenatePickedList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate_picked.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))))));
  }

  /**
   * {@code np.concatenate} over a list appended a value whose points-to set is empty, {@code
   * json.loads(...)}, keeps an unknown dtype member, since its appended contents are not all of its
   * elements (wala/ML#1323). The caller also reads the {@code int32} the function's own read gives.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1409; once the function's own read includes the
   * unrepresented element, the {@code (?)} member of {@code int32} goes, leaving the unknown one
   * and the {@code tf.cast}'s {@code (3)} of {@code int64}.
   */
  @Test
  public void testNpConcatenateUnmodeledAppend()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate_unmodeled_append.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_64, 3),
                new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)),
                new TensorType(UNKNOWN, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * {@code np.concatenate} over tuple literals in a loop, in a program that may add an element the
   * analysis does not record to any list, keeps its operands' {@code float64}: a tuple cannot gain
   * an element (wala/ML#1510).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1507; once a loop-carried operand with one shape per
   * round stops being enumerated, the leading extents {@code 2} through {@code 34} go, leaving
   * {@code (?, 3)}.
   */
  @Test
  public void testNpConcatenateTupleOpen()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate_tuple_open.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Stream.concat(
                    IntStream.rangeClosed(1, 17).mapToObj(n -> TensorType.of(FLOAT_64, 2 * n, 3)),
                    Stream.of(
                        new TensorType(FLOAT_64, asList(DynamicDim.INSTANCE, new NumericDim(3)))))
                .collect(toSet())));
  }

  /**
   * {@code np.concatenate} over a list extended by a value whose points-to set is empty keeps an
   * unknown dtype member, since an {@code extend} adds elements the list's recorded ones are not
   * (wala/ML#1323).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1409; once the function's own read includes the
   * unrecorded elements, the {@code (?)} member of {@code int32} goes, leaving the unknown one and
   * the {@code tf.cast}'s {@code (3)} of {@code int64}.
   */
  @Test
  public void testNpConcatenateUnmodeledExtend()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_concatenate_unmodeled_extend.py",
        "f",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_64, 3),
                new TensorType(INT_32, asList(UnresolvedDim.INSTANCE)),
                new TensorType(UNKNOWN, asList(UnresolvedDim.INSTANCE)))));
  }

  /**
   * A tensor subscript with {@code np.newaxis} between slices, {@code b[:, np.newaxis, np.newaxis,
   * np.newaxis, :, :]} on a {@code (2, 150, 4)} input: each inserts a size-1 axis, as {@code
   * tf.newaxis} does.
   */
  @Test
  public void testSubscriptNumpyNewaxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_newaxis.py",
        "consume_inner",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 1, 1, 1, 150, 4))));
  }

  /**
   * A shape list built by a comprehension whose element is the conditional {@code dynamic[i] if s
   * is None else s}, read in the function that builds it: the axis the static shape leaves
   * undeclared is the scalar {@code int32} the shape vector's subscript yields, not the Python
   * integer of the other arm and not nothing.
   */
  @Test
  public void testShapeListConditionalComprehensionInline()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_shape_list_conditional_comprehension.py",
        "consume_inline",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /** The same list built by a {@code shape_list} helper and read through its return value. */
  @Test
  public void testShapeListConditionalComprehensionHelper()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_shape_list_conditional_comprehension.py",
        "consume_helper",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /** The helper's list read through tuple unpacking, {@code _, max_len, dmodel = shape_list(x)}. */
  @Test
  public void testShapeListConditionalComprehensionUnpacked()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_shape_list_conditional_comprehension.py",
        "consume_unpacked",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * The element at a declared axis is the Python integer of the other arm at run time. The
   * comprehension's list keeps every element under one key, so the element reads as the union of
   * the arms over every position, which is the tensor arm's type: the integer arm is no tensor and
   * adds nothing. The read was no tensor when nothing in the list was typed.
   */
  @Test
  public void testShapeListConditionalComprehensionStaticAxis()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_shape_list_conditional_comprehension.py",
        "consume_static",
        1,
        1,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /** A {@code tf.repeat} of a {@code (2, 3)} input by a scalar {@code 2} along axis 0. */
  @Test
  public void testRepeatScalarAlongAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_scalar",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /** A {@code tf.repeat} by the constant counts {@code [1, 2, 3]} along axis 1, which sum to 6. */
  @Test
  public void testRepeatCountsAlongAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_counts",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 6))));
  }

  /**
   * A {@code tf.repeat} with no axis flattens its {@code (2, 3)} input, then repeats it 3 times.
   */
  @Test
  public void testRepeatFlattened()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_flat",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 18))));
  }

  /** A {@code tf.repeat} keeps its input's {@code int32} dtype, along a negative axis. */
  @Test
  public void testRepeatKeepsDTypeNegativeAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_int",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 2, 6))));
  }

  /**
   * A {@code tf.repeat} by a runtime tensor of counts: the repeated axis's length is one
   * TensorFlow's static shape reports as {@code None}.
   */
  @Test
  public void testRepeatTensorCounts()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_tensor",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * A {@code tf.repeat} whose supplied axis holds a value the analysis cannot read: it is not the
   * omitted default, so the input is not flattened. Each axis it may be gives a member with the
   * input's rank.
   */
  @Test
  public void testRepeatComputedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_computed_axis",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3), TensorType.of(FLOAT_32, 2, 6))));
  }

  /**
   * A {@code tf.repeat} by a list of counts one of which is a runtime tensor: the repeated axis's
   * length is one TensorFlow's static shape reports as {@code None}.
   */
  @Test
  public void testRepeatCountsWithTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tf_repeat.py",
        "consume_mixed_counts",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * A slice of a returned tuple's element (wala/ML#1153): {@code project}'s {@code mode} is a
   * constant at its call, so its rank-4 return is dead there, but the element's points-to set,
   * which the tuple's field holds, keeps that return's allocation. The slice reads its receiver
   * through the tuple literal instead, in the frame where the call's feasible returns decide, so
   * {@code logits[:, -1, :]} is {@code (2, 1)} alone.
   */
  @Test
  public void testSliceOfReturnedTupleElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tuple_element_dead_arm.py",
        "consume_sliced",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 1))));
  }

  /**
   * A slice of a returned tuple's element read by a subscript the program writes, {@code
   * head.call(x)[0]}, whose index constant the front end boxes differently from a destructuring
   * target's (wala/ML#1153).
   */
  @Test
  public void testSliceOfReturnedTupleSubscript()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tuple_element_dead_arm.py",
        "consume_indexed",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 1))));
  }

  /**
   * A slice of an element of a returned tuple that a concatenation builds, {@code (y,) + (x,)},
   * rather than a tuple display. The analysis allocates that tuple at the {@code +} operation,
   * which is no {@code new} instruction, so the element isn't read through a display, and the slice
   * reads the element's points-to union instead of failing on the missing {@code new}
   * (wala/ML#1153). At run time the slice is {@code (2, 1)} alone: the {@code (1, 3, 1)} member is
   * the dead {@code mode == "flat"} return, which the union keeps because the tuple has no display
   * to read through. A later change that reads an operation-built tuple's positions drops it, and
   * this expectation then narrows, an improvement rather than a regression.
   */
  @Test
  public void testSliceOfConcatenatedTupleElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tuple_concat_element.py",
        "consume_sliced",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 1), TensorType.of(FLOAT_32, 1, 3, 1))));
  }

  /**
   * The head of a tuple whose tail is a slice of another, {@code (outputs[0],) + outputs[1:]} as an
   * attention layer returns it, stays its own after a slice of the tuple (wala/ML#1487): the slice
   * is a tuple of its own, so the attention probabilities in the tail never reach {@code
   * outputs[0]}.
   */
  @Test
  public void testTupleConcatSliceHead()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tuple_concat_slice_head.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_4_FLOAT32)));
  }

  /**
   * A {@code tf.concat} of a value that may be a boolean mask's result, whose batch is
   * data-dependent, or a tensor whose batch is a fixed size the analysis cannot compute, keeps both
   * batches (wala/ML#1501). The axis fill (wala/ML#1382) used to read the second's batch as dynamic
   * because the first's was, losing it.
   */
  @Test
  public void testConcatMixedBatch()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concat_mixed_batch.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, new NumericDim(6))),
                new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(6))))));
  }

  /**
   * A {@code tf.concat} of a value that may have one of three batches with itself: of its nine
   * combinations, only the three whose batches agree can run, so the result is their three shapes
   * rather than unknown (wala/ML#1503).
   */
  @Test
  public void testConcatManyBatches()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concat_many_batches.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 1, 6),
                TensorType.of(FLOAT_32, 2, 6),
                TensorType.of(FLOAT_32, 4, 6))));
  }

  /**
   * A {@code tf.concat} of three elements with five possible batches each has 125 combinations,
   * more than the analysis enumerates, so the elements with several shapes read unknown and so does
   * the result (wala/ML#1503).
   */
  @Test
  public void testConcatOverEnumeration()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concat_over_enumeration.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * {@code np.vstack} over two matrices joins them along their first axis: {@code (6, 3)} of {@code
   * float64} (wala/ML#1159).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackMatrices()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack.py",
        "consume_matrices",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 6, 3))));
  }

  /**
   * {@code np.vstack} folded over a tuple's elements in a loop reads the loop-carried operand,
   * which may hold the call's own result, as unknown rather than enumerating its shapes so far, so
   * the result's leading axis is {@code Dynamic} beside the first element's {@code (50, 1)}, with
   * no sum of the rounds the resolver joined (wala/ML#1507).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack_loop.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 50, 1),
                new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(1))))));
  }

  /**
   * {@code np.vstack} folded over the {@code groups} fields of a tuple of objects in a class
   * method, with tuples of two and three objects: each object's own {@code groups} and a {@code
   * Dynamic} leading axis for the stacked ones, with no sum of the rounds the resolver joined
   * (wala/ML#1507).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackLoopFields()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack_loop_fields.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 50, 1),
                TensorType.of(INT_32, 5, 1),
                new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(1))))));
  }

  /**
   * {@code np.vstack} folded over the {@code groups} of a tuple of observations in a class method
   * that builds a new observation from the result. Enumerating the loop-carried operand added one
   * round's size per evaluation, {@code 100} through {@code 450} and {@code 10} through {@code 45},
   * until the union passed the member-set cap and read unknown rank. Read as unknown, it gives the
   * runtime's {@code (50, 1)}, {@code (100, 1)} and {@code (5, 1)}, a {@code Dynamic} leading axis
   * that covers {@code (15, 1)}, and {@code (10, 1)}, the result of one round: the operand's first
   * read had a single shape, which is enumerated, since only an operand with several shapes is read
   * as unknown when it may hold the call's own result (wala/ML#1507). The {@code (0, 1)} comes from
   * the initializer's {@code groups is None} arm, which the analysis does not prune for the call
   * that passes {@code groups}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackLoopStack()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack_loop_stack.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 50, 1),
                TensorType.of(INT_32, 100, 1),
                TensorType.of(INT_32, 10, 1),
                TensorType.of(INT_32, 5, 1),
                TensorType.of(INT_32, 0, 1),
                new TensorType(INT_32, asList(DynamicDim.INSTANCE, new NumericDim(1))))));
  }

  /**
   * {@code np.vstack} in a helper called twice, the outer call stacking the inner one's result:
   * each call has its own allocation, so the outer operand's two shapes, {@code (5, 1)} and {@code
   * (9, 1)}, are enumerated rather than read as the call's own result, giving {@code (9, 1)} and
   * {@code (13, 1)} (wala/ML#1507).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackNestedCalls()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack_nested_calls.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 9, 1), TensorType.of(FLOAT_64, 13, 1))));
  }

  /**
   * {@code np.hstack} extending a buffer with each chunk read from bytes, then trimming it: the
   * buffer operand may hold the call's own result, and the chunk's shape is unknown, so the stacked
   * extent is unknown, but every round shares the buffer's rank, so the result is a vector with a
   * {@code Dynamic} length rather than a tensor of unknown rank (wala/ML#1507). The trim reads the
   * initial buffer's {@code (2400)} and, for the stacked buffer, {@code (Unresolved)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackBuffer()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_buffer.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_64, asList(DynamicDim.INSTANCE)),
                new TensorType(FLOAT_64, asList(UnresolvedDim.INSTANCE)),
                TensorType.of(FLOAT_64, 2400))));
  }

  /**
   * {@code np.hstack} extending buffers of nine initial sizes with each chunk read from bytes: the
   * buffer operand may hold the call's own result and has more shapes than the combinations the
   * analysis enumerates, but they differ only on the joined axis, so they still fix the result's
   * rank and it is a vector with a {@code Dynamic} length (wala/ML#1507). The consumer reads the
   * {@code data} field, which also holds the initial buffers, so their nine lengths are read too.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackBufferSizes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_buffer_sizes.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(FLOAT_64, asList(DynamicDim.INSTANCE)),
                TensorType.of(FLOAT_64, 10),
                TensorType.of(FLOAT_64, 20),
                TensorType.of(FLOAT_64, 30),
                TensorType.of(FLOAT_64, 40),
                TensorType.of(FLOAT_64, 50),
                TensorType.of(FLOAT_64, 60),
                TensorType.of(FLOAT_64, 70),
                TensorType.of(FLOAT_64, 80),
                TensorType.of(FLOAT_64, 90))));
  }

  /**
   * {@code tf.concat} in a decoding loop that appends each step's token, of a shape the analysis
   * does not know, to the tokens so far: the tokens operand may hold the call's own result, so the
   * stacked extent is unknown, but every round shares the operand's rank and first axis, so the
   * result is {@code (1, Dynamic)} rather than a tensor of unknown rank (wala/ML#1507). The {@code
   * (1, 3)} is the initial tokens, for a loop that runs no rounds.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testConcatDecodeLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_concat_decode_loop.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(INT_32, 1, 3),
                new TensorType(INT_32, asList(new NumericDim(1), DynamicDim.INSTANCE)))));
  }

  /**
   * {@code np.vstack} over two 1-D arrays raises each to a row first: {@code (2, 3)} of {@code
   * float64}, not the {@code (6,)} a concatenation gives (wala/ML#1159).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpVstackRows()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_vstack.py",
        "consume_rows",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 3))));
  }

  /**
   * {@code np.hstack} over two matrices joins them along their second axis: {@code (2, 7)} of
   * {@code float32} (wala/ML#1008).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackMatrices()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_matrices.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 7))));
  }

  /**
   * {@code np.hstack} over two 1-D arrays joins them along their first axis: {@code (5,)} of {@code
   * float64}, not the second axis a matrix is joined along (wala/ML#1008).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackVectors()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_vectors.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 5))));
  }

  /**
   * {@code np.hstack} over a {@code float32} and an {@code int64} matrix promotes their dtypes as
   * NumPy does: {@code (2, 4)} of {@code float64} (wala/ML#1008).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackPromoted()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_promoted.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 4))));
  }

  /**
   * {@code np.hstack} over a scalar and a 1-D array raises the scalar to shape {@code (1,)} first:
   * {@code (3,)} of {@code float64} (wala/ML#1008).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNpHstackScalar()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_np_hstack_scalar.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 3))));
  }

  /**
   * An {@code np.zeros} whose shape argument is a value of unknown kind, here a {@code json.loads}
   * result, has an unknown shape: it may be an {@code int} or a sequence (wala/ML#1159).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testZerosOfUnknownKind()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_shape_kinds.py",
        "consume_unknown",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, null))));
  }

  /**
   * An {@code np.zeros} whose shape argument may be an {@code int} of unknown value or a tensor's
   * static shape has an unknown shape, not rank 1 (wala/ML#1159).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testZerosOfIntOrShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_zeros_shape_kinds.py",
        "consume_int_or_shape",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_64, null))));
  }

  /**
   * {@code tf.image.random_crop} returns a tensor with the shape its {@code size} argument gives
   * and the dtype of the tensor it crops, passed by position (wala/ML#1182).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRandomCrop() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_random_crop.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_3_FLOAT32)));
  }

  /**
   * The same, with {@code value} and {@code size} passed by keyword.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRandomCropKeyword() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_random_crop.py", "consume_keyword", 1, 1, Map.of(2, Set.of(TENSOR_1_2_INT32)));
  }

  /**
   * A crop read through its producer, as {@code tf.transpose} reads its operand, keeps the shape
   * and dtype the crop has: {@code (2, 3, 3)} {@code int32} transposed to {@code (3, 3, 2)} {@code
   * int32}. The read delegates to the crop's node-anchored generator (wala/ML#1182).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRandomCropThroughProducer()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_random_crop.py",
        "consume_transposed",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3, 3, 2))));
  }

  /**
   * A position embedding reshaped to a broadcast shape built from {@code []} by {@code append} in a
   * loop over {@code range(num_dims - 2)} and an {@code extend} keeps the rank of the sum it is
   * added to, so a later reshape infers its {@code -1} (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testPositionBroadcastShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_position_broadcast_shape.py",
        "consume_tags",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 10, 46))));
  }

  /**
   * A shape built from {@code []} by {@code append} in a loop over a range and an {@code extend}
   * with a display reads its elements in order (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 1, 3, 4))));
  }

  /**
   * A loop over a range whose bound folds negative appends nothing (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeEmptyRange()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_empty_range.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_4_FLOAT32)));
  }

  /**
   * A shape read inside the loop that appends to it has no one length, so its read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeReadInLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_read_in_loop.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32))));
  }

  /**
   * A loop that may {@code break} may append fewer times than its range, so its read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeBreak()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_break.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop that may {@code continue} past its {@code append} may append fewer times than its range,
   * so its read declines (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeContinue()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_continue.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop whose body may {@code return} is left other than through its header, so its read
   * declines (wala/ML#1245). The decline is conservative: a return leaves the function, so the
   * reshape after the loop runs only when the loop has finished, but the check takes every exit but
   * the header's as one that may reach a read.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeReturn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_return.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A list allocated in the loop that appends to it is a new list each iteration, so its read
   * declines (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeAllocatedInLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_allocated_in_loop.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * An {@code extend} in a loop may run more than once, so its read declines (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeExtendedInLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_extended_in_loop.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape list an object stores may be appended to by the object's methods, so its read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeEscapes()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_escapes.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape list that an object stores and appends another value to holds an element its counted
   * runs don't, so the read declines (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeAppendedElsewhere()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_appended_elsewhere.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop over a range with a start is not counted by one argument, so its read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeRangeStart()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_range_start.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A stack of tensors appended in a loop over a range reads as it did before shape lists built
   * that way had a length: only a shape argument's read counts the loop (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltTensorStack()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_tensor_stack.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * A shape built by appending a parameter in a loop over a range reads the parameter's value at
   * each position (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeParameterElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_parameter_element.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 3))));
  }

  /**
   * A shape built by appending a tensor in a loop over a range has a dimension at each position
   * whose size the analysis does not compute, as a tensor in a shape display has (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeTensorElement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_tensor_element.py",
        "consume",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE, DynamicDim.INSTANCE)))));
  }

  /**
   * A shape built by appending, once, a value that may be either of two sizes reads one shape per
   * size (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeAmbiguousElementOnce()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_ambiguous_element_once.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2), TensorType.of(FLOAT_32, 3))));
  }

  /**
   * A shape built by appending, twice, a value that may be either of two sizes may hold either at
   * each position as far as the read can tell, which it doesn't enumerate, so it declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeAmbiguousElementTwice()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_ambiguous_element_twice.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop over a range whose bound the analysis can't compute isn't counted, so the read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeUnfoldedCount()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_unfolded_count.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop over a range longer than the read's bound on a shape's length isn't read (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeTooLong()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_too_long.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop over a range and an extension that together pass the read's bound on a shape's length
   * aren't read (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeExtendedTooLong()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_extended_too_long.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A loop over a range whose bound is a sum is counted (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeSumCount()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_sum_count.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 1))));
  }

  /**
   * A loop over a range whose bound is a product is counted (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeProductCount()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_product_count.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 1))));
  }

  /**
   * A loop over a range whose bound is a quotient is counted by the quotient's value
   * (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeQuotientCount()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_quotient_count.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 1))));
  }

  /**
   * A loop over a range whose bound is a global is counted by the global's value (wala/ML#1245).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeGlobalCount()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_global_count.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 1, 1))));
  }

  /**
   * A program that deletes an element by subscript from a list the analysis doesn't see may change
   * any list, so a shape built in a loop isn't read (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeDeletedElsewhere()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_deleted_elsewhere.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape list passed to a program function may be changed by it, so the read declines
   * (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapePassedToFunction()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_passed_to_function.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape appended to in two loops on two branches has runs in no fixed order, so the read
   * declines (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeBranches()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_branches.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape iterated over after it is built is held by the iterator the iteration makes, which the
   * read counts as an escape, so it declines (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeIterated()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_iterated.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape extended by a display that is also used elsewhere isn't read (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeDisplayReused()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_display_reused.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /**
   * A shape list read before it is extended isn't read (wala/ML#1245).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1515; the scalar member is the literal shape pin's
   * reading of the {@code []} display, which ignores the appended elements.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testLoopBuiltShapeReadBeforeExtend()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_loop_built_shape_read_before_extend.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32, TensorType.of(FLOAT_32))));
  }

  /** A {@code -1} placeholder over an input with a dynamic axis is dynamic (wala/ML#1563). */
  @Test
  public void testReshapePlaceholderDynamic()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_reshape_placeholder_dynamic.py",
        "consume_flat",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(DynamicDim.INSTANCE)))));
  }

  /**
   * A {@code -1} placeholder beside a known target axis, over an input with a dynamic axis, is
   * dynamic (wala/ML#1563).
   */
  @Test
  public void testReshapePlaceholderDynamicPair()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_reshape_placeholder_dynamic.py",
        "consume_pair",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_2_FLOAT32)));
  }

  /**
   * The same with the input and {@code shape} passed by keyword and the placeholder last
   * (wala/ML#1563).
   */
  @Test
  public void testReshapePlaceholderDynamicKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_reshape_placeholder_dynamic.py",
        "consume_keyword",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(new NumericDim(2), DynamicDim.INSTANCE)))));
  }

  /**
   * A {@code -1} placeholder over an input whose unknown axes are all unresolved is unresolved
   * (wala/ML#1563).
   */
  @Test
  public void testReshapePlaceholderUnresolved()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_reshape_placeholder_dynamic.py",
        "consume_unresolved",
        1,
        1,
        Map.of(2, Set.of(new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE)))));
  }
}
