package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.FLOAT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.INT_32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.SCALAR_TENSOR_OF_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_16_28_28_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_1_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_2_RAGGED_INT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_32_28_28_1_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_3_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_4_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_4_8_FLOAT32;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_INT64;
import static com.ibm.wala.cast.python.ml.test.tensorflow.v2.AbstractTensorTest.TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.COMPLEX64;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.util.Util.addPytestEntrypoints;
import static java.util.Arrays.asList;
import static java.util.Collections.emptyList;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.client.TensorGenerator;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.intset.OrdinalSet;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.Test;

/**
 * Cross-cutting analysis-mechanics tests (value numbering, recursion, containers, entrypoints,
 * strictness) without a feature-area home yet, carved from the {@code TestTensorflow2Model}
 * monolith (wala/ML#635); the assertions are verbatim.
 */
public class TestMisc extends AbstractTensorTest {

  @Test
  public void testValueIndex()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_value_index.py",
        "value_index",
        2,
        2,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32), 3, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testValueIndex2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_value_index2.py",
        "value_index",
        2,
        2,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32), 3, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testValueIndex3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_value_index3.py",
        "value_index",
        2,
        2,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32), 3, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testValueIndex4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_value_index4.py",
        "value_index",
        2,
        2,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_FLOAT32), 3, Set.of(SCALAR_TENSOR_OF_FLOAT32)));
  }

  @Test
  public void testTensorList()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tensor_list.py",
        "add",
        2,
        3,
        Map.of(
            2,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32),
            3,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /**
   * {@code add(a, b)} is called only as {@code add(list, list)} where {@code list = [tf.ones([1,
   * 2]), tf.ones([2, 2])]}, so {@code a} and {@code b} are Python lists. {@code a + b} is therefore
   * list concatenation, not a tensor add, so {@code add} has no tensor variables. Before
   * wala/ML#750 the {@code list} operands' allocations were counted as tensor evidence and {@code a
   * + b} was falsely typed as a tensor (the local count was 1); the concatenation is now correctly
   * not a tensor.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testTensorList2()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_tensor_list2.py", "add", 0, 0);
  }

  @Test
  public void testTensorList3()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // `list.append` is modeled (wala/ML#136): both appended tensors reach `add` through the
    // iteration, so each parameter carries the union of the two shapes, as in testTensorList.
    test(
        "tf2_test_tensor_list3.py",
        "add",
        2,
        3,
        Map.of(
            2,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32),
            3,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  @Test
  public void testTensorList4()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_tensor_list4.py", "add", 0, 0);
  }

  @Test
  public void testTensorList5()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // `list(...)` copies its argument's elements: both listed tensors reach `add` through the
    // iteration, so each parameter carries the union of the two shapes, as in testTensorList3.
    test(
        "tf2_test_tensor_list5.py",
        "add",
        2,
        3,
        Map.of(
            2,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32),
            3,
            Set.of(TENSOR_1_2_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /**
   * Keyword-only parameters are modeled as formal parameters (<a
   * href="https://github.com/wala/ML/issues/596">wala/ML#596</a>). {@code f(x, *, y)} is called
   * {@code f(tf.constant(1), y=tf.ones([2, 3]))}; the keyword-only {@code y} must be a formal so
   * the call-site keyword argument binds to it. {@code consume(y)} pins {@code y}'s type, which is
   * therefore {@code (2, 3) float32}. Before the fix, {@code y} had no value number and {@code
   * consume} saw no tensor parameter.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testKwonlyParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_kwonly_param.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * {@code MyModel.call(self, x)} receives {@code x} from {@code model(images)} calls inside {@code
   * train_step} and {@code test_step}. {@code images} comes from iterating {@code train_ds}, {@code
   * valid_ds}, or {@code test_ds} &mdash; all created from mnist data via {@code
   * .astype(np.float32) / 255.0} and {@code [..., tf.newaxis]}, then batched by 32. At runtime
   * {@code x} has shape {@code (32, 28, 28, 1)} dtype {@code float32} (verified by Python assert
   * statements in {@code tensorflow_eager_execution.py}).
   *
   * <p>Note: {@code test_ds} yields mostly {@code (32, 28, 28, 1)} batches plus one trailing
   * partial batch of shape {@code (16, 28, 28, 1)} (since {@code 10000 % 32 == 16}), so the
   * aspirational union for value 3 includes both shapes.
   *
   * <p>The rule-based count is 5 (1 parameter + 4 intermediate layer-call ops {@code conv1}, {@code
   * flatten}, {@code d1}, {@code d2}); after the fix for wala/ML#358 (chained {@code Dense} shape
   * propagation), {@code d1} and {@code d2} are now tracked through the SSA-chain fallback. Counts
   * are source-level &mdash; one per distinct value number, deduplicated across the two calling
   * contexts ({@code train_step}/{@code test_step}; wala/ML#371, Option 2) &mdash; so the count is
   * 4 (parameter plus three registered intermediates) rather than the context-multiplied 8. The
   * residual gap from 4 to the rule-based 5 is one intermediate that still doesn't register; see
   * wala/ML#389.
   *
   * <p>The local count rose from four to five with wala/ML#820: the {@code Conv2D} layer call's
   * result now carries a shape, so it counts as a tensor-typed local where before it carried
   * nothing at all.
   *
   * <p>With the count check passing, the test now fails on value 3's type: actual {@code {(32, 28)
   * float32, (16, 28) float32, (28, 28) float32, ? unknown}} &mdash; a union that contains an
   * over-peeled shape ({@code (32, 28)} / {@code (16, 28)} = batch applied to a peeled {@code
   * (28,)}), the unbatched source shape {@code (28, 28)}, and a ⊤ entry. The {@code float32} dtype
   * on three of the four entries indicates that per-index dtype dispatch routes {@code x_train}'s
   * dtype to slot 0 correctly; what is missing is (a) the shape contribution from the {@code
   * x_train[..., tf.newaxis]} subscript that would add the trailing {@code 1} dim, and (b)
   * suppression of the erroneous over-peel path. The earlier labels-swap symptom (shape {@code
   * (32,)} uint8) described under wala/ML#396 appears to have been resolved by the per-index dtype
   * delegation work landed on this branch; the remaining shape mismatch is shape-only.
   */
  @Test
  public void testEagerExecution()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tensorflow_eager_execution.py",
        "MyModel.call",
        1,
        5,
        Map.of(3, Set.of(TENSOR_32_28_28_1_FLOAT32, TENSOR_16_28_28_1_FLOAT32)));
  }

  /**
   * Regression test for wala/ML#435: a recursive Python function whose return value flows back into
   * itself used to drive {@link
   * com.ibm.wala.cast.python.ml.client.TensorGeneratorFactory#getGenerator(
   * com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable,
   * com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder)} into unbounded recursion
   * via the return-value follow-through and the assignment-graph predecessor walk, ending in {@code
   * StackOverflowError}. The cycle guard added in this PR returns {@code null} when a {@code
   * PointsToSetVariable} is re-encountered along the current call chain. With the cycle guard in
   * place, the recursive call's return value still resolves through its base-case branch — the
   * input {@code tf.constant(1)} (a scalar int32 tensor) flows back to {@code f}'s parameter.
   *
   * <p>The Python test deliberately omits the {@code @tf.function} decorator. Empirically, the
   * regression reproduces without it (verified by reverting the cycle guard locally — this test
   * still SOes), and the decorated form would re-trace the recursive call at runtime and hit
   * Python's recursion limit before the assertions could run. The undecorated form lets {@code
   * python3.10} execute the file to completion with the {@code shape}/{@code dtype} assertions on
   * {@code result} exercised.
   */
  @Test
  public void testRecursiveFunction()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_recursive_function.py", "f", 1, 1, Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Regression test for wala/ML#451 (reproducer 1): a recursive Python function whose only call
   * sites are {@code recursive_fn(5)} (a Python int literal) and {@code recursive_fn(n - 1)} (still
   * a Python int) must not classify its parameter as a tensor. There is no {@code tf.constant}, no
   * decorator, and no tensor anywhere in the program — the analysis should report zero tensor
   * parameters and zero function-local tensor variables.
   */
  @Test
  public void testRecursionIntOnly()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_recursion_int_only.py", "recursive_fn", 0, 0);
  }

  /**
   * Regression test for wala/ML#451 (reproducer 2): a recursive function whose external call site
   * passes a real tensor ({@code recursive_fn(tf.constant(5))}). The parameter {@code n} should be
   * classified as a scalar int32 tensor (the {@code tf.constant} flows through the assignment graph
   * from the caller), and {@code n - 1} inside the body is a tensor binop too — the binop
   * operand-tensor gate in {@link TensorGeneratorFactory} dispatches {@code n - 1} to {@link
   * ElementWiseOperation} because at least one operand ({@code n}) has tensor evidence in its PTS.
   *
   * <p>Tensor-variable count breakdown: {@code vn=2} (parameter) is seen across two analysis
   * contexts (the top-level call and the recursive self-call), and {@code vn=10} ({@code n - 1}) is
   * the binop result in the top-level context. Counts are source-level &mdash; one per distinct
   * value number, deduplicated across calling contexts (wala/ML#371, Option 2) &mdash; so the
   * parameter's two contexts collapse and the count is 2 ({@code vn=2} and {@code vn=10}), not the
   * three {@code (CGNode, vn)} entries the analysis registers.
   *
   * <p>The count rose from two to three when a comparison that only a condition tests was typed
   * (wala/ML#1074): the guard {@code n > 0} on the {@code int32} tensor {@code n} is a scalar
   * {@code bool} tensor, as at run time.
   */
  @Test
  public void testRecursionTensorOnly()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_recursion_tensor_only.py",
        "recursive_fn",
        1,
        3,
        Map.of(2, Set.of(SCALAR_TENSOR_OF_INT32)));
  }

  /**
   * Regression test for <a href="https://github.com/wala/ML/issues/750">wala/ML#750</a>: a Python
   * list concatenation accumulated in a loop ({@code result_array += [on, off]}) is not a tensor.
   * The pattern is vendored from {@code MusicTransformer-tensorflow2.0}'s {@code
   * midi_processor/processor.py} {@code _divide_note}, where {@code on}/{@code off} are plain
   * {@code SplitNote} objects and {@code result_array} is a list. The concatenation's {@code +}
   * binop lands in {@link
   * com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine#getDataflowSources}'s {@code
   * SSABinaryOpInstruction} branch, so it is gated by operand tensor evidence. The loop-carried
   * {@code result_array} is a phi over the initial {@code []} allocation and the previous
   * concatenation, so its {@code list} allocation is reached only through its points-to set, not
   * its own def. Before the fix, the points-to-set tensor-evidence check counted that {@code list}
   * allocation as evidence, so the binop dispatched to {@code ElementWiseOperation} and typed the
   * result as a tensor; that type then fed back through the loop into {@code result_array}, a
   * self-reinforcing false tensor with a {@code TENSORFLOW} origin. {@code _divide_note} must have
   * no tensor variables.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testListConcatNotTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf750_list_concat.py", "_divide_note", 0, 0);
  }

  /**
   * Companion to {@link #testListConcatNotTensor()} for the {@code tuple} arm of the wala/ML#750
   * fix. {@code _divide_note_tuple} accumulates a loop-carried {@code tuple} with {@code
   * result_tuple += (on, off)}. Like the list case, the {@code +} binop is gated by operand tensor
   * evidence, and the loop-carried {@code tuple}'s allocation is reached only through its points-to
   * set. A {@code tuple} concatenation is not a tensor op, so the accumulator's {@code tuple}
   * allocation must not count as tensor evidence and {@code _divide_note_tuple} must have no tensor
   * variables.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testTupleConcatNotTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf750_list_concat.py", "_divide_note_tuple", 0, 0);
  }

  /**
   * Regression test for <a href="https://github.com/wala/ML/issues/653">wala/ML#653</a>: Python
   * list repetition ({@code [0] * 3}) is not a tensor. The {@code *} binop has a {@code list}
   * operand and an {@code int} operand, so it is list repetition (producing a list), not tensor
   * scalar-multiplication. The binop operand-tensor gate must not treat the bare {@code list}
   * operand as tensor evidence, so {@code consume}'s parameter is not classified as a tensor.
   */
  @Test
  public void testListRepetition()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_list_repetition.py", "consume", 0, 0);
  }

  /**
   * A list times a float literal makes no list, since a sequence repeats only by an integer or a
   * bool (<a href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>): the array of the
   * product of a value that may be a list or an array keeps NumPy's float64.
   */
  @Test
  public void testListTimesFloat()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_times_float.py",
        "consume_scaled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * A list times a float literal raises rather than repeating the list (<a
   * href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>), so the first row of the
   * product of a value that may be a list of {@code (2,)} tensors or a {@code (3, 4)} array is the
   * array's alone.
   */
  @Test
  public void testListTimesFloatNoRepetition()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_times_float.py", "consume_first", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT64)));
  }

  /**
   * A list times a tensor is the tensor's multiplication, so the list's elements count, as an
   * array's do (<a href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>): the {@code
   * (2,)} list beside the {@code (3,)} array.
   */
  @Test
  public void testListTimesTensor()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_times_float.py",
        "consume_tensor_scaled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_FLOAT32, TENSOR_3_FLOAT32)));
  }

  /**
   * As {@link #testListTimesFloat}, where the product feeds a constructor that converts its list
   * argument (<a href="https://github.com/wala/ML/issues/1423">wala/ML#1423</a>).
   */
  @Test
  public void testListTimesFloatCycled()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_list_times_float.py",
        "consume_cycled",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT64)));
  }

  /**
   * Regression test for wala/ML#451 (reopen): asserts the underlying PA state that Hybridize's
   * {@code Function.inferPrimitiveParameters} consumes &mdash; specifically, that no primitive
   * {@link ConstantKey} is reachable through the parameter's points-to set when traversed
   * transitively through instance fields. The traversal here mirrors the recursion in {@code
   * Function.containsPrimitive(InstanceKey, ...)}: a {@code ConstantKey} with a non-null value
   * (excluding bools) is "primitive"; an {@link AllocationSiteInNode} or {@link ConcreteTypeKey} is
   * recursively examined through its declared instance fields.
   *
   * <p>The fixture is the same as {@link #testRecursionTensorOnly()} ({@code recursive_fn(tf
   * .constant(5))}). Pre-fix, this assertion failed because {@code tensorflow.xml}'s {@code
   * tf.constant.do} method bound the user's {@code value} argument to the alloc's {@code value}
   * field via {@code <putfield>}, so the field-traversal walk found the user's {@code
   * ConstantKey<Integer:5>} and classified the parameter as primitive even though the alloc IS a
   * tensor producer. The XML now omits that binding (the {@link
   * com.ibm.wala.cast.python.ml.client.Constant} generator reads dtype/shape directly from the
   * call's value-arg PTS rather than from the alloc's field), and a CG-walk fallback in {@code
   * TensorGenerator.getShapesFromShapeArgument} keeps shape inference working for cases like {@code
   * tf.constant([2, 3])} as a shape argument.
   */
  @Test
  public void testRecursionTensorOnlyHasNoPrimitiveInPTS()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(emptyList(), new String[] {"tf2_test_recursion_tensor_only.py"});
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    addPytestEntrypoints(builder);
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);
    engine.performAnalysis(builder);

    String functionSignature = "script tf2_test_recursion_tensor_only.py.recursive_fn.do()LRoot;";
    boolean checkedAtLeastOneContext = false;

    for (CGNode node : CG) {
      if (!node.getMethod().getSignature().equals(functionSignature)) continue;
      // Parameter `n` is at vn=2 (vn=1 is `self`/function object).
      PointerKey paramPK =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, 2);
      OrdinalSet<InstanceKey> pts = builder.getPointerAnalysis().getPointsToSet(paramPK);
      if (pts == null || pts.isEmpty()) continue;
      checkedAtLeastOneContext = true;
      for (InstanceKey ik : pts) {
        Set<InstanceKey> seen = new HashSet<>();
        assertTrue(
            "Parameter `n` of recursive_fn(tf.constant(5)) should not have any primitive"
                + " ConstantKey reachable through PA field traversal in context "
                + node.getContext()
                + " (instance="
                + ik
                + "). This is the underlying state that Hybridize's"
                + " Function.containsPrimitive consumes (wala/ML#451 reopen).",
            !containsPrimitiveByFieldWalk(ik, builder.getPointerAnalysis(), seen));
      }
    }
    assertTrue(
        "Expected to check at least one CGNode/context for recursive_fn with non-empty PTS"
            + " for vn=2; if this assertion fails, the test setup may not have produced any"
            + " analyzable parameter.",
        checkedAtLeastOneContext);
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/618">wala/ML#618</a>: a tensor
   * passed interprocedurally to a callee types the callee's parameter. {@code Model.get_loss}'s
   * {@code real} and {@code pred} receive {@code tf.constant} tensors via {@code train_step}, so
   * both type to {@code (3,)} float32 rather than being missed. With the widened operand walks
   * (wala/ML#739), all three body producers count as tensor locals with their runtime-true shapes:
   * {@code pred - real} and {@code tf.square} at {@code (3,)} and the {@code tf.reduce_mean} result
   * at scalar rank 0.
   */
  @Test
  public void testInterprocTensorParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TensorType t = TensorType.of(FLOAT_32, 3);

    test(
        "tf2_test_interproc_tensor_param.py",
        "Model.get_loss",
        2,
        5,
        Map.of(3, Set.of(t), 4, Set.of(t)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/642">wala/ML#642</a>: a
   * faithful copy of <a href="https://github.com/wala/ML/issues/637">wala/ML#637</a>'s example,
   * {@code tf.constant([1 + 2j, 3 + 4j], dtype=tf.complex64)}. The complex literal ({@code 2j})
   * folds to a {@code PyComplex} whose {@code asInt()} raises a TypeError; before wala/ML#642 that
   * uncaught exception aborted the module's front-end translation and emptied its entrypoint set.
   * The front end now skips folding it, so the constant builds and types {@code consume}'s
   * parameter to complex64. The shape is unknown (⊤) rather than {@code (2,)}: skipping the fold
   * leaves the list elements non-constant, so the size isn't recovered (the integer-valued {@link
   * #testConstantComplex64()} still gets {@code (2,)}).
   *
   * <p>TODO: https://github.com/wala/ML/issues/644; recover the shape.
   */
  @Test
  public void testComplexLiteralEntrypoint()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_complex_literal.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(new TensorType(COMPLEX64, null))));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/640">wala/ML#640</a>: the
   * constant folder evaluates a foldable expression (in an uncalled function) that raises at
   * evaluation time -- here {@code 1 / 0} ({@code ZeroDivisionError}); the original NLPGNN case was
   * a {@code NameError} on a free name. Folding must skip such an eval-time error rather than abort
   * the class hierarchy. If the hierarchy builds, {@code consume}'s parameter types normally to
   * {@code (3,)} int32.
   */
  @Test
  public void testFoldingEvalError()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_folding_eval_error.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_32, 3))));
  }

  @Test
  public void testStrictnessFailure()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_strictness_failure.py",
        "test_strictness",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_RAGGED_INT32)));
  }

  @Test
  public void testNoneDType()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_none_dtype.py", "test_none_dtype", 1, 1, Map.of(2, Set.of(TENSOR_2_FLOAT32)));
  }

  /**
   * Regression guard for <a href="https://github.com/wala/ML/issues/509">wala/ML#509</a>: a
   * user-defined class that happens to define a {@code set_shape} method must not be classified as
   * a tensor by the static analysis. The {@code set_shape} recognition path must restrict pinning
   * to actual tensor types and let non-tensor receivers fall through untouched.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testSetShapeNonTensorReceiver()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_set_shape_non_tensor.py", "consume", 0, 0, Map.of());
  }

  /**
   * A {@code set_shape} whose shape argument is another tensor's {@code shape}, no list or tuple
   * literal, leaves the receiver's type as it flows (wala/ML#1334).
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws IllegalArgumentException if the input fixture is malformed.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testSetShapeFromShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_set_shape_from_shape.py",
        "consume_logits",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4, 3, 3))));
    test(
        "tf2_test_set_shape_from_shape.py",
        "consume_labels",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_2_INT32)));
  }

  /**
   * Regression guard for the {@code @dataclass} half of <a
   * href="https://github.com/wala/ML/issues/205">wala/ML#205</a>: a module containing a {@code
   * @dataclass} definition loads and analyzes without a front-end parse error. The dataclass is
   * defined but unused in the dataflow; {@code f} receives a tensor directly, so its parameter type
   * is recovered iff the module parsed. Companion to {@link #testModule68}/{@link #testModule69},
   * which guard the same for {@code NamedTuple}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testDataclassParse()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_dataclass_parse.py", "f", 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * Verifies tensor types propagate through a user-defined {@code NamedTuple} field (<a
   * href="https://github.com/wala/ML/issues/579">wala/ML#579</a>): a tensor stored in a {@code
   * NamedTuple} field and read back ({@code b = w.tensor}) keeps its {@code (4, 8) float32} type.
   * Unlike {@link #testModule68}/{@link #testModule69} — which only confirm a {@code NamedTuple}
   * <em>definition</em> parses — this exercises actual field dataflow: PEP-526 annotated fields now
   * reach the CAst as ordered field entities (jython3 grammar/AST support), and the synthesized
   * constructor populates them positionally. It is the minimal form of the GCN blocker in
   * wala/ML#570, where {@code GraphConvolution.call} unwraps a {@code GNNInput} {@code NamedTuple}
   * the same way.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNamedTupleFieldRead()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_namedtuple_field.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  @Test
  public void testNamedTupleFieldMatmul()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_namedtuple_field_matmul.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_4_FLOAT32)));
  }

  /**
   * Same as {@link #testNamedTupleFieldRead} but the {@code NamedTuple} base is written as the
   * dotted attribute chain {@code typing.NamedTuple} rather than a bare {@code NamedTuple}. This
   * guards the dotted-base path of {@code PythonConstructorTargetSelector.isPositionalFieldClass}:
   * the front-end must record the full {@code typing.NamedTuple} supertype name (not just the root
   * {@code typing}) for the positional-field synthesis to fire, so the tensor stored in the field
   * and read back ({@code b = w.tensor}) keeps its {@code (4, 8) float32} type. Without the full
   * dotted-name capture the supertype collapses to {@code typing}, {@code isPositionalFieldClass}
   * returns {@code false}, and {@code consume} sees zero tensor parameters (<a
   * href="https://github.com/wala/ML/issues/571">wala/ML#571</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNamedTupleFieldReadDotted()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_namedtuple_field_dotted.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Verifies tensor types propagate through a {@code typing.Tuple}-annotated tuple-of-tensors
   * parameter: a 2-tuple of tensors passed to {@code f} and unpacked ({@code x, y = inputs}) keeps
   * each element's type, so {@code consume(x)} sees {@code (4, 8) float32}. This mirrors the
   * perf-eval corpus's {@code deep_recommenders} {@code CIN.call(self, inputs: Tuple[tf.Tensor,
   * tf.Tensor])} — an {@code @tf.function}-decorated function the Hybridize tool refactors — and is
   * the tuple-parameter analogue of {@link #testNamedTupleFieldRead}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTupleParam()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_tuple_param.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_4_8_FLOAT32)));
  }

  /**
   * Verifies a module-level PEP-526 annotated assignment with a value (`t: tf.Tensor = tf.ones([2,
   * 3])`) declares its target and propagates the value (wala/ML#579). Outside a class body
   * `visitAnnAssign` must declare a simple-name target like `visitAssign` does; otherwise the
   * target is left undeclared. The tensor flows to `consume` as `(2, 3) float32`.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAnnAssignLocal()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_annassign_local.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * Covers the all-numeric {@link TensorType#of} factories (<a
   * href="https://github.com/wala/ML/issues/594">wala/ML#594</a>): the {@code DType} and {@code
   * String} cell-type overloads map {@code int} dimensions to {@link NumericDim}s, equivalent to
   * the explicit-{@code List} construction, and compose with {@link TensorType#asSparse()}.
   */
  @Test
  public void testTensorTypeNumericFactory() {
    assertEquals(
        new TensorType(FLOAT32, asList(new NumericDim(2), new NumericDim(3))),
        TensorType.of(FLOAT32, 2, 3));
    assertEquals(new TensorType(FLOAT_32, asList(new NumericDim(3))), TensorType.of(FLOAT_32, 3));
    assertTrue(TensorType.of(FLOAT32, 2, 2).asSparse().isSparse());
  }

  /**
   * A {@code TypeFeed} carries a shape rule exactly when its kind is {@code TRANSFORM}
   * (wala/ML#905): a rule-less {@code TRANSFORM} feed and a fixed-kind feed carrying a rule are
   * both refused at construction, so a generator cannot declare a rule the transfer would never
   * apply, or a kind the transfer would apply without one.
   */
  @Test
  public void testTypeFeedCarriesRuleExactlyForTransformKind() {
    TensorGenerator.ShapeTransform identity = input -> Set.of(input);
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new TensorGenerator.TypeFeed(TensorGenerator.TypeFeedKind.TRANSFORM, List.of(), null));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new TensorGenerator.TypeFeed(
                TensorGenerator.TypeFeedKind.PASS_THROUGH, List.of(), identity));
    assertEquals(
        identity,
        new TensorGenerator.TypeFeed(TensorGenerator.TypeFeedKind.TRANSFORM, List.of(), identity)
            .transform());
    assertEquals(
        null,
        new TensorGenerator.TypeFeed(TensorGenerator.TypeFeedKind.PASS_THROUGH, List.of())
            .transform());
  }

  /**
   * The {@code Dynamic} half of {@link #testSliceKeepsRankThroughTypeFeed()}. A decoded JPEG has no
   * static extents, so its axes carry run-time {@code None}-evidence and are {@code Dynamic} rather
   * than {@code Unresolved} (<a href="https://github.com/wala/ML/issues/721">wala/ML#721</a>).
   * Slicing it degrades the extents, and the degradation must PRESERVE that distinction rather than
   * flattening both sentinels to one: an axis that was {@code Dynamic} stays {@code Dynamic}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceKeepsDynamicSentinelThroughTypeFeed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_image.py"},
        "driver_image.py",
        "consume_decoded",
        "sidecar_proj",
        1,
        1,
        Map.of(
            2,
            Set.of(
                new TensorType(
                    UINT_8,
                    asList(DynamicDim.INSTANCE, DynamicDim.INSTANCE, DynamicDim.INSTANCE)))));
  }

  /**
   * A {@code tf.slice} whose input is typed only by dataflow keeps its input's RANK (<a
   * href="https://github.com/wala/ML/issues/876">wala/ML#876</a>). An augmentation helper is
   * reached by two paths, directly with a sidecar-typed array and through a distorted random crop
   * whose {@code tf.slice} bounds come from {@code sample_distorted_bounding_box} and so are
   * genuinely dynamic. The crop's extents are correctly unknown, but its RANK is guaranteed, and
   * {@code Slice.getDefaultShapes} already preserves it. The type feed did not: it declared {@code
   * DTYPE_ONLY}, so on the values the feed exists to serve the fed answer was strictly weaker than
   * the computed one and the parameter lost its rank entirely. The union is now rank-homogeneous,
   * and since the feed carries the crop's own rule (wala/ML#905) the chain member also keeps the
   * channel the crop takes in full: {@code (Unresolved, Unresolved, 3)}, not all three degraded.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceKeepsRankThroughTypeFeed()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_image.py"},
        "driver_image.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(UINT_8, 4830, 2900, 3),
                new TensorType(
                    UINT_8,
                    asList(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3))))));
  }

  /**
   * A {@code tf.slice} crop over an input typed only by a sidecar annotation keeps the channel axis
   * it takes in full (<a href="https://github.com/wala/ML/issues/905">wala/ML#905</a>). The crop's
   * bounds are the destructured outputs of {@code sample_distorted_bounding_box}, whose {@code
   * size} is documented as {@code [h, w, -1]}, so the spatial extents are genuinely unknown while
   * the channel survives verbatim: {@code (Unresolved, Unresolved, 3)} uint8. The fixture mirrors
   * the subject's crop form exactly. Before the fix the sink read {@code (Unresolved, Unresolved,
   * Unresolved)}: the annotated shape reaches the crop only through the type feed, whose
   * rank-preserving kind degraded every axis, while the substrate arm that keeps the channel never
   * saw the annotated input at all.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testSliceKeepsFullyTakenAxisOfAnnotatedInput()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_crop_channel.py"},
        "driver_crop_channel.py",
        "consume_crop",
        "sidecar_proj",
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
   * Control for {@link #testSliceKeepsFullyTakenAxisOfAnnotatedInput()}: the crop's own parameter
   * carries the annotation in full, {@code (4830, 2900, 3)} uint8, so a channel that fails to
   * survive the crop failed inside the crop and not on the way in (wala/ML#905). The dtype is part
   * of the assertion so a fix that recovers the axis for the wrong reason cannot pass on the shape
   * alone.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testAnnotatedInputReachesCropParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_crop_channel.py"},
        "driver_crop_channel.py",
        "distorted_random_crop",
        "sidecar_proj",
        1,
        4,
        Map.of(2, Set.of(TensorType.of(UINT_8, 4830, 2900, 3))));
  }

  /**
   * Precondition guard for the parameter-origin stamp in {@code PythonTensorAnalysisEngine}
   * (wala/ML#901): an annotation anchor cannot name a parameter, so the unconditional {@code
   * initOrigins.put(p, {PARAMETER})} there cannot clobber an {@code ANNOTATION}. The anchor
   * resolver matches only variables DEFINED by an SSA instruction, and a parameter is the IR's
   * entry value, defined by none, so {@code driver_param.py}'s entry anchored on {@code
   * transform}'s parameter {@code image} matches nothing (measured: {@code matched=false}, {@code
   * boundCount=0}) and {@code image} stays untyped, leaving {@code transform} with zero tensor
   * parameters.
   *
   * <p>The assertion is a proxy for "the anchor matched nothing": it checks that the parameter is
   * untyped, which holds iff nothing was seeded, EXCEPT in the remote case where a future grammar
   * change lands a match on an implicit pointer key, whose seeding declines with a warning and
   * continues without typing the parameter. Barring that, if the anchor grammar ever gains
   * parameter support this test flips to one tensor parameter and fails, pointing back at the
   * safety comment at that {@code put}, which must then become a merge.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationCannotAnchorOnParameter()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_param.py"},
        "driver_param.py",
        "transform",
        "sidecar_proj",
        0,
        0,
        Map.of());
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/887">wala/ML#887</a>: an entry that
   * binds nothing is reported.
   *
   * <p>The fixture's {@code t} is fully typed by inference, and its sidecar entry restates that
   * same type, so it refines no axis and contributes nothing. The type assertion pins that the
   * entry really is inert rather than quietly applying; the captured warning pins that the analysis
   * now says so. Before this, the two conditions were indistinguishable: a correctly formed entry
   * beside a correct-looking result read as having produced it.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testInertTypeAnnotationIsReported() throws Exception {
    Logger logger = Logger.getLogger(PythonTensorAnalysisEngine.class.getName());
    List<String> warnings = new ArrayList<>();
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            if (record.getLevel().intValue() >= Level.WARNING.intValue())
              warnings.add(record.getMessage());
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      test(
          new String[] {"sidecar_proj/driver_inert.py"},
          "driver_inert.py",
          "consume",
          "sidecar_proj",
          1,
          1,
          Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
    } finally {
      logger.removeHandler(handler);
    }

    assertTrue(
        "Expecting an inert type-annotation entry to be reported (wala/ML#887). Warnings: "
            + warnings,
        warnings.stream()
            .anyMatch(w -> w.contains("driver_inert.py") && w.contains("contributed nothing")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/1058">wala/ML#1058</a>: a constant in a
   * points-to set is declined by the allocation-site lookup without a warning.
   *
   * <p>A Python literal, such as the {@code 4} in {@code shape} or the attribute name of a property
   * read, is an ordinary points-to member, and it has no allocation site, so the lookup's {@code
   * null} for it is the expected answer, not a condition to report. The lookup used to log a
   * warning for every constant it was asked about, and a generator transfer reruns on every
   * re-evaluation, so a whole-program analysis repeated the same line millions of times. The type
   * assertion pins that the result is the one the analysis computed before.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testConstantAllocationLookupIsQuiet() throws Exception {
    Logger logger = Logger.getLogger(Util.class.getName());
    List<String> warnings = new ArrayList<>();
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            if (record.getLevel().intValue() >= Level.WARNING.intValue())
              warnings.add(record.getMessage());
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      test(
          "tf2_test_negative_tuple_subscript.py",
          "consume_positive",
          1,
          1,
          Map.of(2, Set.of(TensorType.of(FLOAT_64, 4))));
    } finally {
      logger.removeHandler(handler);
    }

    assertTrue(
        "Expecting no warning for a constant points-to member (wala/ML#1058). Warnings: "
            + warnings,
        warnings.stream().noneMatch(w -> w.startsWith("Can't extract AllocationSiteInNode")));
  }

  /**
   * Distilled guard for the type-annotation sidecar (<a
   * href="https://github.com/wala/ML/issues/370">wala/ML#370</a>): {@code np.load} is an opaque
   * content-dependent read the analysis cannot type, and the project's {@code ariadne-types.json}
   * supplies {@code (4, 3) float32} for the loaded binding without touching the program. The seeded
   * type flows to the consuming parameter.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarFillsOpaqueLoad()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver.py"},
        "driver.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * The decline direction of {@link #testTypeAnnotationSidecarFillsOpaqueLoad()} (<a
   * href="https://github.com/wala/ML/issues/370">wala/ML#370</a>): the sidecar's {@code (5, 5)}
   * claim disagrees with the inferred {@code (2, 2) float32}, so the annotation is reported and not
   * applied; inference wins wherever it has a type (the fill-only, check-and-report semantics).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarDoesNotOverrideInference()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_conflict.py"},
        "driver_conflict.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 2))));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/810">wala/ML#810</a>: the parameter of a
   * {@code tf.function} with an {@code input_signature} has the signature's static shape inside its
   * body, and the signature's dtype. {@code g1} declares {@code (None, 4)} float32 and is called on
   * an opaque rank-2 value (a list built in a loop); TensorFlow shows {@code g1} the shape {@code
   * (None, 4)}, asserted in the fixture. Nothing reads the declaration today, so the parameter is
   * rankless.
   *
   * <p>TODO: https://github.com/wala/ML/issues/810; remove the expected {@link AssertionError} once
   * it is fixed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test(expected = AssertionError.class)
  public void testInputSignaturePinFirst()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_input_signature_pin_chain.py",
        "consume_first",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_4_FLOAT32)));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/810">wala/ML#810</a>, the chained case:
   * {@code g1} hands its parameter to {@code g2}, which declares the looser {@code (None, None)}.
   * Inside {@code g2} TensorFlow's static shape is {@code (None, None)}, asserted in the fixture,
   * however tight the value {@code g1} passed. So the declaration wins over the caller's rank, and
   * a reader of the declaration that keeps a caller-supplied rank instead would be wrong here.
   *
   * <p>Paired with {@link #testInputSignaturePinSame()}, the same hand-off into a function
   * declaring the same {@code (None, 4)}, which reads {@code (None, 4)}: the pair separates what
   * the declaration decides from what the caller supplied.
   *
   * <p>TODO: https://github.com/wala/ML/issues/810; remove the expected {@link AssertionError} once
   * it is fixed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test(expected = AssertionError.class)
  public void testInputSignaturePinLooser()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_input_signature_pin_chain.py",
        "consume_looser",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_NONE_FLOAT32)));
  }

  /**
   * Control for {@link #testInputSignaturePinLooser()}: the same hand-off from {@code g1} into
   * {@code g3}, which declares the same {@code (None, 4)} and sees {@code (None, 4)} inside its
   * body (wala/ML#810).
   *
   * <p>TODO: https://github.com/wala/ML/issues/810; remove the expected {@link AssertionError} once
   * it is fixed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test(expected = AssertionError.class)
  public void testInputSignaturePinSame()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_input_signature_pin_chain.py",
        "consume_same",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_4_FLOAT32)));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/915">wala/ML#915</a>, with the dtype
   * half of <a href="https://github.com/wala/ML/issues/810">wala/ML#810</a> riding on it. The value
   * handed to {@code g} is a sidecar-annotated {@code (4, 3)} float32 (a {@code tf.constant} of an
   * opaque {@code np.load}); {@code g} declares {@code (None, 3)} float32. Inside {@code g}
   * TensorFlow's static shape is {@code (None, 3)} and the dtype float32, both asserted in the
   * fixture.
   *
   * <p>Blocked today by wala/ML#915: the parameter inherits the annotation's concrete {@code (4,
   * 3)}, tighter than the static shape in the body. The dtype already reads float32 through the
   * annotation, so the wala/ML#915 fix alone flips this test. A declaration reader that then copies
   * the dtype off the pre-solve top member instead of the declaration, the wala/ML#810 dtype
   * defect, turns it red again for a real reason: the shape would be right and the dtype unknown.
   * Fixing that defect means reading the declared dtype, not this test's expectation.
   *
   * <p>Paired with {@link #testInputSignatureSidecarAnnotationApplied()}, which pins that the
   * annotation itself is applied to the value before the hand-off.
   *
   * <p>TODO: https://github.com/wala/ML/issues/915; remove the expected {@link AssertionError} once
   * it is fixed.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test(expected = AssertionError.class)
  public void testInputSignaturePinKeepsDeclaredDtype()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_signature_pin.py"},
        "driver_signature_pin.py",
        "consume_pinned",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_NONE_3_FLOAT32)));
  }

  /**
   * Control for {@link #testInputSignaturePinKeepsDeclaredDtype()}: the sidecar annotation reaches
   * the annotated value itself, {@code (4, 3)} float32, before it is handed to the decorated
   * function.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInputSignatureSidecarAnnotationApplied()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_signature_pin.py"},
        "driver_signature_pin.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * Axis-level refinement of a top placeholder (<a
   * href="https://github.com/wala/ML/issues/771">wala/ML#771</a>): inference holds a
   * both-axes-unknown member for {@code tf.constant} of an opaque {@code np.load}, and the sidecar
   * fills both axes rather than being declined as a conflict.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarRefinesTopInference()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_refine.py"},
        "driver_refine.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * Axis-level refinement of a partially-known member (<a
   * href="https://github.com/wala/ML/issues/771">wala/ML#771</a>): inference knows {@code
   * tf.zeros}' float32 dtype but not its opaque extent; a shape-only sidecar entry fills the dims
   * axis, and the omitted dtype axis does not conflict with the definite inferred one.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarRefinesPartialShape()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_refine.py"},
        "driver_refine.py",
        "consume2",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 3))));
  }

  /**
   * An inferred {@code Unresolved} axis accepts a concrete annotated size (<a
   * href="https://github.com/wala/ML/issues/800">wala/ML#800</a>): the {@code np.unique} inverse
   * infers {@code [Unresolved] int64}, and {@code Unresolved} asserts precisely that the length is
   * a fixed runtime integer the analysis could not compute, which is the fact the annotation
   * supplies (the wala/ML#721 criterion).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarFillsUnresolvedAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_unresolved.py"},
        "driver_unresolved.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 4))));
  }

  /**
   * A {@code Dynamic} axis now ACCEPTS a concrete annotated extent (<a
   * href="https://github.com/wala/ML/issues/888">wala/ML#888</a>). This test previously pinned the
   * opposite, and the reversal is deliberate rather than a relaxation that slipped through.
   *
   * <p>The prior argument was sound and is worth keeping in view: a batch-size-less {@code
   * tf.keras.Input}'s runtime static shape really is {@code [None, 3]}, the fixture asserts it, and
   * {@code Dynamic} is the faithful representation of that per the wala/ML#721 criterion. So the
   * emitted extent is no longer a statement about what the PROGRAM guarantees.
   *
   * <p>What changed is whose fact it is. {@code Dynamic} records that the size is FEED-DEPENDENT,
   * not that it is unknowable, and an author recording the batch size their program is actually run
   * with is supplying a fact about the workload that the analysis cannot reach. The applied member
   * carries {@code ANNOTATION} origin and the entry carries its attribution, which is what keeps a
   * user-supplied extent distinguishable from a derived one.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarRefinesDynamicAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_unresolved.py"},
        "driver_unresolved.py",
        "consume2",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 3))));
  }

  /**
   * Feed-through of an annotation across an {@code np.array} boundary (<a
   * href="https://github.com/wala/ML/issues/772">wala/ML#772</a>): the sidecar types an opaque
   * {@code np.load} inside a helper, and the {@code int64} dtype reaches the {@code np.array}
   * result through {@code NpArray}'s dtype feed rather than dying at the generator-seeded boundary.
   * The result's shape stays unknown: the {@code DTYPE_ONLY} feed borrows only the dtype.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarFeedsThroughNpArray()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_feed.py"},
        "driver_feed.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_INT64)));
  }

  /**
   * The feed's decline leg (<a href="https://github.com/wala/ML/issues/774">wala/ML#774</a>): an
   * explicit {@code dtype} argument overrides the source's dtype at runtime, so when a caller
   * passes one the dtype resolution cannot map, the feed must decline and the result stays soundly
   * both-axes-unknown rather than borrowing the operand's {@code int64}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarFeedDeclinesOnDtypeArgument()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        new String[] {"sidecar_proj/driver_feed.py"},
        "driver_feed.py",
        "consume2",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /**
   * The faithful loader shape for {@link #testTypeAnnotationSidecarFeedsThroughNpArray()} (<a
   * href="https://github.com/wala/ML/issues/772">wala/ML#772</a>): the annotated opaque read is
   * conditionally slice-reassigned inside its method, collected by a list comprehension in a second
   * method, and batched through {@code np.array} behind a method-call boundary. The comprehension
   * trampoline stores each element under the append-contents property (<a
   * href="https://github.com/wala/ML/issues/773">wala/ML#773</a>), so container-element consumers
   * observe comprehension-built elements like append-built ones and the annotated {@code int64}
   * arrives at the parameter.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTypeAnnotationSidecarFeedsThroughLoaderChain()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    // The shape tightened from the unknown floor to the runtime-true (2, 4): the batcher's arity
    // composes from `random.sample`'s literal `k` and the window from the slice contract
    // (wala/ML#851), beside the annotation-fed int64 this test pins.
    test(
        new String[] {"sidecar_proj/driver_feed2.py"},
        "driver_feed2.py",
        "consume",
        "sidecar_proj",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(INT_64, 2, 4))));
  }

  /**
   * Witness for wala/ML#880: the numpy {@code .T} transpose attribute reverses the axes like the
   * {@code transpose} method, rather than collapsing the rank. {@code np.eye(2, 4).T} is {@code (4,
   * 2)}; before the fix the bare property read fell through to the element-read path and resolved
   * to {@code (4,)}.
   */
  @Test
  public void testTransposeAttribute()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_attr.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 4, 2))));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/898">wala/ML#898</a>: a
   * receiver-positioned generator whose seeded type leaves an axis unproven, so the engine requests
   * a type feed. The receiver is named by a sentinel sharing the position channel with real
   * argument indices, and the arity guard cannot screen it, since both sides of the comparison
   * shift together; the walk indexed the use list at -1 and threw rather than degrading.
   *
   * <p>{@link #testTransposeAttribute()} does not reach that path: its receiver resolves fully, and
   * a fully-resolved seed returns before the feed is ever requested. The starred unpacking here is
   * what leaves the extent unproven.
   *
   * <p>What this pins is that the analysis <em>completes</em>. The parameter carries an unknown
   * rank with its dtype intact, which is the degradation the throwing path skipped; recovering the
   * extent through the starred unpacking is a separate matter and not what this guards. Without the
   * fix this test errors rather than fails.
   */
  @Test
  public void testTransposeAttributeUnprovenAxis()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_attr_unproven.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_FLOAT32)));
  }

  /**
   * Round-trip arm of {@link #testTransposeAttribute()} (wala/ML#880): the {@code .T} attribute
   * reads a value produced by another generator, {@code np.transpose(e)}, rather than a direct
   * allocation, exercising the receiver read through a computed base. {@code np.transpose((2, 4))}
   * is {@code (4, 2)} and its {@code .T} is {@code (2, 4)}, the shape the {@code
   * permutation(eye.T).T} driver takes.
   */
  @Test
  public void testTransposeAttributeRoundTrip()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_transpose_attr.py",
        "consume_round_trip",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 4))));
  }

  /**
   * A shape-composing op recovers an operand's rank through a type feed when the operand is typed
   * only in dataflow state that PTS-based resolution cannot see (<a
   * href="https://github.com/wala/ML/issues/877">wala/ML#877</a>). A rank-2 {@code (?, 4)} tensor
   * reaches {@code tf.matmul} through a tuple-unpack, so {@code matmul}'s operand walk finds
   * nothing and its result would floor to unknown rank; the {@code MatMul} type feed replaces that
   * unresolved seed with a synthetic dataflow edge from the operands, composing {@code (?, 4)} with
   * {@code (4, 10)} into {@code (?, 10)}. Before the feed the parameter was unknown-rank float32.
   */
  @Test
  public void testMatMulTypeFeedThroughUnpack()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_tuple_unpack_rank.py",
        "consume",
        1,
        1,
        Map.of(
            2, Set.of(new TensorType(FLOAT_32, asList(new SymbolicDim("?"), new NumericDim(10))))));
  }

  /**
   * A {@code dtype} argument whose value is a test function's PARAMETER, which is the shape that
   * ended a whole project's analysis (<a
   * href="https://github.com/wala/ML/issues/860">wala/ML#860</a>).
   *
   * <p>Under test entrypoints such a function is analysed as a root, so its parameters have no
   * incoming value and resolve to nothing a dtype can be read from. That reached a resolver which
   * raised {@code IllegalStateException}, and since nothing catches it before the analysis returns,
   * ONE unreadable value ended the analysis of everything rather than of that value.
   *
   * <p>Three earlier attempts at this witness failed because all three reconstructed the shape from
   * LIBRARY code. The reachable site was in a test file, so the ingredient none of them had was the
   * entrypoint: a parameter with no caller to supply it. Reading source tells you which shapes
   * exist and not which the analysis reaches under a given configuration.
   *
   * <p>The expectation is a tensor of unknown dtype rather than no result at all. The dtype is
   * unknown because the argument's members cannot be read, which is the state of an argument that
   * was never supplied; the shape is the {@code (4,)} of the {@code np.arange(4)} the {@code
   * astype} preserves (wala/ML#909; it read unknown while {@code np.arange} had no summary). What
   * matters is that the analysis COMPLETES: before the fix this program ended it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testEntrypointParameterDtypeDeclines()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("entrypoint_dtype_test.py", "consume", 1, 1, Map.of(2, Set.of(TensorType.of(UNKNOWN, 4))));
  }

  /**
   * A rank predicate over a statically-known rank folds so only the feasible branch arm survives
   * (<a href="https://github.com/wala/ML/issues/882">wala/ML#882</a>). {@code guarded(x)} wraps
   * {@code tf.expand_dims(x, -1)} in {@code if x.shape.ndims == 2}; called with a rank-2 {@code
   * tf.ones([8, 10])}, the predicate is determinately true, so the result is {@code (8, 10, 1)}
   * alone. Before the fold both arms survived and {@code consume} saw the spurious rank-2 {@code
   * (8, 10)} beside it.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testNdimsFold()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ndims_fold.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_8_10_1_FLOAT32)));
  }

  /**
   * The rank-predicate fold resolves {@code x.shape.ndims} in both directions (<a
   * href="https://github.com/wala/ML/issues/882">wala/ML#882</a>): here {@code guarded} is called
   * with a rank-3 {@code tf.ones([8, 10, 1])}, so {@code x.shape.ndims == 2} is determinately false
   * and the ideal result is {@code (8, 10, 1)} alone. The expand arm is nevertheless not pruned,
   * because its governing branch sits three blocks back — behind the {@code expand_dims} invoke's
   * block split — past the two-level walk in {@code computePhiArmFeasibility}, so {@code consume}
   * still sees the spurious rank-4 {@code (8, 10, 1, 1)} beside {@code (8, 10, 1)}. That is a
   * distinct, pre-existing phi-arm-feasibility limitation, not a gap in the fold: the fold resolves
   * the rank correctly in this direction too, and leaving the arm undecided is an
   * over-approximation rather than a wrong answer. The guard-true direction, where the spurious
   * member sits on the skip arm that does leave directly from the branch block, is pruned and is
   * covered by {@link #testNdimsFold()}.
   *
   * <p>The arm is now left out: the return value's dispatch reads every creator of the returned φ
   * and omits the arms the guard's fold proves untaken (wala/ML#962), so the result is {@code (8,
   * 10, 1)} alone, the reading wala/ML#885 asked for.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testNdimsFoldRank3Control()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_ndims_fold_rank3.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_8_10_1_FLOAT32)));
  }

  /**
   * The rank-predicate fold declines, and keeps both arms, when the rank is not statically known
   * (<a href="https://github.com/wala/ML/issues/882">wala/ML#882</a>). Here {@code guarded}'s
   * argument is drawn from a list of a rank-2 and a rank-3 tensor, so {@code x} carries both ranks
   * and {@code x.shape.ndims} has no single value. The fold reduces the operand's shapes to their
   * common rank and declines on disagreement, so the guard does not fold and both arms survive: the
   * skip arm contributes {@code (8, 10)} and {@code (8, 10, 1)}, and the expand arm contributes
   * {@code (8, 10, 1)} and {@code (8, 10, 1, 1)}. The rank-2 {@code (8, 10)} member is present only
   * because the skip arm was not pruned; its presence pins the soundness property that a
   * not-statically-known rank keeps both arms rather than folding to a picked rank.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testNdimsFoldDeclinesOnUnresolvedRank()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ndims_fold_unresolved.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_8_10_FLOAT32, TENSOR_8_10_1_FLOAT32, TENSOR_8_10_1_1_FLOAT32)));
  }

  /**
   * A rank guard on a value merged from tensors of different ranks has no single rank to decide
   * from, so both of its arms run (<a
   * href="https://github.com/wala/ML/issues/1188">wala/ML#1188</a>). {@code pick}'s {@code x} is a
   * rank-2 {@code tf.ones([2, 2])} on one path and a rank-3 {@code tf.ones([2, 2, 2])} on the
   * other, and {@code if x.shape.rank == 3} replaces it with {@code tf.ones([4, 2])}. The fold
   * finds that {@code x} has more than one creator and declines, so {@code consume} sees the
   * replacement {@code (4, 2)} and both values the guard skips. Before, the fold read only the
   * first creator its walk reached, decided the guard from that one's rank, and dropped an arm that
   * runs.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRankFoldDeclinesOnMergedRanks()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ndims_fold_merged.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_2_FLOAT32, TENSOR_2_2_2_FLOAT32, TENSOR_4_2_FLOAT32)));
  }

  /**
   * A rank guard in a loop whose base is the loop's own φ reads to an end (<a
   * href="https://github.com/wala/ML/issues/1188">wala/ML#1188</a>). The guard governs an arm of a
   * φ that flows back into its own base, so a fold that decided the arms of the φs on the walk back
   * from the base would meet itself again. The loop may run any number of times, so {@code consume}
   * sees both the reshaped {@code (4)} and the original {@code (2, 2)}.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRankFoldInLoop()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ndims_fold_loop.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /**
   * {@link #testRankFoldInLoop()} with the loop in a function called twice, so the guard is read in
   * two contexts (<a href="https://github.com/wala/ML/issues/1188">wala/ML#1188</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRankFoldInLoopFunction()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ndims_fold_loop_function.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_4_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /**
   * {@link #testRankFoldDeclinesOnMergedRanks()} with the two arms of the merge in the other order,
   * which the first-creator read decided the other way (<a
   * href="https://github.com/wala/ML/issues/1188">wala/ML#1188</a>).
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws IllegalArgumentException On illegal argument.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error.
   */
  @Test
  public void testRankFoldDeclinesOnMergedRanksSwapped()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_ndims_fold_merged_swapped.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_2_FLOAT32, TENSOR_2_2_2_FLOAT32, TENSOR_4_2_FLOAT32)));
  }

  /**
   * Captures the sidecar warnings a run raises for one driver, so a test can assert what the
   * analysis SAYS about an entry rather than only what it binds.
   *
   * @param driver The driver module under {@code sidecar_proj}.
   * @param function The sink whose parameter the harness checks.
   * @param expected The expected parameter types.
   * @return The warnings mentioning that driver.
   * @throws Exception On analysis error.
   */
  private List<String> sidecarWarnings(
      String driver, String function, Map<Integer, Set<TensorType>> expected) throws Exception {
    Logger logger = Logger.getLogger(PythonTensorAnalysisEngine.class.getName());
    List<String> warnings = new ArrayList<>();
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            if (record.getLevel().intValue() >= Level.WARNING.intValue()
                && String.valueOf(record.getMessage()).contains(driver))
              warnings.add(record.getMessage());
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      test(
          new String[] {"sidecar_proj/" + driver},
          driver,
          function,
          "sidecar_proj",
          1,
          1,
          expected);
    } finally {
      logger.removeHandler(handler);
    }
    return warnings;
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/890">wala/ML#890</a>: an entry is not
   * judged against a binding that is OVERWRITTEN before the method returns.
   *
   * <p>{@code v} is bound to a string and then to a tensor on the same straight-line path, so the
   * string is not a value {@code v} holds at the end and an entry describing the tensor was never
   * about it. Before this, the entry was judged against both and the string produced a conflict
   * report about a disagreement that says nothing.
   *
   * <p>Paired with {@link #testBranchArmConflictIsReported()}, which is the case that must NOT be
   * filtered. The pair is what makes this a report about overwritten bindings rather than about
   * multiply-bound names generally.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testOverwrittenBindingIsNotJudged() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_rebind.py", "consume_reassigned", Map.of(2, Set.of(TENSOR_4_3_FLOAT32)));
    assertTrue(
        "The overwritten string binding must not be judged against the entry (wala/ML#890)."
            + " Warnings: "
            + warnings,
        warnings.stream().noneMatch(w -> w.contains("reassigned") && w.contains("of string")));
  }

  /**
   * The case {@link #testOverwrittenBindingIsNotJudged()} must not break: a variable assigned in
   * MUTUALLY EXCLUSIVE branches has a terminal binding per arm, so an entry agreeing with one
   * genuinely disagrees with the other and that conflict is a true statement about a reachable path
   * (<a href="https://github.com/wala/ML/issues/890">wala/ML#890</a>).
   *
   * <p>Suppressing it would hide a correct result, and selecting the textually last arm would do so
   * by an accident of how the front end orders them.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testBranchArmConflictIsReported() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_rebind.py",
            "consume_branched",
            // Both arms reach the sink, which is the point: each is a terminal binding of `w`.
            Map.of(2, Set.of(TENSOR_4_3_FLOAT32, TensorType.of(INT_32, 4, 3))));
    assertTrue(
        "A disagreement with a branch arm's terminal binding must keep being reported"
            + " (wala/ML#890). Warnings: "
            + warnings,
        warnings.stream().anyMatch(w -> w.contains("branched") && w.contains("of int32")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/888">wala/ML#888</a>: an annotation's
   * concrete extent refines an axis inference holds as {@code Dynamic}.
   *
   * <p>{@code tf.keras.Input(shape=(4,))} is rank 2 with a feed-dependent leading axis. {@code
   * Dynamic} records that TensorFlow's own static shape reports {@code None} there, which says the
   * size is feed-dependent rather than unknowable, so an author recording what their program is
   * actually run with supplies a fact the analysis cannot reach instead of contradicting one it
   * holds. Before this the entry conflicted and was discarded, leaving the axis open.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testAnnotationRefinesDynamicAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_dynamic_extent.py",
            "consume",
            Map.of(2, Set.of(TensorType.of(FLOAT_32, 8, 4))));
    assertTrue(
        "A concrete extent must refine a Dynamic axis rather than conflicting with it"
            + " (wala/ML#888). Warnings: "
            + warnings,
        warnings.stream()
            .noneMatch(w -> w.contains("driver_dynamic_extent") && w.contains("conflicts")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/1045">wala/ML#1045</a>: an annotation
   * that names one axis still fills another.
   *
   * <p>{@code make}'s leading axis is the length of its argument, a different size at each call,
   * which inference holds as {@code Unresolved} and an author can only name. Its second axis is a
   * count computed from the data, held as {@code Dynamic}, which the entry states as 4. The name
   * asserts no extent, so it keeps the inferred axis; before this it conflicted and the whole entry
   * was discarded, leaving the second axis open.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNamedAnnotationAxisKeepsInferredAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_named_axis.py",
            "consume",
            Map.of(
                2,
                Set.of(
                    new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))))));
    assertTrue(
        "A named axis must not conflict with an Unresolved axis (wala/ML#1045). Warnings: "
            + warnings,
        warnings.stream()
            .noneMatch(w -> w.contains("driver_named_axis") && w.contains("conflicts")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/1043">wala/ML#1043</a>: an annotation's
   * concrete extent fills the axis a {@code -1} reshape leaves as {@code ?}.
   *
   * <p>{@code read} reshapes a flat array whose length inference does not compute into rows of 7,
   * so the row count is {@code ?}. That placeholder says only that the extent was not computed, so
   * an author recording the count their program reads supplies a fact the analysis cannot reach.
   * Before this the entry conflicted and was discarded, leaving the axis open.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testAnnotationFillsReshapePlaceholderAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_reshape_extent.py",
            "consume",
            Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 7))));
    assertTrue(
        "A concrete extent must fill a reshape's `?` axis rather than conflicting with it"
            + " (wala/ML#1043). Warnings: "
            + warnings,
        warnings.stream()
            .noneMatch(w -> w.contains("driver_reshape_extent") && w.contains("conflicts")));
  }

  /**
   * A named entry axis keeps the {@code ?} a {@code -1} reshape leaves (<a
   * href="https://github.com/wala/ML/issues/1043">wala/ML#1043</a>, with the <a
   * href="https://github.com/wala/ML/issues/1045">wala/ML#1045</a> rule).
   *
   * <p>{@code read_named}'s entry names the row count and states the 7 inference already holds, so
   * it refines nothing and is reported inert rather than in conflict.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNamedAnnotationAxisKeepsReshapePlaceholderAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_reshape_extent.py",
            "consume_named",
            Map.of(
                2,
                Set.of(new TensorType(FLOAT_32, asList(new SymbolicDim("?"), new NumericDim(7))))));
    assertTrue(
        "A named axis must keep a reshape's `?` axis rather than conflicting with it"
            + " (wala/ML#1043). Warnings: "
            + warnings,
        warnings.stream()
            .anyMatch(w -> w.contains("read_named") && w.contains("contributed nothing")));
    assertTrue(
        "A named axis must keep a reshape's `?` axis rather than conflicting with it"
            + " (wala/ML#1043). Warnings: "
            + warnings,
        warnings.stream().noneMatch(w -> w.contains("read_named") && w.contains("conflicts")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/1506">wala/ML#1506</a>: an annotation
   * that names an axis the analysis resolves to a different number at each call still fills another
   * axis.
   *
   * <p>{@code make} is called with a batch of 10 and a batch of 1, so the analysis holds its
   * leading axis as 10 and as 1, and the entry, covering both calls, names it. Before this the name
   * conflicted with each number and the whole entry was discarded, leaving the second axis open.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNamedAnnotationAxisKeepsVaryingNumericAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_named_batch.py",
            "consume",
            Map.of(2, Set.of(TensorType.of(FLOAT_32, 10, 4), TensorType.of(FLOAT_32, 1, 4))));
    assertTrue(
        "A named axis must not conflict with an axis whose extent differs between calls"
            + " (wala/ML#1506). Warnings: "
            + warnings,
        warnings.stream()
            .noneMatch(w -> w.contains("driver_named_batch") && w.contains("conflicts")));
  }

  /**
   * A named entry axis still conflicts with an axis the analysis holds as one fixed number (<a
   * href="https://github.com/wala/ML/issues/1506">wala/ML#1506</a>, keeping the <a
   * href="https://github.com/wala/ML/issues/1045">wala/ML#1045</a> rule).
   *
   * <p>{@code make} is only called with a batch of 10. A name says the size changes from call to
   * call, which the one size the analysis holds contradicts, so the entry is reported in conflict
   * and not applied. The second axis is the module global {@code depth}, a fixed size the analysis
   * can't compute, so it is unresolved (wala/ML#1565).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNamedAnnotationAxisConflictsWithFixedNumericAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_fixed_batch.py",
            "consume",
            Map.of(
                2,
                Set.of(
                    new TensorType(FLOAT_32, asList(new NumericDim(10), UnresolvedDim.INSTANCE)))));
    assertTrue(
        "A named axis must still conflict with an axis held as one fixed number (wala/ML#1506)."
            + " Warnings: "
            + warnings,
        warnings.stream()
            .anyMatch(w -> w.contains("driver_fixed_batch") && w.contains("conflicts")));
  }

  /**
   * A named entry axis keeps a number when the other binding's extent there is {@code Unresolved}
   * (<a href="https://github.com/wala/ML/issues/1506">wala/ML#1506</a>).
   *
   * <p>{@code make} is called with a batch of 10 and with a length the analysis cannot compute.
   * {@code Unresolved} is a fixed size that may or may not be 10 (wala/ML#721), so nothing shows
   * the axis is one fixed size, and the entry applies at both calls: the name keeps each batch and
   * the entry fills the second axis.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNamedAnnotationAxisKeepsNumericBesideUnresolvedAxis() throws Exception {
    List<String> warnings =
        sidecarWarnings(
            "driver_unresolved_batch.py",
            "consume",
            Map.of(
                2,
                Set.of(
                    TensorType.of(FLOAT_32, 10, 4),
                    new TensorType(FLOAT_32, asList(UnresolvedDim.INSTANCE, new NumericDim(4))))));
    assertTrue(
        "A named axis must not conflict with a number beside an Unresolved extent"
            + " (wala/ML#1506). Warnings: "
            + warnings,
        warnings.stream()
            .noneMatch(w -> w.contains("driver_unresolved_batch") && w.contains("conflicts")));
  }

  /**
   * Witness for <a href="https://github.com/wala/ML/issues/1046">wala/ML#1046</a>: an annotation on
   * a binding its function returns reaches the caller.
   *
   * <p>The entry fills {@code make}'s {@code x}. The caller's {@code out} holds the same array, but
   * it is seeded on its own from the {@code np.zeros} that created it, so before this the caller
   * read the unfilled type beside the filled one. The leading axis is each label array's length, 3
   * or 2 (<a href="https://github.com/wala/ML/issues/1254">wala/ML#1254</a>).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testAnnotationOnReturnedBindingReachesCaller() throws Exception {
    sidecarWarnings(
        "driver_returned_binding.py",
        "consume",
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 3, 4), TensorType.of(FLOAT_32, 2, 4))));
  }

  /**
   * A numpy array's shape and dtype are read from its construction, and a transpose preserves both.
   * The controls that localise <a href="https://github.com/wala/ML/issues/910">wala/ML#910</a> to
   * one call rather than to the chain around it.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNumpyConstructionAndTransposeKeepShape() throws Exception {
    test(
        "tf2_test_numpy_binop_shape.py",
        "consume_eye",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 20))));
    test(
        "tf2_test_numpy_binop_shape.py",
        "consume_eye_t",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 20, 2))));
  }

  /**
   * An elementwise operation preserves its operands' shape. This is the control that exonerates the
   * binary operators: they were originally accused of dropping the shape, and what they were
   * actually doing was propagating a rankless operand correctly.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testNumpyElementwiseSumPreservesShape() throws Exception {
    test(
        "tf2_test_numpy_binop_shape.py",
        "consume_operand",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 20))));
  }

  /**
   * A permutation returns an array of exactly its input's shape and dtype, permuted along the first
   * axis, so both are preserved. The argument here is a transpose result whose points-to set is
   * empty, so the shape and dtype are recovered from the caller's frame (wala/ML#910).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testRandomStatePermutationKeepsShapeAndDType() throws Exception {
    test(
        "tf2_test_numpy_binop_shape.py",
        "consume_perm",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 20, 2))));
  }

  /**
   * Everything downstream of the permutation inherits the recovered shape and dtype, which is how a
   * single modelled call keeps a parameter well typed several operations later (wala/ML#910).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testValuesDownstreamOfPermutationKeepShape() throws Exception {
    test(
        "tf2_test_numpy_binop_shape.py",
        "consume_sum",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 20))));
  }

  /**
   * The positive control for the starred-unpack chain: {@code rng.uniform(size=logits_shape)} reads
   * the tuple local through the {@code size=} keyword, not a starred unpack, so both its shape and
   * its NumPy-default {@code float64} dtype resolve. The starred-eye tests below share this frame,
   * so this pins that the surrounding machinery works here (wala/ML#910).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testStarredUniformSize() throws Exception {
    test(
        "tf2_test_permutation_starred.py",
        "consume_uniform_size",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_64, 2, 20))));
  }

  /**
   * {@code np.eye(*logits_shape)} unpacks a tuple local into {@code N} and {@code M}, so the shape
   * resolves to {@code (2, 20)} rather than flooring to ⊤ (wala/ML#910). The dtype is ⊤ by design,
   * not float64: a starred unpack could in principle supply the {@code dtype} positional, so its
   * absence is indeterminate and the API default is not asserted (wala/ML#865). The dtype loss is
   * invisible in the corpus idiom, where a downstream {@code .astype} pins it.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testStarredEye() throws Exception {
    test(
        "tf2_test_permutation_starred.py",
        "consume_eye_starred",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, asList(new NumericDim(2), new NumericDim(20))))));
  }

  /**
   * The transpose of the starred eye keeps the recovered shape, swapping axes to {@code (20, 2)}
   * (wala/ML#910). The dtype stays ⊤ for the reason in {@link #testStarredEye()}.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testStarredEyeTranspose() throws Exception {
    test(
        "tf2_test_permutation_starred.py",
        "consume_eye_starred_t",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, asList(new NumericDim(20), new NumericDim(2))))));
  }

  /**
   * The permutation of the starred eye's transpose keeps the recovered shape {@code (20, 2)}: the
   * permutation reads its overlay-resolved argument in the caller's frame (wala/ML#910), and the
   * shape now flows the whole chain np.eye(*shape) &rarr; transpose &rarr; permutation. This is the
   * corpus construct, reproduced faithfully — the literal-dimension form does not exercise the
   * starred-unpack loss. The dtype stays ⊤ for the reason in {@link #testStarredEye()}.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testStarredPermutation() throws Exception {
    test(
        "tf2_test_permutation_starred.py",
        "consume_perm_starred",
        1,
        1,
        Map.of(2, Set.of(new TensorType(UNKNOWN, asList(new NumericDim(20), new NumericDim(2))))));
  }

  /**
   * A script that hands its {@code main} to {@code fire.Fire} has {@code main} called, with its
   * parameter at its default, so the tensor {@code main} passes on is typed (wala/ML#1336).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testFireMain() throws Exception {
    test("tf2_test_fire_main.py", "consume", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * The arm a flag that {@code fire.Fire} binds selects is reached, though the flag's default does
   * not select it: the command line may pass the flag, so no guard is decided from its default (<a
   * href="https://github.com/wala/ML/issues/1498">wala/ML#1498</a>).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testFireFlagArm() throws Exception {
    test("tf2_test_fire_flag.py", "consume_records", 1, 1, Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * The arm the flag's default selects is reached as well.
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testFireFlagDefaultArm() throws Exception {
    test("tf2_test_fire_flag.py", "consume_slices", 1, 1, Map.of(2, Set.of(TENSOR_4_FLOAT32)));
  }

  /**
   * What a component that {@code fire.Fire} runs returns from the arm its flag selects reaches the
   * caller, though the flag's default does not select that arm: no return is pruned on the default
   * either (<a href="https://github.com/wala/ML/issues/1498">wala/ML#1498</a>).
   *
   * @throws Exception On analysis error.
   */
  @Test
  public void testFireFlagReturn() throws Exception {
    test(
        "tf2_test_fire_flag_return.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32, TENSOR_4_FLOAT32)));
  }
}
