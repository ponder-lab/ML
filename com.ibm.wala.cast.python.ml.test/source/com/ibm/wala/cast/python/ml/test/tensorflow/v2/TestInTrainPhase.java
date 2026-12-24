package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Collections.emptyList;
import static java.util.stream.Collectors.toSet;
import static org.junit.Assert.assertEquals;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import java.util.stream.StreamSupport;
import org.junit.Test;

/**
 * {@code tf.keras.backend.in_train_phase} and {@code in_test_phase} call each callable argument,
 * since the phase may select either, so a function reached only through one gets the types it is
 * passed there (<a href="https://github.com/wala/ML/issues/1553">wala/ML#1553</a>).
 */
public class TestInTrainPhase extends AbstractTensorTest {

  /** What the training branch passes {@code consume}: a mean kept over two axes. */
  private static final TensorType TRAINING = TensorType.of(FLOAT_32, 1, 1, 4);

  /** What the inference branch passes {@code consume}. */
  private static final TensorType INFERENCE = TensorType.of(FLOAT_32, 4);

  /** The sink's types when both branches reach it. */
  private static final Map<Integer, Set<TensorType>> BOTH = Map.of(2, Set.of(TRAINING, INFERENCE));

  /** Both branches are called when passed by position. */
  @Test
  public void testInTrainPhase() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase.py", "consume", 1, 1, BOTH);
  }

  /** Both branches are called when passed by keyword. */
  @Test
  public void testInTrainPhaseKeyword()
      throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase_keyword.py", "consume", 1, 1, BOTH);
  }

  /** Both branches are called when one is passed by position and one by keyword. */
  @Test
  public void testInTrainPhaseMixed() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_train_phase_mixed.py", "consume", 1, 1, BOTH);
  }

  /** {@code in_test_phase} calls both branches too. */
  @Test
  public void testInTestPhase() throws ClassHierarchyException, CancelException, IOException {
    test("tf2_test_in_test_phase.py", "consume", 1, 1, BOTH);
  }

  /** The result is what either callable branch returns. */
  @Test
  public void testInTrainPhaseResult()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_in_train_phase_result.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4))));
  }

  /** Given tensors rather than callables, the result is either tensor. */
  @Test
  public void testInTrainPhaseTensors()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_in_train_phase_tensors.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TensorType.of(FLOAT_32, 2, 3), TensorType.of(FLOAT_32, 4))));
  }

  /** Given a variable or a sparse tensor, the result is either argument. */
  @Test
  public void testInTrainPhaseVariable()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_in_train_phase_variable.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TensorType.of(FLOAT_32, 2, 3),
                TensorType.of(FLOAT_32, 2, 3).asSparse(),
                TensorType.of(FLOAT_32, 4))));
  }

  /**
   * Calling a tensor argument dispatches into the tensor's class.
   *
   * <p>TODO: The call should resolve to nothing, since a tensor is not callable (<a
   * href="https://github.com/wala/ML/issues/1555">wala/ML#1555</a>).
   */
  @Test
  public void testInTrainPhaseTensorsCallees()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("Ltensorflow/python/framework/ops/Tensor"),
        callees("tf2_test_in_train_phase_tensors.py"));
  }

  /**
   * Calling a variable or a sparse tensor argument dispatches into its constructor's summary.
   *
   * <p>TODO: The call should resolve to nothing, since neither is callable (<a
   * href="https://github.com/wala/ML/issues/1555">wala/ML#1555</a>).
   */
  @Test
  public void testInTrainPhaseVariableCallees()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of(
            "Ltensorflow/python/framework/ops/Tensor",
            "Ltensorflow/python/ops/variables/Variable",
            "Ltensorflow/python/framework/sparse_tensor/SparseTensor"),
        callees("tf2_test_in_train_phase_variable.py"));
  }

  /**
   * Returns the classes declaring the methods that {@code in_train_phase}'s summary calls in the
   * given fixture.
   *
   * @param file The fixture.
   * @return The names of the callees' declaring classes.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  private Set<String> callees(String file)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH, emptyList(), file);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph cg = builder.makeCallGraph(builder.getOptions());
    return StreamSupport.stream(cg.spliterator(), false)
        .filter(
            n ->
                n.getMethod()
                    .getDeclaringClass()
                    .getName()
                    .toString()
                    .equals("Ltensorflow/functions/in_train_phase"))
        .flatMap(
            n ->
                StreamSupport.stream(
                    ((Iterable<CGNode>) () -> cg.getSuccNodes(n)).spliterator(), false))
        .map(n -> n.getMethod().getDeclaringClass().getName().toString())
        .collect(toSet());
  }
}
