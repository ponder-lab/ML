package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Collections.emptyList;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.modref.PythonModRef;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AbstractFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Iterator;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests the summary of {@code tf.lite.Interpreter} (<a
 * href="https://github.com/wala/ML/issues/1489">wala/ML#1489</a>): the state a program changes
 * through an interpreter, as a mod-ref query over the call graph sees it, and the types of the
 * arrays an interpreter gives a program. Before, the class had no summary, so a call of any of its
 * methods resolved to nothing.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lite/Interpreter">
 *     tf.lite.Interpreter</a>
 */
public class TestTfLiteInterpreter extends AbstractTensorTest {

  /** The interpreter's tensors field, on the instance its constructor allocates. */
  private static final String TENSORS_FIELD =
      "Ltensorflow/lite/python/interpreter/Interpreter@Ltensorflow/functions/Interpreter.tensors";

  /** The interpreter's tensors, the ndarray its constructor allocates. */
  private static final String TENSORS =
      "Lnumpy/ndarray@Ltensorflow/lite/python/interpreter/Interpreter/buffer";

  /** {@code invoke()} changes the interpreter's tensors. */
  @Test
  public void testInvoke() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_invoke.py", "run", TENSORS_FIELD);
  }

  /** {@code set_tensor(index, value)} changes the interpreter's tensors. */
  @Test
  public void testSetTensor() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_set_tensor.py", "set_input", TENSORS_FIELD);
  }

  /** {@code allocate_tensors()} changes the interpreter's tensors. */
  @Test
  public void testAllocateTensors() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_allocate_tensors.py", "allocate", TENSORS_FIELD);
  }

  /** {@code resize_tensor_input(index, size)} changes the interpreter's tensors. */
  @Test
  public void testResizeTensorInput() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_resize_tensor_input.py", "resize", TENSORS_FIELD);
  }

  /** {@code reset_all_variables()} changes the interpreter's tensors. */
  @Test
  public void testResetAllVariables() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_reset_all_variables.py", "reset", TENSORS_FIELD);
  }

  /**
   * The {@code Interpreter} of {@code tflite_runtime.interpreter} is {@code tf.lite.Interpreter}:
   * its {@code invoke()} changes the interpreter's tensors.
   */
  @Test
  public void testRuntimeInvoke() throws ClassHierarchyException, CancelException, IOException {
    this.assertModifies("tf2_test_tflite_runtime_invoke.py", "run", TENSORS_FIELD);
  }

  /**
   * The array {@code tensor(index)()} returns is the interpreter's tensors, which the interpreter's
   * constructor allocates, outside the function that stores into it. A store into a slice of it
   * lowers to a call of the {@code slice} builtin, which writes nothing, so it modifies nothing
   * outside the function.
   */
  // TODO: Expect TENSORS once a slice store is a store (https://github.com/wala/ML/issues/1130).
  @Test
  public void testViewStore() throws ClassHierarchyException, CancelException, IOException {
    Set<String> modified = this.modifiedOutside("tf2_test_tflite_view_store.py", "fill_input");
    assertFalse(modified.toString(), modified.contains(TENSORS));
  }

  /**
   * A store by index into a row of the array {@code tensor(index)()} returns writes the row the
   * subscript allocates, in the function that stores, and not the interpreter's tensors.
   */
  // TODO: Expect TENSORS once a write into an array's element writes the array
  // (https://github.com/wala/ML/issues/1491).
  @Test
  public void testViewRowStore() throws ClassHierarchyException, CancelException, IOException {
    Set<String> modified =
        this.modifiedOutside("tf2_test_tflite_view_row_store.py", "set_input_row");
    assertFalse(modified.toString(), modified.contains(TENSORS));
  }

  /** {@code get_tensor(index)} reads the interpreter's tensors without changing them. */
  @Test
  public void testGetTensorModifiesNothing()
      throws ClassHierarchyException, CancelException, IOException {
    Set<String> modified = this.modifiedOutside("tf2_test_tflite_get_tensor.py", "read_output");
    assertFalse(modified.toString(), modified.contains(TENSORS_FIELD));
  }

  /** {@code get_tensor(index)} returns an ndarray whose shape and dtype the model fixes. */
  @Test
  public void testGetTensorType() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tflite_get_tensor.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /** The array {@code tensor(index)()} returns has a shape and dtype the model fixes. */
  @Test
  public void testViewType() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tflite_view_type.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNKNOWN_SHAPE_UNKNOWN_DTYPE)));
  }

  /** The {@code shape} of a tensor's details is an {@code int32} array of one axis. */
  @Test
  public void testDetailsShape() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_tflite_details_shape.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_UNRESOLVED_INT32)));
  }

  /**
   * Asserts that a function modifies a location allocated outside it.
   *
   * @param file The fixture.
   * @param function The function.
   * @param location The location, as {@link #modifiedOutside} names it.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  private void assertModifies(String file, String function, String location)
      throws ClassHierarchyException, CancelException, IOException {
    Set<String> modified = this.modifiedOutside(file, function);
    assertTrue(function + " modifies " + location + ": " + modified, modified.contains(location));
  }

  /**
   * Runs the analysis on a fixture and collects the locations a function modifies, transitively
   * through its callees, whose object is allocated outside the function and its callees: a change
   * the function makes to state it does not create. Each is named {@code Type@Allocator.field},
   * where the allocator is the class of the method that allocates the object, and the field is
   * omitted for a location that is no named field, such as an element.
   *
   * @param file The fixture.
   * @param function The function.
   * @return The locations.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  private Set<String> modifiedOutside(String file, String function)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH, emptyList(), file);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph cg = builder.makeCallGraph(builder.getOptions());
    Map<CGNode, OrdinalSet<PointerKey>> mod =
        new PythonModRef().computeMod(cg, builder.getPointerAnalysis());

    String signature = "script " + file + "." + function + ".do()LRoot;";
    Set<String> ret = HashSetFactory.make();
    boolean reached = false;
    for (CGNode node : cg) {
      if (!node.getMethod().getSignature().equals(signature)) continue;
      reached = true;
      Set<CGNode> closure = closure(cg, node);
      for (PointerKey key : mod.get(node)) {
        if (!(key instanceof AbstractFieldPointerKey fieldKey)) continue;
        InstanceKey instance = fieldKey.getInstanceKey();
        String field =
            key instanceof InstanceFieldKey named ? "." + named.getField().getName() : "";
        for (Iterator<Pair<CGNode, NewSiteReference>> sites = instance.getCreationSites(cg);
            sites.hasNext(); ) {
          CGNode allocator = sites.next().fst;
          if (closure.contains(allocator)) continue;
          ret.add(
              instance.concreteType().getName()
                  + "@"
                  + allocator.getMethod().getDeclaringClass().getName()
                  + field);
        }
      }
    }
    assertTrue("Function must exist in call graph: " + signature, reached);
    return ret;
  }

  /**
   * The nodes a node reaches in the call graph, itself included.
   *
   * @param cg The call graph.
   * @param node The node.
   * @return The nodes.
   */
  private static Set<CGNode> closure(CallGraph cg, CGNode node) {
    Set<CGNode> ret = HashSetFactory.make();
    Deque<CGNode> work = new ArrayDeque<>();
    work.push(node);
    while (!work.isEmpty()) {
      CGNode next = work.pop();
      if (!ret.add(next)) continue;
      for (Iterator<CGNode> succs = cg.getSuccNodes(next); succs.hasNext(); )
        work.push(succs.next());
    }
    return ret;
  }
}
