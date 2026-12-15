package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Collections.emptyList;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.modref.PythonModRef;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AbstractFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a store into a view of an array, an element read by an index or a slice, which shares
 * the array's memory, is a store into the array, as a mod-ref query sees it (<a
 * href="https://github.com/wala/ML/issues/1491">wala/ML#1491</a>). Before, the element the read
 * allocates was all the store wrote, so a function storing into an element of an array its caller
 * passes read as changing nothing outside it.
 */
public class TestViewWrites extends AbstractTensorTest {

  /** A store into an element of an array, {@code a[0]}, writes the array. */
  @Test
  public void testElementStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_element_store.py"));
  }

  /** A store into a slice of an array, {@code a[1:3]}, writes the array. */
  @Test
  public void testSliceStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_slice_store.py"));
  }

  /**
   * A store into a slice of an element of an array, {@code row = a[0]; row[1:3] = v}, writes the
   * array: the store is keyed by a slice object (wala/ML#1130), and the element is a view of the
   * array.
   */
  @Test
  public void testSliceIntoViewStore()
      throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_slice_into_view_store.py"));
  }

  /** A store into an element of an element of an array writes the array. */
  @Test
  public void testNestedStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_nested_store.py"));
  }

  /**
   * A store into an array read by a list of indices, {@code a[[0, 1]]}, a copy, writes no more than
   * the copy, but the read lowers to the call the slice {@code a[0:1]} lowers to, so it reads as a
   * view.
   */
  // TODO: Expect no modification once a subscript by a list literal is no slice
  // (https://github.com/wala/ML/issues/1492).
  @Test
  public void testCopyStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_copy_store.py"));
  }

  /** A store into an element read by an integer index held in a variable writes the array. */
  @Test
  public void testVariableIndexStore()
      throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_variable_index_store.py"));
  }

  /**
   * A store into an element read by the index {@code np.argmax} returns, whose points-to set is
   * empty, writes the array.
   */
  @Test
  public void testArgmaxIndexStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_argmax_index_store.py"));
  }

  /**
   * A store into an element read by the index {@code random.randrange} returns, whose points-to set
   * is empty, writes the array.
   */
  @Test
  public void testRandrangeIndexStore()
      throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_randrange_index_store.py"));
  }

  /**
   * A store into an element read by the scalar {@code np.random.randint} returns, a rank-0 index of
   * the type an index array has, writes the array.
   */
  @Test
  public void testRandintIndexStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_randint_index_store.py"));
  }

  /**
   * A store into an array read by an array of indices of rank one, a copy, does not write the array
   * (wala/ML#1493).
   */
  @Test
  public void testArrayIndexStore() throws ClassHierarchyException, CancelException, IOException {
    assertFalse(this.modifiesArgument("tf2_test_view_array_index_store.py"));
  }

  /**
   * A store into an array read by a boolean mask, which has the array's rank, a copy, does not
   * write the array (wala/ML#1493).
   */
  @Test
  public void testMaskStore() throws ClassHierarchyException, CancelException, IOException {
    assertFalse(this.modifiesArgument("tf2_test_view_mask_store.py"));
  }

  /**
   * A store into an array read by an index whose rank the analysis cannot resolve is taken for a
   * store into the array, since the index may be one that selects a row (wala/ML#1493).
   */
  @Test
  public void testUnresolvedIndexStore()
      throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_unresolved_index_store.py"));
  }

  /** A store into an array by an array of indices, {@code a[idx] = v}, writes the array. */
  @Test
  public void testArrayIndexDirectStore()
      throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_array_index_direct_store.py"));
  }

  /** A store into an array by a boolean mask, {@code a[mask] = v}, writes the array. */
  @Test
  public void testMaskDirectStore() throws ClassHierarchyException, CancelException, IOException {
    assertTrue(this.modifiesArgument("tf2_test_view_mask_direct_store.py"));
  }

  /** A store into the result of arithmetic over an array, a new array, does not. */
  @Test
  public void testArithmeticStore() throws ClassHierarchyException, CancelException, IOException {
    assertFalse(this.modifiesArgument("tf2_test_view_arithmetic_store.py"));
  }

  /**
   * Whether a fixture's {@code store} function modifies, transitively through its callees, a
   * location of the array its caller passes it, as a mod-ref query sees it.
   *
   * @param file The fixture.
   * @return {@code true} iff it does.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the fixture cannot be read.
   */
  private boolean modifiesArgument(String file)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH, emptyList(), file);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph cg = builder.makeCallGraph(builder.getOptions());
    // The engine retracts the bases of the reads it proves copies (wala/ML#1493).
    engine.performAnalysis(builder);
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    String signature = "script " + file + ".store.do()LRoot;";
    for (CGNode node : cg) {
      if (!node.getMethod().getSignature().equals(signature)) continue;
      Set<InstanceKey> arrays = HashSetFactory.make();
      pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)).forEach(arrays::add);
      assertFalse("The array the caller passes must be known.", arrays.isEmpty());
      for (PointerKey key : new PythonModRef().computeMod(cg, pa).get(node))
        if (key instanceof AbstractFieldPointerKey field && arrays.contains(field.getInstanceKey()))
          return true;
      return false;
    }
    throw new AssertionError("`store` must be in the call graph of " + file + ".");
  }
}
