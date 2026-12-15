package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static java.util.Collections.emptyList;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.modref.PythonModRef;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.AbstractFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import org.junit.Test;

/**
 * Tests that a store into a subscript whose read is a call of the slice builtin, such as {@code
 * z[1:3] = v}, is a store: a property write marked as a subscript, keyed by the object Python
 * passes to {@code __setitem__} (<a
 * href="https://github.com/wala/ML/issues/1130">wala/ML#1130</a>). Before, it lowered to the read's
 * call with the value as one more argument, which wrote nothing.
 */
public class TestSliceStore extends AbstractTensorTest {

  /** {@code z[1:3] = v} is keyed by the slice object {@code slice(1, 3, None)}. */
  @Test
  public void testSliceStore() throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store.py");
    List<PythonPropertyWrite> writes = store.subscriptWrites();
    assertEquals(writes.toString(), 1, writes.size());
    assertEquals("No read of the slice builtin.", 0, store.sliceBuiltinReads());
    assertEquals("Lslice", store.allocatedType(writes.get(0).getMemberRef()));
    assertEquals(
        Map.of("start", "1", "step", "null", "stop", "3"),
        store.fields(writes.get(0).getMemberRef()));
  }

  /** {@code z[:, 0] = v} is keyed by the tuple of a slice object and the index. */
  @Test
  public void testExtendedSliceStore()
      throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store_extended.py");
    List<PythonPropertyWrite> writes = store.subscriptWrites();
    assertEquals(writes.toString(), 1, writes.size());
    assertEquals("No read of the slice builtin.", 0, store.sliceBuiltinReads());
    int key = writes.get(0).getMemberRef();
    assertEquals("Ltuple", store.allocatedType(key));
    Map<String, String> dims = store.fields(key);
    assertEquals("0", dims.get("1"));
    assertEquals("Lslice", dims.get("0"));
  }

  /** {@code z[[0, 2]] = v} is keyed by the list. */
  @Test
  public void testListKeyStore() throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store_list_key.py");
    List<PythonPropertyWrite> writes = store.subscriptWrites();
    assertEquals(writes.toString(), 1, writes.size());
    assertEquals("No read of the slice builtin.", 0, store.sliceBuiltinReads());
    assertEquals("Llist", store.allocatedType(writes.get(0).getMemberRef()));
  }

  /**
   * {@code z[1:3] += v} reads the slice as a read of {@code z[1:3]} does, by a call of the slice
   * builtin, and stores the result by the slice object {@code slice(1, 3, None)}.
   */
  @Test
  public void testAugmentedSliceStore()
      throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store_augmented.py");
    List<PythonPropertyWrite> writes = store.subscriptWrites();
    assertEquals(writes.toString(), 1, writes.size());
    int key = writes.get(0).getMemberRef();
    assertEquals("Lslice", store.allocatedType(key));
    assertEquals(Map.of("start", "1", "step", "null", "stop", "3"), store.fields(key));
    assertEquals("One read of the slice builtin.", 1, store.sliceBuiltinReads());
    for (SSAInstruction instruction : store.ir().getInstructions())
      if (instruction instanceof PythonPropertyRead read)
        assertFalse("No subscript read: " + read, read.isSubscript());
  }

  /**
   * {@code z[start():3] += v} calls {@code start} once, as Python does, though both its read of the
   * slice and its store read the bound.
   */
  @Test
  public void testAugmentedSliceStoreBoundOnce()
      throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store_augmented_call_bound.py");
    assertEquals(1, store.nameReads("start"));
    assertEquals(1, store.sliceBuiltinReads());
    assertEquals(1, store.subscriptWrites().size());
  }

  /**
   * An augmented store into a slice of a list, {@code l[0:1] += [t]}, adds the elements of the list
   * it computes, the slice's elements and {@code t}, to the list.
   */
  @Test
  public void testAugmentedListSliceStore()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_slice_store_list_augmented.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /** A mod-ref query sees {@code z[1:3] = v} modify the array its caller passes. */
  @Test
  public void testSliceStoreModifies()
      throws ClassHierarchyException, CancelException, IOException {
    Store store = this.store("tf2_test_slice_store.py");
    PointerAnalysis<InstanceKey> pa = store.builder().getPointerAnalysis();
    Set<InstanceKey> arrays = HashSetFactory.make();
    pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(store.node(), 2))
        .forEach(arrays::add);
    assertFalse("The stored array must be known.", arrays.isEmpty());
    boolean modified = false;
    for (PointerKey key : new PythonModRef().computeMod(store.cg(), pa).get(store.node()))
      if (key instanceof AbstractFieldPointerKey field && arrays.contains(field.getInstanceKey()))
        modified = true;
    assertTrue("`store` modifies the array it stores into.", modified);
  }

  /**
   * A store into a slice of a list adds the stored list's elements to the list, so a read of the
   * list holds them as well as the list's own.
   */
  @Test
  public void testListSliceStore() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_slice_store_list.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32, TENSOR_2_2_FLOAT32)));
  }

  /**
   * The analysis of a fixture's {@code store} function: its node and IR, in the call graph the
   * builder made.
   */
  private record Store(
      PythonSSAPropagationCallGraphBuilder builder, CallGraph cg, CGNode node, IR ir, DefUse du) {

    /** The number of reads of the name of the slice builtin, which a slice read calls. */
    int sliceBuiltinReads() {
      return this.nameReads("slice");
    }

    /**
     * The number of reads of a name of an enclosing scope.
     *
     * @param name The name.
     * @return The number of reads.
     */
    int nameReads(String name) {
      int ret = 0;
      for (SSAInstruction instruction : this.ir.getInstructions())
        if (instruction instanceof AstLexicalRead read
            && read.getAccessCount() == 1
            && read.getAccess(0).variableName().equals(name)) ret++;
      return ret;
    }

    /** The writes marked as subscripts, in instruction order. */
    List<PythonPropertyWrite> subscriptWrites() {
      List<PythonPropertyWrite> ret = new ArrayList<>();
      for (SSAInstruction instruction : this.ir.getInstructions())
        if (instruction instanceof PythonPropertyWrite write && write.isSubscript()) ret.add(write);
      return ret;
    }

    /**
     * The type a value's defining allocation allocates.
     *
     * @param vn The value.
     * @return The type's name, or {@code null} when no allocation defines the value.
     */
    String allocatedType(int vn) {
      return this.du.getDef(vn) instanceof SSANewInstruction allocation
          ? allocation.getConcreteType().getName().toString()
          : null;
    }

    /**
     * The fields the body writes into an object it allocates, by their constant names, each as its
     * constant value, or as the type of the allocation defining it.
     *
     * @param vn The object.
     * @return The fields.
     */
    Map<String, String> fields(int vn) {
      SymbolTable symbols = this.ir.getSymbolTable();
      Map<String, String> ret = new TreeMap<>();
      for (SSAInstruction instruction : this.ir.getInstructions())
        if (instruction instanceof PythonPropertyWrite write
            && write.getObjectRef() == vn
            && symbols.isConstant(write.getMemberRef())) {
          int value = write.getValue();
          ret.put(
              String.valueOf(symbols.getConstantValue(write.getMemberRef())),
              symbols.isConstant(value)
                  ? String.valueOf(symbols.getConstantValue(value))
                  : this.allocatedType(value));
        }
      return ret;
    }
  }

  /**
   * Analyzes a fixture and finds its {@code store} function.
   *
   * @param file The fixture.
   * @return The function's analysis.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the fixture cannot be read.
   */
  private Store store(String file) throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH, emptyList(), file);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph cg = builder.makeCallGraph(builder.getOptions());
    String signature = "script " + file + ".store.do()LRoot;";
    for (CGNode node : cg)
      if (node.getMethod().getSignature().equals(signature))
        return new Store(builder, cg, node, node.getIR(), node.getDU());
    throw new AssertionError("`store` must be in the call graph of " + file + ".");
  }
}
