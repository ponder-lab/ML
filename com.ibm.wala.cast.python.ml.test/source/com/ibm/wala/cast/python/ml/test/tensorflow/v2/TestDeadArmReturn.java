package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A return a constant flag rules out, on {@code tf2_test_dead_arm_return.py} (<a
 * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). The helper returns {@code
 * (outputs, loss_func)} when its flag is true and {@code outputs} otherwise, and its only call
 * passes {@code True}, so the call's result is the first return's tuple alone.
 */
public class TestDeadArmReturn extends AbstractTensorTest {

  private static final String FILE = "tf2_test_dead_arm_return.py";

  /**
   * The builder reports the arm it cut to a reader of the IR (wala/ML#1256): in {@code pool}'s one
   * context, the block of {@code return outputs} is deferred and that of {@code return outputs,
   * loss_func} is not, the branch's edge into the first is deferred and its other edge is not, and
   * the deferred instructions hold the first return's.
   */
  @Test
  public void testDeferredBlocksAndEdges()
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine =
        makeEngine(
            PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH,
            this.getPathFiles(""),
            new String[] {FILE});
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph callGraph = builder.makeCallGraph(builder.getOptions());
    int pools = 0;
    for (CGNode node : callGraph) {
      if (!node.getMethod().getSignature().contains(".pool.do(")) continue;
      pools++;
      SSACFG cfg = node.getIR().getControlFlowGraph();
      ISSABasicBlock live = null, dead = null, branch = null;
      for (ISSABasicBlock block : cfg) {
        for (SSAInstruction instruction : block)
          // `return outputs, loss_func` returns a tuple its own block builds; `return outputs`
          // returns the one built above the branch.
          if (instruction instanceof SSAReturnInstruction ret && ret.getResult() > 0) {
            SSAInstruction def = node.getDU().getDef(ret.getResult());
            if (def instanceof SSANewInstruction
                && cfg.getBlockForInstruction(def.iIndex()).equals(block)) live = block;
            else dead = block;
          }
        if (block.getLastInstructionIndex() >= 0
            && block.getLastInstruction() instanceof SSAConditionalBranchInstruction)
          branch = block;
      }
      assertNotNull(live);
      assertNotNull(dead);
      assertNotNull(branch);
      assertFalse(builder.isDeferred(node, live));
      assertTrue(builder.isDeferred(node, dead));
      assertTrue(builder.isDeferred(node, branch, dead));
      ISSABasicBlock taken = null;
      for (ISSABasicBlock successor : cfg.getNormalSuccessors(branch))
        if (!successor.equals(dead)) taken = successor;
      assertNotNull(taken);
      assertFalse(builder.isDeferred(node, branch, taken));
      assertTrue(builder.deferredInstructions(node).get(dead.getLastInstructionIndex()));
    }
    assertEquals(1, pools);
  }

  /**
   * A triangle, {@code y = zeros; if flag: y = ones}, whose flag is {@code True} at the one call:
   * the edge from the test straight into the merge is deferred, though the test's block runs, so
   * the φ takes no operand from it and the result is the {@code (3,)} tensor alone. The {@code
   * then} block's edge into the merge is not deferred.
   */
  @Test
  public void testTriangleEdge() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_pick", 1, 1, Map.of(2, Set.of(TENSOR_3_FLOAT32)));
    PythonTensorAnalysisEngine engine =
        makeEngine(
            PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH,
            this.getPathFiles(""),
            new String[] {FILE});
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph callGraph = builder.makeCallGraph(builder.getOptions());
    int picks = 0;
    for (CGNode node : callGraph) {
      if (!node.getMethod().getSignature().contains(".pick.do(")) continue;
      picks++;
      SSACFG cfg = node.getIR().getControlFlowGraph();
      ISSABasicBlock merge = null;
      for (ISSABasicBlock block : cfg)
        if (block instanceof SSACFG.BasicBlock basic && basic.hasPhi()) merge = block;
      assertNotNull(merge);
      assertFalse(builder.isDeferred(node, merge));
      int deferred = 0, open = 0;
      for (ISSABasicBlock pred : cfg.getNormalPredecessors(merge)) {
        assertFalse(builder.isDeferred(node, pred));
        if (builder.isDeferred(node, pred, merge)) {
          deferred++;
          assertTrue(
              "The deferred edge comes from the test.",
              pred.getLastInstructionIndex() >= 0
                  && pred.getLastInstruction() instanceof SSAConditionalBranchInstruction);
        } else open++;
      }
      assertEquals(1, deferred);
      assertEquals(1, open);
    }
    assertEquals(1, picks);
  }

  /** The unpacked loss function is no tensor. */
  @Test
  public void testLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_loss", 0, 0);
  }

  /** The unpacked index is the {@code (3,)} {@code int32} tensor the call passes. */
  @Test
  public void testIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_index", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }

  /**
   * Through a Keras model's {@code call}, which takes its flag by keyword through the layer call,
   * the unpacked loss function is no tensor.
   */
  @Test
  public void testLayerLoss() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_layer_loss", 0, 0);
  }

  /**
   * Through a Keras model's {@code call}, the unpacked index is the reshaped {@code (3,)} index.
   */
  @Test
  public void testLayerIndex() throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "consume_layer_index", 1, 1, Map.of(2, Set.of(TENSOR_3_INT32)));
  }
}
