package com.ibm.wala.cast.python.ml.test;

import static org.eclipse.lsp4j.DiagnosticSeverity.Error;
import static org.eclipse.lsp4j.DiagnosticSeverity.Warning;

import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Collection;
import java.util.Iterator;
import java.util.Set;
import org.junit.Test;

public class TestTensorflowModel extends TestPythonMLCallGraphShape {

  /**
   * The reshape of the flat MNIST images to {@code [-1, 11, 28, 1]} at line 41 of {@code
   * buggy_convolutional_network.py} is reported, as a warning (<a
   * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>), and so is the {@code
   * tf.layers.conv2d} of the same flat images at line 58, as an error (<a
   * href="https://github.com/wala/ML/issues/1396">wala/ML#1396</a>).
   */
  @Test
  public void testBuggyConvolutionalNetworkErrors()
      throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "buggy_convolutional_network.py",
        "conv_net",
        Set.of(
            new ExpectedError(
                41, Warning, "Cannot reshape float32[n][28 * 28] to float32[?][11][28][1]"),
            new ExpectedError(
                58,
                Error,
                "Bad type to convolve float32[n][28 * 28], needs 4 dimensions (possible fix:"
                    + " tf.reshape(xxx, [-1, 28, 28, 1]))")));
  }

  @Test
  public void testTf1()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<TensorTypeAnalysis> E = makeEngine("tf1.py");
    PythonSSAPropagationCallGraphBuilder builder = E.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());

    // CAstCallGraphUtil.AVOID_DUMP = false;
    //
    // CAstCallGraphUtil.dumpCG(((SSAPropagationCallGraphBuilder)builder).getCFAContextInterpreter(),
    // builder.getPointerAnalysis(), CG);

    // System.err.println(CG);

    Collection<CGNode> nodes = getNodes(CG, "script tf1.py/model_fn");
    assert !nodes.isEmpty() : "model_fn should be called";
    check:
    {
      for (CGNode node : nodes) {
        for (Iterator<CGNode> ns = CG.getPredNodes(node); ns.hasNext(); ) {
          if (ns.next().getMethod().isWalaSynthetic()) {
            break check;
          }
        }

        assert false : node + " should have synthetic caller";
      }
    }
  }
}
