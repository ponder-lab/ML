package com.ibm.wala.cast.python.ml.test.tensorflow.v1;

import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.test.TestPythonMLCallGraphShape;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Collection;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import org.junit.Test;

public class TestTensorflowModel extends TestPythonMLCallGraphShape {

  /**
   * The reshape of the flat MNIST images to {@code [-1, 11, 28, 1]} at line 41 of {@code
   * buggy_convolutional_network.py} is reported, naming the input and target types (<a
   * href="https://github.com/wala/ML/issues/1392">wala/ML#1392</a>).
   *
   * <p>TODO: https://github.com/wala/ML/issues/1396; once the convolution check reads the input
   * again, the {@code tf.layers.conv2d} of the same flat images at line 58 is reported too.
   */
  @Test
  public void testBuggyConvolutionalNetworkErrors()
      throws ClassHierarchyException, CancelException, IOException {
    testErrors(
        "buggy_convolutional_network.py",
        "conv_net",
        Set.of(
            new TensorTypeAnalysis.ReshapeError(
                TensorType.mnistInput(),
                new TensorType(
                    "float32",
                    List.of(
                        new SymbolicDim("?"),
                        new NumericDim(11),
                        new NumericDim(28),
                        new NumericDim(1))),
                at(41),
                null)));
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
