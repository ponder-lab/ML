package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertFalse;

import com.ibm.wala.cast.ipa.callgraph.CAstCallGraphUtil;
import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.CallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.SSAPropagationCallGraphBuilder;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.NullProgressMonitor;
import java.io.IOException;
import java.util.Collection;
import java.util.Set;
import java.util.TreeSet;

public abstract class TestJythonCallGraphShape extends TestPythonCallGraphShape {

  /**
   * What the parameter of a fixture's function {@code sink} may be: each constant's value, and each
   * other object's type name.
   *
   * @param file The fixture.
   * @return The parameter's pointees.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the fixture cannot be read.
   */
  protected Set<String> sinkPointees(String file)
      throws ClassHierarchyException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine(file);
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Collection<CGNode> nodes = getNodes(CG, "script " + file + "/sink");
    // An unreached sink would read as an empty set, so its presence is asserted.
    assertFalse(file + ": sink is unreached", nodes.isEmpty());
    Set<String> values = new TreeSet<>();
    for (CGNode node : nodes)
      // The parameter is value number 2; value number 1 is the function object.
      for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
        values.add(
            ik instanceof ConstantKey<?> constant
                ? String.valueOf(constant.getValue())
                : ik.concreteType().getName().toString());
    return values;
  }

  public static void main(String[] args)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    TestJythonCallGraphShape driver = new TestJythonCallGraphShape() {};

    PythonAnalysisEngine<?> E = driver.makeEngine(Util.getPathFiles(args[1]), args[0]);

    CallGraphBuilder<? super InstanceKey> builder = E.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(E.getOptions(), new NullProgressMonitor());

    CAstCallGraphUtil.AVOID_DUMP.set(false);
    CAstCallGraphUtil.dumpCG(
        ((SSAPropagationCallGraphBuilder) builder).getCFAContextInterpreter(),
        builder.getPointerAnalysis(),
        CG);
  }
}
