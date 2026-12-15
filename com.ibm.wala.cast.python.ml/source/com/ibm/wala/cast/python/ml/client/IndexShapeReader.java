package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Reads the shapes an element read's index may have, exactly, so the engine can tell a read by an
 * array of indices or a mask, which copies, from a read by an integer, which is a view (<a
 * href="https://github.com/wala/ML/issues/1493">wala/ML#1493</a>). It types nothing itself.
 */
@DispatchExempt(
    "Constructed by PythonTensorAnalysisEngine to read an element read's index, not to type a"
        + " value (wala/ML#1493).")
class IndexShapeReader extends TensorGenerator {

  /**
   * Constructs a reader of the indices read in a node.
   *
   * @param node The node of the element read.
   */
  IndexShapeReader(CGNode node) {
    super(node);
  }

  /**
   * The shapes an index may have, an unresolvable member marking the unknown remainder.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param index The index's points-to set.
   * @return The shapes.
   */
  ShapeResult read(PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> index) {
    return this.getShapeResultOfValue(builder, index, true);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return null;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(DType.UNKNOWN);
  }

  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
