package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.RAGGED_TO_TENSOR;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * A generator for the dense tensor a ragged tensor's summarized {@code to_tensor} method gives
 * (wala/ML#1001): the receiver's dtype and rank, each ragged axis dynamic. {@link RaggedToTensor}
 * types the method where the receiver carries no summary of it.
 *
 * <p>The method's summary body reads its receiver into a local of its own. That local, and the
 * {@code shape} parameter, are read in the body's own frame, whether this generator is anchored at
 * the call's result or, for producer delegation, at the body itself.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/RaggedTensor#to_tensor">tf.RaggedTensor.to_tensor</a>
 */
public class RaggedToTensorMethod extends TensorGenerator {

  /** The position of the {@code shape} argument, excluding the receiver. */
  private static final int SHAPE_POSITION = 2;

  private static final String SHAPE = "shape";

  protected RaggedToTensorMethod(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the tensor the body allocates.
   *
   * @param node The method's summary body.
   */
  protected RaggedToTensorMethod(CGNode node) {
    super(node);
  }

  /**
   * The receivers' shapes with their ragged axes made dynamic. A {@code shape} argument that may be
   * given reshapes the result to what it gives, which is not read, so the shape is unknown then.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dense shapes, or {@code null} when they are not known.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (CGNode body : getBodies(builder)) {
      IR ir = body.getIR();
      if (ir == null
          || ir.getNumberOfParameters() <= SHAPE_POSITION + 1
          || this.reshapes(builder, body)) return null;
      Set<List<Dimension<?>>> receiver =
          this.getShapesOfValue(builder, getReceiverPointsToSet(builder, body));
      if (receiver == null) return null;
      for (List<Dimension<?>> shape : receiver) ret.addAll(RaggedToTensor.densify(shape));
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * Whether the body's {@code shape} argument may be given a value other than {@code None}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param body The method's summary body.
   * @return {@code false} iff every value is {@code None}, or the argument is surely absent.
   */
  private boolean reshapes(PropagationCallGraphBuilder builder, CGNode body) {
    OrdinalSet<InstanceKey> shape =
        getLocalPointsToSet(builder, body, body.getIR().getParameter(SHAPE_POSITION + 1));
    if (!shape.isEmpty()) return !allNullConstants(shape);
    return !Boolean.FALSE.equals(
        isArgumentSyntacticallySuppliedAt(builder, body, SHAPE_POSITION, SHAPE));
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (CGNode body : getBodies(builder)) {
      OrdinalSet<InstanceKey> receiver = getReceiverPointsToSet(builder, body);
      Set<DType> dtypes = receiver.isEmpty() ? null : this.getDTypesOfValue(builder, receiver);
      if (dtypes == null) ret.add(DType.UNKNOWN);
      else ret.addAll(dtypes);
    }
    if (ret.isEmpty()) ret.add(DType.UNKNOWN);
    return ret;
  }

  /**
   * The points-to set of the local the body reads its receiver into.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param body The method's summary body.
   * @return The receiver's points-to set, empty when it is not read.
   */
  private static OrdinalSet<InstanceKey> getReceiverPointsToSet(
      PropagationCallGraphBuilder builder, CGNode body) {
    OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
    IR ir = body.getIR();
    if (ir == null) return ret;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction instanceof SSAGetInstruction get
          && get.getDeclaredField().getName().toString().equals("receiver"))
        ret = OrdinalSet.unify(ret, getLocalPointsToSet(builder, body, get.getDef()));
    return ret;
  }

  private static OrdinalSet<InstanceKey> getLocalPointsToSet(
      PropagationCallGraphBuilder builder, CGNode body, int vn) {
    OrdinalSet<InstanceKey> ret =
        excludeClientOnlyKeys(
            builder.getPointerAnalysis().getPointsToSet(builder.getPointerKeyForLocal(body, vn)));
    return ret == null ? OrdinalSet.empty() : ret;
  }

  /**
   * The summary bodies this generator reads: its own node when it is anchored at one, and otherwise
   * the bodies its call dispatches to.
   */
  private Set<CGNode> getBodies(PropagationCallGraphBuilder builder) {
    Set<CGNode> ret = new HashSet<>();
    CGNode node = getNode();
    if (node.getMethod().getDeclaringClass().getReference().equals(RAGGED_TO_TENSOR)) {
      ret.add(node);
      return ret;
    }
    SSAAbstractInvokeInstruction invoke = getInvokeInstruction();
    if (invoke == null) return ret;
    for (CGNode target : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (target.getMethod().getDeclaringClass().getReference().equals(RAGGED_TO_TENSOR))
        ret.add(target);
    return ret;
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
