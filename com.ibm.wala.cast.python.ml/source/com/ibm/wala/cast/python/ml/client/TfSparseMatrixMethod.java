package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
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
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * A method of a {@code tf_sparse} {@code SparseMatrix} whose result has a shape computed from its
 * receiver's (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). The result is
 * {@code float32}, as the receiver is. The summary body reads its receiver from the method object's
 * {@code receiver} field, in the body's own frame, whether this generator is anchored at the call's
 * result or, for producer delegation, at the body itself.
 */
public abstract class TfSparseMatrixMethod extends TensorGenerator {

  /** The field of the method object that holds its receiver. */
  private static final String RECEIVER_FIELD = "receiver";

  protected TfSparseMatrixMethod(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the value the summary allocates.
   *
   * @param node The summary's {@code do()} node.
   */
  protected TfSparseMatrixMethod(CGNode node) {
    super(node);
  }

  /**
   * The type of the method's summary.
   *
   * @return The type of the method object whose {@code do()} is the summary.
   */
  protected abstract TypeReference getMethodType();

  /**
   * The shape of the result for a shape of the receiver: by default, the receiver's.
   *
   * @param receiver A shape of the receiver, a matrix.
   * @return The result's shape.
   */
  protected List<Dimension<?>> getResultShape(List<Dimension<?>> receiver) {
    return receiver;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> receivers = this.getReceiverShapes(builder);
    if (receivers == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : receivers) ret.add(this.getResultShape(shape));
    return ret;
  }

  /**
   * The shapes of the matrices the method is called on, over the summary bodies the call reaches.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The shapes, or {@code null} when a body's receiver does not resolve.
   */
  protected Set<List<Dimension<?>>> getReceiverShapes(PropagationCallGraphBuilder builder) {
    Set<CGNode> bodies = this.getBodies(builder);
    if (bodies.isEmpty()) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (CGNode body : bodies) {
      OrdinalSet<InstanceKey> receivers = getReceiverPointsToSet(builder, body);
      if (receivers.isEmpty()) return null;
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, receivers);
      if (shapes == null || shapes.isEmpty()) return null;
      ret.addAll(shapes);
    }
    return ret;
  }

  /** A matrix's values are {@code float32}, whatever they were made from. */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(FLOAT32);
  }

  /**
   * The points-to set of the local a body reads its receiver into.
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
          && get.getDeclaredField().getName().toString().equals(RECEIVER_FIELD)) {
        OrdinalSet<InstanceKey> pts =
            excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(builder.getPointerKeyForLocal(body, get.getDef())));
        if (pts != null) ret = OrdinalSet.unify(ret, pts);
      }
    return ret;
  }

  /**
   * The summary bodies this generator reads: its own node when it is anchored at one, and otherwise
   * the bodies its call dispatches to.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The bodies.
   */
  private Set<CGNode> getBodies(PropagationCallGraphBuilder builder) {
    Set<CGNode> ret = HashSetFactory.make();
    CGNode node = this.getNode();
    if (node.getMethod().getDeclaringClass().getReference().equals(this.getMethodType())) {
      ret.add(node);
      return ret;
    }
    SSAAbstractInvokeInstruction invoke = this.getInvokeInstruction();
    if (invoke == null) return ret;
    for (CGNode target : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (target.getMethod().getDeclaringClass().getReference().equals(this.getMethodType()))
        ret.add(target);
    return ret;
  }

  /** The shape comes from the receiver, which {@link #getDefaultShapes} reads. */
  @Override
  protected int getShapeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  /** The dtype is that of every matrix. */
  @Override
  protected int getDTypeParameterPosition() {
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }
}
