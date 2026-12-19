package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ir.PythonBinaryOp;
import com.ibm.wala.cast.python.ml.client.SparseMatrixOperands.Share;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import java.util.Set;

/**
 * The matrix multiplication operator, {@code a @ b} (<a
 * href="https://peps.python.org/pep-0465/">PEP 465</a>, <a
 * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>). On tensors it is {@code
 * tf.matmul(a, b)}, so it composes shapes and dtypes as {@link MatMul} does, without the flags
 * {@code tf.matmul} takes. Its operands are the operator's own, read in its own frame.
 *
 * <p>A {@code tf_sparse} {@code SparseMatrix} operand multiplies as the matrix it stands for: the
 * product of two is another {@code SparseMatrix}, so it is sparse, and the product of one and a
 * dense tensor is dense.
 */
public class MatMulOperator extends MatMul {

  protected MatMulOperator(PointsToSetVariable source) {
    super(source);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected MatMulOperator clone() throws CloneNotSupportedException {
    return (MatMulOperator) super.clone();
  }

  /** The operands are the operator's two; it has no flags. */
  @Override
  protected int getParameterPosition(Parameters parameter) {
    return switch (parameter) {
      case A, B -> parameter.getIndex();
      default -> UNDEFINED_PARAMETER_POSITION;
    };
  }

  /** The operands have no names. */
  @Override
  protected String getParameterName(Parameters parameter) {
    return null;
  }

  /**
   * Reads the operand in the operator's own frame. A call's caller walk would read the arguments of
   * the calls to the function the operator is in instead. An operand that is itself a matrix
   * product is read through its own generator, which the dispatch guard against reading one's own
   * class would otherwise refuse.
   */
  @Override
  protected ShapeResult shapeResultOfArg(PropagationCallGraphBuilder builder, Parameters operand) {
    int vn = this.getOperand(operand.getIndex());
    if (vn <= 0) return ShapeResult.unknown();
    MatMulOperator nested = getNested(builder, this.getNode(), vn);
    if (nested != null) return memoizedShapeResult(builder, nested);
    return this.getShapeResult(builder, this.getNode(), vn, true);
  }

  /** The dtype counterpart of {@link #shapeResultOfArg}. */
  @Override
  protected Set<DType> dtypesOfArg(
      PropagationCallGraphBuilder builder, int paramPos, String paramName) {
    int vn = this.getOperand(paramPos);
    if (vn <= 0) return null;
    MatMulOperator nested = getNested(builder, this.getNode(), vn);
    if (nested != null) return memoizedDTypes(builder, nested);
    return this.getDTypes(builder, this.getNode(), vn);
  }

  /**
   * The operator dispatches on its operands at run time as every binary operator does, so its
   * result's origin is classified as an elementwise operator's is: two arrays give an array, and a
   * tensor operand gives a tensor.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    if (this.getBinaryOpInstruction() == null) return super.getOrigins(builder);
    return new ElementWiseOperation(this.getSource()).getOrigins(builder);
  }

  /** A product of two sparse matrices is a sparse matrix. */
  @Override
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    Share a = SparseMatrixOperands.share(builder, this.getNode(), this.getOperand(0));
    Share b = SparseMatrixOperands.share(builder, this.getNode(), this.getOperand(1));
    Share sparse =
        a == Share.ALL && b == Share.ALL
            ? Share.ALL
            : a == Share.NONE || b == Share.NONE ? Share.NONE : Share.SOME;
    return SparseMatrixOperands.withLayout(super.getTensorTypes(builder), sparse);
  }

  /**
   * The value number of an operand.
   *
   * @param position The operand's position, {@code 0} or {@code 1}.
   * @return Its value number, or {@code -1} when this is not anchored at an operator.
   */
  private int getOperand(int position) {
    SSABinaryOpInstruction binop = this.getBinaryOpInstruction();
    return binop == null || position < 0 || position >= binop.getNumberOfUses()
        ? -1
        : binop.getUse(position);
  }

  /**
   * The generator of an operand that is itself a matrix product.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the operand.
   * @param vn The operand's value number.
   * @return The operand's generator, or {@code null} when it is no {@code @}.
   */
  static MatMulOperator getNested(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    if (!isMatMulOperator(node.getDU().getDef(vn))) return null;
    PointerKey pk = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (builder.getPropagationSystem().isImplicit(pk)) return null;
    return new MatMulOperator(builder.getPropagationSystem().findOrCreatePointsToSet(pk));
  }

  /**
   * Whether an instruction is a {@code @}.
   *
   * @param instruction The instruction.
   * @return {@code true} iff it is the matrix multiplication operator.
   */
  static boolean isMatMulOperator(SSAInstruction instruction) {
    return instruction instanceof SSABinaryOpInstruction binop
        && binop.getOperator() == PythonBinaryOp.MATMUL;
  }
}
