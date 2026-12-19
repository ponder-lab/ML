package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;

import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ir.PythonBinaryOp;
import com.ibm.wala.cast.python.ml.client.SparseMatrixOperands.Share;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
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
 *
 * <p>Its dtype is not {@code tf.matmul}'s. A tensor operand converts the other, an array or a
 * Python sequence, to its own dtype, in either order, as NumPy defers to the tensor's operator, and
 * two NumPy arrays promote as NumPy does; only two tensors must agree.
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
   * The dtype of {@code a @ b} (<a href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
   * Two tensors must agree, as {@code tf.matmul}'s operands do, so their product has the dtypes
   * they share. A tensor beside anything else converts it to its own dtype, in either order, so the
   * product has the tensor's dtypes. Two arrays a NumPy summary makes promote as NumPy does. Any
   * other pair may be either, as an array the analysis allocates at a program's arithmetic may be a
   * tensor at run time (wala/ML#1009), so the product may have either operand's dtype or their
   * promotion.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The product's dtypes.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.getBinaryOpInstruction() == null) return super.getDefaultDTypes(builder);
    Set<DType> a = this.dtypesOfArg(builder, 0, null);
    Set<DType> b = this.dtypesOfArg(builder, 1, null);

    if (!isResolvedDTypes(a) || !isResolvedDTypes(b)) return super.getDefaultDTypes(builder);
    Kind aKind = this.kindOf(builder, this.getOperand(0));
    Kind bKind = this.kindOf(builder, this.getOperand(1));

    if (aKind == Kind.TENSOR && bKind == Kind.TENSOR) return super.getDefaultDTypes(builder);

    if (aKind == Kind.TENSOR) return a;

    if (bKind == Kind.TENSOR) return b;
    Set<DType> ret = EnumSet.noneOf(DType.class);

    // An operand that may be a tensor gives the product its own dtype; an array gives it only
    // through promotion.
    if (aKind != Kind.ARRAY) ret.addAll(a);

    if (bKind != Kind.ARRAY) ret.addAll(b);
    for (DType x : a) for (DType y : b) ret.add(NpConcatenate.promote(x, y));
    return ret;
  }

  /** What an operand may be, as far as its dtype rule goes. */
  private enum Kind {
    /** Only TensorFlow tensors and variables. */
    TENSOR,
    /** Only arrays a NumPy summary makes. */
    ARRAY,
    /** Anything else, or nothing the analysis sees. */
    OTHER
  }

  /** The types of the TensorFlow objects that convert the other operand of {@code @}. */
  private static final Set<TypeReference> TENSOR_TYPES =
      Set.of(TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.VARIABLES_VARIABLE);

  /**
   * What an operand may be.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param vn The operand's value number in {@link #getNode()}.
   * @return Its kind, {@link Kind#OTHER} when it holds nothing or objects of more than one kind.
   */
  private Kind kindOf(PropagationCallGraphBuilder builder, int vn) {
    if (vn <= 0 || this.getNode().getIR().getSymbolTable().isConstant(vn)) return Kind.OTHER;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(this.getNode(), vn)));

    if (pts == null || pts.isEmpty()) return Kind.OTHER;
    Kind ret = null;
    for (InstanceKey key : pts) {
      Kind kind = Kind.OTHER;
      if (key instanceof AllocationSiteInNode site) {
        TypeReference type = site.concreteType().getReference();
        if (TENSOR_TYPES.contains(type)) kind = Kind.TENSOR;
        else if (type.equals(NumpyTypes.NDARRAY_TYPE)
            && !(site.getNode().getMethod() instanceof AstMethod)) kind = Kind.ARRAY;
      }

      if (ret != null && ret != kind) return Kind.OTHER;
      ret = kind;
    }
    return ret;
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
