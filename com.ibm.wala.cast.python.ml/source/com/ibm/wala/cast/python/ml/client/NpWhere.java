package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.util.collections.Iterator2Iterable;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Generator for the result of {@code np.where(condition, x, y)} (<a
 * href="https://github.com/wala/ML/issues/1550">wala/ML#1550</a>).
 *
 * <p>Called with {@code x} and {@code y}, it selects per element and returns an array, typed as
 * {@code tf.where}'s three-argument form is by {@link Where}. Called with the condition alone, it
 * returns a tuple of index arrays, which is no tensor; {@link NpWhereIndices} types its slots.
 *
 * @see <a href="https://numpy.org/doc/stable/reference/generated/numpy.where.html">np.where</a>
 */
public class NpWhere extends Where {

  protected NpWhere(PointsToSetVariable source) {
    super(source);
  }

  protected NpWhere(CGNode node) {
    super(node);
  }

  /** The condition-only form returns a tuple, which is no tensor. */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (this.returnsIndices(builder)) return Collections.emptySet();
    return super.getDefaultShapes(builder);
  }

  /** The condition-only form returns a tuple, which is no tensor. */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.returnsIndices(builder)) return Collections.emptySet();
    return super.getDefaultDTypes(builder);
  }

  /**
   * Whether this call returns the indices where its condition holds, as a call that supplies
   * neither {@code x} nor {@code y} does.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} only when the call determinately supplies neither.
   */
  boolean returnsIndices(PropagationCallGraphBuilder builder) {
    return Boolean.FALSE.equals(this.selectsValues(builder));
  }

  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    return EnumSet.of(TensorOrigin.NUMPY);
  }

  /**
   * Whether this call selects values, as {@code np.where(condition, x, y)} does, rather than
   * returning the indices where the condition holds.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code TRUE} when the call supplies {@code x} or {@code y}, {@code FALSE} when it
   *     supplies neither, and {@code null} when that cannot be told.
   */
  private Boolean selectsValues(PropagationCallGraphBuilder builder) {
    return either(
        this.isArgumentSyntacticallySupplied(
            builder, Parameters.X.getIndex(), Parameters.X.getName()),
        this.isArgumentSyntacticallySupplied(
            builder, Parameters.Y.getIndex(), Parameters.Y.getName()));
  }

  /**
   * Whether every call to the given {@code np.where} node selects values rather than returning
   * indices, read per call site. The sites are read from the call graph alone, without deciding any
   * caller's guards: a dead site can only make the answer {@code false}, which keeps a slot typed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param where The node of {@code np.where}'s summary.
   * @return {@code true} only when there is a call and each one supplies {@code x} or {@code y}.
   */
  static boolean everyCallSelectsValues(PropagationCallGraphBuilder builder, CGNode where) {
    CallGraph cg = builder.getCallGraph();
    boolean sawCall = false;

    for (CGNode caller : Iterator2Iterable.make(cg.getPredNodes(where))) {
      IR ir = caller.getIR();

      if (ir == null) return false;
      for (CallSiteReference site : Iterator2Iterable.make(cg.getPossibleSites(caller, where)))
        for (SSAAbstractInvokeInstruction call : ir.getCalls(site)) {
          if (!(call instanceof PythonInvokeInstruction invoke)) return false;
          Boolean selects =
              either(
                  invokeSuppliesArgument(invoke, Parameters.X.getIndex(), Parameters.X.getName()),
                  invokeSuppliesArgument(invoke, Parameters.Y.getIndex(), Parameters.Y.getName()));

          if (!Boolean.TRUE.equals(selects)) return false;
          sawCall = true;
        }
    }
    return sawCall;
  }

  /**
   * The three-valued disjunction of two answers.
   *
   * @param a The first answer.
   * @param b The second answer.
   * @return {@code TRUE} if either is, {@code FALSE} if both are, and {@code null} otherwise.
   */
  private static Boolean either(Boolean a, Boolean b) {
    if (Boolean.TRUE.equals(a) || Boolean.TRUE.equals(b)) return true;
    return Boolean.FALSE.equals(a) && Boolean.FALSE.equals(b) ? Boolean.FALSE : null;
  }
}
