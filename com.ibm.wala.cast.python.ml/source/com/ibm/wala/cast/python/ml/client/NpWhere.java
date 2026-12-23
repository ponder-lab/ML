package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.Kind;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.ScalarDType;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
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

  /**
   * The condition-only form returns a tuple, which is no tensor. The select form converts a Python
   * scalar {@code x} or {@code y} as NumPy does, not as TensorFlow does: an {@code int} to {@code
   * int64} and a {@code float} to {@code float64} (<a
   * href="https://github.com/wala/ML/issues/1552">wala/ML#1552</a>). Beside an array, it keeps the
   * array's dtype unless the scalar is of a higher kind, as NumPy 1.x's value-based casting does.
   * An argument that may be a scalar or an array contributes both readings.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.returnsIndices(builder)) return Collections.emptySet();
    Operand x = this.operand(builder, Parameters.X);
    Operand y = this.operand(builder, Parameters.Y);

    if (x.scalars().isEmpty() && y.scalars().isEmpty()) return super.getDefaultDTypes(builder);

    // As in `Where`, a side of unknown dtypes (⊤) makes the result ⊤.
    if (x.arrays() == null || y.arrays() == null) return EnumSet.of(DType.UNKNOWN);

    // A side that is no tensor, such as one the call omits, decides nothing.
    if (x.isEmpty()) return y.all();

    if (y.isEmpty()) return x.all();
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (DType first : x.scalars())
      for (DType second : y.scalars()) ret.add(promote(first, second));

    for (DType scalar : x.scalars())
      for (DType array : y.arrays()) ret.add(againstArray(array, scalar));

    for (DType array : x.arrays())
      for (DType scalar : y.scalars()) ret.add(againstArray(array, scalar));

    // Two arrays select as `Where` reads them.
    if (!x.arrays().isEmpty() && !y.arrays().isEmpty()) {
      ret.addAll(x.arrays());
      ret.addAll(y.arrays());
    }
    return ret;
  }

  /**
   * The dtypes of an {@code x} or {@code y} argument, split by what its values are.
   *
   * @param scalars The dtypes NumPy gives the Python numbers and bools it may be: {@code int64} for
   *     an {@code int}, {@code float64} for a {@code float}, and {@code bool} for a {@code bool}.
   * @param arrays The dtypes of the other values it may be, or {@code null} when they are unknown.
   */
  private record Operand(Set<DType> scalars, Set<DType> arrays) {

    /**
     * Whether the argument is no tensor and no scalar, as an omitted one is.
     *
     * @return {@code true} iff neither set has a member.
     */
    boolean isEmpty() {
      return this.scalars.isEmpty() && this.arrays.isEmpty();
    }

    /**
     * Every dtype the argument may have.
     *
     * @return The union of both sets.
     */
    Set<DType> all() {
      Set<DType> ret = EnumSet.noneOf(DType.class);
      ret.addAll(this.scalars);
      ret.addAll(this.arrays);
      return ret;
    }
  }

  /**
   * Reads an {@code x} or {@code y} argument, splitting the Python numbers and bools it may be from
   * the other values.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param param The argument.
   * @return The argument's dtypes.
   */
  private Operand operand(PropagationCallGraphBuilder builder, Parameters param) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, param.getIndex(), param.getName());

    if (pts == null || pts.isEmpty()) {
      DType scalar = this.getArgumentScalarDType(builder, param.getIndex(), param.getName());

      if (scalar != null)
        return new Operand(EnumSet.of(numpyDTypeOfPythonScalar(scalar)), Collections.emptySet());
      return new Operand(Collections.emptySet(), this.dtypesOfArg(builder, param));
    }
    Set<DType> scalars = EnumSet.noneOf(DType.class);
    List<InstanceKey> others = new ArrayList<>();
    for (InstanceKey key : pts) {
      ScalarDType member = PythonScalarDTypes.of(key);

      if (member.kind() == Kind.INT_OF_UNKNOWN_VALUE) scalars.add(DType.INT64);
      else if (member.kind() == Kind.SCALAR)
        for (DType dtype : member.dtypes()) scalars.add(numpyDTypeOfPythonScalar(dtype));
      else others.add(key);
    }

    if (others.isEmpty()) return new Operand(scalars, Collections.emptySet());

    if (scalars.isEmpty()) return new Operand(scalars, this.dtypesOfArg(builder, param));
    OrdinalSet<InstanceKey> arrays =
        OrdinalSet.toOrdinalSet(others, builder.getPointerAnalysis().getInstanceKeyMapping());
    return new Operand(scalars, this.getDTypesOfValue(builder, arrays));
  }

  /**
   * NumPy's kind of a dtype, in promotion order: bool, integer, floating point, complex.
   *
   * @param dtype The dtype.
   * @return The kind's rank, or {@code -1} for a dtype that does not promote numerically.
   */
  private static int kind(DType dtype) {
    if (dtype == DType.BOOL) return 0;

    if (dtype.isIntegral()) return 1;

    if (dtype.isFloatingPoint()) return 2;
    return dtype.isNumeric() ? 3 : -1;
  }

  /**
   * The dtype NumPy selects into from two Python scalars, each given as NumPy converts it.
   *
   * @param first The first scalar's dtype.
   * @param second The second scalar's dtype.
   * @return The dtype of the higher kind.
   */
  private static DType promote(DType first, DType second) {
    return kind(first) >= kind(second) ? first : second;
  }

  /**
   * The dtype NumPy 1.x selects into from an array and a Python scalar: the array's, unless the
   * scalar is of a higher kind, whose NumPy dtype it then is.
   *
   * @param array The array's dtype.
   * @param scalar The scalar's dtype, as NumPy converts it.
   * @return The selected dtype, or {@link DType#UNKNOWN} when the array's does not promote
   *     numerically.
   */
  private static DType againstArray(DType array, DType scalar) {
    if (kind(array) < 0) return DType.UNKNOWN;
    return kind(scalar) > kind(array) ? scalar : array;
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
