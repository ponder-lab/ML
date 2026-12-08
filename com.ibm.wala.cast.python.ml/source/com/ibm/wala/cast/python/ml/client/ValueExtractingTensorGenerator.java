package com.ibm.wala.cast.python.ml.client;

import static java.util.Collections.emptyList;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Base for generators of TensorFlow APIs that produce a tensor whose shape and dtype are inferred
 * from a value/input argument (e.g. {@code tf.constant}, {@code tf.zeros_like}, {@code
 * tf.convert_to_tensor}). It owns the value-argument shape/dtype inference, with the value at
 * position 0 and the dtype at position 1 by default; there is no explicit shape argument by
 * default. Subclasses override the value accessor when their argument is named differently (e.g.
 * {@code zeros_like}'s {@code input}) and add an explicit shape argument when the API has one (e.g.
 * {@code constant}). Replaces {@code extends Constant} code-reuse-not-is-a inheritance (<a
 * href="https://github.com/wala/ML/issues/514">wala/ML#514</a>).
 */
public abstract class ValueExtractingTensorGenerator extends TensorGenerator {

  protected enum Parameters {
    VALUE,
    DTYPE,
    NAME;

    public String getName() {
      return this.name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return this.ordinal();
    }
  }

  protected ValueExtractingTensorGenerator(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected ValueExtractingTensorGenerator(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    // If the shape argument is not specified, then the shape is inferred from the shape of value.
    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getValueParameterPosition(), this.getValueParameterName());
    if ((pointsToSet == null || pointsToSet.isEmpty()) && this.getValueScalarDType(builder) != null)
      return Set.of(emptyList());
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, pointsToSet);
    // An empty result means the shape could not be inferred — treat as unknown (null / ⊤).
    // `getShapesOfValue` documents that it returns `null` (not an empty set) when the
    // value's points-to set is empty; honor that contract instead of NPE-ing.
    return (shapes == null || shapes.isEmpty()) ? null : shapes;
  }

  /**
   * {@inheritDoc}
   *
   * <p>If the <code>dtype</code> argument is not specified, then the type is inferred from the type
   * of value.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getValueParameterPosition(), this.getValueParameterName());
    if (pointsToSet == null || pointsToSet.isEmpty()) {
      DType scalar = this.getValueScalarDType(builder);
      if (scalar != null) return EnumSet.of(scalar);
    }
    Set<DType> dTypes = this.getDTypesOfValue(builder, pointsToSet);
    // An empty result means the dtype could not be inferred — treat as unknown
    // (⊤). The produced value is always a tensor; we just cannot pin down its dtype.
    // `getDTypesOfValue` documents that it returns `null` (not an empty set) when
    // the value's points-to set is empty; honor that contract instead of NPE-ing.
    return (dTypes == null || dTypes.isEmpty()) ? EnumSet.of(DType.UNKNOWN) : dTypes;
  }

  /**
   * The dtypes of the result, joined over the calls of this generator's operation (<a
   * href="https://github.com/wala/ML/issues/1426">wala/ML#1426</a>). Each call contributes what its
   * own {@code dtype} argument gives: the value's dtypes when it passes none or passes {@code
   * None}, another tensor's dtypes when it passes that tensor's {@code .dtype}, and otherwise what
   * the argument may be, followed through an enclosing function's parameter to that function's
   * calls. An argument that resolves to nothing is an unknown dtype, never the value's. A call
   * passing nothing never decides for a call passing something, nor the reverse.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The result's dtypes.
   */
  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    int position = this.getDTypeParameterPosition();
    String name = this.getDTypeParameterName();
    if (position < 0 && name == null) return super.getDTypes(builder);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    boolean[] valueDType = {false};
    boolean sawCall = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, this.getNode())) {
      if (!(callerInvoke.snd instanceof PythonInvokeInstruction invoke)) continue;
      sawCall = true;
      int argVn = -1;
      if (name != null && invoke.getKeywords().contains(name)) argVn = invoke.getUse(name);
      else if (position >= 0
          && invoke.firstStarredPosition() > 0
          && position + 1 >= invoke.firstStarredPosition()) argVn = AMBIGUOUS_ARGUMENT;
      // The first positional use is the called function.
      else if (position >= 0 && position < invoke.getNumberOfPositionalParameters() - 1)
        argVn = invoke.getUse(position + 1);
      // Passed neither by keyword nor by position.
      else argVn = 0;
      if (argVn == AMBIGUOUS_ARGUMENT) ret.add(DType.UNKNOWN);
      else if (argVn <= 0) valueDType[0] = true;
      else
        this.addDTypeArgumentDTypes(
            builder, callerInvoke.fst, argVn, ret, valueDType, HashSetFactory.make());
    }
    if (!sawCall) return super.getDTypes(builder);
    if (valueDType[0]) ret.addAll(this.getDefaultDTypes(builder));
    return ret;
  }

  /**
   * Adds the dtypes a {@code dtype} argument gives, or marks that it asks for the value's.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR holds the argument.
   * @param vn The argument's value number.
   * @param ret The dtypes found so far.
   * @param valueDType Set to {@code true} when the argument may be {@code None}.
   * @param visited The arguments already followed.
   */
  private void addDTypeArgumentDTypes(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<DType> ret,
      boolean[] valueDType,
      Set<Pair<CGNode, Integer>> visited) {
    if (!visited.add(Pair.make(node, vn))) return;
    SymbolTable symtab = node.getIR().getSymbolTable();
    if (symtab.isConstant(vn)) {
      if (symtab.getConstantValue(vn) == null) valueDType[0] = true;
      else ret.add(DType.UNKNOWN);
      return;
    }
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof PythonPropertyRead read
        && symtab.isStringConstant(read.getMemberRef())
        && "dtype".equals(symtab.getStringValue(read.getMemberRef()))) {
      Set<DType> dtypes = this.getDTypes(builder, node, read.getObjectRef());
      if (dtypes == null || dtypes.isEmpty()) ret.add(DType.UNKNOWN);
      else ret.addAll(dtypes);
      return;
    }
    int position = def == null ? parameterPosition(node, vn) : Integer.MIN_VALUE;
    if (position >= 0) {
      boolean sawCaller = false;
      CallGraph cg = builder.getCallGraph();
      for (Iterator<CGNode> callers = cg.getPredNodes(node); callers.hasNext(); ) {
        CGNode caller = callers.next();
        if (caller.getIR() == null) continue;
        for (Iterator<CallSiteReference> sites = cg.getPossibleSites(caller, node);
            sites.hasNext(); )
          for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next())) {
            sawCaller = true;
            int argument = callerArgumentValueNumber(call, position);
            if (argument == AMBIGUOUS_ARGUMENT) argument = keywordArgument(node, vn, call);
            if (argument == AMBIGUOUS_ARGUMENT) ret.add(DType.UNKNOWN);
            // A defaulted argument takes the parameter's own default, read off its points-to set.
            else if (argument == 0) this.addPointsToDTypes(builder, node, vn, ret, valueDType);
            else this.addDTypeArgumentDTypes(builder, caller, argument, ret, valueDType, visited);
          }
      }
      if (sawCaller) return;
    }
    this.addPointsToDTypes(builder, node, vn, ret, valueDType);
  }

  /**
   * Adds the dtypes a {@code dtype} argument's points-to set gives: the value's for its {@code
   * None} member, those of its other members, and an unknown dtype when no member resolves or the
   * argument may take a value no points-to set holds.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR holds the argument.
   * @param vn The argument's value number.
   * @param ret The dtypes found so far.
   * @param valueDType Set to {@code true} when the argument may be {@code None}.
   */
  private void addPointsToDTypes(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<DType> ret,
      boolean[] valueDType) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pts =
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn));
    List<InstanceKey> others = new ArrayList<>();
    if (pts != null)
      for (InstanceKey key : pts)
        if (key instanceof ConstantKey<?> constant && constant.getValue() == null)
          valueDType[0] = true;
        else others.add(key);
    // A value no points-to set holds, such as another tensor's `.dtype` read into a container,
    // may be any dtype.
    if (mayTakeUnseenValue(builder, node, vn, HashSetFactory.make())) ret.add(DType.UNKNOWN);
    if (others.isEmpty()) {
      if (pts == null || pts.isEmpty()) ret.add(DType.UNKNOWN);
      return;
    }
    Set<DType> dtypes =
        this.getDTypesFromDTypeArgument(
            builder, OrdinalSet.toOrdinalSet(others, pa.getInstanceKeyMapping()));
    if (dtypes == null || dtypes.isEmpty()) ret.add(DType.UNKNOWN);
    else ret.addAll(dtypes);
  }

  /**
   * The dtype of the value argument when it is a Python number or bool of unknown value, such as
   * the result of a call to the {@code float}, {@code int} or {@code bool} builtin (see {@link
   * #getArgumentScalarDType}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dtype, or {@code null} when the value argument is not such a call.
   */
  private DType getValueScalarDType(PropagationCallGraphBuilder builder) {
    return this.getArgumentScalarDType(
        builder, this.getValueParameterPosition(), this.getValueParameterName());
  }

  protected int getValueArgumentValueNumber() {
    return this.getArgumentValueNumber(this.getValueParameterPosition());
  }

  protected int getValueParameterPosition() {
    return Parameters.VALUE.getIndex();
  }

  protected String getValueParameterName() {
    return Parameters.VALUE.getName();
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
    return Parameters.DTYPE.getIndex();
  }

  @Override
  protected String getDTypeParameterName() {
    return Parameters.DTYPE.getName();
  }
}
