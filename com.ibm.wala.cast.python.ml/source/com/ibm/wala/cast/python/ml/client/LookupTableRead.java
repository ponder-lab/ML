package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOOKUP_TABLE_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STATIC_VOCABULARY_TABLE_LOOKUP;
import static com.ibm.wala.cast.python.util.Util.withoutClientOnlyKeys;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A generator for the ids a {@code tf.lookup} table's {@code lookup} gives back (wala/ML#1361). The
 * result has the shape of the {@code keys} it is given. A {@code StaticVocabularyTable} gives
 * {@code int64} ids. A {@code StaticHashTable} gives values of its initializer's value dtype: the
 * {@code value_dtype} argument when one is given, and otherwise the dtype of the initializer's
 * {@code values}.
 *
 * <p>The summary body of a {@code StaticHashTable}'s {@code lookup} reads the initializer's {@code
 * values} and {@code value_dtype} into locals of its own. Those locals, and the {@code keys}
 * parameter, are read in the body's own frame, whether this generator is anchored at the call's
 * result or, for producer delegation, at the body itself.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lookup">tf.lookup</a>
 */
public class LookupTableRead extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(LookupTableRead.class.getName());

  public LookupTableRead(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the tensor a {@code lookup} body
   * allocates.
   *
   * @param node The method's summary body.
   */
  public LookupTableRead(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (CGNode body : getBodies(builder)) {
      IR ir = body.getIR();
      if (ir == null || ir.getNumberOfParameters() < 2) return null;
      OrdinalSet<InstanceKey> keys = getLocalPointsToSet(builder, body, ir.getParameter(1));
      if (!addShapesOrTop(ret, this.getShapesOfValue(builder, keys))) return null;
    }
    return ret.isEmpty() ? null : ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (CGNode body : getBodies(builder)) {
      if (body.getMethod()
          .getDeclaringClass()
          .getReference()
          .equals(STATIC_VOCABULARY_TABLE_LOOKUP)) ret.add(DType.INT64);
      else ret.addAll(getValueDTypes(builder, body));
    }
    if (ret.isEmpty()) ret.add(DType.UNKNOWN);
    return ret;
  }

  /**
   * The value dtypes of the tables a {@code StaticHashTable}'s {@code lookup} body reads: the
   * {@code value_dtype} tokens its initializers are given, joined with the dtypes of their {@code
   * values} when some initializer is given none.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param body The {@code lookup} body.
   * @return The value dtypes, {@link DType#UNKNOWN} among them when one does not resolve.
   */
  private Set<DType> getValueDTypes(PropagationCallGraphBuilder builder, CGNode body) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    OrdinalSet<InstanceKey> valueDType = getFieldReadPointsToSet(builder, body, "value_dtype");
    OrdinalSet<InstanceKey> values = getFieldReadPointsToSet(builder, body, "values");
    List<InstanceKey> tokens = new ArrayList<>();
    boolean defaulted = valueDType.isEmpty();
    for (InstanceKey ik : valueDType)
      if (ik instanceof ConstantKey<?> constant && constant.getValue() == null) defaulted = true;
      else tokens.add(ik);
    if (!tokens.isEmpty()) ret.addAll(this.getDTypesFromDTypeArgument(builder, tokens));
    if (defaulted) {
      Set<DType> valuesDTypes = values.isEmpty() ? null : this.getDTypesOfValue(builder, values);
      if (valuesDTypes == null) {
        LOGGER.fine(() -> "LookupTableRead: no value dtype reaches " + body + ".");
        ret.add(DType.UNKNOWN);
      } else ret.addAll(valuesDTypes);
    }
    return ret;
  }

  /**
   * The points-to set of the locals a body reads a field into.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param body The summary body.
   * @param field The field's name.
   * @return The union of the points-to sets of the locals the body reads the field into.
   */
  private static OrdinalSet<InstanceKey> getFieldReadPointsToSet(
      PropagationCallGraphBuilder builder, CGNode body, String field) {
    OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
    IR ir = body.getIR();
    if (ir == null) return ret;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction instanceof SSAGetInstruction get
          && get.getDeclaredField().getName().toString().equals(field))
        ret = OrdinalSet.unify(ret, getLocalPointsToSet(builder, body, get.getDef()));
    return ret;
  }

  private static OrdinalSet<InstanceKey> getLocalPointsToSet(
      PropagationCallGraphBuilder builder, CGNode body, int vn) {
    OrdinalSet<InstanceKey> ret =
        withoutClientOnlyKeys(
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
    if (LOOKUP_TABLE_READS.contains(node.getMethod().getDeclaringClass().getReference())) {
      ret.add(node);
      return ret;
    }
    SSAAbstractInvokeInstruction invoke = getInvokeInstruction();
    if (invoke == null) return ret;
    for (CGNode target : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (LOOKUP_TABLE_READS.contains(target.getMethod().getDeclaringClass().getReference()))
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
