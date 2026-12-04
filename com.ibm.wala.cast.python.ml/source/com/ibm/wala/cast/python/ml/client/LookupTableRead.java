package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.LOOKUP_TABLE_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.STATIC_VOCABULARY_TABLE_LOOKUP;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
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
 * <p>The summary body of a {@code StaticHashTable}'s {@code lookup} reads its table's initializer
 * into a local of its own. That local, and the {@code keys} parameter, are read in the body's own
 * frame, whether this generator is anchored at the call's result or, for producer delegation, at
 * the body itself.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/lookup">tf.lookup</a>
 */
public class LookupTableRead extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(LookupTableRead.class.getName());

  /**
   * The position of {@code KeyValueTensorInitializer}'s {@code value_dtype}, excluding the
   * receiver.
   */
  private static final int VALUE_DTYPE_POSITION = 3;

  protected LookupTableRead(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the tensor a {@code lookup} body
   * allocates.
   *
   * @param node The method's summary body.
   */
  protected LookupTableRead(CGNode node) {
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
   * The value dtypes of the tables a {@code StaticHashTable}'s {@code lookup} body reads, joined
   * over the initializers the body reads from its table.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param body The {@code lookup} body.
   * @return The value dtypes, {@link DType#UNKNOWN} among them when one does not resolve.
   */
  private Set<DType> getValueDTypes(PropagationCallGraphBuilder builder, CGNode body) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    OrdinalSet<InstanceKey> initializers = getFieldReadPointsToSet(builder, body, "initializer");
    if (initializers.isEmpty()) ret.add(DType.UNKNOWN);
    for (InstanceKey initializer : initializers) {
      AllocationSiteInNode asin = getAllocationSiteInNode(initializer);
      if (asin == null) ret.add(DType.UNKNOWN);
      else ret.addAll(this.getInitializerValueDTypes(builder, asin));
    }
    return ret;
  }

  /**
   * The value dtype an initializer gives its table: its {@code value_dtype} when one is given and
   * read. Otherwise it is the dtype of its {@code values}. TensorFlow converts the values to the
   * given {@code value_dtype} and raises on a tensor of another dtype, so a tensor's dtype is the
   * table's either way. A Python literal or NumPy array is converted to whatever {@code
   * value_dtype} is given, so its own default dtype is the table's only when the argument is {@code
   * None} or provably omitted. An omitted argument and a supplied one that does not resolve leave
   * the same empty field behind, so the initializer's call sites decide (wala/ML#865).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param initializer The initializer's allocation.
   * @return The value dtypes, {@link DType#UNKNOWN} among them when one does not resolve.
   */
  private Set<DType> getInitializerValueDTypes(
      PropagationCallGraphBuilder builder, AllocationSiteInNode initializer) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    List<InstanceKey> tokens = new ArrayList<>();
    boolean none = false;
    for (InstanceKey ik : getFieldPointsToSet(builder, initializer, "value_dtype"))
      if (ik instanceof ConstantKey<?> constant && constant.getValue() == null) none = true;
      else tokens.add(ik);
    if (!tokens.isEmpty()) ret.addAll(this.getDTypesFromDTypeArgument(builder, tokens));
    if (!tokens.isEmpty() && !none) return ret;

    OrdinalSet<InstanceKey> values = getFieldPointsToSet(builder, initializer, "values");
    List<InstanceKey> tensors = new ArrayList<>();
    List<InstanceKey> converted = new ArrayList<>();
    for (InstanceKey ik : values)
      if (isConverted(ik)) converted.add(ik);
      else tensors.add(ik);
    if (values.isEmpty()) ret.add(DType.UNKNOWN);
    if (!tensors.isEmpty())
      addOrUnknown(
          ret,
          this.getDTypesOfValue(builder, OrdinalSet.toOrdinalSet(tensors, values.getMapping())));
    if (!converted.isEmpty()) {
      boolean defaulted =
          none
              || Boolean.FALSE.equals(
                  isArgumentSyntacticallySuppliedAt(
                      builder, initializer.getNode(), VALUE_DTYPE_POSITION, "value_dtype"));
      if (defaulted)
        addOrUnknown(
            ret,
            this.getDTypesOfValue(
                builder, OrdinalSet.toOrdinalSet(converted, values.getMapping())));
      else {
        LOGGER.fine(() -> "LookupTableRead: no value dtype is read for " + initializer + ".");
        ret.add(DType.UNKNOWN);
      }
    }
    return ret;
  }

  private static void addOrUnknown(Set<DType> union, Set<DType> dtypes) {
    if (dtypes == null) union.add(DType.UNKNOWN);
    else union.addAll(dtypes);
  }

  /**
   * Whether a {@code values} member is one TensorFlow converts to the given {@code value_dtype}: a
   * constant, or a list, tuple or NumPy array.
   *
   * @param ik A member of the {@code values} points-to set.
   * @return {@code true} iff the member is a constant or a list, tuple or NumPy array allocation.
   */
  private static boolean isConverted(InstanceKey ik) {
    if (ik instanceof ConstantKey) return true;
    if (!(ik instanceof AllocationSiteInNode asin)) return false;
    TypeReference ref = asin.concreteType().getReference();
    return ref.equals(list) || ref.equals(tuple) || ref.equals(NumpyTypes.NDARRAY_TYPE);
  }

  /**
   * The points-to set of a field of an allocation.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param asin The allocation.
   * @param field The field's name.
   * @return The field's points-to set, empty when the field does not resolve.
   */
  private static OrdinalSet<InstanceKey> getFieldPointsToSet(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin, String field) {
    IField f =
        builder
            .getClassHierarchy()
            .resolveField(FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(field), Root));
    if (f == null) return OrdinalSet.empty();
    PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
    if (pk == null) return OrdinalSet.empty();
    OrdinalSet<InstanceKey> ret =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    return ret == null ? OrdinalSet.empty() : ret;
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
