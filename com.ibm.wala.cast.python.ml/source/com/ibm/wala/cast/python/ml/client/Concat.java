package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.util.logging.Logger.getLogger;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Generator for {@code tf.concat(values, axis=0, name='concat')}. Computes the precise output shape
 * by walking every entry in the {@code values} list, summing each input's dim along the resolved
 * {@code axis}, and inheriting the rest of the shape from the first input. The output dtype is
 * inherited from the first element of {@code values}.
 *
 * <p>Falls back to ⊤ shape when:
 *
 * <ul>
 *   <li>The {@code values} argument's PTS doesn't resolve to a list/tuple.
 *   <li>The {@code axis} argument is non-constant or evaluates to multiple values.
 *   <li>Any input element's shape can't be resolved or has a non-numeric dim at the {@code axis}
 *       position (e.g., a {@code SymbolicDim}).
 * </ul>
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/concat">tf.concat</a>
 * @see <a href="https://github.com/wala/ML/issues/449">wala/ML#449</a> (Tier 5).
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class Concat extends TensorGenerator {

  @SuppressWarnings("unused")
  private static final Logger LOGGER = getLogger(Concat.class.getName());

  /**
   * Parameter positions and keyword names for {@code tf.concat(values, axis=0, name='concat')}.
   * Ordinals match the position in {@code tensorflow.xml}'s {@code paramNames} after the implicit
   * {@code self} receiver, so {@code Parameters.VALUES.getIndex() == 0} resolves to the first
   * user-facing positional argument.
   */
  protected enum Parameters {
    /**
     * The list of tensors to concatenate; all must have the same rank and matching non-axis dims.
     */
    VALUES,

    /** The axis along which to concatenate. Default {@code 0}. */
    AXIS,

    /** Optional debug name for the op; not consumed by this generator. */
    NAME;

    /**
     * Lowercase keyword name used in argument-resolution helpers.
     *
     * @return The lowercased enum name (e.g. {@code "values"}).
     */
    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    /**
     * Positional index of this parameter, excluding the implicit {@code self} receiver.
     *
     * @return The zero-based positional index.
     */
    public int getIndex() {
      return ordinal();
    }
  }

  protected Concat(PointsToSetVariable source) {
    super(source);
  }

  protected Concat(CGNode node) {
    super(node);
  }

  /**
   * The tensors-list argument's positional index, excluding the implicit {@code self} receiver.
   * Overridable because the Keras layer spelling receives the list at a different position
   * (wala/ML#840).
   *
   * @return The zero-based positional index.
   */
  protected int getValuesParameterIndex() {
    return Parameters.VALUES.getIndex();
  }

  /**
   * The tensors-list argument's keyword name. Overridable because the Keras spellings name it
   * {@code inputs} (wala/ML#840).
   *
   * @return The keyword name.
   */
  protected String getValuesParameterName() {
    return Parameters.VALUES.getName();
  }

  /**
   * The shapes an element takes part in the concatenation with. A concatenation takes each element
   * as it is; {@link NpVstack} first raises an element of rank below 2 to a row (wala/ML#1159).
   *
   * @param shapes An element's possible shapes.
   * @return The shapes the concatenation joins.
   */
  protected Set<List<Dimension<?>>> promoteElementShapes(Set<List<Dimension<?>>> shapes) {
    return shapes;
  }

  /**
   * The axis used when the call supplies none: {@code tf.concat}'s documented default. Overridable
   * because the Keras concatenate family defaults to {@code -1} instead (wala/ML#840).
   *
   * @return The default concatenation axis.
   */
  protected int getDefaultAxis() {
    return 0;
  }

  /**
   * The axis the elements of a given rank are joined along: the resolved axis itself here. {@link
   * NpHstack} joins arrays of rank 1 along their first axis and others along their second
   * (wala/ML#1008).
   *
   * @param axis The resolved axis.
   * @param rank The rank of the elements, after {@link #promoteElementShapes}.
   * @return The axis to join along.
   */
  protected int concatenationAxis(int axis, int rank) {
    return axis;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    // A copy of the value a binding rebinds holds the bound component's elements, whose number the
    // copy does not know (wala/ML#1486).
    OrdinalSet<InstanceKey> boundElements =
        this.boundCopiedElements(
            builder, this.getValuesParameterIndex(), this.getValuesParameterName());
    if (boundElements != null) {
      Integer boundAxis = resolveConstantAxis(builder);
      if (boundAxis == null) return null;
      ShapeResult appended = this.computeAppendedShape(builder, boundElements, boundAxis);
      if (appended.isBottom()) return Collections.emptySet();
      return appended.members().isEmpty() ? null : appended.members();
    }

    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, this.getValuesParameterIndex(), this.getValuesParameterName());
    if (valuesPts == null || valuesPts.isEmpty()) return null;

    Integer axis = resolveConstantAxis(builder);
    if (axis == null) return null; // axis present but unresolved → ⊤.

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    boolean sawConvergingElement = false;
    for (InstanceKey valIk : valuesPts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valIk);
      if (asin == null) continue;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) continue;

      OrdinalSet<InstanceKey> catalog =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      ShapeResult outShape =
          catalog.size() == 0
              ? ShapeResult.bottom()
              : computeConcatenatedShape(builder, asin, catalog, axis);
      // An append-populated list resolves nothing through the catalog: its elements live under
      // the synthetic append-contents field, and its catalog is empty or carries only attribute
      // keys. Whenever the catalog path yields no members, the appended contents decide; the
      // element count is not statically known there, so the axis dim is dynamic while the rank
      // and non-axis dims survive (wala/ML#570).
      if (outShape.members().isEmpty()) {
        OrdinalSet<InstanceKey> contentsPts = getAppendedContentsPts(builder, asin);
        ShapeResult appended =
            contentsPts == null
                ? ShapeResult.unknown()
                : this.computeAppendedShape(builder, contentsPts, axis);
        if (!appended.members().isEmpty()) outShape = appended;
      }
      if (outShape.isBottom()) sawConvergingElement = true;
      ret.addAll(outShape.members());
    }
    // A concat every one of whose lists has an element that cannot execute is itself no tensor, a
    // settled answer rather than a converging one (wala/ML#961, wala/ML#962).
    if (ret.isEmpty() && sawConvergingElement && this.cannotExecute(builder))
      return Collections.emptySet();
    if (ret.isEmpty()) {
      // Clause 3 (wala/ML#758): with the element reads engine-visible, a memberless evaluation
      // that consumed a still-converging (⊥) element contributes ⊥, so the ascent delivers the
      // resolved shape instead of freezing a transient ⊤ mark; the settled recomputation restores
      // the legacy ⊤ when the elements finally resolve nothing. Seed composition only ever reads
      // the settled value, so the interim ⊥ never pairs with a resolved dtype there. A memberless
      // evaluation with no ⊥ element keeps the legacy ⊤ outright.
      if (sawConvergingElement && !isObservationFinal(builder)) return Collections.emptySet();
      return null;
    }
    return ret;
  }

  /**
   * Declares a dtype feed over the {@code values} list's element keys. The elements' dtypes often
   * exist only in dataflow state (e.g. seeded binary-op results whose points-to sets are empty, the
   * NLPGNN merge chain of wala/ML#796), so the seed-time resolution of {@link
   * #getDefaultDTypes(PropagationCallGraphBuilder)} starves while the state-side evidence is
   * complete; the feed composes the result's dtype from the element states instead.
   *
   * <p>The elements also agree with the result on every axis but the concatenated one, so where the
   * list's elements are known one by one, the feed declares them as agreeing operands, whose states
   * fill the seed's unsized axes (wala/ML#1382).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dtype feed over the {@code values} argument and its container element keys, or
   *     {@code null} when the argument cannot be located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    int valuesVn = getArgumentValueNumber(this.getValuesParameterIndex());
    if (valuesVn <= 0) return null;
    // A concat that cannot execute is no tensor, so nothing feeds its result (wala/ML#1009).
    if (this.cannotExecute(builder)) return null;
    PointerKey argument =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(this.getNode(), valuesVn);
    List<PointerKey> operands = new ArrayList<>();
    operands.add(argument);
    addContainerElementOperands(builder, argument, operands);
    TypeFeed feed = new TypeFeed(TypeFeedKind.DTYPE_ONLY, operands);
    TypeFeed.Agreement agreement = this.getAgreement(builder, argument);
    return agreement == null ? feed : feed.withAgreement(agreement);
  }

  /**
   * Whether each element takes part in the concatenation with its own shape, so that the elements
   * agree with the result on every axis but the concatenated one. {@link NpVstack} first raises an
   * element of rank below 2 to a row, so its elements need not (wala/ML#1382).
   *
   * @return Whether the elements join as they are.
   */
  protected boolean joinsElementsAsTheyAre() {
    return true;
  }

  /**
   * Whether the elements all have the result's dtype, as {@code tf.concat} requires of them. {@link
   * NpConcatenate} promotes its arrays' dtypes instead (wala/ML#1382).
   *
   * @return Whether the elements share the result's dtype.
   */
  protected boolean joinsElementsOfItsDType() {
    return true;
  }

  /**
   * The elements that agree with the result on every axis but the concatenated one (wala/ML#1382):
   * each element of the one list or tuple the {@code values} argument may be, where its elements
   * are known one by one. A list with appended contents has an element count the analysis does not
   * know, and an argument that may be several lists has elements from several executions, so
   * neither declares any.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param argument The {@code values} argument's pointer key.
   * @return The agreeing elements, or {@code null} where none are declared.
   */
  private TypeFeed.Agreement getAgreement(
      PropagationCallGraphBuilder builder, PointerKey argument) {
    if (!this.joinsElementsAsTheyAre()) return null;
    Integer axis = this.resolveConstantAxis(builder);
    if (axis == null) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> containers = excludeClientOnlyKeys(pa.getPointsToSet(argument));
    if (containers.size() != 1) return null;
    AllocationSiteInNode asin = getAllocationSiteInNode(containers.iterator().next());
    if (asin == null) return null;
    TypeReference reference = asin.concreteType().getReference();
    if (!reference.equals(list) && !reference.equals(tuple)) return null;
    IField contents =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    Root,
                    findOrCreateAsciiAtom(
                        PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD),
                    Root));
    if (contents != null
        && !pa.getPointsToSet(builder.getPointerKeyForInstanceField(asin, contents)).isEmpty())
      return null;
    List<PointerKey> elements = new ArrayList<>();
    for (InstanceKey key :
        excludeClientOnlyCatalogKeys(
            pa.getPointsToSet(
                ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                    .getPointerKeyForObjectCatalog(asin)))) {
      if (!(key instanceof ConstantKey<?> constant)) continue;
      Integer index = getFieldIndex(constant);
      if (index == null) continue;
      IField element =
          builder
              .getClassHierarchy()
              .resolveField(
                  FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(index.toString()), Root));
      if (element != null) elements.add(builder.getPointerKeyForInstanceField(asin, element));
    }
    return elements.isEmpty()
        ? null
        : new TypeFeed.Agreement(axis, elements, this.joinsElementsOfItsDType());
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // See getDefaultShapes on a copy of a bound value (wala/ML#1486).
    OrdinalSet<InstanceKey> boundElements =
        this.boundCopiedElements(
            builder, this.getValuesParameterIndex(), this.getValuesParameterName());
    if (boundElements != null) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, boundElements);
      return dtypes == null || dtypes.isEmpty() ? EnumSet.of(DType.UNKNOWN) : dtypes;
    }

    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, this.getValuesParameterIndex(), this.getValuesParameterName());
    if (valuesPts == null || valuesPts.isEmpty()) return EnumSet.of(DType.UNKNOWN);

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<DType> ret = EnumSet.noneOf(DType.class);
    boolean noneElement = false;

    for (InstanceKey valIk : valuesPts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valIk);
      if (asin == null) continue;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) continue;

      OrdinalSet<InstanceKey> catalog =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      OrdinalSet<InstanceKey> firstElemPts = getElementPts(builder, asin, catalog, 0);
      boolean appended = firstElemPts == null;
      // An append-populated list has no numeric catalog; union the dtypes of the values
      // accumulated under the synthetic append-contents field instead (wala/ML#570).
      if (appended) firstElemPts = getAppendedContentsPts(builder, asin);
      // A list or tuple an operation builds, such as a slice's own container, holds its elements
      // under its operation contents, with no positions (wala/ML#1487).
      if (firstElemPts == null) firstElemPts = getOperationContentsPts(builder, asin);
      if (firstElemPts == null) continue;
      // The shape read's twin (wala/ML#961): a None-only element yields no tensor on this axis too,
      // at any position (wala/ML#962), so a dead list is read the same way on both axes.
      if (hasDeadElement(builder, asin, catalog, firstElemPts)) {
        noneElement = true;
        continue;
      }
      Set<DType> listDTypes =
          appended
              ? this.getDTypesOfValue(builder, firstElemPts)
              : this.getConvertedDTypes(builder, asin, catalog, firstElemPts);
      if (listDTypes != null) ret.addAll(listDTypes);
    }
    final boolean noneElementFinal = noneElement;
    LOGGER.fine(
        () ->
            "wala/ML#962 concat dtype tail node="
                + this.getNode().getGraphNodeId()
                + " values="
                + valuesPts
                + " ret="
                + ret
                + " noneElement="
                + noneElementFinal);
    if (ret.isEmpty() && noneElement) return Collections.emptySet();
    return ret.isEmpty() ? EnumSet.of(DType.UNKNOWN) : ret;
  }

  /**
   * The dtypes of a concatenation over a {@code values} list's elements (wala/ML#1362). TensorFlow
   * converts every element that is not a tensor, a Python literal such as {@code [1]} or a NumPy
   * array, to the dtype of the list's first tensor, so the result takes that tensor's dtype
   * wherever such an element sits. Only a list holding no tensor takes its first element's dtype.
   * An element whose points-to set mixes converted members and tensors may be either, so the walk
   * joins the dtypes of each element's tensors up to the first element that is a tensor in every
   * execution, and joins the first element's dtype too when no element is. An element the walk
   * reaches whose dtype does not resolve joins {@link DType#UNKNOWN}, since the result may take its
   * dtype.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param listAsin The list or tuple allocation passed as {@code values}.
   * @param catalog The list's object catalog.
   * @param firstElemPts The first element's points-to set, already resolved.
   * @return The result's possible dtypes.
   */
  private Set<DType> getConvertedDTypes(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog,
      OrdinalSet<InstanceKey> firstElemPts) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    OrdinalSet<InstanceKey> elemPts = firstElemPts;
    for (int index = 1; elemPts != null; index++) {
      List<InstanceKey> tensors = new ArrayList<>();
      boolean mayBeLiteral = false;
      for (InstanceKey ik : elemPts)
        if (isConvertedLiteral(ik)) mayBeLiteral = true;
        else tensors.add(ik);
      // An element whose points-to set is empty is no literal, since a converted value always has
      // its constant or allocation, so it may be a tensor of a dtype unresolved here.
      if (!tensors.isEmpty() || !mayBeLiteral) {
        Set<DType> dtypes =
            tensors.isEmpty()
                ? null
                : this.getDTypesOfValue(
                    builder, OrdinalSet.toOrdinalSet(tensors, elemPts.getMapping()));
        if (dtypes == null) ret.add(DType.UNKNOWN);
        else ret.addAll(dtypes);
      }
      if (!mayBeLiteral) return ret;
      elemPts = getElementPts(builder, listAsin, catalog, index);
    }
    Set<DType> firstDTypes = this.getDTypesOfValue(builder, firstElemPts);
    if (firstDTypes != null) ret.addAll(firstDTypes);
    return ret;
  }

  /**
   * Whether a {@code values} element is one TensorFlow converts to the dtype of the list's tensors
   * (wala/ML#1362): a constant, a list or tuple, or a NumPy array (wala/ML#1363).
   *
   * @param ik A member of the element's points-to set.
   * @return {@code true} iff the member is a constant or a list, tuple or NumPy array allocation.
   */
  private static boolean isConvertedLiteral(InstanceKey ik) {
    if (ik instanceof ConstantKey) return true;
    if (!(ik instanceof AllocationSiteInNode asin)) return false;
    TypeReference ref = asin.concreteType().getReference();
    return ref.equals(list) || ref.equals(tuple) || ref.equals(NumpyTypes.NDARRAY_TYPE);
  }

  /**
   * Computes the concatenated shape for an append-populated list: the output keeps the elements'
   * rank and non-axis dims, and the axis dim degrades, since the element count (and each element's
   * axis extent) is not statically known — to {@link DynamicDim} when an element's axis is itself
   * {@code None}-evidenced, else to {@link UnresolvedDim} (wala/ML#721).
   *
   * <p>The appended values may have shapes of one rank that disagree on a non-axis dim, as the
   * elements a {@code zip} transposes into one list do when the analysis joins its positions. A
   * call runs only over elements that agree on those dims, as {@link #computeConcatenatedShape}
   * reads the elements of a list it knows one by one, so each group of agreeing shapes gives one
   * output shape, and the result is their union, up to {@link #MAX_COMPOSITION_COMBINATIONS} groups
   * (wala/ML#1478). Shapes of different ranks still make the result unknown, and so do several
   * groups unless an exact read of the values leaves no remainder: a list a loop appends to may
   * hold a rank or an extent the loop goes on to raise, as a loop-carried value read at a bounded
   * depth does, so the shapes read are then no complete set.
   *
   * @param builder The propagation call graph builder.
   * @param contentsPts The appended contents of the list.
   * @param axis The resolved concatenation axis.
   * @return The resolution result: an output shape per group of agreeing appended shapes, ⊥ while
   *     the appended values are still unresolved, or the unknown element when they are
   *     settled-unknown, disagree on the rank, or form more groups than the cap.
   */
  private ShapeResult computeAppendedShape(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> contentsPts, int axis) {
    // The appended template computes from the resolvable subset, this path's historical
    // default-mode contract (wala/ML#716); an exact read would collapse a partial's members at
    // every legacy-view boundary. A memberless unmarked result is the engine's ⊥ and propagates;
    // only a memberless unknown collapses the result.
    ShapeResult contents = this.getShapeResultOfValue(builder, contentsPts, false);
    if (contents.isBottom()) return ShapeResult.bottom();
    if (contents.members().isEmpty()) return ShapeResult.unknown();
    Set<List<Dimension<?>>> shapes = this.promoteElementShapes(contents.members());

    int rank = -1;
    for (List<Dimension<?>> shape : shapes) {
      if (rank < 0) rank = shape.size();
      else if (shape.size() != rank) return ShapeResult.unknown(); // rank mismatch
    }
    int rankAxis = this.concatenationAxis(axis, rank);
    int normalizedAxis = rankAxis < 0 ? rankAxis + rank : rankAxis;
    if (normalizedAxis < 0 || normalizedAxis >= rank) return ShapeResult.unknown();

    // The shapes grouped by their non-axis dims, the axis position left open, each group with
    // whether any of its shapes has a `None`-evidenced axis.
    Map<List<Dimension<?>>, Boolean> groups = new LinkedHashMap<>();
    for (List<Dimension<?>> shape : shapes) {
      List<Dimension<?>> key = new ArrayList<>(shape);
      key.set(normalizedAxis, null);
      groups.merge(key, shape.get(normalizedAxis) instanceof DynamicDim, Boolean::logicalOr);
    }
    if (groups.size() > MAX_COMPOSITION_COMBINATIONS) return ShapeResult.unknown();
    // Several groups are read as the result only when an exact read of the appended values leaves
    // no remainder, as {@link #computeConcatenatedShape} enumerates an element's several shapes: a
    // default-mode read gives a loop-carried value's resolvable subset, which omits the extents the
    // loop goes on to build, and grouping that subset would assert them absent. On the null-engine
    // path (wala/ML#753) the remainder is not marked, so there the groups stay unknown.
    if (groups.size() > 1
        && (WorklistTypeResolver.active(builder) == null
            || this.getShapeResultOfValue(builder, contentsPts, true).hasUnknown()))
      return ShapeResult.unknown();

    // The concatenation axis sums the appended elements' axis sizes over an unknown element
    // count: a sum involving any `None` axis is itself `None` at run time; otherwise it is a
    // fixed value (the loop's trip count times fixed extents) the analysis could not compute
    // (wala/ML#721).
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (Map.Entry<List<Dimension<?>>, Boolean> group : groups.entrySet()) {
      List<Dimension<?>> outShape = new ArrayList<>(group.getKey());
      outShape.set(normalizedAxis, group.getValue() ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE);
      ret.add(outShape);
    }
    return ShapeResult.of(ret);
  }

  /**
   * Computes the concatenated shape: takes the first input's shape verbatim except at the {@code
   * axis} position, where the dim is replaced by the sum across all inputs. Propagates ⊥ while any
   * input is still unresolved and the unknown element when an input is settled-unknown, ambiguous,
   * or has a non-{@link NumericDim} at the axis.
   */
  private ShapeResult computeConcatenatedShape(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog,
      int axis) {
    // Get the first element's shape as the template. A still-unresolved element is the engine's ⊥
    // and propagates as ⊥ so the evaluation ascends when it resolves; a settled-unknown or
    // ambiguous (multi-shape) element makes the output unknown (wala/ML#758). The previous
    // arbitrary pick from a multi-shape element followed hash order, itself a run-to-run
    // nondeterminism.
    // Every element must be read. An element that cannot execute makes the call not a tensor
    // (wala/ML#961, wala/ML#962); a still-unresolved element is the engine's ⊥ and propagates so
    // the
    // evaluation ascends when it resolves (wala/ML#758). An element whose shape is unknown or
    // ambiguous no longer decides the result by itself: `tf.concat` requires every element to have
    // the same rank and the same non-axis dimensions, so any element whose shape is known fixes
    // both, and only the axis extent stays open (wala/ML#985).
    // An element with several possible shapes (a value typed differently in different calling
    // contexts) is enumerated, as Einsum's multi-shape inputs are (wala/ML#737): each combination
    // of one shape per element is concatenated, and the result is the union. Past
    // MAX_COMPOSITION_COMBINATIONS, such an element counts as unknown instead, which still lets the
    // single-shape elements fix the rank and the non-axis extents.
    List<Set<List<Dimension<?>>>> candidates = new ArrayList<>();
    boolean anyUnknown = false;
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) return ShapeResult.unknown();
      Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
      if (fieldIndex == null) return ShapeResult.unknown();
      OrdinalSet<InstanceKey> elemPts = getElementPts(builder, listAsin, catalog, fieldIndex);
      if (elemPts == null) {
        anyUnknown = true;
        continue;
      }
      if (allNullConstants(elemPts)) return ShapeResult.bottom(); // wala/ML#961
      if (allInfeasible(builder, elemPts)) return ShapeResult.bottom(); // wala/ML#962
      ShapeResult elemResult = this.getShapeResultOfValue(builder, elemPts, false);
      if (elemResult.isBottom()) return ShapeResult.bottom();
      // An element with several shapes is enumerated only when an exact read leaves no remainder:
      // a default-mode read returns a partial value's resolvable subset, which for a loop-carried
      // element omits the values the loop goes on to build (wala/ML#931), and enumerating that
      // subset would assert them absent. The exact read marks that remainder only where the
      // worklist resolver iterates the cycle; on the null-engine path (wala/ML#753) a recursion
      // guard answers it once and the mark is lost, so there an element with several shapes stays
      // unknown.
      // An element that may hold this concatenation's own result is one a loop carries back to it:
      // its shapes are those of the rounds the analysis has joined so far, never every round the
      // loop runs, so enumerating their axis extents adds one more round's sizes each time and
      // asserts the rest absent (wala/ML#1507). Every round shares its operands' rank and non-axis
      // extents, though, so its shapes still fix those, and only its axis extent is unknown.
      if (elemResult.members().size() > 1 && this.mayHoldOwnResult(builder, elemPts)) {
        anyUnknown = true;
        candidates.add(this.withDynamicAxis(this.promoteElementShapes(elemResult.members()), axis));
      } else if (elemResult.members().size() > 1
          && (WorklistTypeResolver.active(builder) == null
              || this.getShapeResultOfValue(builder, elemPts, true).hasUnknown()))
        anyUnknown = true;
      else if (elemResult.hasUnknown() || elemResult.members().isEmpty()) anyUnknown = true;
      else candidates.add(this.promoteElementShapes(elemResult.members()));
    }

    if (candidates.isEmpty()) return ShapeResult.unknown();
    long combinations = 1;
    for (Set<List<Dimension<?>>> shapes : candidates) combinations *= shapes.size();
    // The cap bounds the result, not the combinations: most combinations of elements with several
    // shapes cannot run, as one whose elements disagree on a non-axis extent, so their results are
    // few although the combinations are many (wala/ML#1503). Past either bound, such an element
    // counts as unknown, as before.
    Set<List<Dimension<?>>> outShapes =
        combinations <= MAX_ENUMERATED_COMBINATIONS
            ? this.compose(candidates, anyUnknown, axis)
            : null;
    if (outShapes == null || outShapes.size() > MAX_COMPOSITION_COMBINATIONS) {
      int before = candidates.size();
      candidates.removeIf(shapes -> shapes.size() > 1);
      if (candidates.size() < before) anyUnknown = true;
      if (candidates.isEmpty()) return ShapeResult.unknown();
      outShapes = this.compose(candidates, anyUnknown, axis);
    }
    if (outShapes.isEmpty()) return ShapeResult.unknown();
    return ShapeResult.of(outShapes);
  }

  /**
   * Concatenates each combination of one shape per element and collects the results. A combination
   * whose elements disagree on the rank or on a non-axis extent cannot run, since {@code tf.concat}
   * raises on it, so it contributes nothing.
   *
   * @param candidates The known elements' possible shapes, in order.
   * @param anyUnknown Whether some element's shape is unknown, so its axis extent is too.
   * @param axis The axis argument.
   * @return The results, empty when no combination can run.
   */
  private Set<List<Dimension<?>>> compose(
      List<Set<List<Dimension<?>>>> candidates, boolean anyUnknown, int axis) {
    Set<List<Dimension<?>>> outShapes = HashSetFactory.make();
    List<List<List<Dimension<?>>>> combos = new ArrayList<>();
    combos.add(new ArrayList<>());
    for (Set<List<Dimension<?>>> shapes : candidates) {
      List<List<List<Dimension<?>>>> next = new ArrayList<>();
      for (List<List<Dimension<?>>> prefix : combos)
        for (List<Dimension<?>> shape : shapes) {
          List<List<Dimension<?>>> extended = new ArrayList<>(prefix);
          extended.add(shape);
          next.add(extended);
        }
      combos = next;
    }
    for (List<List<Dimension<?>>> known : combos) {
      List<Dimension<?>> outShape =
          concatenate(known, anyUnknown, this.concatenationAxis(axis, known.get(0).size()));
      if (outShape != null) outShapes.add(outShape);
    }
    return outShapes;
  }

  /**
   * Returns whether a value may hold this concatenation's own result, as an operand a loop carries
   * back to the concatenation that builds it does (wala/ML#1507). The points-to analysis is final
   * before any generator runs, so the answer is the same in every round of the resolution, for a
   * source anchor and a manual one, and on the null-engine path.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis is read.
   * @param valuePts The value's points-to set.
   * @return {@code true} iff {@code valuePts} shares an allocation with this concatenation's
   *     result: the source variable's points-to set for a source anchor, the return value's of the
   *     anchored node for a manual one.
   */
  private boolean mayHoldOwnResult(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePts) {
    PointerKey resultKey =
        this.getSource() != null
            ? this.getSource().getPointerKey()
            : builder
                .getPointerAnalysis()
                .getHeapModel()
                .getPointerKeyForReturnValue(this.getNode());
    OrdinalSet<InstanceKey> resultPts = builder.getPointerAnalysis().getPointsToSet(resultKey);
    if (resultPts == null) return false;
    for (InstanceKey ik : valuePts) if (resultPts.contains(ik)) return true;
    return false;
  }

  /**
   * Gives each of an element's shapes a {@link DynamicDim} on the axis it is joined along, so
   * shapes that differ only there become one. Used for an element that may hold this
   * concatenation's own result, whose axis extent the result reads as dynamic anyway: its shapes
   * still fix the rank and the non-axis extents, and merging them keeps the rounds a loop joined
   * from filling the combination cap, past which the element would fix neither (wala/ML#1507).
   *
   * @param shapes The element's shapes, after {@link #promoteElementShapes}.
   * @param axis The resolved axis, possibly negative.
   * @return The shapes with a dynamic axis extent; a shape whose rank the axis is out of range for
   *     is kept as it is, for {@link #concatenate} to reject.
   */
  private Set<List<Dimension<?>>> withDynamicAxis(Set<List<Dimension<?>>> shapes, int axis) {
    Set<List<Dimension<?>>> merged = HashSetFactory.make();
    for (List<Dimension<?>> shape : shapes) {
      int rank = shape.size();
      int joinAxis = this.concatenationAxis(axis, rank);
      int normalized = joinAxis < 0 ? joinAxis + rank : joinAxis;
      if (normalized < 0 || normalized >= rank) {
        merged.add(shape);
        continue;
      }
      List<Dimension<?>> dynamic = new ArrayList<>(shape);
      dynamic.set(normalized, DynamicDim.INSTANCE);
      merged.add(dynamic);
    }
    return merged;
  }

  /**
   * The cap on a concatenation's results from multi-shape elements, as for Einsum's inputs
   * (wala/ML#737).
   */
  private static final int MAX_COMPOSITION_COMBINATIONS = 8;

  /**
   * The most combinations of multi-shape elements enumerated to find the results, most of which may
   * not run (wala/ML#1503).
   */
  private static final int MAX_ENUMERATED_COMBINATIONS = 64;

  /**
   * Concatenates one shape per known element along an axis.
   *
   * @param known The known elements' shapes, one per element, at least one.
   * @param anyUnknown Whether some element's shape is unknown, so its axis extent is too.
   * @param axis The axis, possibly negative.
   * @return The result's shape, or {@code null} when the elements disagree on the rank or on a
   *     non-axis extent, or the axis is out of range, so the concatenation cannot run.
   */
  private static List<Dimension<?>> concatenate(
      List<List<Dimension<?>>> known, boolean anyUnknown, int axis) {
    int rank = known.get(0).size();
    for (List<Dimension<?>> shape : known) if (shape.size() != rank) return null;
    int normalizedAxis = axis < 0 ? axis + rank : axis;
    if (normalizedAxis < 0 || normalizedAxis >= rank) return null;

    List<Dimension<?>> outShape = new ArrayList<>(known.get(0));
    // A non-axis dimension is the same in every element at run time, so a numeric reading from any
    // known element stands for all of them; two different numeric readings cannot both hold.
    for (int d = 0; d < rank; d++) {
      if (d == normalizedAxis) continue;
      for (List<Dimension<?>> shape : known) {
        Dimension<?> dim = shape.get(d);
        if (!(dim instanceof NumericDim)) continue;
        Dimension<?> current = outShape.get(d);
        if (!(current instanceof NumericDim)) outShape.set(d, dim);
        else if (!current.equals(dim)) return null;
      }
    }

    // The axis extent is the sum of the elements' extents when every one is known and numeric. An
    // element whose shape is unknown gives no evidence either way about its extent, which may be
    // data-dependent (a boolean-mask subscript, a `tf.where`). The letter of the wala/ML#721
    // criterion would read "no None-evidence" as unresolved, but that asserts a fixed size the
    // analysis has not seen, whereas a dynamic extent is the over-approximation that is correct
    // whether the true extent is fixed or data-dependent. So the sum is dynamic then, as the
    // absent-argument precedent reads an unknown extent (wala/ML#978); it is also dynamic when a
    // known element's extent is. Only a sum over known elements with no dynamic extent is fixed
    // but not computed here.
    long sum = 0;
    boolean summable = !anyUnknown;
    boolean dynamic = anyUnknown;
    for (List<Dimension<?>> shape : known) {
      Dimension<?> axisDim = shape.get(normalizedAxis);
      if (axisDim instanceof NumericDim numeric) sum += numeric.value();
      else {
        summable = false;
        if (axisDim instanceof DynamicDim) dynamic = true;
      }
    }
    if (summable) outShape.set(normalizedAxis, new NumericDim((int) sum));
    else outShape.set(normalizedAxis, dynamic ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE);
    return outShape;
  }

  /**
   * Reads the {@code axis} argument's PTS and resolves it to a concrete integer if all keys are
   * {@code ConstantKey<Number>}. Returns {@link #getDefaultAxis()} when {@code axis} isn't passed
   * and {@code null} when the argument is present but unresolvable (caller should emit ⊤).
   * Overridable because the Keras layer spelling stores the axis on the instance at construction
   * rather than passing it at the call (wala/ML#840).
   *
   * @param builder The propagation call graph builder.
   * @return The resolved axis, or {@code null} when it does not resolve to exactly one integer.
   */
  protected Integer resolveConstantAxis(PropagationCallGraphBuilder builder) {
    boolean axisPresent =
        this.isKeywordArgumentPresent(builder, Parameters.AXIS.getName())
            || this.getNumberOfPossiblePositionalArguments(builder).stream()
                .anyMatch(n -> n > Parameters.AXIS.getIndex());
    if (!axisPresent) return this.getDefaultAxis();
    OrdinalSet<InstanceKey> axisPts =
        this.getArgumentPointsToSet(builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName());
    if (axisPts == null || axisPts.isEmpty()) return null;
    Integer ret = null;
    for (InstanceKey ik : axisPts) {
      if (!(ik instanceof ConstantKey)) return null;
      Object val = ((ConstantKey<?>) ik).getValue();
      if (!(val instanceof Number)) return null;
      int v = ((Number) val).intValue();
      if (ret == null) ret = v;
      else if (ret != v) return null;
    }
    return ret == null ? this.getDefaultAxis() : ret;
  }

  /**
   * Whether this concat cannot execute: every caller passes it lists or tuples only, all visible,
   * and each has an element that is the {@code None} constant (wala/ML#961) or a value every
   * producer of which cannot run on its {@code None}-only input (wala/ML#962). Such a concat
   * raises, so its result is no tensor. A caller whose argument has no allocation the points-to
   * analysis sees could pass a list that executes, so it makes the answer {@code false} rather than
   * being left out (the silent-skip class of wala/ML#900).
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @return {@code true} iff every caller's every list has such an element.
   */
  private boolean cannotExecute(PropagationCallGraphBuilder builder) {
    int valuesVn = getArgumentValueNumber(this.getValuesParameterIndex());
    if (valuesVn <= 0) return false;
    CGNode node = this.getNode();
    // Anchored on the call's result, the generator reads the argument at that one call site, in
    // the calling frame; anchored on the concat's own body, every caller passes it.
    if (this.getInvokeInstruction() != null) return listsCannotExecute(builder, node, valuesVn);
    int paramPos = parameterPosition(node, valuesVn);
    if (paramPos < 0) return false;
    boolean anyCaller = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> callerInvoke :
        getCallerInvokes(builder, node)) {
      anyCaller = true;
      int argVn = callerArgumentValueNumber(callerInvoke.snd, paramPos);
      if (argVn <= 0 || !listsCannotExecute(builder, callerInvoke.fst, argVn)) return false;
    }
    return anyCaller;
  }

  /**
   * Whether a value is visible, only lists or tuples, and each has an element that cannot execute.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param node The node whose frame holds the value.
   * @param vn The value's number.
   * @return {@code true} iff the value's points-to set is non-empty and every member is a list or
   *     tuple with an element that cannot execute.
   */
  private boolean listsCannotExecute(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    // A literal list's key is implicitly represented; the pointer analysis computes its contents.
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn)));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey valIk : pts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valIk);
      if (asin == null) return false;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) return false;
      OrdinalSet<InstanceKey> catalog =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      if (!cannotExecute(builder, asin, catalog)) return false;
    }
    return true;
  }

  /**
   * Whether a list or tuple this concat receives has an element that cannot execute; see {@link
   * #cannotExecute(PropagationCallGraphBuilder)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param listAsin The list or tuple.
   * @param catalog The list's object catalog.
   * @return {@code true} iff some element cannot execute.
   */
  private boolean cannotExecute(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog) {
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
      if (fieldIndex == null) continue;
      OrdinalSet<InstanceKey> elemPts = getElementPts(builder, listAsin, catalog, fieldIndex);
      if (elemPts != null && (allNullConstants(elemPts) || allInfeasible(builder, elemPts)))
        return true;
    }
    return false;
  }

  /**
   * Resolves the points-to set of the element at {@code fieldIndex} on the given list/tuple alloc,
   * or {@code null} if the field can't be resolved.
   */
  protected OrdinalSet<InstanceKey> getElementPts(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog,
      int fieldIndex) {
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer idx = getFieldIndex((ConstantKey<?>) catalogIK);
      if (idx == null || idx != fieldIndex) continue;
      FieldReference subscript =
          FieldReference.findOrCreate(
              Root, findOrCreateAsciiAtom(Integer.toString(fieldIndex)), Root);
      IField f = builder.getClassHierarchy().resolveField(subscript);
      if (f == null) continue;
      PointerKey pk = builder.getPointerKeyForInstanceField(listAsin, f);
      if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
      return excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
    }
    return null;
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

  /**
   * Whether a list holds an element that yields no tensor: a None-only element (wala/ML#961) or an
   * element produced by an operation that cannot execute (wala/ML#962), at any position. The first
   * element's set is taken as given, so an append-populated list (no numeric catalog) is judged by
   * its accumulated contents alone.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param listAsin The list's allocation.
   * @param catalog The list's object catalog.
   * @param firstElemPts The first element's points-to set, already resolved.
   * @return {@code true} iff some element of the list yields no tensor.
   */
  protected boolean hasDeadElement(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog,
      OrdinalSet<InstanceKey> firstElemPts) {
    if (allNullConstants(firstElemPts) || allInfeasible(builder, firstElemPts)) return true;
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
      if (fieldIndex == null || fieldIndex == 0) continue;
      OrdinalSet<InstanceKey> elemPts = getElementPts(builder, listAsin, catalog, fieldIndex);
      if (elemPts != null && (allNullConstants(elemPts) || allInfeasible(builder, elemPts)))
        return true;
    }
    return false;
  }

  /**
   * Whether an element is infeasible (wala/ML#962): its points-to set is non-empty and every member
   * is produced by an operation that cannot execute on its None-only input, or by a concat with
   * such an element. The quantifier is universal, as {@link #allNullConstants}'s is: a set mixing
   * an infeasible piece with a live tensor (a merged arm, or a producer shared by a None-passing
   * and a tensor-passing caller) says the element may be live, so the concat may execute and stays
   * typed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving producers.
   * @param elemPts The element's points-to set.
   * @return {@code true} iff the set is non-empty and every member is provably infeasible.
   */
  private static boolean allInfeasible(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> elemPts) {
    return allInfeasible(builder, elemPts, HashSetFactory.make());
  }

  private static boolean allInfeasible(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> elemPts,
      Set<InstanceKey> visited) {
    if (elemPts == null || elemPts.isEmpty()) return false;
    for (InstanceKey ik : elemPts) {
      boolean infeasible = isInfeasibleByNoneInput(builder, ik, visited);
      LOGGER.fine(() -> "wala/ML#962 element " + ik + " infeasible=" + infeasible);
      if (!infeasible) return false;
    }
    return true;
  }

  /**
   * Whether this concat has an infeasible element (wala/ML#962), read from this generator's own
   * frame; used when this concat is itself the producer of another concat's element.
   *
   * @param builder The {@link PropagationCallGraphBuilder} resolving elements and producers.
   * @param visited The allocation keys already on the walk.
   * @return {@code true} iff some element of some list this concat receives is infeasible.
   */
  boolean hasInfeasibleElement(PropagationCallGraphBuilder builder, Set<InstanceKey> visited) {
    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, this.getValuesParameterIndex(), this.getValuesParameterName());
    if (valuesPts == null) return false;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    for (InstanceKey valIk : valuesPts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valIk);
      if (asin == null) continue;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) continue;
      OrdinalSet<InstanceKey> catalog =
          excludeClientOnlyCatalogKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      for (InstanceKey catalogIK : catalog) {
        if (!(catalogIK instanceof ConstantKey)) continue;
        Integer idx = getFieldIndex((ConstantKey<?>) catalogIK);
        if (idx == null) continue;
        OrdinalSet<InstanceKey> elemPts = getElementPts(builder, asin, catalog, idx);
        if (elemPts != null
            && (allNullConstants(elemPts) || allInfeasible(builder, elemPts, visited))) return true;
      }
    }
    return false;
  }
}
