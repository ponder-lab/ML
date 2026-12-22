package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.sanitize;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.util.logging.Logger.getLogger;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.util.ContainerMutations;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Generator for {@code tf.stack(values, axis=0, name='stack')}. Computes the precise output shape
 * by combining the {@code values} list's PTS-derived length {@code N} with the first element's
 * shape: {@code values[0].shape[:axis] + (N,) + values[0].shape[axis:]}. The output dtype is
 * inherited from the first element of {@code values}.
 *
 * <p>Currently handles {@code axis=0} (default) and constant {@code axis} values that resolve to
 * {@code 0} or a positive index in range. For non-zero {@code axis}, the implementation reads the
 * constant axis value if available; non-constant axis falls back to ⊤ shape.
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/stack">tf.stack</a>
 * @see <a href="https://github.com/wala/ML/issues/449">wala/ML#449</a> (Tier 5).
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class Stack extends TensorGenerator {

  @SuppressWarnings("unused")
  private static final Logger LOGGER = getLogger(Stack.class.getName());

  /**
   * Parameter positions and keyword names for {@code tf.stack(values, axis=0, name='stack')}.
   * Ordinals match the position in {@code tensorflow.xml}'s {@code paramNames} after the implicit
   * {@code self} receiver, so {@code Parameters.VALUES.getIndex() == 0} resolves to the first
   * user-facing positional argument.
   */
  protected enum Parameters {
    /** The list of tensors to stack. */
    VALUES,

    /** The axis along which to insert the new dimension. Default {@code 0}. */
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

  protected Stack(PointsToSetVariable source) {
    super(source);
  }

  protected Stack(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.VALUES.getIndex(), this.getValuesParameterName());
    if (valuesPts == null || valuesPts.isEmpty()) return null;

    Integer axis = resolveConstantAxis(builder);
    if (axis == null) return null; // axis present but unresolved → ⊤.

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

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
      int n = catalog.size();
      if (n == 0) continue;

      // The shape every element can have (wala/ML#1016): a stack needs equal element shapes, so
      // an element with several possible shapes contributes only those the others share, and a
      // container no combination of whose elements packs contributes nothing. Reading the first
      // element alone took its every shape and missed the others' constraints.
      Set<List<Dimension<?>>> firstShapes = packedElementShapes(builder, asin);
      if (firstShapes == null) continue;

      Set<Dimension<?>> lengths = listLengths(builder, asin, n);
      for (List<Dimension<?>> firstShape : firstShapes) {
        // Negative-axis normalization: TF allows axis ∈ [-(R+1), R+1] where R = rank of first
        // element. After normalization the axis is the insertion index in [0, R].
        int rank = firstShape.size();
        int normalizedAxis = axis < 0 ? axis + rank + 1 : axis;
        if (normalizedAxis < 0 || normalizedAxis > rank) continue; // invalid → skip
        for (Dimension<?> length : lengths) {
          List<Dimension<?>> outShape = new ArrayList<>(rank + 1);
          outShape.addAll(firstShape.subList(0, normalizedAxis));
          outShape.add(length);
          outShape.addAll(firstShape.subList(normalizedAxis, rank));
          ret.add(outShape);
        }
      }
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * The lengths a list can have at run time (wala/ML#1439): the number of its catalogued positions,
   * unless {@code tf.unstack} or {@code tf.split} returned it. Their summaries write one piece at a
   * fixed number of indices whatever the call returns, so their lists are counted by the call's own
   * piece count, and an unknown count is unresolved: a fixed size the analysis could not compute. A
   * list the program may resize after the call, by an {@code append}, a {@code pop}, a {@code del}
   * or a means the analysis does not record ({@link ContainerMutations}), no longer has the call's
   * length, so its length is unresolved too.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for call graph and PA lookup.
   * @param list The list's allocation.
   * @param positions The number of its catalogued positions.
   * @return The possible lengths.
   */
  private static Set<Dimension<?>> listLengths(
      PropagationCallGraphBuilder builder, AllocationSiteInNode list, int positions) {
    TypeReference producer =
        sanitize(list.getNode().getMethod().getDeclaringClass().getReference());
    Set<Dimension<?>> counts;
    if (producer.equals(TensorFlowTypes.UNSTACK.getDeclaringClass()))
      counts = new Unstack(list.getNode()).getPieceCounts(builder);
    else if (producer.equals(TensorFlowTypes.SPLIT.getDeclaringClass()))
      counts = new Split(list.getNode()).getPieceCounts(builder);
    else return Set.of(new NumericDim(positions));
    ContainerMutations mutations = ContainerMutations.of(builder);
    if (mutations.isAppended(builder, list)
        || mutations.mayRepositionUnappended(builder, list)
        || mutations.mayHoldUnrecordedElement(builder, list)) return Set.of(UnresolvedDim.INSTANCE);
    return counts == null ? Set.of(UnresolvedDim.INSTANCE) : counts;
  }

  /**
   * Declares a {@link TypeFeedKind#DTYPE_ONLY} feed over the {@code values} argument and its
   * container-element keys, in {@link Concat}'s form (wala/ML#949). The seed's dtype comes from the
   * first element's points-to walk, which cannot see a value typed only by the dataflow, and cycles
   * where a stacked value is fed back as an operand of the values it stacks (a decoder's {@code
   * present} returned as the next call's {@code past}); the walk then resolves nothing or promotes
   * to unknown, and without a feed that seed dtype was never filled although the elements' dataflow
   * state carried it. The shape is not fed: it inserts the stacked count at {@code axis}, which the
   * generator computes from the substrate.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The dtype-only feed over {@code values} and its element keys, or {@code null} when the
   *     argument cannot be located.
   */
  @Override
  protected TypeFeed getTypeFeed(PropagationCallGraphBuilder builder) {
    int valuesVn = getArgumentValueNumber(Parameters.VALUES.getIndex());
    if (valuesVn <= 0) return null;
    PointerKey argument =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(this.getNode(), valuesVn);
    List<PointerKey> operands = new ArrayList<>();
    operands.add(argument);
    addContainerElementOperands(builder, argument, operands);
    return new TypeFeed(TypeFeedKind.DTYPE_ONLY, operands);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.VALUES.getIndex(), this.getValuesParameterName());
    if (valuesPts == null || valuesPts.isEmpty()) return EnumSet.of(DType.UNKNOWN);

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<DType> ret = EnumSet.noneOf(DType.class);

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
      OrdinalSet<InstanceKey> firstElemPts = getFirstElementPts(builder, asin, catalog);
      // A static shape element, `t.shape[k]`, is a Python int, which converts to int32.
      if ((firstElemPts == null || firstElemPts.isEmpty())
          && isStaticShapeElementWrite(builder, asin, 0)) {
        ret.add(DType.INT32);
        continue;
      }
      if (firstElemPts == null) continue;
      Set<DType> firstDTypes = this.getDTypesOfValue(builder, firstElemPts);
      if (firstDTypes != null) ret.addAll(firstDTypes);
    }
    return ret.isEmpty() ? EnumSet.of(DType.UNKNOWN) : ret;
  }

  /**
   * Returns the keyword name of the values parameter, which a subclass modeling a function that
   * spells it differently overrides ({@link NpStack}'s {@code arrays}).
   *
   * @return The keyword name of the values parameter.
   */
  protected String getValuesParameterName() {
    return Parameters.VALUES.getName();
  }

  /**
   * Reads the {@code axis} argument's PTS and resolves it to a concrete integer if all keys are
   * {@code ConstantKey<Number>}. Returns {@code 0} when {@code axis} isn't passed (TF default) and
   * {@code null} when the argument is present but unresolvable (caller should emit ⊤).
   */
  private Integer resolveConstantAxis(PropagationCallGraphBuilder builder) {
    boolean axisPresent =
        this.isKeywordArgumentPresent(builder, Parameters.AXIS.getName())
            || this.getNumberOfPossiblePositionalArguments(builder).stream()
                .anyMatch(n -> n > Parameters.AXIS.getIndex());
    if (!axisPresent) return 0;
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
      else if (ret != v) return null; // ambiguous axis → ⊤
    }
    return ret == null ? 0 : ret;
  }

  /**
   * Reads field {@code "0"} of the {@code values} list/tuple and returns the shapes of that
   * element, or {@code null} if the field can't be resolved.
   */
  private Set<List<Dimension<?>>> getShapesOfFirstElement(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog) {
    OrdinalSet<InstanceKey> firstElemPts = getFirstElementPts(builder, listAsin, catalog);
    if (firstElemPts == null) return null;
    return this.getShapesOfValue(builder, firstElemPts);
  }

  /**
   * Resolves the points-to set of field {@code "0"} on the given list/tuple alloc, or {@code null}
   * if the field can't be resolved.
   */
  private OrdinalSet<InstanceKey> getFirstElementPts(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode listAsin,
      OrdinalSet<InstanceKey> catalog) {
    for (InstanceKey catalogIK : catalog) {
      if (!(catalogIK instanceof ConstantKey)) continue;
      Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
      if (fieldIndex == null || fieldIndex != 0) continue;
      FieldReference subscript =
          FieldReference.findOrCreate(Root, findOrCreateAsciiAtom("0"), Root);
      IField f = builder.getClassHierarchy().resolveField(subscript);
      if (f == null) continue;
      PointerKey pk = builder.getPointerKeyForInstanceField(listAsin, f);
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
   * {@inheritDoc}
   *
   * <p>The {@code values} list, which TensorFlow converts to a tensor (wala/ML#961).
   */
  @Override
  protected List<TensorArgument> argumentsRaisingOnNone() {
    return List.of(new TensorArgument(Parameters.VALUES.getIndex(), this.getValuesParameterName()));
  }

  /**
   * {@inheritDoc}
   *
   * <p>A stack also cannot execute when its {@code values} list cannot become a tensor; see {@link
   * #listArgumentCannotExecute(PropagationCallGraphBuilder, int)}.
   */
  @Override
  public boolean cannotExecute(PropagationCallGraphBuilder builder) {
    return super.cannotExecute(builder)
        || this.listArgumentCannotExecute(builder, Parameters.VALUES.getIndex());
  }
}
