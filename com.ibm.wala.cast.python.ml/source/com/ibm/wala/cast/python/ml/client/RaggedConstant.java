package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.lang.Math.max;
import static java.util.Collections.emptySet;
import static java.util.logging.Logger.getLogger;
import static java.util.stream.Collectors.toSet;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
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
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;
import java.util.logging.Logger;
import java.util.stream.StreamSupport;

/**
 * A representation of the `tf.ragged.constant()` API in TensorFlow.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/ragged/constant">tf.ragged.constant</a>.
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class RaggedConstant extends Constant {

  private static final Logger LOGGER = getLogger(RaggedConstant.class.getName());

  protected enum Parameters {
    PYLIST,
    DTYPE,
    RAGGED_RANK,
    INNER_SHAPE,
    NAME,
    ROW_SPLITS_DTYPE;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected RaggedConstant(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected RaggedConstant(CGNode node) {
    super(node);
  }

  /**
   * Signals that a {@code pylist} element (or a nested element) is neither a {@code list} nor a
   * {@code tuple}, so the ragged shape cannot be computed structurally. Thrown deep in the
   * recursive shape/dtype walk and caught at the {@link
   * #getShapesOfValue(PropagationCallGraphBuilder, OrdinalSet)} and {@link
   * #getDefaultDTypes(PropagationCallGraphBuilder)} entry points, where it floors the result to ⊤
   * (unknown) rather than aborting the whole analysis. <a
   * href="https://github.com/wala/ML/issues/612">wala/ML#612</a>.
   */
  private static final class UnresolvableRaggedElement extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /**
     * Constructs the exception for an element of the given type.
     *
     * @param reference The type of the unresolvable element.
     */
    UnresolvableRaggedElement(TypeReference reference) {
      super("Expected a list or tuple, but found: " + reference + ".");
    }
  }

  protected int getPylistParameterPosition() {
    return Parameters.PYLIST.getIndex();
  }

  protected String getPylistParameterName() {
    return Parameters.PYLIST.getName();
  }

  @Override
  protected int getValueParameterPosition() {
    return this.getPylistParameterPosition();
  }

  @Override
  protected String getValueParameterName() {
    return this.getPylistParameterName();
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

  protected int getRaggedRankParameterPosition() {
    return Parameters.RAGGED_RANK.getIndex();
  }

  protected String getRaggedRankParameterName() {
    return Parameters.RAGGED_RANK.getName();
  }

  protected int getRaggedRankArgumentValueNumber(PropagationCallGraphBuilder builder) {
    return this.getArgumentValueNumber(
        builder, this.getRaggedRankParameterPosition(), getRaggedRankParameterName(), true);
  }

  protected int getInnerShapeParameterPosition() {
    return Parameters.INNER_SHAPE.getIndex();
  }

  protected String getInnerShapeParameterName() {
    return Parameters.INNER_SHAPE.getName();
  }

  protected int getInnerShapeArgumentValueNumber(PropagationCallGraphBuilder builder) {
    return this.getArgumentValueNumber(
        builder, this.getInnerShapeParameterPosition(), getInnerShapeParameterName(), true);
  }

  private static Set<Integer> getPossibleInnerListLengths(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> pts) {
    Set<Integer> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey ik : pts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      TypeReference reference = asin.concreteType().getReference();

      // A `list` or `tuple`.
      if (reference.equals(list) || reference.equals(tuple)) {
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        assert objectCatalogPointsToSet.iterator().hasNext();

        InstanceKey catalogIK =
            objectCatalogPointsToSet
                .iterator()
                .next(); // Just need one element to check inner length.

        ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
        Object constantKeyValue = constantKey.getValue();

        Integer fieldIndex = (Integer) constantKeyValue;

        FieldReference subscript =
            FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

        IField f = builder.getClassHierarchy().resolveField(subscript);

        PointerKey pointerKey = builder.getPointerKeyForInstanceField(asin, f);

        OrdinalSet<InstanceKey> instanceFieldPointsToSet =
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKey));

        boolean containsAllListsOrTuples =
            StreamSupport.stream(instanceFieldPointsToSet.spliterator(), false)
                .allMatch(
                    ifk -> {
                      AllocationSiteInNode innerAsin = getAllocationSiteInNode(ifk);

                      if (innerAsin == null) return false;

                      TypeReference innerReference = innerAsin.concreteType().getReference();
                      return innerReference.equals(list) || innerReference.equals(tuple);
                    });

        if (!containsAllListsOrTuples) ret.add(objectCatalogPointsToSet.size());
        else ret.addAll(getPossibleInnerListLengths(builder, instanceFieldPointsToSet));
      } else throw new UnresolvableRaggedElement(reference);
    }

    return ret;
  }

  private static Set<Integer> getPossibleOuterListLengths(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {
    Set<Integer> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey valueIK : valuePointsToSet) {
      AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
      TypeReference reference = asin.concreteType().getReference();

      // A `list` or `tuple`.
      if (reference.equals(list) || reference.equals(tuple)) {
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        ret.add(objectCatalogPointsToSet.size());
      } else throw new UnresolvableRaggedElement(reference);
    }

    return ret;
  }

  private static boolean containsScalars(PropagationCallGraphBuilder builder, InstanceKey ik) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    if (ik instanceof ConstantKey) return true; // Scalar value.
    else {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      TypeReference reference = asin.concreteType().getReference();

      // A nested `list`, `tuple`, or `np.ndarray`.
      if (reference.equals(list) || reference.equals(tuple)) {
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        for (InstanceKey catalogIK : objectCatalogPointsToSet) {
          ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
          Object constantKeyValue = constantKey.getValue();

          Integer fieldIndex = (Integer) constantKeyValue;

          FieldReference subscript =
              FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

          IField f = builder.getClassHierarchy().resolveField(subscript);

          PointerKey pointerKey = builder.getPointerKeyForInstanceField(asin, f);

          OrdinalSet<InstanceKey> instanceFieldPointsToSet =
              excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKey));

          for (InstanceKey fieldIK : instanceFieldPointsToSet)
            if (containsScalars(builder, fieldIK)) return true;
        }
      } else throw new UnresolvableRaggedElement(reference);
    }

    return false;
  }

  private static int getMaximumDepthOfEmptyList(
      PropagationCallGraphBuilder builder, InstanceKey valueIK) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    int maxDepth = 0;

    AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
    TypeReference reference = asin.concreteType().getReference();

    // A nested `list` or `tuple`.
    if (reference.equals(list) || reference.equals(tuple)) {
      OrdinalSet<InstanceKey> objectCatalogPointsToSet =
          excludeClientOnlyCatalogKeys(
              pointerAnalysis.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));

      for (InstanceKey catalogIK : objectCatalogPointsToSet) {
        ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
        Object constantKeyValue = constantKey.getValue();

        Integer fieldIndex = (Integer) constantKeyValue;

        FieldReference subscript =
            FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

        IField f = builder.getClassHierarchy().resolveField(subscript);

        PointerKey pointerKey = builder.getPointerKeyForInstanceField(asin, f);

        OrdinalSet<InstanceKey> instanceFieldPointsToSet =
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKey));

        if (instanceFieldPointsToSet.isEmpty())
          // An empty list at this field.
          maxDepth = max(maxDepth, 0);

        for (InstanceKey fieldIK : instanceFieldPointsToSet) {
          int depthOfField = getMaximumDepthOfEmptyList(builder, fieldIK);
          maxDepth = max(maxDepth, 1 + depthOfField);
        }
      }
    } else throw new UnresolvableRaggedElement(reference);

    return maxDepth;
  }

  private static int getMaximumDepthOfScalars(
      PropagationCallGraphBuilder builder, InstanceKey valueIK) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    int maxDepth = 0;

    if (valueIK instanceof ConstantKey) maxDepth = max(maxDepth, 0); // Scalar value.
    else {
      AllocationSiteInNode asin = getAllocationSiteInNode(valueIK);
      TypeReference reference = asin.concreteType().getReference();

      // A nested `list`, `tuple`, or `np.ndarray`.
      if (reference.equals(list) || reference.equals(tuple)) {
        OrdinalSet<InstanceKey> objectCatalogPointsToSet =
            excludeClientOnlyCatalogKeys(
                pointerAnalysis.getPointsToSet(
                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                        .getPointerKeyForObjectCatalog(asin)));

        for (InstanceKey catalogIK : objectCatalogPointsToSet) {
          ConstantKey<?> constantKey = (ConstantKey<?>) catalogIK;
          Object constantKeyValue = constantKey.getValue();

          Integer fieldIndex = (Integer) constantKeyValue;

          FieldReference subscript =
              FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);

          IField f = builder.getClassHierarchy().resolveField(subscript);

          PointerKey pointerKey = builder.getPointerKeyForInstanceField(asin, f);

          OrdinalSet<InstanceKey> instanceFieldPointsToSet =
              excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pointerKey));

          for (InstanceKey fieldIK : instanceFieldPointsToSet) {
            int depthOfField = getMaximumDepthOfScalars(builder, fieldIK);
            maxDepth = max(maxDepth, 1 + depthOfField);
          }
        }
      } else throw new UnresolvableRaggedElement(reference);
    }

    return maxDepth;
  }

  @Override
  protected Set<List<Dimension<?>>> getShapesOfValue(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {
    // Returns a potentially ragged tensor with rank K and the specified `ragged_rank`, containing
    // the values from `pylist`.

    // All scalar values in `pylist` must have the same nesting depth K, and the returned
    // `RaggedTensor` will have rank K. If `pylist` contains no scalar values, then K is one greater
    // than the maximum depth of empty lists in `pylist`.

    // Step 1: Calculate K, the maximum depth of scalar values in `pylist`.
    // The shape rides on the `pylist` argument; when it's unresolvable (empty points-to set) floor
    // to ⊤ (unknown shape) rather than aborting the whole analysis. wala/ML#612.
    if (valuePointsToSet == null || valuePointsToSet.isEmpty()) {
      LOGGER.fine(
          () ->
              "Empty points-to set for value in source: "
                  + this.getSource()
                  + "; flooring shape to unknown.");
      return null;
    }

    try {
      return getShapesOfResolvedValue(builder, valuePointsToSet);
    } catch (UnresolvableRaggedElement e) {
      // A `pylist` element isn't a recognized list/tuple, so the structural shape walk can't
      // proceed. Floor to ⊤ (unknown shape) rather than aborting the analysis. wala/ML#612.
      LOGGER.fine(() -> e.getMessage() + " Flooring shape to unknown.");
      return null;
    }
  }

  /**
   * Computes the ragged shapes for a non-empty, structurally resolvable {@code pylist} points-to
   * set. Throws {@link UnresolvableRaggedElement} (caught by the caller and floored to ⊤) when an
   * element isn't a recognized {@code list} or {@code tuple}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param valuePointsToSet The non-empty points-to set of the {@code pylist} argument.
   * @return The possible ragged shapes, or {@code null} (⊤) when {@code inner_shape} is present but
   *     unparseable.
   */
  private Set<List<Dimension<?>>> getShapesOfResolvedValue(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    Set<InstanceKey> valuesWithScalars =
        StreamSupport.stream(valuePointsToSet.spliterator(), false)
            .filter(ik -> containsScalars(builder, ik))
            .collect(toSet());

    for (InstanceKey valueIK : valuePointsToSet) {
      int maxDepth = getMaximumDepthOfInstance(builder, valuesWithScalars, valueIK);
      LOGGER.fine("Maximum depth of `pylist`: " + maxDepth);

      // Step 2: Determine Ragged Rank (R).
      int K = maxDepth;
      LOGGER.fine("Tensor rank: " + K);

      Set<Long> rankArguments =
          this.getPossibleRaggedRankArguments(builder).stream()
              .filter(Objects::nonNull)
              .collect(toSet());

      Set<List<Dimension<?>>> rawInnerShapeArguments = this.getPossibleInnerShapeArguments(builder);
      // Soundness: a `null` from `getPossibleInnerShapeArguments` means `inner_shape` was
      // present but unparseable — the overall ragged-constant shape must be ⊤ in that case.
      if (rawInnerShapeArguments == null) return null;
      Set<List<Dimension<?>>> innerShapeArguments =
          rawInnerShapeArguments.stream().filter(Objects::nonNull).collect(toSet());

      if (rankArguments.isEmpty())
        // Default ragged rank.
        if (innerShapeArguments.isEmpty()) rankArguments.add(max(0, K - 1L));
        else
          for (List<Dimension<?>> innerShape : innerShapeArguments)
            rankArguments.add(max(0, K - 1L - innerShape.size()));

      for (Long R : rankArguments) {
        LOGGER.fine("Ragged rank: " + R);

        // Step 3: Construct shape with rank K and ragged rank R.
        // The final shape is constructed by concatenating the Ragged Portion and the Uniform
        // Portion.

        // Part A: The Ragged Portion (Dimensions 0 to R)

        // For the ragged dimensions, TensorFlow does not look for a uniform length. It assigns the
        // shape based on the row_splits.

        // Get the length of the outer list.
        Set<Integer> possibleOuterListLengths =
            getPossibleOuterListLengths(builder, valuePointsToSet);

        // FIXME: Doesn't seem right if there are multiple possible values. We need to create new
        // shapes to return in that case.
        for (int outerListLength : possibleOuterListLengths) {
          LOGGER.fine("Outer list length: " + outerListLength);

          List<Dimension<?>> shape = new ArrayList<>();

          // Dim 0 (Batch): Always fixed. It is simply len(input_list).
          shape.add(new NumericDim(outerListLength));

          // The first R dimensions are ragged.
          // Dim 1 to R: These are assigned None (or ? in older outputs) in the static shape,
          // indicating they can vary.
          for (long i = 0L; i < R; i++) shape.add(RaggedDim.INSTANCE);

          // Part B: The Uniform Portion (Dimensions R + 1 to K)
          // If R < K - 1 (meaning you requested fewer ragged dimensions than the total depth),
          // TensorFlow enforces uniformity on the remaining inner dimensions.

          // 1. It checks the length of every sub-list at these levels.
          // 2. If any lengths differ, it throws a ValueError.
          // 3. If they match, that length becomes the fixed size for that dimension.

          if (R < K - 1) {
            Set<Integer> possibleInnerListLengths =
                getPossibleInnerListLengths(builder, valuePointsToSet);

            // Determine the uniform lengths for dimensions R + 1 to K - 1.
            for (int innerListLength : possibleInnerListLengths) {
              List<Dimension<?>> newShape = new ArrayList<>(shape.size());
              newShape.addAll(shape);

              for (long i = R + 1; i < K; i++) newShape.add(new NumericDim(innerListLength));

              ret.add(newShape);
            }

            continue;
          }

          if (!innerShapeArguments.isEmpty()) {
            for (List<Dimension<?>> innerShape : innerShapeArguments) {
              List<Dimension<?>> newShape = new ArrayList<>(shape.size());

              newShape.addAll(shape);
              newShape.addAll(innerShape);

              ret.add(newShape);
            }

            continue;
          }

          ret.add(shape);
        }
      }
    }

    return ret;
  }

  private static int getMaximumDepthOfInstance(
      PropagationCallGraphBuilder builder,
      Set<InstanceKey> instancesWithScalars,
      InstanceKey instance) {
    if (instancesWithScalars.contains(instance)) return getMaximumDepthOfScalars(builder, instance);
    else
      // If `pylist` contains no scalar values, then K is one greater than the maximum depth of
      // empty lists in `pylist`.
      return 1 + getMaximumDepthOfEmptyList(builder, instance);
  }

  protected Set<Long> getPossibleRaggedRankArguments(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getRaggedRankParameterPosition(), getRaggedRankParameterName());
    Set<Long> values = getPossibleLongValues(pointsToSet);
    // A null result means `ragged_rank` is not statically resolvable (wala/ML#669); treat it like
    // an unspecified argument (callers fall back to depth-based rank inference).
    return values == null ? Collections.emptySet() : values;
  }

  protected Set<List<Dimension<?>>> getPossibleInnerShapeArguments(
      PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getInnerShapeParameterPosition(), getInnerShapeParameterName());

    if (pointsToSet != null && !pointsToSet.isEmpty()) {
      // The helper still throws `IllegalStateException` for unparseable `inner_shape` forms
      // (e.g., a runtime tensor). The keep-throw contract is intentional &mdash; per wala/ML#471
      // the strict signal surfaces missing modeling rather than silently degrading. The
      // exception propagates up to the analysis driver; only `BroadcastTo` localizes a catch
      // (because runtime-tensor shape args are the legitimate use case there). Empty (no PTS
      // recovered, or `inner_shape` not provided at all) returns the empty set, distinct from
      // an unparseable form, and means "use defaults".
      return this.getShapesFromShapeArgument(builder, pointsToSet);
    } else return emptySet();
  }

  /**
   * {@inheritDoc}
   *
   * <p>If there no scalars, we default to <code>tf.float32</code>. This isn't in the documentation,
   * but it seems to be the case.
   *
   * @see The <a href="https://github.com/tensorflow/tensorflow/issues/105858">"Update default dtype
   *     description in ragged_factory_ops.py" GitHub issue</a>.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> valuePointsToSet =
        this.getArgumentPointsToSet(
            builder, this.getValueParameterPosition(), this.getValueParameterName());

    // The dtype rides on the `pylist` argument; when it's unresolvable (empty points-to set) floor
    // to ⊤ (unknown dtype) rather than aborting the whole analysis. wala/ML#612.
    if (valuePointsToSet == null || valuePointsToSet.isEmpty()) {
      LOGGER.fine(
          () ->
              "Empty points-to set for value in source: "
                  + this.getSource()
                  + "; flooring dtype to unknown.");
      return EnumSet.of(DType.UNKNOWN);
    }

    try {
      if (StreamSupport.stream(valuePointsToSet.spliterator(), false)
              .filter(ik -> containsScalars(builder, ik))
              .count()
          == 0) {
        LOGGER.fine("No scalars found in `pylist`; defaulting to `tf.float32` dtype.");
        return EnumSet.of(FLOAT32);
      }

      // Otherwise, there are values available to infer the dtype from.
      return super.getDefaultDTypes(builder);
    } catch (UnresolvableRaggedElement e) {
      // A `pylist` element isn't a recognized list/tuple, so the structural dtype walk can't
      // proceed. Floor to ⊤ (unknown dtype) rather than aborting the analysis. wala/ML#612.
      LOGGER.fine(() -> e.getMessage() + " Flooring dtype to unknown.");
      return EnumSet.of(DType.UNKNOWN);
    }
  }
}
