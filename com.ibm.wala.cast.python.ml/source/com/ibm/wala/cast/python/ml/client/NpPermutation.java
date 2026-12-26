package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Modeling of {@code numpy.random.permutation(x)}, and of the {@code RandomState} method of the
 * same name (<a href="https://github.com/wala/ML/issues/858">wala/ML#858</a>).
 *
 * <p>The operation has two arms, and they disagree about the result's shape, so the argument
 * decides which applies:
 *
 * <ul>
 *   <li><b>An array argument.</b> The draw shuffles along the FIRST axis and rearranges nothing
 *       else, so the result has the argument's shape exactly. This is the arm that matters in
 *       practice and the one the subject idiom uses.
 *   <li><b>An integer argument.</b> The result is a shuffled {@code arange}, a rank-one array of
 *       that length with dtype {@code int64}.
 * </ul>
 *
 * <p>The arms have to be distinguished rather than collapsed into a pass-through. An integer's own
 * shape is the scalar {@code ()}, so passing it through would report a scalar where the runtime
 * produces a vector, which is a confidently wrong shape rather than a missing one. Both were
 * checked against NumPy 1.23.5. NumPy raises on any other rank-0 argument, a 0-d array or a float,
 * so a rank-0 argument the array arm reads is an integer, such as one of unknown value (<a
 * href="https://github.com/wala/ML/issues/1571">wala/ML#1571</a>).
 *
 * <p>An argument that resolves to neither leaves the result at ⊤, which is the honest reading: the
 * shape is the argument's and the argument's is unknown.
 */
public class NpPermutation extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(NpPermutation.class.getName());

  /** The 0-based position of the argument, after {@code self}. */
  private static final int X_PARAMETER_POSITION = 0;

  /** The keyword name of the argument. */
  private static final String X_PARAMETER_NAME = "x";

  protected NpPermutation(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the {@code ndarray} this operation
   * allocates.
   *
   * @param node The synthetic {@code do()} node that allocated the value.
   */
  protected NpPermutation(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Integer length = this.resolveStaticIntArgument(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME);

    if (length != null) {
      // The integer arm: a shuffled `arange`, so rank one of that length. Reached only when the
      // argument is a statically resolvable integer, which an array argument never is.
      LOGGER.fine(() -> "NpPermutation: integer argument " + length + "; result is rank one.");
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      ret.add(List.of(new NumericDim(length)));
      return ret;
    }

    OrdinalSet<InstanceKey> argumentPointsToSet =
        this.getArgumentPointsToSet(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME);

    if (isIntegralArgument(argumentPointsToSet)) {
      // Still the integer arm, with a length that does not resolve to one value: the argument is
      // numeric at every site but carries more than one, so `resolveStaticIntArgument` declines.
      // Falling through to the array arm here would map a number to its own scalar shape and
      // report `()` where the runtime gives a vector, which is the confidently wrong shape this
      // class exists to avoid, reached by the other route. The rank is known regardless of the
      // length, so the extent is what degrades.
      LOGGER.fine(() -> "NpPermutation: integral argument of unresolved length; rank one.");
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      ret.add(List.of(UnresolvedDim.INSTANCE));
      return ret;
    }

    // The array arm: the shape survives the draw unchanged, except a rank-0 argument's.
    Set<List<Dimension<?>>> argumentShapes =
        this.getArrayArgumentShapes(builder, argumentPointsToSet);

    // ⊤ when the argument does not resolve anywhere: the result is still an array shaped like its
    // argument, never ⊥.
    if (argumentShapes == null) return null;

    // A rank-0 argument is an integer the analysis holds no value for, such as `int(5e2)`, whose
    // result carries no allocation: NumPy raises on any other rank-0 argument, a 0-d array or a
    // float. So it is the integer arm, a vector of unresolved length, and never the scalar the
    // pass-through would report (wala/ML#1571).
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    for (List<Dimension<?>> shape : argumentShapes)
      ret.add(shape.isEmpty() ? List.of(UnresolvedDim.INSTANCE) : shape);

    return ret;
  }

  /**
   * The shapes of the argument as an array, read from its points-to set or, when that holds nothing
   * typed, in the callers' frames.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @param argumentPointsToSet The argument's points-to set.
   * @return The argument's shapes, or {@code null} when they don't resolve anywhere.
   */
  private Set<List<Dimension<?>>> getArrayArgumentShapes(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> argumentPointsToSet) {
    Set<List<Dimension<?>>> preserved = this.getShapesOfValue(builder, argumentPointsToSet);

    if (preserved != null && !preserved.isEmpty()) {
      LOGGER.fine(() -> "NpPermutation: array argument; preserved shapes " + preserved + ".");
      return preserved;
    }

    // The argument is frequently overlay-resolved (e.g. a transpose result) and carries no
    // points-to allocation into the synthetic draw node, so its points-to set is empty even though
    // the analysis has its shape. Read it in the caller's frame instead (the wala/ML#718
    // caller-aware path, as in ElementWiseOperation), where the argument's value number resolves
    // through its own generator.
    Set<List<Dimension<?>>> viaCallers =
        this.getArgumentShapeResultViaCallers(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME)
            .toLegacy();
    LOGGER.fine(() -> "NpPermutation: array argument; caller-resolved shapes " + viaCallers + ".");
    return viaCallers == null || viaCallers.isEmpty() ? null : viaCallers;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Integer length = this.resolveStaticIntArgument(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME);

    // The integer arm produces indices, whatever the integer's own dtype.
    if (length != null) return EnumSet.of(DType.INT64);

    OrdinalSet<InstanceKey> argumentPointsToSet =
        this.getArgumentPointsToSet(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME);

    // The dtype shares the shape's edge: an integral argument whose length does not resolve is
    // still the integer arm, and its result is still indices rather than the argument's own dtype.
    if (isIntegralArgument(argumentPointsToSet)) return EnumSet.of(DType.INT64);

    // A rank-0 argument is the integer arm too, as the shape reads it (wala/ML#1571). When every
    // shape is rank 0, the result is indices alone; when only some are, the indices join the
    // argument's own dtypes, which then include the integer's.
    Set<List<Dimension<?>>> argumentShapes =
        this.getArrayArgumentShapes(builder, argumentPointsToSet);
    boolean integral = argumentShapes != null && argumentShapes.stream().anyMatch(List::isEmpty);

    if (integral && argumentShapes.stream().allMatch(List::isEmpty)) return EnumSet.of(DType.INT64);

    Set<DType> argumentDTypes = this.getArrayArgumentDTypes(builder, argumentPointsToSet);

    if (!integral) return argumentDTypes;

    Set<DType> ret = EnumSet.copyOf(argumentDTypes);
    ret.add(DType.INT64);
    return ret;
  }

  /**
   * The dtypes of the argument as an array, read from its points-to set or, when that holds nothing
   * typed, in the callers' frames.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @param argumentPointsToSet The argument's points-to set.
   * @return The argument's dtypes, {@link DType#UNKNOWN} when they don't resolve anywhere.
   */
  private Set<DType> getArrayArgumentDTypes(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> argumentPointsToSet) {
    Set<DType> preserved = this.getDTypesOfValue(builder, argumentPointsToSet);
    if (preserved != null && !preserved.isEmpty()) return preserved;

    // As with the shape, fall back to the caller frame when the argument's points-to set is empty
    // (an overlay-resolved argument, e.g. a transpose result).
    Set<DType> viaCallers =
        this.getArgumentDTypesViaCallers(builder, X_PARAMETER_POSITION, X_PARAMETER_NAME);
    return viaCallers == null || viaCallers.isEmpty() ? EnumSet.of(DType.UNKNOWN) : viaCallers;
  }

  /**
   * Whether the argument is an integer at every site it can hold, which selects the integer arm
   * whether or not a single length resolves.
   *
   * <p>Separate from {@link #resolveStaticIntArgument}, which answers a narrower question: that
   * helper declines a multi-valued argument, and declining is not the same as the argument not
   * being an integer. Treating the decline as "not an integer" sends a numeric argument down the
   * array arm, whose pass-through maps a number to the scalar shape the number itself has.
   *
   * @param argumentPointsToSet The argument's points-to set.
   * @return {@code true} iff the set is non-empty and every member is a numeric constant.
   */
  private static boolean isIntegralArgument(OrdinalSet<InstanceKey> argumentPointsToSet) {
    if (argumentPointsToSet == null || argumentPointsToSet.isEmpty()) return false;

    for (InstanceKey instanceKey : argumentPointsToSet) {
      if (!(instanceKey instanceof ConstantKey)) return false;
      if (!(((ConstantKey<?>) instanceKey).getValue() instanceof Number)) return false;
    }

    return true;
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
   * Returns the producing library of the modeled value: a NumPy draw, so the value is an ndarray
   * (wala/ML#724).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@link TensorOrigin#NUMPY}, singleton.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    return EnumSet.of(TensorOrigin.NUMPY);
  }
}
