package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.util.TensorShapeUtil;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Generator for the 3-argument form of {@code tf.where(condition, x, y, name=None)}, which selects
 * per-element from {@code x} or {@code y} based on {@code condition}.
 *
 * <p>The output shape is the broadcast of all three inputs, and its dtype is {@code x}'s, which
 * TensorFlow requires {@code y} to share. A condition of a higher rank than {@code x} and {@code y}
 * therefore widens the result: {@code tf.where(mask, 1, 0)} with a rank-2 {@code mask} is rank 2,
 * not a scalar (wala/ML#482). The shape is the broadcast of each combination of the three inputs'
 * shapes; a condition of unknown shape, which may widen the result to any rank, makes it unknown. A
 * condition that is no tensor, such as a Python {@code bool}, is read as widening nothing, so the
 * shape is then that of {@code x} or {@code y}.
 *
 * <p>The dtype is the union over {@code x} and {@code y} rather than either alone because of static
 * imprecision: under the analyzer's lattice, the inferred sets for {@code x} and {@code y} can
 * disagree (e.g., when one is the result of a binary op whose PTS is empty). Unioning ensures we
 * don't drop {@code y}'s contribution.
 *
 * <p>The 1-argument form {@code tf.where(condition)} is semantically different &mdash; it returns
 * {@code int64} indices of the true entries &mdash; and has no test fixture today. This generator
 * targets the common 3-argument form. For the 1-argument form, the union over {@code x} and {@code
 * y} below resolves to ⊤ (both args are absent), which is a sound fallback.
 *
 * @see <a href="https://www.tensorflow.org/api_docs/python/tf/where">tf.where</a>
 * @see <a href="https://github.com/wala/ML/issues/422">wala/ML#422</a>.
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class Where extends TensorGenerator {

  /**
   * Parameter positions and keyword names for {@code tf.where(condition, x, y, name=None)}.
   * Ordinals match the position in the XML's {@code paramNames} after the implicit {@code self}
   * receiver, so {@code Parameters.CONDITION.getIndex() == 0} resolves to the first user-facing
   * positional argument.
   */
  protected enum Parameters {
    /** Boolean mask selecting between {@code x} (true) and {@code y} (false), per-element. */
    CONDITION,

    /** Tensor whose value is taken where {@code condition} is true; dtype/shape source. */
    X,

    /** Tensor whose value is taken where {@code condition} is false; dtype/shape source. */
    Y,

    /** Optional debug name for the op; not consumed by this generator. */
    NAME;

    /**
     * Lowercase keyword name used in {@link #getArgumentPointsToSet} / similar arg-resolution
     * helpers when the call site uses {@code keyword=value} syntax.
     *
     * @return The lowercased enum name (e.g. {@code "condition"}).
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

  protected Where(PointsToSetVariable source) {
    super(source);
  }

  protected Where(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> xShapes = shapesOfArg(builder, Parameters.X);
    Set<List<Dimension<?>>> yShapes = shapesOfArg(builder, Parameters.Y);
    // Lattice: `null` means ⊤ (unknown). If either side is ⊤, the union is ⊤ &mdash; taking only
    // the other side's concrete shapes would be an unsound narrowing (we'd claim the result is
    // exactly that shape when the unknown side could be any shape).
    if (xShapes == null || yShapes == null) return null;
    Set<List<Dimension<?>>> values = broadcast(xShapes, yShapes);
    if (values == null) return null;
    Set<List<Dimension<?>>> conditionShapes = shapesOfArg(builder, Parameters.CONDITION);
    // A condition of unknown shape may widen the result to any rank (wala/ML#482).
    if (conditionShapes == null) return null;
    // An input that is no tensor (an empty set, ⊥) widens nothing, so only three inputs that are
    // no tensor give ⊥. Don't collapse that to `null` (⊤) &mdash; that would conflate ⊥ with ⊤.
    return broadcast(conditionShapes, values);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> xDTypes = dtypesOfArg(builder, Parameters.X);
    Set<DType> yDTypes = dtypesOfArg(builder, Parameters.Y);
    // Same lattice rule as `getDefaultShapes`: `null` means ⊤. If either side is ⊤, the result
    // is ⊤ &mdash; collapse to `{UNKNOWN}` rather than narrow to the concrete side.
    if (xDTypes == null || yDTypes == null) return EnumSet.of(DType.UNKNOWN);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    ret.addAll(xDTypes);
    ret.addAll(yDTypes);
    // An UNKNOWN member from either side keeps the union partial, the other members still the
    // dtypes that resolved (wala/ML#862).
    // Empty propagates as-is: empty set = ⊥ (provably not a tensor). Don't collapse to
    // `{UNKNOWN}` (⊤) &mdash; that would conflate ⊥ with ⊤.
    return ret;
  }

  /**
   * The broadcast of two inputs' shapes, one member per combination that broadcasts. An input that
   * is no tensor (an empty set) widens nothing, so the other's shapes stand.
   *
   * @param a The first input's shapes.
   * @param b The second input's shapes.
   * @return The broadcast shapes, or {@code null} (⊤) when no combination broadcasts, since such
   *     inputs raise at run time and their shape is not read.
   */
  private static Set<List<Dimension<?>>> broadcast(
      Set<List<Dimension<?>>> a, Set<List<Dimension<?>>> b) {
    if (a.isEmpty()) return b;
    if (b.isEmpty()) return a;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> first : a)
      for (List<Dimension<?>> second : b)
        if (TensorShapeUtil.areBroadcastable(first, second))
          ret.add(TensorShapeUtil.getBroadcastedShapes(first, second));
    return ret.isEmpty() ? null : ret;
  }

  /**
   * PTS-first arg-shape resolver with caller-walk fallback. Mirrors {@link
   * PassThroughUnaryTensorGenerator}'s private helper but takes a {@link Parameters} enum.
   *
   * @param builder The propagation call graph builder.
   * @param param The argument to resolve.
   * @return The resolved shapes, or {@code null} if neither path recovers.
   */
  private Set<List<Dimension<?>>> shapesOfArg(
      PropagationCallGraphBuilder builder, Parameters param) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, param.getIndex(), param.getName());
    if (pts != null && !pts.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, pts);
      if (shapes != null && !shapes.isEmpty()) return shapes;
    }
    return this.getArgumentShapesViaCallers(builder, param.getIndex(), param.getName());
  }

  /**
   * Dtype counterpart of {@link #shapesOfArg}.
   *
   * @param builder The propagation call graph builder.
   * @param param The argument to resolve.
   * @return The resolved dtypes, or {@code null} if neither path recovers.
   */
  protected Set<DType> dtypesOfArg(PropagationCallGraphBuilder builder, Parameters param) {
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(builder, param.getIndex(), param.getName());
    if (pts != null && !pts.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, pts);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }
    return this.getArgumentDTypesViaCallers(builder, param.getIndex(), param.getName());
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
