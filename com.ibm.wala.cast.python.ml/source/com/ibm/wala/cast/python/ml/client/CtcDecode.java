package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT64;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Generator for {@code tf.keras.backend.ctc_decode(y_pred, input_length, greedy=True,
 * beam_width=100, top_paths=1)} (<a
 * href="https://github.com/wala/ML/issues/1468">wala/ML#1468</a>). It returns a pair: a list of
 * decoded sequences, each an {@code int64} tensor of shape {@code (batch, decoded length)} padded
 * with {@code -1}, and the {@code float32} log probabilities of shape {@code (batch, top_paths)}.
 * The batch is {@code y_pred}'s leading dimension, and the decoded length varies per call, so it is
 * dynamic.
 *
 * <p>The summary returns a tuple holding the list, which holds the first sequence, and the log
 * probabilities, so a component is read at its path: {@code [0, 0]} for the first sequence and
 * {@code [1]} for the log probabilities. The list itself is no tensor. A beam search with {@code
 * top_paths} above one decodes that many sequences, of which only the first, {@code [0, 0]}, is
 * modeled; {@code [0, k]} for a later {@code k} reads nothing.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/backend/ctc_decode">tf.keras.backend.ctc_decode</a>
 */
public class CtcDecode extends TensorGenerator implements TupleElementProvider {

  /** The tuple position of the list of decoded sequences. */
  private static final int DECODED_INDEX = 0;

  /** The tuple position of the log probabilities. */
  private static final int LOG_PROBABILITIES_INDEX = 1;

  /** The path of the first decoded sequence. */
  private static final List<Object> SEQUENCE_PATH = List.of(DECODED_INDEX, 0);

  /** The path of the log probabilities. */
  private static final List<Object> LOG_PROBABILITIES_PATH = List.of(LOG_PROBABILITIES_INDEX);

  /**
   * Parameter positions and keyword names, matching {@code tensorflow.xml}'s {@code paramNames}
   * after the implicit {@code self} receiver.
   */
  protected enum Parameters {
    /** The class probabilities, of shape {@code (batch, time, classes)}. */
    Y_PRED,

    /** The input lengths; not consumed by this generator. */
    INPUT_LENGTH,

    /** Whether to decode greedily, giving one path; default {@code True}. */
    GREEDY,

    /** The beam width; not consumed by this generator. */
    BEAM_WIDTH,

    /** How many paths a beam search returns; default {@code 1}. */
    TOP_PATHS;

    /**
     * Lowercase keyword name used in argument-resolution helpers.
     *
     * @return The lowercased enum name.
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

  protected CtcDecode(PointsToSetVariable source) {
    super(source);
  }

  protected CtcDecode(CGNode node) {
    super(node);
  }

  @Override
  public boolean yieldsTuple(PropagationCallGraphBuilder builder) {
    return true;
  }

  @Override
  public boolean resolvesPath(PropagationCallGraphBuilder builder, List<Object> path) {
    return path.equals(SEQUENCE_PATH) || path.equals(LOG_PROBABILITIES_PATH);
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForPath(
      PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.equals(SEQUENCE_PATH)) return this.withBatch(builder, DynamicDim.INSTANCE);
    if (path.equals(LOG_PROBABILITIES_PATH)) return this.withBatch(builder, this.getPaths(builder));
    return null;
  }

  @Override
  public Set<DType> getDTypesForPath(PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.equals(SEQUENCE_PATH)) return EnumSet.of(INT64);
    if (path.equals(LOG_PROBABILITIES_PATH)) return EnumSet.of(FLOAT32);
    return EnumSet.of(DType.UNKNOWN);
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForIndex(PropagationCallGraphBuilder builder, int index) {
    // The list of sequences is no tensor.
    if (index == DECODED_INDEX) return Collections.emptySet();
    if (index == LOG_PROBABILITIES_INDEX) return this.getShapesForPath(builder, List.of(index));
    return null;
  }

  @Override
  public Set<DType> getDTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    if (index == DECODED_INDEX) return Collections.emptySet();
    return this.getDTypesForPath(builder, List.of(index));
  }

  @Override
  public Set<TensorType> getTensorTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    // The list of sequences is no tensor, as its shapes and dtypes read.
    if (index == DECODED_INDEX) return Collections.emptySet();
    return this.getTensorTypesForPath(builder, List.of(index));
  }

  /**
   * The shapes of a rank-2 output whose leading dimension is {@code y_pred}'s batch.
   *
   * @param builder The builder.
   * @param second The second dimension.
   * @return The shapes; a dynamic batch where {@code y_pred}'s shape does not resolve.
   */
  private Set<List<Dimension<?>>> withBatch(
      PropagationCallGraphBuilder builder, Dimension<?> second) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (Dimension<?> batch : this.getBatches(builder)) ret.add(List.of(batch, second));
    return ret;
  }

  /**
   * The leading dimensions of {@code y_pred}'s shapes.
   *
   * @param builder The builder.
   * @return The batches, or an unresolved one when {@code y_pred}'s shape does not resolve, since
   *     that is no evidence of a {@code None} batch.
   */
  private Set<Dimension<?>> getBatches(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> shapes = null;
    OrdinalSet<InstanceKey> pts =
        this.getArgumentPointsToSet(
            builder, Parameters.Y_PRED.getIndex(), Parameters.Y_PRED.getName());
    if (pts != null && !pts.isEmpty()) shapes = this.getShapesOfValue(builder, pts);
    if (shapes == null || shapes.isEmpty())
      shapes =
          this.getArgumentShapeResultViaCallers(
                  builder, Parameters.Y_PRED.getIndex(), Parameters.Y_PRED.getName())
              .toLegacy();
    Set<Dimension<?>> ret = HashSetFactory.make();
    if (shapes != null)
      for (List<Dimension<?>> shape : shapes)
        if (shape == null || shape.isEmpty()) return Set.of(UnresolvedDim.INSTANCE);
        else ret.add(shape.get(0));
    return ret.isEmpty() ? Set.of(UnresolvedDim.INSTANCE) : ret;
  }

  /**
   * How many paths the log probabilities hold: one for a greedy decode, the default, and otherwise
   * {@code top_paths}, whose default is one.
   *
   * @param builder The builder.
   * @return The count, or an unresolved one when {@code top_paths} is passed but not a constant.
   */
  private Dimension<?> getPaths(PropagationCallGraphBuilder builder) {
    if (!this.isPassed(builder, Parameters.GREEDY) && !this.isPassed(builder, Parameters.TOP_PATHS))
      return new NumericDim(1);
    OrdinalSet<InstanceKey> greedy =
        this.getArgumentPointsToSet(
            builder, Parameters.GREEDY.getIndex(), Parameters.GREEDY.getName());
    if (greedy != null
        && !greedy.isEmpty()
        && !holdsUnknownValue(greedy)
        && getConstantValues(greedy, false).stream().allMatch(Boolean.TRUE::equals))
      return new NumericDim(1);
    if (!this.isPassed(builder, Parameters.TOP_PATHS)) return new NumericDim(1);
    OrdinalSet<InstanceKey> paths =
        this.getArgumentPointsToSet(
            builder, Parameters.TOP_PATHS.getIndex(), Parameters.TOP_PATHS.getName());
    if (paths != null && !holdsUnknownValue(paths))
      for (Object value : getConstantValues(paths, false))
        if (value instanceof Number number) return new NumericDim(number.intValue());
    return UnresolvedDim.INSTANCE;
  }

  /**
   * Whether the call passes a parameter, positionally or by keyword.
   *
   * @param builder The builder.
   * @param parameter The parameter.
   * @return {@code true} iff it is passed.
   */
  private boolean isPassed(PropagationCallGraphBuilder builder, Parameters parameter) {
    return this.isKeywordArgumentPresent(builder, parameter.getName())
        || this.getNumberOfPossiblePositionalArguments(builder).stream()
            .anyMatch(n -> n >= parameter.getIndex() + 1);
  }

  @Override
  protected Set<TensorType> getTensorTypes(PropagationCallGraphBuilder builder) {
    Set<TensorType> ret = HashSetFactory.make();
    ret.addAll(this.getTensorTypesForPath(builder, SEQUENCE_PATH));
    ret.addAll(this.getTensorTypesForPath(builder, LOG_PROBABILITIES_PATH));
    return ret;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    // The pair has no single tensor shape; each component's is read at its path.
    return null;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return EnumSet.of(INT64, FLOAT32);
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
