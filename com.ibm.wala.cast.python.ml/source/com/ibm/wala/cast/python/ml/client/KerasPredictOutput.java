package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.dict;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Generator for one output of a Keras model's {@code predict} (<a
 * href="https://github.com/wala/ML/issues/1535">wala/ML#1535</a>). {@code predict} runs the model
 * on batches of {@code x} and returns each output as a NumPy array, the outputs of the batches
 * concatenated along the first axis. So the array has the forward pass's output's dtype and its
 * axes after the first, and as many rows as {@code x} has, or, where {@code steps} and {@code
 * batch_size} are both given, as the first {@code steps} batches hold.
 *
 * <p>The rows are those of an array or tensor {@code x}. A NumPy array's extents are fixed run-time
 * integers, never {@code None}, so rows that are not a known number, and the rows of an {@code x}
 * that is a dataset, a list, tuple or dict of inputs, or another object, are an {@link
 * UnresolvedDim}.
 *
 * <p>The output's shapes are read exactly: a member of the output whose shape does not resolve is
 * the record's unknown remainder, not dropped, so the legacy read of a partial is {@code null}. The
 * dtypes are the output's, read as every generator reads a value's dtypes, since the engine has no
 * record-carrying dtype read.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/Model#predict">tf.keras.Model.predict</a>
 */
public class KerasPredictOutput extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(KerasPredictOutput.class.getName());

  /** The positional index of the forward pass's output, after the receiver. */
  private static final int OUTPUT = 0;

  /** The positional index of {@code predict}'s {@code x}, after the receiver. */
  private static final int X = 1;

  /** The positional index of {@code predict}'s {@code batch_size}, after the receiver. */
  private static final int BATCH_SIZE = 2;

  /** The positional index of {@code predict}'s {@code steps}, after the receiver. */
  private static final int STEPS = 3;

  /** The keyword name of {@code predict}'s {@code batch_size}. */
  private static final String BATCH_SIZE_NAME = "batch_size";

  /** The keyword name of {@code predict}'s {@code steps}. */
  private static final String STEPS_NAME = "steps";

  /**
   * The positional index of {@code batch_size} in a call of {@code predict}, after the receiver, as
   * {@link FitDataGenerator} reads it.
   */
  private static final int PREDICT_BATCH_SIZE = 2;

  /**
   * The positional index of {@code steps} in a call of {@code predict}, after the receiver, as
   * {@link FitDataGenerator} reads it.
   */
  private static final int PREDICT_STEPS = 4;

  protected KerasPredictOutput(PointsToSetVariable source) {
    super(source);
  }

  protected KerasPredictOutput(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return this.getDefaultShapeResult(builder).toLegacy();
  }

  @Override
  protected ShapeResult getDefaultShapeResult(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> output = this.getArgumentPointsToSet(builder, OUTPUT, "output");
    ShapeResult outputShapes = this.getShapeResultOfValue(builder, output, true);
    if (outputShapes.isBottom()) return ShapeResult.unknown();

    Set<Dimension<?>> rows = this.readRows(builder);
    Set<List<Dimension<?>>> members = HashSetFactory.make();

    for (List<Dimension<?>> shape : outputShapes.members()) {
      // `predict` raises on a rank-0 output, so no array comes from one. The member is kept as read
      // rather than dropped, so that the shapes stay paired with the dtypes, which keep it too.
      if (shape.isEmpty()) {
        members.add(shape);
        continue;
      }

      for (Dimension<?> row : rows) {
        List<Dimension<?>> concatenated = new ArrayList<>(shape);
        concatenated.set(0, row);
        members.add(concatenated);
      }
    }

    ShapeResult ret = new ShapeResult(members, outputShapes.hasUnknown());
    LOGGER.fine(
        () -> "KerasPredictOutput.getDefaultShapeResult: " + this.getNode() + " -> " + ret + ".");
    return ret;
  }

  /**
   * The model calls whose results the forward pass's output may be, each with its output displays,
   * when every one is a functional model's call whose outputs are a list or a tuple display
   * (wala/ML#1157). Such a call returns a list of the outputs, which its result stands in for as
   * one tensor, and {@code predict} then returns a list of arrays, one per output.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The calls and their displays, or {@code null} when the output may be anything else.
   */
  private List<Pair<ModelCall, List<ModelCall.OutputDisplay>>> sequenceOutputs(
      PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> output = this.getArgumentPointsToSet(builder, OUTPUT, "output");
    if (output == null || output.isEmpty()) return null;
    List<Pair<ModelCall, List<ModelCall.OutputDisplay>>> ret = new ArrayList<>();

    for (InstanceKey key : output) {
      AllocationSiteInNode allocation = getAllocationSiteInNode(key);
      if (allocation == null) return null;

      TensorGenerator generator;
      try {
        generator = createManualGenerator(allocation.getNode(), allocation, builder);
      } catch (IllegalArgumentException e) {
        return null;
      }
      if (!(generator instanceof ModelCall call)) return null;

      List<ModelCall.OutputDisplay> displays = call.getSequenceOutputGenerators(builder);
      if (displays == null) return null;
      ret.add(Pair.make(call, displays));
    }
    return ret;
  }

  /**
   * Whether an element of this array is an array of one of a functional model's outputs rather than
   * a slice of one array; see {@link #sequenceOutputs}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff the forward pass's output is a list or tuple of outputs.
   */
  boolean hasSequenceOutputs(PropagationCallGraphBuilder builder) {
    return this.sequenceOutputs(builder) != null;
  }

  /**
   * The shapes of an element of this array where it is a list of arrays ({@link
   * #hasSequenceOutputs}): those of the output at the index, or of every output where the index is
   * not a constant, with {@code x}'s rows, as {@code predict} concatenates the batches of each. A
   * list of one output is returned as that output's array itself, whose element is a row.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param index The element's constant index, or {@code null} for any element.
   * @return The shapes, empty when the index is out of range, or {@code null} when an output's
   *     shapes do not resolve.
   */
  Set<List<Dimension<?>>> getOutputElementShapes(
      PropagationCallGraphBuilder builder, Integer index) {
    Set<Dimension<?>> rows = this.readRows(builder);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    for (Pair<ModelCall, List<ModelCall.OutputDisplay>> outputs : this.sequenceOutputs(builder))
      for (ModelCall.OutputDisplay display : outputs.snd) {
        Set<List<Dimension<?>>> shapes =
            outputs.fst.getOutputElementShapes(builder, List.of(display), index);
        if (shapes == null) return null;

        for (List<Dimension<?>> shape : shapes) {
          if (display.unwrapped() || shape.isEmpty()) {
            ret.add(shape);
            continue;
          }

          for (Dimension<?> row : rows) {
            List<Dimension<?>> concatenated = new ArrayList<>(shape);
            concatenated.set(0, row);
            ret.add(concatenated);
          }
        }
      }
    return ret;
  }

  /**
   * The dtypes of an element of this array where it is a list of arrays ({@link
   * #hasSequenceOutputs}), as {@link #getOutputElementShapes} gives its shapes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param index The element's constant index, or {@code null} for any element.
   * @return The dtypes.
   */
  Set<DType> getOutputElementDTypes(PropagationCallGraphBuilder builder, Integer index) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (Pair<ModelCall, List<ModelCall.OutputDisplay>> outputs : this.sequenceOutputs(builder))
      ret.addAll(outputs.fst.getOutputElementDTypes(builder, outputs.snd, index));
    return ret;
  }

  /**
   * The possible numbers of rows of the array: those of {@code x}, each limited to {@code steps}
   * batches of {@code batch_size} rows where both are given.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The possible numbers of rows, never empty.
   */
  private Set<Dimension<?>> readRows(PropagationCallGraphBuilder builder) {
    Limits limits = this.readLimits(builder);
    Set<Dimension<?>> ret = HashSetFactory.make();

    for (Dimension<?> rows : this.readInputRows(builder)) {
      if (limits.whole()) ret.add(rows);

      for (long limit : limits.rows())
        ret.add(
            rows instanceof NumericDim numeric && numeric.value() != null
                ? new NumericDim((int) Math.min(numeric.value(), limit))
                : UnresolvedDim.INSTANCE);

      if (limits.unknown()) ret.add(UnresolvedDim.INSTANCE);
    }
    return ret;
  }

  /**
   * The possible numbers of rows of {@code x}: the first axis of each array or tensor it may be,
   * and an {@link UnresolvedDim} for each other object, for an object whose shape does not resolve,
   * and for a first axis that is not a number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The possible numbers of rows, never empty.
   */
  private Set<Dimension<?>> readInputRows(PropagationCallGraphBuilder builder) {
    Set<Dimension<?>> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> x = this.getArgumentPointsToSet(builder, X, "x");

    if (x == null || x.isEmpty()) {
      ret.add(UnresolvedDim.INSTANCE);
      return ret;
    }
    List<InstanceKey> arrays = new ArrayList<>();

    for (InstanceKey object : x) {
      TypeReference type = object.concreteType().getReference();

      if (type.equals(list)
          || type.equals(tuple)
          || type.equals(dict)
          || type.getName().toString().startsWith(TensorFlowTypes.DATA_PACKAGE_PREFIX))
        ret.add(UnresolvedDim.INSTANCE);
      else arrays.add(object);
    }

    if (!arrays.isEmpty()) {
      ShapeResult shapes =
          this.getShapeResultOfValue(
              builder,
              OrdinalSet.toOrdinalSet(arrays, builder.getPointerAnalysis().getInstanceKeyMapping()),
              true);

      if (shapes.hasUnknown() || shapes.members().isEmpty()) ret.add(UnresolvedDim.INSTANCE);

      for (List<Dimension<?>> shape : shapes.members())
        ret.add(
            !shape.isEmpty() && shape.get(0) instanceof NumericDim
                ? shape.get(0)
                : UnresolvedDim.INSTANCE);
    }
    return ret;
  }

  /**
   * How {@code steps} and {@code batch_size} may limit the rows. Keras runs {@code predict} on the
   * first {@code steps} batches only, so where both are given the array has at most their product
   * of rows. Where {@code steps} is not given, is {@code None} or is zero, every batch runs, and
   * where {@code batch_size} is not given or is {@code None}, Keras sizes the batches from the
   * steps, which then cover every row.
   *
   * @param whole Whether the rows may be all of {@code x}'s.
   * @param rows The possible limits, each the product of a {@code steps} and a {@code batch_size}.
   * @param unknown Whether the rows may be limited by a number that is not known.
   */
  private record Limits(boolean whole, Set<Long> rows, boolean unknown) {}

  /**
   * The limits that {@code steps} and {@code batch_size} put on the rows, over every call of {@code
   * predict} that makes this array.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The limits.
   */
  private Limits readLimits(PropagationCallGraphBuilder builder) {
    Set<CGNode> predicts = this.predictNodes(builder);
    if (predicts.isEmpty()) return new Limits(true, Set.of(), true);

    Set<Long> steps = this.readCount(builder, predicts, STEPS, PREDICT_STEPS, STEPS_NAME);
    if (steps == null) return new Limits(true, Set.of(), true);

    boolean whole = false;
    boolean unknown = false;
    Set<Long> rows = HashSetFactory.make();

    for (Long step : steps) {
      if (step == null) {
        whole = true;
        continue;
      }

      Set<Long> sizes =
          this.readCount(builder, predicts, BATCH_SIZE, PREDICT_BATCH_SIZE, BATCH_SIZE_NAME);

      if (sizes == null) {
        unknown = true;
        continue;
      }

      for (Long size : sizes)
        if (size == null) whole = true;
        else rows.add(step * size);
    }
    return new Limits(whole, rows, unknown);
  }

  /**
   * The possible values of a count argument of {@code predict}, {@code steps} or {@code
   * batch_size}, with {@code null} for one that is surely not given, is {@code None} or is zero,
   * which Keras reads as none.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param predicts The nodes of the calls of {@code predict} that make this array.
   * @param position The argument's position in the call of this op.
   * @param predictPosition The argument's position in a call of {@code predict}.
   * @param name The argument's keyword name.
   * @return The possible values, or {@code null} when they are not known: a value that is not a
   *     constant or is negative, or an argument that may be given though no value of it is read,
   *     since only an argument that is surely absent is none (wala/ML#865).
   */
  private Set<Long> readCount(
      PropagationCallGraphBuilder builder,
      Set<CGNode> predicts,
      int position,
      int predictPosition,
      String name) {
    Set<Long> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> values = this.getArgumentPointsToSet(builder, position, name);

    if (values == null || values.isEmpty()) {
      for (CGNode predict : predicts)
        if (!Boolean.FALSE.equals(
            isArgumentSyntacticallySuppliedAt(builder, predict, predictPosition, name)))
          return null;

      ret.add(null);
      return ret;
    }

    Set<Long> longs;
    try {
      longs = getPossibleLongValues(values);
    } catch (IllegalStateException e) {
      // A constant that is no number, which Keras rejects.
      return null;
    }
    if (longs == null) return null;

    for (Long value : longs) {
      if (value != null && value < 0) return null;
      ret.add(value == null || value == 0 ? null : value);
    }
    return ret;
  }

  /**
   * The nodes of the calls of {@code predict} that make this array: the node of the call of this op
   * for a source-based anchor, and the callers of this op's node for a manual one.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The nodes.
   */
  private Set<CGNode> predictNodes(PropagationCallGraphBuilder builder) {
    if (this.getInvokeInstruction() != null) return Set.of(this.getNode());

    Set<CGNode> ret = HashSetFactory.make();
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller :
        getCallerInvokes(builder, this.getNode())) ret.add(caller.fst);
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> output = this.getArgumentPointsToSet(builder, OUTPUT, "output");
    if (output == null || output.isEmpty()) return EnumSet.of(DType.UNKNOWN);

    Set<DType> dtypes = this.getDTypesOfValue(builder, output);
    return dtypes == null || dtypes.isEmpty() ? EnumSet.of(DType.UNKNOWN) : dtypes;
  }

  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    return EnumSet.of(TensorOrigin.NUMPY);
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
