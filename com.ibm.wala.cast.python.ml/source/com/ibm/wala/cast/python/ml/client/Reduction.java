package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static java.util.Collections.emptySet;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Base for axis-reduction generators ({@code tf.reduce_*}, {@code tf.argmax}/{@code tf.argmin}):
 * the shared {@code axis}/{@code keepdims} shape collapse. By default the output dtype
 * <em>preserves</em> the input dtype (as {@code tf.reduce_sum}/{@code max}/{@code min}/{@code mean}
 * do), except that a {@code bool} input, on which they raise, gives no tensor; {@link
 * #convert(PropagationCallGraphBuilder, Set)} maps the input's dtypes to the result's. Subclasses
 * with different dtype semantics override it, or override {@link
 * #getDTypes(PropagationCallGraphBuilder)} (e.g. {@link Argmax} emits index types). Replaces {@code
 * extends ReduceMean} code-reuse-not-is-a inheritance (<a
 * href="https://github.com/wala/ML/issues/514">wala/ML#514</a>).
 */
public abstract class Reduction extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(Reduction.class.getName());

  protected enum Parameters {
    INPUT_TENSOR,
    AXIS,
    KEEPDIMS,
    NAME;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected Reduction(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected Reduction(CGNode node) {
    super(node);
  }

  /**
   * The positional index of the input-tensor parameter. Overridable so subclasses whose op names
   * the input differently (e.g. {@code argmax}'s {@code input}) resolve keyword calls correctly.
   *
   * @return The zero-based positional index of the input-tensor parameter.
   */
  protected int getInputTensorParameterPosition() {
    return Parameters.INPUT_TENSOR.getIndex();
  }

  /**
   * The keyword name of the input-tensor parameter. Overridable so subclasses whose op names the
   * input differently (e.g. {@code argmax}'s {@code input}) resolve keyword calls correctly.
   *
   * @return The keyword name of the input-tensor parameter.
   */
  protected String getInputTensorParameterName() {
    return Parameters.INPUT_TENSOR.getName();
  }

  /**
   * Resolves the possible {@code keepdims} values for this reduction from the {@code keepdims}
   * argument. When the argument is absent, defaults to {@code {false}}; a non-boolean, non-numeric
   * constant (which can never be a boolean flag) widens to {@code {false, true}} to stay sound.
   * Subclasses whose op has no {@code keepdims} parameter (e.g. {@code argmax}) override this to
   * force {@code {false}}, which also prevents misreading an argument that sits at the same
   * positional index as {@code keepdims} (see {@link Argmax}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The set of possible {@code keepdims} values; never empty.
   */
  protected Set<Boolean> getKeepDimsValues(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> keepDimsPts =
        this.getArgumentPointsToSet(
            builder, Parameters.KEEPDIMS.getIndex(), Parameters.KEEPDIMS.getName());

    Set<Boolean> keepDimsValues = new HashSet<>();
    if (keepDimsPts == null || keepDimsPts.isEmpty()) {
      // An omitted argument and a supplied one the analysis cannot read leave the same empty set
      // (wala/ML#896); only the omitted one is the default, and the other may be either value.
      keepDimsValues.add(false);
      if (!Boolean.FALSE.equals(
          this.isArgumentSyntacticallySupplied(
              builder, Parameters.KEEPDIMS.getIndex(), Parameters.KEEPDIMS.getName())))
        keepDimsValues.add(true);
    } else {
      for (InstanceKey ik : keepDimsPts) {
        if (ik instanceof ConstantKey) {
          Object val = ((ConstantKey<?>) ik).getValue();
          if (val instanceof Boolean) {
            keepDimsValues.add((Boolean) val);
          } else if (val instanceof Number) { // Python bools are ints
            keepDimsValues.add(((Number) val).intValue() != 0);
          } else if (val == null) {
            keepDimsValues.add(false); // Default if None passed?
          } else {
            // A non-boolean, non-numeric constant can never be a boolean flag; widen to both for
            // soundness.
            keepDimsValues.add(false);
            keepDimsValues.add(true);
          }
        } else {
          // assume both? or false?
          keepDimsValues.add(false);
          keepDimsValues.add(true);
        }
      }
    }
    if (keepDimsValues.isEmpty()) keepDimsValues.add(false);
    return keepDimsValues;
  }

  /**
   * Whether a {@code None} axis reduces every axis, as it does for the {@code tf.reduce_*}
   * operations. {@link Argmax} overrides this, since its {@code None} axis is axis 0.
   *
   * @return {@code true} iff a {@code None} axis reduces every axis.
   */
  protected boolean reducesEveryAxisWhenAxisIsNone() {
    return true;
  }

  /**
   * Whether this reduction's {@code axis} is surely {@code None}: omitted, or supplied only as the
   * {@code None} constant. A supplied value the analysis cannot read may be any axis (wala/ML#896),
   * and so may a Python number of unknown value beside the {@code None} (wala/ML#1569).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff the {@code axis} argument is surely {@code None}.
   */
  private boolean isAxisSurelyNone(PropagationCallGraphBuilder builder) {
    if (this.mayAxisBeNumberOfUnknownValue(builder)) return false;

    OrdinalSet<InstanceKey> axisPts =
        this.getArgumentPointsToSet(builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName());

    if (axisPts == null || axisPts.isEmpty())
      return Boolean.FALSE.equals(
          this.isArgumentSyntacticallySupplied(
              builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName()));

    for (InstanceKey ik : axisPts)
      if (!(ik instanceof ConstantKey) || ((ConstantKey<?>) ik).getValue() != null) return false;

    return true;
  }

  /**
   * Whether this reduction's {@code axis} may be a Python number of unknown value, such as the
   * result of {@code int(...)}, which its read points-to set leaves out (wala/ML#1569).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@code true} iff the {@code axis} argument may be such a number.
   */
  private boolean mayAxisBeNumberOfUnknownValue(PropagationCallGraphBuilder builder) {
    return this.mayBeArgumentNumberOfUnknownValue(
        builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName());
  }

  /**
   * {@inheritDoc}
   *
   * <p>No tensor when every input dtype is one the operation raises on, so the shape axis agrees
   * with the dtype axis.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<DType> dtypes = this.getDefaultDTypes(builder);
    if (dtypes != null && dtypes.isEmpty()) return Collections.emptySet();

    // If no axis is specified, it reduces all dimensions to a scalar (unless keepdims=True).
    // Default keepdims is False.

    int inputValNum =
        this.getArgumentValueNumber(
            builder,
            this.getInputTensorParameterPosition(),
            this.getInputTensorParameterName(),
            false);
    Set<List<Dimension<?>>> inputShapes = this.getShapes(builder, inputValNum);
    if (inputShapes == null) {
      // A reduction over every axis is a scalar whatever the input's rank, so it needs no input
      // shape (wala/ML#1380).
      if (this.reducesEveryAxisWhenAxisIsNone()
          && this.isAxisSurelyNone(builder)
          && !this.getKeepDimsValues(builder).contains(true)) {
        Set<List<Dimension<?>>> scalar = HashSetFactory.make();
        scalar.add(Collections.emptyList());
        return scalar;
      }
      return null;
    }

    OrdinalSet<InstanceKey> axisPts =
        this.getArgumentPointsToSet(builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName());

    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    Set<Boolean> keepDimsValues = this.getKeepDimsValues(builder);

    // Determine possible values for axis
    Set<Set<Integer>> axisValues = new HashSet<>(); // Each element is a set of axes to reduce
    boolean axisIsNone = false;

    if (axisPts == null || axisPts.isEmpty()) {
      // Only an omitted axis is the default, `None`. A supplied one the analysis cannot read may
      // be any axis or list of axes, so the reduced rank is unknown (wala/ML#896).
      if (!Boolean.FALSE.equals(
          this.isArgumentSyntacticallySupplied(
              builder, Parameters.AXIS.getIndex(), Parameters.AXIS.getName()))) {
        LOGGER.fine(() -> "Unreadable supplied axis for " + describe(this.getSource()) + ".");
        return this.getShapesForUnreadableAxis(builder, inputShapes, emptySet());
      }
      axisIsNone = true;
    } else {
      for (InstanceKey ik : axisPts) {
        if (ik instanceof ConstantKey) {
          Object val = ((ConstantKey<?>) ik).getValue();
          if (val == null) {
            axisIsNone = true;
          } else if (val instanceof Number) {
            Set<Integer> s = new HashSet<>();
            s.add(((Number) val).intValue());
            axisValues.add(s);
          }
        } else {
          // Try to handle list/tuple of axes.
          Set<List<Dimension<?>>> axesLists =
              this.getShapesFromShapeArgument(builder, Collections.singleton(ik));
          // The helper has two failure modes: throw `IllegalStateException` for unrecognized
          // top-level allocation types (which propagates up — `performAnalysis` doesn't catch
          // generator exceptions today, so the run aborts), or return `null` for recognized
          // sub-parse failures during recursive descent (empty `tf.constant` value PTS, empty
          // `TensorSpec`/`RaggedTensorSpec` shape PTS, recursive null). Either can fire here
          // when the axis arg is e.g. `tf.constant([...])` whose value-field PTS is empty, so
          // the null guard below is live, not defensive — read `null` as an axis the analysis
          // can't read.
          if (axesLists == null)
            return this.getShapesForUnreadableAxis(builder, inputShapes, emptySet());
          for (List<Dimension<?>> axesList : axesLists) {
            Set<Integer> s = new HashSet<>();
            boolean unreadable = false;
            for (Dimension<?> d : axesList)
              if (d instanceof NumericDim) s.add(((NumericDim) d).value());
              else unreadable = true;
            // An entry the analysis can't read may be any axis, so skipping it would leave the
            // axis it names unreduced (wala/ML#1562). The entries it reads are surely reduced only
            // when this list is the only value the axis may be.
            if (unreadable)
              return this.getShapesForUnreadableAxis(
                  builder,
                  inputShapes,
                  axisPts.size() == 1 && axesLists.size() == 1 ? s : emptySet());
            axisValues.add(s);
          }
        }
      }

      // A Python number of unknown value beside the values read may be any axis, so the result
      // joins the reading of an axis the analysis can't read (wala/ML#1569).
      if (this.mayAxisBeNumberOfUnknownValue(builder)) {
        Set<List<Dimension<?>>> unreadable =
            this.getShapesForUnreadableAxis(builder, inputShapes, emptySet());
        if (unreadable == null) return null;
        ret.addAll(unreadable);
      }
    }

    for (List<Dimension<?>> inputShape : inputShapes) {
      int rank = inputShape.size();

      // Case 1: Axis is None (reduce all)
      if (axisIsNone) {
        for (boolean keep : keepDimsValues) {
          if (!keep) {
            ret.add(Collections.emptyList()); // Scalar
          } else {
            List<Dimension<?>> newShape = new ArrayList<>();
            for (int i = 0; i < rank; i++) newShape.add(new NumericDim(1));
            ret.add(newShape);
          }
        }
      }

      // Case 2: Axis specified
      for (Set<Integer> axes : axisValues) {
        // Validate axes for this rank
        boolean validAxes = true;
        for (Integer a : axes) {
          int normalizedAxis = a < 0 ? a + rank : a;
          if (normalizedAxis < 0 || normalizedAxis >= rank) {
            validAxes = false;
            break;
          }
        }
        if (!validAxes) continue;

        for (boolean keep : keepDimsValues) {
          List<Dimension<?>> newShape = new ArrayList<>();
          for (int i = 0; i < rank; i++) {
            boolean reduced = false;
            // Handle negative indices
            for (Integer a : axes) {
              int normalizedAxis = a < 0 ? a + rank : a;
              if (normalizedAxis == i) {
                reduced = true;
                break;
              }
            }

            if (reduced) {
              if (keep) {
                newShape.add(new NumericDim(1));
              }
              // else: removed
            } else {
              newShape.add(inputShape.get(i));
            }
          }
          ret.add(newShape);
        }
      }
    }

    return ret.isEmpty() ? null : ret;
  }

  /**
   * Returns the result's shapes for a supplied axis the analysis can't read, which may be any axis
   * or list of axes. Without {@code keepdims}, the reduced rank is unknown (<a
   * href="https://github.com/wala/ML/issues/896">wala/ML#896</a>). With every {@code keepdims}
   * value {@code true}, the result keeps each input shape's rank, and each axis is either {@code 1}
   * or the input's size there: an axis of size {@code 1} stays {@code 1}, a {@link DynamicDim}
   * stays dynamic, and any other axis is {@link UnresolvedDim}, a fixed size the analysis can't
   * tell. An axis that a list of axes surely names, beside the entries the analysis can't read, is
   * {@code 1} (<a href="https://github.com/wala/ML/issues/1562">wala/ML#1562</a>).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param inputShapes The input's shapes.
   * @param reduced The axes surely reduced, possibly negative.
   * @return The result's shapes, or {@code null} when its rank is unknown.
   */
  private Set<List<Dimension<?>>> getShapesForUnreadableAxis(
      PropagationCallGraphBuilder builder,
      Set<List<Dimension<?>>> inputShapes,
      Set<Integer> reduced) {
    if (this.getKeepDimsValues(builder).contains(false)) return null;

    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    for (List<Dimension<?>> inputShape : inputShapes) {
      int rank = inputShape.size();
      List<Dimension<?>> shape = new ArrayList<>();

      for (int i = 0; i < rank; i++) {
        Dimension<?> dim = inputShape.get(i);

        if (reduced.contains(i) || reduced.contains(i - rank)) shape.add(new NumericDim(1));
        else if (dim instanceof NumericDim && ((NumericDim) dim).value() == 1) shape.add(dim);
        else if (dim instanceof DynamicDim) shape.add(dim);
        else shape.add(UnresolvedDim.INSTANCE);
      }

      ret.add(shape);
    }

    return ret.isEmpty() ? null : ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // Inherit dtype from the input tensor. Resolve its IR value number first; `getDTypes(builder,
    // int)` expects a value number, not the parameter index. wala/ML#592.
    int inputValNum =
        this.getArgumentValueNumber(
            builder,
            this.getInputTensorParameterPosition(),
            this.getInputTensorParameterName(),
            false);
    return this.convert(builder, this.getDTypes(builder, inputValNum));
  }

  /**
   * Returns the result's dtypes given the input's. By default a {@code bool} input member is
   * dropped, since the {@code tf.reduce_*} operations other than {@code reduce_all} and {@code
   * reduce_any} raise on it, and every other dtype is kept (<a
   * href="https://github.com/wala/ML/issues/1557">wala/ML#1557</a>). An input whose every member is
   * {@code bool} therefore gives no tensor.
   *
   * @param builder The propagation call graph builder.
   * @param dtypes The input's dtypes, or {@code null}.
   * @return The result's dtypes, or {@code null} when the input's are.
   */
  protected Set<DType> convert(PropagationCallGraphBuilder builder, Set<DType> dtypes) {
    if (dtypes == null || !dtypes.contains(DType.BOOL)) return dtypes;

    Set<DType> ret = EnumSet.noneOf(DType.class);
    ret.addAll(dtypes);
    ret.remove(DType.BOOL);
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
    // tf.reduce_mean does not have a 'dtype' parameter that allows specifying the output type
    // directly.
    // The output type is derived from the input type.
    return UNDEFINED_PARAMETER_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }

  @Override
  protected Set<DType> getDTypes(PropagationCallGraphBuilder builder) {
    // A reduction preserves the input tensor's dtype by default (e.g. tf.reduce_sum/max/min/mean),
    // through `convert`; ops with different semantics override this (e.g. Argmax emits index
    // types).
    int inputValNum =
        this.getArgumentValueNumber(
            builder,
            this.getInputTensorParameterPosition(),
            this.getInputTensorParameterName(),
            false);
    return this.convert(builder, this.getDTypes(builder, inputValNum));
  }
}
