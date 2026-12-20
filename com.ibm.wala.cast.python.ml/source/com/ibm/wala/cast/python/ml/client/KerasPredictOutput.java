package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.dict;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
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
 * axes after the first, and as many rows as {@code x} has.
 *
 * <p>The rows are those of an array or tensor {@code x}. A NumPy array's extents are fixed run-time
 * integers, never {@code None}, so rows that are not a known number, and the rows of an {@code x}
 * that is a dataset or a list, tuple or dict of inputs, are an {@link UnresolvedDim}.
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

  protected KerasPredictOutput(PointsToSetVariable source) {
    super(source);
  }

  protected KerasPredictOutput(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> output = this.getArgumentPointsToSet(builder, OUTPUT, "output");
    if (output == null || output.isEmpty()) return null;

    Set<List<Dimension<?>>> outputShapes = this.getShapesOfValue(builder, output);
    if (outputShapes == null || outputShapes.isEmpty()) return null;

    Set<Dimension<?>> rows = this.readRows(builder);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    for (List<Dimension<?>> shape : outputShapes) {
      if (shape == null) return null;

      // A scalar output has no rows to replace.
      if (shape.isEmpty()) {
        ret.add(shape);
        continue;
      }
      for (Dimension<?> row : rows) {
        List<Dimension<?>> concatenated = new ArrayList<>(shape);
        concatenated.set(0, row);
        ret.add(concatenated);
      }
    }
    LOGGER.fine(
        () -> "KerasPredictOutput.getDefaultShapes: " + this.getNode() + " -> " + ret + ".");
    return ret;
  }

  /**
   * The possible numbers of rows of {@code x}: the first axis of each array or tensor it may be,
   * and an {@link UnresolvedDim} for each other object, or for a first axis that is not a number.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The possible numbers of rows, never empty.
   */
  private Set<Dimension<?>> readRows(PropagationCallGraphBuilder builder) {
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
      Set<List<Dimension<?>>> shapes =
          this.getShapesOfValue(
              builder,
              OrdinalSet.toOrdinalSet(
                  arrays, builder.getPointerAnalysis().getInstanceKeyMapping()));

      if (shapes == null || shapes.isEmpty()) ret.add(UnresolvedDim.INSTANCE);
      else
        for (List<Dimension<?>> shape : shapes)
          ret.add(
              shape != null && !shape.isEmpty() && shape.get(0) instanceof NumericDim
                  ? shape.get(0)
                  : UnresolvedDim.INSTANCE);
    }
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
