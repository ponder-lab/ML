package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UINT8;

import com.ibm.wala.cast.python.ml.types.OpenCvTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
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

/**
 * An image OpenCV's {@code cv2} module reads or converts, an ndarray (<a
 * href="https://github.com/wala/ML/issues/1478">wala/ML#1478</a>). Its height and width are fixed
 * by the image the analysis cannot read, so each is {@link UnresolvedDim}.
 *
 * <ul>
 *   <li>{@code imread(filename, flags=IMREAD_COLOR)}: {@code uint8}, of shape {@code (h, w, 3)} for
 *       {@code IMREAD_COLOR} and {@code (h, w)} for {@code IMREAD_GRAYSCALE}. Any other flag, or
 *       one that cannot be read, may give either rank, four channels or another depth, so the shape
 *       and the dtype are unknown.
 *   <li>{@code cvtColor(src, code)}: {@code src}'s dtype, and {@code src}'s shape for a conversion
 *       that swaps the order of three channels, {@code COLOR_BGR2RGB} or {@code COLOR_RGB2BGR}. Any
 *       other conversion may change the channels, so the shape is unknown.
 *   <li>{@code resize(src, dsize)}: {@code src}'s dtype and rank, its height and width unresolved
 *       and its channels kept.
 * </ul>
 *
 * @see <a href="https://docs.opencv.org/4.x/">OpenCV</a>
 */
public class OpenCvImage extends TensorGenerator {

  /** The position of the image argument of {@code cvtColor} and {@code resize}. */
  private static final int SRC_POSITION = 0;

  /** The name of the image argument of {@code cvtColor} and {@code resize}. */
  private static final String SRC_NAME = "src";

  /** The position of {@code imread}'s flags. */
  private static final int FLAGS_POSITION = 1;

  /** The name of {@code imread}'s flags. */
  private static final String FLAGS_NAME = "flags";

  /** The position of {@code cvtColor}'s conversion code. */
  private static final int CODE_POSITION = 1;

  /** The name of {@code cvtColor}'s conversion code. */
  private static final String CODE_NAME = "code";

  /** The value of {@code IMREAD_GRAYSCALE}. */
  private static final int IMREAD_GRAYSCALE = 0;

  /** The value of {@code IMREAD_COLOR}. */
  private static final int IMREAD_COLOR = 1;

  /** The value of {@code COLOR_BGR2RGB} and {@code COLOR_RGB2BGR}. */
  private static final int COLOR_SWAP = 4;

  /** A color image: height, width and three channels. */
  private static final List<Dimension<?>> COLOR =
      List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE, new NumericDim(3));

  /** A grayscale image: height and width. */
  private static final List<Dimension<?>> GRAYSCALE =
      List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE);

  OpenCvImage(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the ndarray the summary allocates.
   *
   * @param node The function's {@code do()} node.
   */
  OpenCvImage(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected OpenCvImage clone() throws CloneNotSupportedException {
    return (OpenCvImage) super.clone();
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    TypeReference function = this.getNode().getMethod().getDeclaringClass().getReference();
    if (function.equals(OpenCvTypes.IMREAD)) return this.imreadShapes(builder);
    if (function.equals(OpenCvTypes.CVT_COLOR)) {
      Integer code = this.constantArgument(builder, CODE_POSITION, CODE_NAME);
      return code != null && code == COLOR_SWAP ? this.sourceShapes(builder) : null;
    }
    Set<List<Dimension<?>>> source = this.sourceShapes(builder);
    if (source == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : source) {
      if (shape.size() < 2) return null;
      List<Dimension<?>> resized = new ArrayList<>(shape);
      resized.set(0, UnresolvedDim.INSTANCE);
      resized.set(1, UnresolvedDim.INSTANCE);
      ret.add(resized);
    }
    return ret;
  }

  /**
   * The shape {@code imread} reads by its flags: {@code (h, w, 3)} for {@code IMREAD_COLOR} and
   * {@code (h, w)} for {@code IMREAD_GRAYSCALE}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The shapes, or {@code null} when the flags may give another.
   */
  private Set<List<Dimension<?>>> imreadShapes(PropagationCallGraphBuilder builder) {
    Set<Integer> flags = this.imreadFlags(builder);
    if (flags == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (int flag : flags)
      if (flag == IMREAD_COLOR) ret.add(COLOR);
      else if (flag == IMREAD_GRAYSCALE) ret.add(GRAYSCALE);
      else return null;
    return ret;
  }

  /**
   * The flags {@code imread}'s calls may pass: each constant its {@code flags} argument may be, and
   * {@code IMREAD_COLOR}, the default, where a call omits it. One node may serve calls that pass
   * flags and calls that do not, so both are read.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The flags, or {@code null} when a call may pass flags whose value cannot be read.
   */
  private Set<Integer> imreadFlags(PropagationCallGraphBuilder builder) {
    Set<Integer> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> flags =
        this.getArgumentPointsToSet(builder, FLAGS_POSITION, FLAGS_NAME);
    if (flags != null)
      for (InstanceKey key : flags) {
        Object value = key instanceof ConstantKey<?> constant ? constant.getValue() : null;
        if (!(value instanceof Number number)) return null;
        ret.add(number.intValue());
      }
    boolean supplies = false;
    boolean omits = false;
    for (Pair<CGNode, SSAAbstractInvokeInstruction> caller :
        getCallerInvokes(builder, this.getNode())) {
      if (suppliesFlags(caller.snd)) supplies = true;
      else omits = true;
    }
    // A call passes flags no points-to set holds a constant for.
    if (supplies && ret.isEmpty()) return null;
    if (omits || !supplies) ret.add(IMREAD_COLOR);
    return ret;
  }

  /**
   * Whether a call of {@code imread} may pass flags: by position, by name, or in arguments whose
   * positions or names cannot be read, a starred argument or a {@code **} spread.
   *
   * @param call The call.
   * @return {@code true} iff the call may pass them.
   */
  private static boolean suppliesFlags(SSAAbstractInvokeInstruction call) {
    if (!(call instanceof PythonInvokeInstruction invoke)) return true;
    return invoke.firstStarredPosition() > 0
        || invoke.getNumberOfPositionalParameters() > FLAGS_POSITION + 1
        || invoke.getKeywords().contains(FLAGS_NAME)
        || invoke.getKeywords().contains(DOUBLE_STARRED_KEYWORD);
  }

  /**
   * The value of an argument every value of which is the same integer constant.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param position The argument's position.
   * @param name The argument's name.
   * @return The constant, or {@code null} when the argument is not one integer constant.
   */
  private Integer constantArgument(PropagationCallGraphBuilder builder, int position, String name) {
    OrdinalSet<InstanceKey> argument = this.getArgumentPointsToSet(builder, position, name);
    if (argument == null || argument.isEmpty()) return null;
    Integer ret = null;
    for (InstanceKey key : argument) {
      Object value = key instanceof ConstantKey<?> constant ? constant.getValue() : null;
      if (!(value instanceof Number number) || (ret != null && ret != number.intValue()))
        return null;
      ret = number.intValue();
    }
    return ret;
  }

  /**
   * The shapes of the image argument of {@code cvtColor} or {@code resize}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The shapes, or {@code null} when they are unknown.
   */
  private Set<List<Dimension<?>>> sourceShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> source = this.getArgumentPointsToSet(builder, SRC_POSITION, SRC_NAME);
    if (source == null || source.isEmpty()) return null;
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, source);
    return shapes == null || shapes.isEmpty() ? null : shapes;
  }

  /**
   * For {@code imread}, {@code uint8} where its flags are {@code IMREAD_COLOR} or {@code
   * IMREAD_GRAYSCALE}, which read eight bits per channel, and unknown otherwise, since {@code
   * IMREAD_UNCHANGED} and the flags that keep the file's depth may read {@code uint16} or {@code
   * float32}. For {@code cvtColor} and {@code resize}, the image argument's dtype.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (this.getNode().getMethod().getDeclaringClass().getReference().equals(OpenCvTypes.IMREAD)) {
      Set<Integer> flags = this.imreadFlags(builder);
      if (flags == null) return EnumSet.of(DType.UNKNOWN);
      for (int flag : flags)
        if (flag != IMREAD_COLOR && flag != IMREAD_GRAYSCALE) return EnumSet.of(DType.UNKNOWN);
      return EnumSet.of(UINT8);
    }
    OrdinalSet<InstanceKey> source = this.getArgumentPointsToSet(builder, SRC_POSITION, SRC_NAME);
    if (source == null || source.isEmpty()) return EnumSet.of(DType.UNKNOWN);
    Set<DType> dtypes = this.getDTypesOfValue(builder, source);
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
