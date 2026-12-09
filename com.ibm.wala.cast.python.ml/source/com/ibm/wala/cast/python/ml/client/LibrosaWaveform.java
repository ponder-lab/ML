package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

/**
 * The waveform {@code librosa.load} reads from an audio file, its result's first slot (<a
 * href="https://github.com/wala/ML/issues/1434">wala/ML#1434</a>). It is an ndarray of rank 1, or,
 * when {@code mono} is false, of rank 1 for a single-channel file or rank 2, channels by samples,
 * for a file of several, whose extents are fixed by the file the analysis cannot read, so each axis
 * is {@link UnresolvedDim}. Its dtype is the {@code dtype} argument's, {@code float32} when that is
 * omitted.
 *
 * <p>The summary passes {@code load}'s {@code mono} and {@code dtype} to the waveform's own class,
 * always, so whether a program supplied one is read from its calls of {@code load}: an argument
 * whose value nothing reads is the default only where no call supplies it (wala/ML#865).
 *
 * @see <a href="https://librosa.org/doc/0.10.1/generated/librosa.load.html">librosa.load</a>
 */
public class LibrosaWaveform extends TensorGenerator {

  /** The name of the class whose calls a program writes, {@code librosa.load}. */
  private static final String LOAD_CLASS = "Llibrosa/load";

  /** The position of {@code mono} in the waveform's class, after the receiver. */
  private static final int MONO_POSITION = 0;

  /** The name of the channel-mixing parameter. */
  private static final String MONO_NAME = "mono";

  /** The position of {@code dtype} in the waveform's class, after the receiver. */
  private static final int DTYPE_POSITION = 1;

  /** The name of the dtype parameter. */
  private static final String DTYPE_NAME = "dtype";

  /** A mono waveform: rank 1. */
  private static final List<Dimension<?>> MONO = List.of(UnresolvedDim.INSTANCE);

  /** A multi-channel waveform: rank 2, channels by samples. */
  private static final List<Dimension<?>> CHANNELS =
      List.of(UnresolvedDim.INSTANCE, UnresolvedDim.INSTANCE);

  LibrosaWaveform(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the ndarray the summary allocates.
   *
   * @param node The waveform's {@code do()} node.
   */
  LibrosaWaveform(CGNode node) {
    super(node);
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: it adds no field.
   */
  @Override
  protected LibrosaWaveform clone() throws CloneNotSupportedException {
    return (LibrosaWaveform) super.clone();
  }

  /**
   * Rank 1, and also rank 2 where {@code mono} may be false: with {@code mono} false, a file of
   * several channels gives rank 2 and a single-channel file still rank 1, so a false {@code mono}
   * allows both. An omitted {@code mono} is {@code true}, and a value that is no constant may be
   * either.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> mono = this.getArgumentPointsToSet(builder, MONO_POSITION, MONO_NAME);
    if (mono == null || mono.isEmpty())
      return this.anyLoadCallSupplies(builder, MONO_NAME) ? Set.of(MONO, CHANNELS) : Set.of(MONO);
    boolean channels = false;
    for (InstanceKey key : mono) {
      Object value = key instanceof ConstantKey<?> constant ? constant.getValue() : null;
      if (value instanceof Boolean b) {
        if (!b) channels = true;
      } else if (value instanceof Number n) {
        if (n.doubleValue() == 0) channels = true;
      } else return Set.of(MONO, CHANNELS);
    }
    return channels ? Set.of(MONO, CHANNELS) : Set.of(MONO);
  }

  /**
   * {@code float32}, librosa's default, for a call that omits {@code dtype}, and unknown for one
   * that supplies a value nothing could read, joined over the calls of {@code load}.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    boolean sawCall = false;
    for (SSAAbstractInvokeInstruction call : this.loadCalls(builder)) {
      sawCall = true;
      ret.add(supplies(call, DTYPE_NAME) ? UNKNOWN : FLOAT32);
    }
    return sawCall ? ret : EnumSet.of(FLOAT32);
  }

  /**
   * Whether some call of {@code load} supplies the given keyword-only parameter.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param name The parameter's name.
   * @return {@code true} iff a call passes it, or passes keywords that cannot be read.
   */
  private boolean anyLoadCallSupplies(PropagationCallGraphBuilder builder, String name) {
    for (SSAAbstractInvokeInstruction call : this.loadCalls(builder))
      if (supplies(call, name)) return true;
    return false;
  }

  /**
   * Whether a call of {@code load} supplies a keyword-only parameter: it names it, or it spreads
   * arguments whose names cannot be read. Every parameter after {@code path} is keyword-only.
   *
   * @param call The call.
   * @param name The parameter's name.
   * @return {@code true} iff the call may supply it.
   */
  private static boolean supplies(SSAAbstractInvokeInstruction call, String name) {
    if (!(call instanceof PythonInvokeInstruction invoke)) return true;
    return invoke.getKeywords().contains(name) || invoke.firstStarredPosition() > 0;
  }

  /**
   * The program's calls of {@code load} this waveform comes from: those of this generator's node
   * when it is {@code load}'s, else those of the {@code load} nodes that call it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The calls.
   */
  private Set<SSAAbstractInvokeInstruction> loadCalls(PropagationCallGraphBuilder builder) {
    Set<CGNode> loads = HashSetFactory.make();
    CGNode node = this.getNode();
    if (isLoad(node)) loads.add(node);
    else
      for (Iterator<CGNode> callers = builder.getCallGraph().getPredNodes(node);
          callers.hasNext(); ) {
        CGNode caller = callers.next();
        if (isLoad(caller)) loads.add(caller);
      }
    Set<SSAAbstractInvokeInstruction> ret = HashSetFactory.make();
    for (CGNode load : loads)
      for (Pair<CGNode, SSAAbstractInvokeInstruction> caller : getCallerInvokes(builder, load))
        ret.add(caller.snd);
    return ret;
  }

  private static boolean isLoad(CGNode node) {
    return LOAD_CLASS.equals(node.getMethod().getDeclaringClass().getName().toString());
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
    return DTYPE_POSITION;
  }

  @Override
  protected String getDTypeParameterName() {
    return DTYPE_NAME;
  }
}
