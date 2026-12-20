/*
 * Copyright (c) 2018 IBM Corporation.
 * All rights reserved. This program and the accompanying materials
 * are made available under the terms of the Eclipse Public License v1.0
 * which accompanies this distribution, and is available at
 * http://www.eclipse.org/legal/epl-v10.html
 *
 * Contributors:
 *     IBM Corporation - initial API and implementation
 */
package com.ibm.wala.cast.python.ml.analysis;

import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.lsp.AnalysisError;
import com.ibm.wala.cast.python.ml.client.TensorGenerator;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.CompoundDim;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ml.util.TensorShapeUtil;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.util.SourceBuffer;
import com.ibm.wala.dataflow.graph.AbstractMeetOperator;
import com.ibm.wala.dataflow.graph.DataflowSolver;
import com.ibm.wala.dataflow.graph.IKilldallFramework;
import com.ibm.wala.dataflow.graph.ITransferFunctionProvider;
import com.ibm.wala.fixpoint.UnaryOperator;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.graph.Graph;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.logging.Logger;
import org.eclipse.lsp4j.DiagnosticSeverity;

public class TensorTypeAnalysis extends DataflowSolver<PointsToSetVariable, TensorVariable>
    implements Iterable<Pair<PointerKey, TensorVariable>> {

  private static final Logger LOGGER = Logger.getLogger(TensorTypeAnalysis.class.getName());

  static class ReshapeError implements AnalysisError {
    ReshapeError(TensorType from, TensorType to, Position pos, Position definer) {
      this.definer = definer;
      this.from = from;
      this.to = to;
      this.pos = pos;
    }

    TensorType from, to;
    Position pos, definer;

    public Iterable<Pair<Position, String>> related() {
      return Collections.singleton(Pair.make(definer, "definition"));
    }

    @Override
    public Position position() {
      return pos;
    }

    @Override
    public String toString() {
      return toString(false);
    }

    @Override
    public String toString(boolean useMarkdown) {
      return "Cannot reshape " + from.toCString(useMarkdown) + " to " + to.toCString(useMarkdown);
    }

    @Override
    public DiagnosticSeverity severity() {
      return DiagnosticSeverity.Warning;
    }

    @Override
    public String source() {
      return "Ariadne";
    }
  }

  static class ConvError implements AnalysisError {
    ConvError(TensorType from, int dims, Position pos, Position definer) {
      this.definer = definer;
      this.from = from;
      this.dims = dims;
      this.pos = pos;
    }

    Position definer;
    TensorType from;
    int dims;
    Position pos;

    public Iterable<Pair<Position, String>> related() {
      return Collections.singleton(Pair.make(definer, "definition"));
    }

    @Override
    public String toString() {
      return toString(false);
    }

    @Override
    public Position position() {
      return pos;
    }

    private String checkReshape() {
      boolean first = true;
      int n = 0;
      String shape = "";
      for (Dimension<?> d : from) {
        if (d instanceof CompoundDim) {
          for (Dimension<?> dd : ((CompoundDim) d).value()) {
            shape = shape + (!first ? ", " : "") + dd.value();
            first = false;
          }
          n += ((CompoundDim) d).value().size();
        } else {
          shape = shape + (!first ? ", " : "") + ((d instanceof SymbolicDim) ? "-1" : d.value());
          first = false;
          n++;
        }
      }
      if (n == dims + 1) {
        n++;
        shape = shape + ", 1";
      }
      if (n == dims + 2) {
        try {
          SourceBuffer s = new SourceBuffer(pos);
          return "tf.reshape(" + s.toString() + ", [" + shape + "])";
        } catch (IOException e) {
          e.printStackTrace();
          return null;
        }
      } else {
        return null;
      }
    }

    @Override
    public String toString(boolean useMarkdown) {
      String msg =
          "Bad type to convolve "
              + from.toCString(useMarkdown)
              + ", needs "
              + (dims + 2)
              + " dimensions";
      String newDims = checkReshape();
      if (newDims != null) {
        msg = msg + " (possible fix: " + newDims + ")";
      }
      return msg;
    }

    @Override
    public DiagnosticSeverity severity() {
      return DiagnosticSeverity.Error;
    }

    @Override
    public String source() {
      return "Ariadne";
    }
  }

  /**
   * A transfer function that pins its destination's state to empty and fixed &mdash; blocks any
   * predecessor contributions from propagating into {@code lhs}. Used for PointsToSetVariables that
   * are semantically non-tensor (e.g., the integer index of {@code enumerate()}'s first tuple
   * field) but whose PA-graph predecessors would otherwise leak tensor types in via the assignment
   * graph's union semantics. See wala/ML#409.
   */
  static final class DropOp extends UnaryOperator<TensorVariable> {
    static final DropOp INSTANCE = new DropOp();

    private DropOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      boolean changed = false;
      if (lhs != null) {
        if (lhs.state != null && !lhs.state.isEmpty()) {
          lhs.state.clear();
          changed = true;
        }
        // A dropped destination is semantically non-tensor; leaked origin evidence goes with the
        // leaked types (wala/ML#724).
        if (!lhs.origins.isEmpty()) {
          lhs.origins.clear();
          changed = true;
        }
      }
      return changed ? CHANGED_AND_FIXED : NOT_CHANGED_AND_FIXED;
    }

    @Override
    public int hashCode() {
      return 0x7E9D50FF; // arbitrary constant; this is a singleton
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DropOp;
    }

    @Override
    public String toString() {
      return "drop tensor types (enumerate first-field / non-tensor pin)";
    }
  }

  /**
   * A transfer function for a call-site-infeasible return edge (wala/ML#746): the destination is a
   * call result whose site's constant bindings decide the callee's guard, and this edge carries the
   * merged return value that includes the pruned arms. The edge contributes nothing; the feasible
   * returns' values arrive over the direct edges installed alongside the suppression. Unlike {@link
   * DropOp} the destination's state is untouched, so every other predecessor contributes as usual.
   */
  static final class ArmSuppressOp extends UnaryOperator<TensorVariable> {
    static final ArmSuppressOp INSTANCE = new ArmSuppressOp();

    private ArmSuppressOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return 0x746A0501; // arbitrary constant; this is a singleton
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ArmSuppressOp;
    }

    @Override
    public String toString() {
      return "suppress a call-site-infeasible return edge (wala/ML#746)";
    }
  }

  /**
   * The provenance markers, which record a fact about a value rather than the library that produced
   * it, so they cross the boundaries that block producing-library origins: {@link
   * TensorOrigin#ANNOTATION} (wala/ML#901) and {@link TensorOrigin#KERAS_SYMBOLIC} (wala/ML#1101).
   */
  private static final Set<TensorOrigin> MARKERS =
      EnumSet.of(TensorOrigin.ANNOTATION, TensorOrigin.KERAS_SYMBOLIC);

  /**
   * Crosses the provenance markers ({@link #MARKERS}) from an inflow value into a parameter
   * destination whose barrier otherwise blocks origin inflow (wala/ML#726, wala/ML#901,
   * wala/ML#1101). ANNOTATION records that a fact rests on a user-supplied annotation rather than
   * on inference, and crossing a parameter boundary does not change that; it is already a
   * boundary-crossing additive marker elsewhere in this file ({@link TypeFeedOp} unions it from an
   * operand; {@code RefineShapeOp} crosses it for non-parameter destinations), so the parameter
   * barrier's blanket origin block was an inconsistency with the file's own handling rather than a
   * deliberate provenance invariant. KERAS_SYMBOLIC records that the value is a Keras symbolic
   * tensor, which a function receiving it receives as one. Only the markers cross, so wala/ML#726's
   * invariant is preserved intact: a symbolic parameter still does not inherit its eager feeds'
   * producing-library origins ({@link TensorOrigin#NUMPY}/{@link TensorOrigin#TENSORFLOW}), which
   * is what that barrier exists to block.
   *
   * @param lhs The parameter destination variable.
   * @param rhs The inflow variable.
   * @return Whether {@code lhs}'s origins changed.
   */
  private static boolean crossMarkers(TensorVariable lhs, TensorVariable rhs) {
    return crossMarkers(lhs, rhs, MARKERS);
  }

  /**
   * Crosses the given provenance markers from an inflow value into a destination, as {@link
   * #crossMarkers(TensorVariable, TensorVariable)} crosses all of them.
   *
   * @param lhs The destination variable.
   * @param rhs The inflow variable.
   * @param markers The markers that cross.
   * @return Whether {@code lhs}'s origins changed.
   */
  private static boolean crossMarkers(
      TensorVariable lhs, TensorVariable rhs, Set<TensorOrigin> markers) {
    if (rhs == null || rhs.origins == null) return false;
    boolean changed = false;
    for (TensorOrigin marker : markers)
      if (rhs.origins.contains(marker)) changed |= lhs.origins.add(marker);
    return changed;
  }

  /**
   * A transfer function for an edge that carries only the provenance markers (wala/ML#1101): from
   * an argument of a TensorFlow call to the call's result, which the call's own generator types.
   * Tensor state does not flow, since the result's type is the operation's and not the argument's,
   * but the markers do: an operation or layer applied to a Keras symbolic tensor yields one.
   */
  static final class MarkerOp extends UnaryOperator<TensorVariable> {
    static final MarkerOp INSTANCE = new MarkerOp();

    private MarkerOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (lhs == null || rhs == null) return NOT_CHANGED;
      return crossMarkers(lhs, rhs) ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return 0x1101A7C5; // arbitrary constant; this is a singleton
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof MarkerOp;
    }

    @Override
    public String toString() {
      return "propagate the provenance markers only";
    }
  }

  /**
   * A transfer function for an edge from a φ's arm a dtype test rules dtypes out of (<a
   * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>): the destination's own transfer
   * of the inflow without its members of those dtypes. Wrapping the destination's own transfer
   * keeps whatever that transfer applies.
   */
  static final class DTypeExclusionOp extends UnaryOperator<TensorVariable> {
    /** The destination's own transfer. */
    private final UnaryOperator<TensorVariable> delegate;

    /** The dtypes the arm cannot bring. */
    private final Set<DType> excluded;

    /**
     * Wraps a destination's own transfer.
     *
     * @param delegate The transfer.
     * @param excluded The dtypes the arm cannot bring.
     */
    DTypeExclusionOp(UnaryOperator<TensorVariable> delegate, Set<DType> excluded) {
      this.delegate = delegate;
      this.excluded = excluded;
    }

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (rhs == null || rhs.state == null) return delegate.evaluate(lhs, rhs);
      TensorVariable kept = new TensorVariable();
      kept.copyState(rhs);
      kept.state.removeIf(member -> excluded.contains(member.getDType()));
      return delegate.evaluate(lhs, kept);
    }

    @Override
    public int hashCode() {
      return 0x1443 ^ delegate.hashCode() ^ excluded.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DTypeExclusionOp other
          && delegate.equals(other.delegate)
          && excluded.equals(other.excluded);
    }

    @Override
    public String toString() {
      return delegate + ", without " + excluded + " (dtype test)";
    }
  }

  /**
   * A transfer function for an edge into a value that a Keras {@code call} body receives through
   * {@code Layer.__call__} (wala/ML#1134): an argument parameter, or an element read out of one.
   * {@code Layer.__call__} makes a graph tensor for every Keras symbolic tensor it is given, nested
   * ones included, so the edge transfers what the destination's own transfer would, but from an
   * inflow without {@link TensorOrigin#KERAS_SYMBOLIC}. Wrapping the destination's own transfer,
   * rather than replacing it, keeps the dtype cast, coercion and barrier that transfer applies.
   */
  static final class KerasCallInputOp extends UnaryOperator<TensorVariable> {
    /** The destination's own transfer. */
    private final UnaryOperator<TensorVariable> delegate;

    /**
     * Wraps a destination's own transfer.
     *
     * @param delegate The transfer.
     */
    KerasCallInputOp(UnaryOperator<TensorVariable> delegate) {
      this.delegate = delegate;
    }

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (rhs == null || !rhs.origins.contains(TensorOrigin.KERAS_SYMBOLIC))
        return delegate.evaluate(lhs, rhs);
      TensorVariable converted = new TensorVariable();
      converted.copyState(rhs);
      converted.origins.remove(TensorOrigin.KERAS_SYMBOLIC);
      return delegate.evaluate(lhs, converted);
    }

    @Override
    public int hashCode() {
      return 0x1134CA11 ^ delegate.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof KerasCallInputOp other && delegate.equals(other.delegate);
    }

    @Override
    public String toString() {
      return delegate + ", without the Keras symbolic origin (Keras call input)";
    }
  }

  /**
   * A transfer function for parameter destinations (wala/ML#726): tensor types flow through
   * unchanged, and the producing-library origins union is skipped, so a parameter keeps its seeded
   * {@link TensorOrigin#PARAMETER} instead of inheriting its call sites' eager origins. The {@link
   * TensorOrigin#ANNOTATION} provenance marker crosses regardless (wala/ML#901; see {@link
   * #crossMarkers}), since it is not an eager producing library. Otherwise mirrors the plain node
   * transfer's state handling minus the producer provenance; a ⊤-state (unknown tensor) predecessor
   * contributes only its ANNOTATION, if any.
   */
  static final class ParameterBarrierOp extends UnaryOperator<TensorVariable> {
    static final ParameterBarrierOp INSTANCE = new ParameterBarrierOp();

    private ParameterBarrierOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (lhs == null || rhs == null) return NOT_CHANGED;
      boolean changed = false;
      if (rhs.state != null) {
        if (lhs.state == null) {
          lhs.state = HashSetFactory.make(rhs.state);
          changed = true;
        } else changed = lhs.state.addAll(rhs.state);
      }
      changed |= crossMarkers(lhs, rhs);
      return changed ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return 0x726BA44E; // arbitrary constant; this is a singleton
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ParameterBarrierOp;
    }

    @Override
    public String toString() {
      return "propagate tensor types, block origin inflow (parameter boundary)";
    }
  }

  /**
   * A transfer function for iteration-product destinations (wala/ML#729): tensor types flow through
   * unchanged and non-parameter origin evidence flows with them, but {@link TensorOrigin#PARAMETER}
   * is filtered from the inflow. Iterating a symbolic tensor raises under {@code tf.function}
   * tracing (the iteration protocol is Python-level, not a traceable op), so a value iterated out
   * of a parameter is an eager-only product of the fed data: its provenance comes from its own
   * seed's creator walk, which reaches the caller-side producer, and the PA's aliasing of iteration
   * results with their iterables must not pull the parameter constant across.
   */
  static final class ParameterOriginFilterOp extends UnaryOperator<TensorVariable> {
    static final ParameterOriginFilterOp INSTANCE = new ParameterOriginFilterOp();

    private ParameterOriginFilterOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (lhs == null || rhs == null) return NOT_CHANGED;
      boolean changed = false;
      if (rhs.state != null) {
        if (lhs.state == null) {
          lhs.state = HashSetFactory.make(rhs.state);
          changed = true;
        } else changed |= lhs.state.addAll(rhs.state);
      }
      for (TensorOrigin origin : rhs.origins)
        if (origin != TensorOrigin.PARAMETER) changed |= lhs.origins.add(origin);
      return changed ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return 0x729F117E; // arbitrary constant; this is a singleton
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ParameterOriginFilterOp;
    }

    @Override
    public String toString() {
      return "propagate tensor types, filter the parameter origin (iteration product)";
    }
  }

  /**
   * A transfer function for the first argument of a Keras {@code call} body (<a
   * href="https://github.com/wala/ML/issues/821">wala/ML#821</a>): an incoming floating-point type
   * is rewritten to the layer's compute dtype and everything else flows unchanged. {@code
   * Layer.__call__} casts its first argument to {@code self.compute_dtype} before dispatching to
   * {@code call}, so the caller's dtype is not the parameter's, and propagating it named a dtype no
   * call ever passes.
   *
   * <p>Only floating-point cells are rewritten. Keras leaves an integral, boolean or complex
   * argument alone, which is why a {@code uint8} label parameter keeps reporting the caller's type.
   *
   * <p>The compute dtype is taken to be {@link #COMPUTE_DTYPE}, the default policy. A layer
   * constructed with an explicit {@code dtype=} is therefore reported as if it carried the default;
   * that construction is rare and unmodeled, and the runtime evidence is what would catch it.
   *
   * <p>Origins are blocked exactly as {@link ParameterBarrierOp} blocks them, since this
   * destination is a parameter and this operator replaces rather than supplements that barrier; the
   * {@link TensorOrigin#ANNOTATION} provenance marker crosses regardless (wala/ML#901, {@link
   * #crossMarkers}), as it does at that barrier.
   */
  static final class ComputeDTypeCastOp extends UnaryOperator<TensorVariable> {
    static final ComputeDTypeCastOp INSTANCE = new ComputeDTypeCastOp();

    /**
     * The provenance markers that cross into a Keras {@code call} body's input: {@link
     * TensorOrigin#ANNOTATION} only, since the body receives a graph tensor where the caller holds
     * a Keras symbolic one (wala/ML#1109).
     *
     * <p>A direct {@code layer.call(x)} bypasses {@code Layer.__call__}, so its input keeps the
     * marker and its dtype. Its body is keyed on the {@code call} method object rather than the
     * layer instance, and the engine leaves such a body's input out of this transfer's destinations
     * (wala/ML#1114).
     */
    private static final Set<TensorOrigin> CALL_INPUT_MARKERS = EnumSet.of(TensorOrigin.ANNOTATION);

    /** The compute dtype of a layer under the default policy. */
    private static final DType COMPUTE_DTYPE = DType.FLOAT32;

    private ComputeDTypeCastOp() {}

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (lhs == null || rhs == null) return NOT_CHANGED;
      boolean changed = false;
      if (rhs.state != null) {
        // Materializing a null state is itself a change, even from an empty rhs.
        changed = lhs.state == null;
        if (changed) lhs.state = HashSetFactory.make();
        for (TensorType t : rhs.state) changed |= lhs.state.add(cast(t));
      }
      // wala/ML#901: the annotation provenance crosses the parameter boundary. A Keras symbolic
      // argument does not reach `call` as one: `Layer.__call__` runs `call` on a graph tensor it
      // makes for the symbolic input, and the application's result, not `call`'s parameter, is the
      // symbolic tensor (wala/ML#1109).
      changed |= crossMarkers(lhs, rhs, CALL_INPUT_MARKERS);
      return changed ? CHANGED : NOT_CHANGED;
    }

    /**
     * The type as the {@code call} body sees it.
     *
     * @param type The type the caller holds.
     * @return {@code type} with a floating-point cell replaced by the compute dtype, or {@code
     *     type} itself when Keras would not cast it.
     */
    private static TensorType cast(TensorType type) {
      DType dtype = type.getDType();
      if (dtype == null || !dtype.isFloatingPoint() || dtype == COMPUTE_DTYPE) return type;
      return TensorType.of(COMPUTE_DTYPE, type.getDims(), type.layout());
    }

    @Override
    public int hashCode() {
      return 0x821CA57;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ComputeDTypeCastOp;
    }

    @Override
    public String toString() {
      return "cast a floating-point argument to the layer's compute dtype (Keras call input)";
    }
  }

  /**
   * A transfer function for a parameter whose consumers coerce it (<a
   * href="https://github.com/wala/ML/issues/828">wala/ML#828</a>): the incoming cell is rewritten
   * to the dtype eager execution imposes where the parameter is used, and the shape flows
   * unchanged. TensorFlow converts a NumPy argument through the dtype of the operand beside it, so
   * the dtype a parameter is fed is not the dtype its body computes with, and only the latter
   * survives tracing. A signature written from the fed dtype turns a working eager call into a
   * failing traced one.
   *
   * <p>The rewrite is unconditional on the incoming cell's dtype, unlike {@link
   * ComputeDTypeCastOp}'s floating-point-only cast: eager coercion applies to an integral NumPy
   * argument just as it does to a floating-point one, and the collected dtype is what the runtime
   * computes with in either case. It applies only to an argument TensorFlow converts, though: one
   * that is no tensor, such as a NumPy array (wala/ML#1253). An argument that is a TensorFlow
   * tensor keeps its dtype, since a consumer that imposes another raises when it runs, so it is on
   * a path the run never takes, such as an arm guarded by a test the argument's own value fails. An
   * argument that may be either is kept as it is and cast as well.
   *
   * <p>Where the consumers disagree, the rewrite is the union over the imposed dtypes rather than a
   * decline to the fed dtype (wala/ML#829): the parameter genuinely is computed at more than one
   * dtype, at different ops, and the fed dtype is not a claim the analysis believes there. Each
   * incoming member is cast to every imposed dtype, which is notation the emission already produces
   * and consumers already parse.
   *
   * <p>Origins are blocked exactly as {@link ParameterBarrierOp} blocks them, since this
   * destination is a parameter and this operator replaces rather than supplements that barrier; the
   * {@link TensorOrigin#ANNOTATION} provenance marker crosses regardless (wala/ML#901, {@link
   * #crossMarkers}), as it does at that barrier.
   */
  static final class CoerceDTypeOp extends UnaryOperator<TensorVariable> {

    /**
     * The dtypes eager execution imposes on this destination. A singleton pins; a larger set is the
     * union over disagreeing consumers (wala/ML#829): the parameter genuinely is computed at more
     * than one dtype, at different ops, and each incoming member is cast to every imposed dtype so
     * the disagreement reaches a consumer of the analysis instead of being silently replaced by the
     * fed dtype.
     */
    private final EnumSet<DType> coerced;

    /**
     * Whether this is the edge's transfer into the parameter, which carries the argument's
     * producing libraries into the parameter's incoming variable, so the node's transfer out of it
     * can tell a tensor from what TensorFlow converts (wala/ML#1253). The node's transfer blocks
     * them, as the parameter barrier does.
     */
    private final boolean edge;

    CoerceDTypeOp(EnumSet<DType> coerced, boolean edge) {
      // A defensive copy: hashCode/equals derive from the contents, and the caller's set is the
      // live map value — a later mutation of it would change this operator's hash in place inside
      // WALA's hash-keyed fixpoint structures, the wala/ML#753 instability class.
      this.coerced = EnumSet.copyOf(coerced);
      this.edge = edge;
    }

    @Override
    public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
      if (lhs == null || rhs == null) return NOT_CHANGED;
      boolean changed = false;
      if (rhs.state != null) {
        // Materializing a null state is itself a change, even from an empty rhs.
        changed = lhs.state == null;
        if (changed) lhs.state = HashSetFactory.make();
        // A tensor keeps its dtype; anything else may be converted (wala/ML#1253). A parameter's
        // or an annotation's origin, or none, does not say which the argument is, so it does both:
        // only an argument known to be an array is cast alone, and only one known to be a tensor
        // is kept alone.
        boolean unknown =
            rhs.origins.isEmpty()
                || rhs.origins.contains(TensorOrigin.PARAMETER)
                || rhs.origins.contains(TensorOrigin.ANNOTATION);
        boolean tensor =
            unknown
                || rhs.origins.contains(TensorOrigin.TENSORFLOW)
                || rhs.origins.contains(TensorOrigin.KERAS_SYMBOLIC);
        boolean converted = unknown || rhs.origins.contains(TensorOrigin.NUMPY);
        for (TensorType t : rhs.state) {
          if (tensor) changed |= lhs.state.add(t);
          if (converted) for (DType d : this.coerced) changed |= lhs.state.add(cast(t, d));
        }
      }
      changed |= crossMarkers(lhs, rhs); // wala/ML#901: provenance crosses the parameter boundary
      if (this.edge) changed |= lhs.origins.addAll(rhs.origins);
      return changed ? CHANGED : NOT_CHANGED;
    }

    /**
     * The type as the body computes with it at one of its consumers.
     *
     * @param type The type the caller feeds.
     * @param coerced The dtype one consumer imposes.
     * @return {@code type} with its cell replaced by {@code coerced}, or {@code type} itself when
     *     it already carries that dtype.
     */
    private static TensorType cast(TensorType type, DType coerced) {
      if (type.getDType() == coerced) return type;
      return TensorType.of(coerced, type.getDims(), type.layout());
    }

    @Override
    public int hashCode() {
      // The dtypes' ordinals, not their identity hashes: an enum's default hash varies between
      // runs, and identity-hash iteration order is what carried the wala/ML#753 nondeterminism
      // (an EnumSet's own hashCode sums its elements' identity hashes, so it inherits the same
      // instability). The parameterized operators beside this one key on a
      // `PointsToSetVariable`, which has no stable id to use instead; this one does, so it uses
      // it.
      int bits = 0;
      for (DType d : this.coerced) bits |= 1 << d.ordinal();
      return 0x828C0E4 + 2 * bits + (this.edge ? 1 : 0);
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof CoerceDTypeOp other
          && other.coerced.equals(this.coerced)
          && other.edge == this.edge;
    }

    @Override
    public String toString() {
      return "coerce a parameter to the " + this.coerced + " its consumers impose";
    }
  }

  /**
   * Which axes of the suppressed seed a type feed trusts (wala/ML#758): a fill keeps the axis the
   * generator proved and composes only the unproven one from the operands' converged state, so
   * proven evidence is never lost to a weaker operand member.
   */
  public enum FeedMode {
    /** The whole member composes from the operands per the declared kind (wala/ML#736). */
    REPLACE,

    /**
     * The generator proved the seed's shape but not its dtype: each retained seed member keeps its
     * dims and takes the operand member's dtype. The dtype is kind-independent, so the declared
     * kind is not consulted. A member whose dtype the generator did prove, beside one whose dtype
     * it did not (a partial dtype union, wala/ML#862), is retained verbatim.
     */
    DTYPE_FILL,

    /**
     * The generator proved the seed's dtype but some member's shape stayed at ⊤: shape-resolved
     * seed members are retained verbatim, and each ⊤-shape member takes its dims from the operand
     * state composed per the declared kind, keeping its own dtype when proven.
     */
    SHAPE_FILL,

    /**
     * The generator proved the seed's rank, but some member has an axis with no size (see {@link
     * #isUnsized}) or, where the operands share the result's dtype, an unknown dtype, and the feed
     * declares operands that agree with the result on every axis but one (wala/ML#1382). A member
     * with neither is retained verbatim, and each other member takes, on each axis with no size,
     * the extents the agreeing operands' states allow there, and for an unknown dtype, the dtypes
     * every one allows (see {@link FeedPlan#axisRefinements}). A member none of whose refinements
     * exists by the end of the solve is restored by {@link #restoreUnfilledAxisSeeds}.
     */
    AXIS_FILL
  }

  /**
   * The most members one seed member is refined into by {@link FeedMode#AXIS_FILL}, beyond which it
   * is refined into none and restored as it is (wala/ML#1382).
   */
  private static final int MAX_AXIS_REFINEMENTS = 16;

  /**
   * Whether an axis has no size: {@link UnresolvedDim}, {@link DynamicDim}, or the {@code ?} a
   * reshape's {@code -1} leaves (wala/ML#1382).
   *
   * @param dim The axis.
   * @return Whether it has no size.
   */
  static boolean isUnsized(Dimension<?> dim) {
    return dim instanceof UnresolvedDim
        || dim instanceof DynamicDim
        || (dim instanceof SymbolicDim symbolic && "?".equals(symbolic.value()));
  }

  /**
   * Whether a member has a known rank and an axis with no size (see {@link #isUnsized}).
   *
   * @param member The member.
   * @return Whether it has such an axis.
   */
  public static boolean hasUnsizedAxis(TensorType member) {
    List<Dimension<?>> dims = member.getDims();
    return dims != null && dims.stream().anyMatch(TensorTypeAnalysis::isUnsized);
  }

  /**
   * A type feed installed on a destination (wala/ML#736, wala/ML#682): the generator-declared
   * composition kind, the trusted-axes mode, the feeding operand variables in operand order, and
   * the suppressed seed's members.
   *
   * @param kind The generator-declared composition kind.
   * @param mode Which axes of the suppressed seed the feed trusts (wala/ML#758).
   * @param operands The feeding operand variables, in operand order.
   * @param seedMembers The suppressed seed's retained members for the fill modes; empty for {@link
   *     FeedMode#REPLACE}.
   * @param seedOrigins The suppressed seed's origins, stamped on the fed result: the producing
   *     library is the modeled operation's, whatever produced the operand (wala/ML#724,
   *     wala/ML#772).
   * @param transform The generator's own shape rule for {@link
   *     TensorGenerator.TypeFeedKind#TRANSFORM}, and {@code null} for every other kind
   *     (wala/ML#905).
   * @param dtypeTransform The generator's own dtype rule for a {@link
   *     TensorGenerator.TypeFeedKind#DTYPE_ONLY} feed that maps its operand's dtype, else {@code
   *     null} (wala/ML#1008).
   * @param matmulReadings The possible readings of a {@link TensorGenerator.TypeFeedKind#MATMUL}
   *     call's operand flags, the plain reading alone for a call setting no flag, and {@code null}
   *     for every other kind, or for a {@link TensorGenerator.TypeFeedKind#MATMUL} feed declared
   *     without readings, which composes the plain reading (wala/ML#1164).
   * @param agreeing The operand variables that agree with the result on every axis but {@code
   *     agreementAxis}, for {@link FeedMode#AXIS_FILL}, and {@code null} for every other mode
   *     (wala/ML#1382).
   * @param agreementAxis The axis on which the agreeing operands and the result may differ,
   *     negative counting from the last; unused where {@code agreeing} is {@code null}.
   * @param agreeingDType Whether the agreeing operands also have the result's dtype; unused where
   *     {@code agreeing} is {@code null}.
   * @param droppedLayouts The layouts of the operand members the feed drops (<a
   *     href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
   */
  public record FeedPlan(
      TensorGenerator.TypeFeedKind kind,
      FeedMode mode,
      List<PointsToSetVariable> operands,
      Set<TensorType> seedMembers,
      Set<TensorOrigin> seedOrigins,
      TensorGenerator.ShapeTransform transform,
      TensorGenerator.DTypeTransform dtypeTransform,
      Set<TensorShapeUtil.MatMulReading> matmulReadings,
      List<PointsToSetVariable> agreeing,
      int agreementAxis,
      boolean agreeingDType,
      Set<Layout> droppedLayouts) {

    /**
     * The operand members the feed composes: those of a layout it does not drop (<a
     * href="https://github.com/wala/ML/issues/1418">wala/ML#1418</a>).
     *
     * @param operand An operand variable.
     * @return {@code operand} itself when the feed drops no member of it, and otherwise a variable
     *     holding its other members and its origins.
     */
    TensorVariable fedOperand(TensorVariable operand) {
      if (this.droppedLayouts.isEmpty()
          || operand.state == null
          || operand.state.stream().noneMatch(t -> this.droppedLayouts.contains(t.layout())))
        return operand;
      TensorVariable fed = new TensorVariable();
      fed.state = HashSetFactory.make();
      for (TensorType t : operand.state)
        if (!this.droppedLayouts.contains(t.layout())) fed.state.add(t);
      fed.origins = operand.origins;
      return fed;
    }

    /**
     * Whether {@link FeedMode#AXIS_FILL} refines a seed member: one with a known rank and an axis
     * with no size (see {@link #isUnsized}), or an unknown dtype where the agreeing operands share
     * the result's.
     *
     * @param member The seed member.
     * @return Whether the agreeing operands' states refine it.
     */
    boolean axisFills(TensorType member) {
      return hasUnsizedAxis(member)
          || (this.agreeingDType && member.getDims() != null && member.getDType() == DType.UNKNOWN);
    }

    /**
     * The members a seed member is refined into by the agreeing operands' states (wala/ML#1382). In
     * any one execution, every agreeing operand has the result's extent on each axis but {@link
     * #agreementAxis}, so on each such axis where the member has no size (see {@link #isUnsized}),
     * the result's possible extents are those every operand allows: an operand allows the numbers
     * its members of the member's rank and dtype have there, or any extent once one of them has no
     * number there or one has an unknown rank. On {@link #agreementAxis}, the result's extent is
     * the sum of the operands' there, so its possible extents are the sums of one each operand
     * allows, and any extent once one operand allows any. An axis where the operands allow any
     * extent keeps the member's own, and also reads {@link DynamicDim} if one of their members is
     * dynamic there: a member of another execution being dynamic does not make this member's extent
     * dynamic (wala/ML#1501).
     *
     * <p>A member whose dtype is unknown, where the operands share the result's dtype, likewise
     * takes the dtypes every operand allows: those its members of the member's rank have, or any
     * dtype once one of them has an unknown dtype. Where every operand allows any, the member takes
     * every dtype the operands' members have, the unknown one among them, as a dtype fill would, so
     * the refinement never knows less about the dtype than that fill.
     *
     * <p>An operand with no members yet allows nothing, so the refinements are empty until every
     * agreeing operand has a member, and grow as their states grow. So what the solve ends with
     * does not depend on the order the states arrive in, up to members a later refinement covers: a
     * numeric refinement made before an operand gained a member that allows any extent there, or
     * before the cap was crossed, stays beside the member that covers it. Empty refinements also
     * mean that no execution reaches the operation with these operands, or that the refinements
     * number more than {@link #MAX_AXIS_REFINEMENTS}.
     *
     * @param member A seed member {@link #axisFills} holds of.
     * @param out The variables' current states.
     * @param bottomAllowsAny Whether an operand with no members allows any extent and dtype rather
     *     than none: sound only once the solve is over, when no operand's state grows any more.
     * @return The refinements, empty where there are none.
     */
    Set<TensorType> axisRefinements(
        TensorType member,
        Function<PointsToSetVariable, TensorVariable> out,
        boolean bottomAllowsAny) {
      List<Dimension<?>> dims = member.getDims();
      if (dims == null || this.agreeing == null) return Collections.emptySet();
      int rank = dims.size();
      int axis = this.agreementAxis < 0 ? this.agreementAxis + rank : this.agreementAxis;
      if (axis < 0 || axis >= rank) return Collections.emptySet();
      // Per axis, the numbers every operand so far allows, or null where they allow any extent.
      List<Set<Integer>> allowed = new ArrayList<>(Collections.nCopies(rank, null));
      boolean[] dynamic = new boolean[rank];
      // The dtypes every operand so far allows, or null where they allow any; read only for a
      // member whose dtype is unknown.
      boolean fillsDType = member.getDType() == DType.UNKNOWN && this.agreeingDType;
      Set<DType> dtypes = null;
      // Every dtype the operands' members have, which the member takes where every operand allows
      // any.
      Set<DType> union = EnumSet.noneOf(DType.class);
      // The sums of one extent each operand so far allows on the agreement axis, or null once one
      // allows any.
      Set<Integer> sums = HashSetFactory.make();
      sums.add(0);
      for (PointsToSetVariable operand : this.agreeing) {
        TensorVariable variable = out.apply(operand);
        // An unknown tensor allows any extent on every axis, the summed one included.
        if (variable != null && variable.state == null) {
          sums = null;
          union.add(DType.UNKNOWN);
          continue;
        }
        if (variable == null || variable.state.isEmpty()) {
          if (!bottomAllowsAny) return Collections.emptySet();
          sums = null;
          continue;
        }
        List<List<Dimension<?>>> members = new ArrayList<>();
        boolean anyRank = false;
        for (TensorType t : variable.state)
          if (t.getDims() == null) anyRank = true;
          // Where the operands need not have the result's dtype, as NumPy's promote theirs, a
          // member
          // of another dtype is one the result may still be made from.
          else if (t.getDims().size() == rank
              && (!this.agreeingDType
                  || t.getDType() == DType.UNKNOWN
                  || member.getDType() == DType.UNKNOWN
                  || t.getDType() == member.getDType())) members.add(t.getDims());
        if (fillsDType) for (TensorType t : variable.state) union.add(t.getDType());
        if (anyRank) {
          sums = null;
          continue;
        }
        if (members.isEmpty()) return Collections.emptySet();
        if (fillsDType) {
          Set<DType> operandDTypes = EnumSet.noneOf(DType.class);
          boolean anyDType = false;
          for (TensorType t : variable.state)
            if (t.getDims() != null && t.getDims().size() == rank)
              if (t.getDType() == DType.UNKNOWN) anyDType = true;
              else operandDTypes.add(t.getDType());
          if (!anyDType) {
            if (dtypes == null) dtypes = operandDTypes;
            else dtypes.retainAll(operandDTypes);
            if (dtypes.isEmpty()) return Collections.emptySet();
          }
        }
        for (int d = 0; d < rank; d++) {
          if (!isUnsized(dims.get(d))) continue;
          Set<Integer> numbers = HashSetFactory.make();
          boolean any = false;
          for (List<Dimension<?>> m : members) {
            Dimension<?> dim = m.get(d);
            if (dim instanceof DynamicDim) dynamic[d] = true;
            if (dim instanceof NumericDim numeric) numbers.add(numeric.value());
            else any = true;
          }
          if (d == axis) {
            if (any || sums == null) sums = null;
            else {
              Set<Integer> extended = HashSetFactory.make();
              for (int sum : sums) for (int n : numbers) extended.add(sum + n);
              sums = extended.size() > MAX_AXIS_REFINEMENTS ? null : extended;
            }
            continue;
          }
          if (any) continue;
          Set<Integer> previous = allowed.get(d);
          if (previous == null) allowed.set(d, numbers);
          else previous.retainAll(numbers);
          if (allowed.get(d).isEmpty()) return Collections.emptySet();
        }
      }
      if (sums != null && isUnsized(dims.get(axis))) allowed.set(axis, sums);
      List<List<Dimension<?>>> refinements = new ArrayList<>();
      refinements.add(new ArrayList<>());
      for (int d = 0; d < rank; d++) {
        List<Dimension<?>> choices = new ArrayList<>();
        if (!isUnsized(dims.get(d))) choices.add(dims.get(d));
        else if (allowed.get(d) == null) {
          // The member's own extent is an execution the operands allow, so it stays; a dynamic
          // operand member adds another beside it rather than replacing it (wala/ML#1501).
          choices.add(dims.get(d));
          if (dynamic[d] && !(dims.get(d) instanceof DynamicDim)) choices.add(DynamicDim.INSTANCE);
        } else allowed.get(d).stream().sorted().forEach(n -> choices.add(new NumericDim(n)));
        if (refinements.size() * choices.size() > MAX_AXIS_REFINEMENTS)
          return Collections.emptySet();
        List<List<Dimension<?>>> extended = new ArrayList<>();
        for (List<Dimension<?>> prefix : refinements)
          for (Dimension<?> choice : choices) {
            List<Dimension<?>> next = new ArrayList<>(prefix);
            next.add(choice);
            extended.add(next);
          }
        refinements = extended;
      }
      Set<DType> refinedDTypes =
          !fillsDType
              ? EnumSet.of(member.getDType())
              : dtypes != null ? dtypes : union.isEmpty() ? EnumSet.of(DType.UNKNOWN) : union;
      if (refinements.size() * refinedDTypes.size() > MAX_AXIS_REFINEMENTS)
        return Collections.emptySet();
      Set<TensorType> ret = HashSetFactory.make();
      for (List<Dimension<?>> refined : refinements)
        for (DType dtype : refinedDTypes) ret.add(TensorType.of(dtype, refined, member.layout()));
      return ret;
    }

    /**
     * The result's dtype for a fed operand dtype: the operand's own, or the generator's mapping of
     * it when the feed carries one (wala/ML#1008).
     *
     * @param operand The operand member's dtype.
     * @return The result's dtype.
     */
    DType fedDType(DType operand) {
      return this.dtypeTransform == null ? operand : this.dtypeTransform.apply(operand);
    }
  }

  /**
   * The shape a {@code tf.while_loop}'s {@code shape_invariants} gives one of its loop variables
   * (wala/ML#1379). TensorFlow gives the loop variable this shape in the condition and the body, so
   * an axis the invariant leaves {@code None} is {@link DynamicDim} there however its initial value
   * reads.
   *
   * @param dims The invariant's axes, or {@code null} where the invariant leaves the rank unknown.
   *     A {@link DynamicDim} axis is {@code None}, a {@link NumericDim} axis is the size it gives,
   *     and an {@link UnresolvedDim} axis is a size the analysis could not read, which leaves the
   *     incoming axis as it is.
   */
  public record LoopInvariant(List<Dimension<?>> dims) {

    /**
     * Relaxes an incoming loop-variable type to this invariant.
     *
     * @param t The incoming type.
     * @return {@code t} with its shape relaxed to this invariant, keeping its dtype and layout; an
     *     unknown rank where the invariant leaves it unknown; and {@code t} itself where its rank
     *     contradicts the invariant's, which TensorFlow rejects at the call.
     */
    TensorType relax(TensorType t) {
      if (this.dims == null) return TensorType.of(t.getDType(), null, t.layout());
      List<Dimension<?>> have = t.getDims();
      if (have == null) return TensorType.of(t.getDType(), this.dims, t.layout());
      if (have.size() != this.dims.size()) return t;
      List<Dimension<?>> relaxed = new ArrayList<>(have.size());
      for (int i = 0; i < have.size(); i++) {
        Dimension<?> want = this.dims.get(i);
        relaxed.add(want instanceof UnresolvedDim ? have.get(i) : want);
      }
      return relaxed.equals(have) ? t : TensorType.of(t.getDType(), relaxed, t.layout());
    }
  }

  /**
   * A {@code tf.while_loop}'s read of one loop variable, which passes it to the condition and the
   * body (wala/ML#1379). The variable is read two ways. Run eagerly, the loop calls the condition
   * and the body once per iteration with the variable's current value, which is its initial value
   * or what the body last returned, so the read takes both, and an axis on which the body's return
   * differs from the value it grew from reads {@link UnresolvedDim}, as the iterations' extents are
   * fixed run-time integers past the one step the body's seed shows. Run traced, TensorFlow gives
   * the variable its {@code shape_invariants} shape, so where the loop may run traced, each member
   * is also relaxed to the invariant.
   *
   * @param invariant The invariant the read is relaxed to where the loop may run traced, or {@code
   *     null} where it runs eagerly only or has no invariant this reads.
   * @param bodyReturns The body's returned values at this variable's position, which flow back into
   *     the read.
   * @param fixedReturns Those of {@code bodyReturns} that are the same on every call of the body,
   *     built only from constants and TensorFlow calls on them rather than from the loop variables
   *     (wala/ML#1385).
   */
  public record LoopVariable(
      LoopInvariant invariant,
      Set<PointsToSetVariable> bodyReturns,
      Set<PointsToSetVariable> fixedReturns) {

    /**
     * The member joining two of the same rank, dtype and layout: an axis on which they differ reads
     * {@link DynamicDim} if either is dynamic there, and {@link UnresolvedDim} otherwise.
     *
     * @param a One member.
     * @param b The other.
     * @return The joined member, or {@code null} where the two differ in rank, dtype or layout, or
     *     either has an unknown rank.
     */
    static TensorType widen(TensorType a, TensorType b) {
      List<Dimension<?>> x = a.getDims();
      List<Dimension<?>> y = b.getDims();
      if (x == null
          || y == null
          || x.size() != y.size()
          || !a.getDType().equals(b.getDType())
          || a.layout() != b.layout()) return null;
      List<Dimension<?>> joined = new ArrayList<>(x.size());
      for (int i = 0; i < x.size(); i++)
        if (x.get(i).equals(y.get(i))) joined.add(x.get(i));
        else
          joined.add(
              x.get(i) instanceof DynamicDim || y.get(i) instanceof DynamicDim
                  ? DynamicDim.INSTANCE
                  : UnresolvedDim.INSTANCE);
      return TensorType.of(a.getDType(), joined, a.layout());
    }
  }

  private static IKilldallFramework<PointsToSetVariable, TensorVariable> createProblem(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> reshapeNodes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Set<PointsToSetVariable> kerasCallInputs,
      Map<PointsToSetVariable, LoopVariable> loopVariables,
      Map<PointsToSetVariable, Map<PointsToSetVariable, Set<DType>>> dtypeExclusions,
      AtomicReference<Function<PointsToSetVariable, TensorVariable>> outAccessor,
      Map<PointerKey, AnalysisError> errorLog) {
    // The members each loop-variable read has received from its initial values and from the body's
    // returns (wala/ML#1379), shared by the read's edge transfers.
    Map<PointsToSetVariable, Map<Boolean, Set<TensorType>>> loopVariableMembers =
        HashMapFactory.make();
    return new IKilldallFramework<PointsToSetVariable, TensorVariable>() {

      @Override
      public Graph<PointsToSetVariable> getFlowGraph() {
        return G;
      }

      @Override
      public ITransferFunctionProvider<PointsToSetVariable, TensorVariable>
          getTransferFunctionProvider() {
        return new ITransferFunctionProvider<PointsToSetVariable, TensorVariable>() {

          private Position getTargetPos(PointerKey pk) {
            if (pk instanceof LocalPointerKey) {
              LocalPointerKey lpk = (LocalPointerKey) pk;
              DefUse du = lpk.getNode().getDU();
              SSAInstruction inst = du.getDef(lpk.getValueNumber());
              if (lpk.getNode().getMethod() instanceof AstMethod) {
                return ((AstMethod) lpk.getNode().getMethod())
                    .debugInfo()
                    .getOperandPosition(inst.iIndex(), 1);
              }
            }

            return null;
          }

          private Position getTargetDef(PointerKey pk) {
            if (pk instanceof LocalPointerKey) {
              LocalPointerKey lpk = (LocalPointerKey) pk;
              DefUse du = lpk.getNode().getDU();
              SSAInstruction inst = du.getDef(lpk.getValueNumber());
              if (lpk.getNode().getMethod() instanceof AstMethod) {
                SSAInstruction def = du.getDef(inst.getUse(1));
                // A synthesized definition (e.g. a constructor-injected trampoline wire or a phi)
                // has a negative instruction index and no source position.
                if (def != null && def.iIndex() >= 0) {
                  return ((AstMethod) lpk.getNode().getMethod())
                      .debugInfo()
                      .getInstructionPosition(def.iIndex());
                }
              }
            }

            return null;
          }

          final class SetShapeOp extends UnaryOperator<TensorVariable> {
            private final Set<TensorType> setShapeTo;

            public SetShapeOp(Set<TensorType> reshapeTo) {
              this.setShapeTo = reshapeTo;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              // https://github.com/wala/ML/issues/509: `x.set_shape(s)` is a user-supplied shape
              // assertion that should
              // OVERRIDE any per-op-generator init seed on the receiver, not union with it. The
              // previous `add`-only semantics caused the cast result's Cast-generator-seeded
              // `(?, dtype)` to leak into the post-set_shape state alongside the asserted shape.
              // Clear-then-add mirrors `DropOp`'s clear-state pattern with CHANGED_AND_FIXED.
              //
              // The pinned value is a SET rather than a single type (wala/ML#813): a subscript
              // result routed here legitimately carries one member per calling context, and
              // restricting the pin to singletons left multi-member results unpinned, which is
              // exactly the leak the reroute exists to block.
              boolean changed = false;
              if (!lhs.state.equals(setShapeTo)) {
                lhs.state.clear();
                lhs.state.addAll(setShapeTo);
                changed = true;
              }
              // Pinning replaces the SHAPE, not the provenance: the destination's value is still
              // produced by whatever produced the incoming flow (a `set_shape` receiver keeps its
              // pre-assertion origins; a subscript result routed here by the wala/ML#405 reroute
              // keeps its container's), so origins union from the predecessor as everywhere else
              // (wala/ML#724).
              if (rhs != null) changed |= lhs.origins.addAll(rhs.origins);
              return changed ? CHANGED_AND_FIXED : NOT_CHANGED_AND_FIXED;
            }

            @Override
            public int hashCode() {
              return setShapeTo.hashCode();
            }

            @Override
            public boolean equals(Object o) {
              return this == o
                  || ((o instanceof SetShapeOp) && setShapeTo.equals(((SetShapeOp) o).setShapeTo));
            }

            @Override
            public String toString() {
              return "set shape to " + setShapeTo;
            }
          }

          /**
           * A transfer function for einsum-operand destinations (wala/ML#704): each incoming tensor
           * type is refined against the shape the einsum equation proves for the operand. An
           * unknown-rank (⊤-shape) member takes the proven shape outright, keeping its dtype and
           * layout; a member of the proven rank fills each non-numeric axis from the constraint's
           * known one. A member that contradicts the constraint (a different rank) passes through
           * unchanged: such a value fails at the einsum call at runtime, and the analysis reports
           * what flows rather than fabricating agreement. Unlike {@code SetShapeOp} this is a
           * monotone per-member refinement, not a pin: predecessors keep contributing, and concrete
           * incoming state is never discarded.
           *
           * <p>Origin handling matches the transfer this op displaces on its destination: a
           * parameter destination blocks origin inflow ({@code ParameterBarrierOp}, wala/ML#726),
           * an iteration-product destination filters {@link TensorOrigin#PARAMETER} ({@code
           * ParameterOriginFilterOp}, wala/ML#729), and any other destination unions origins as the
           * plain transfer does.
           */
          final class RefineShapeOp extends UnaryOperator<TensorVariable> {
            private final List<Dimension<?>> constraint;
            private final PointsToSetVariable destination;

            public RefineShapeOp(List<Dimension<?>> constraint, PointsToSetVariable destination) {
              this.constraint = constraint;
              this.destination = destination;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              if (lhs == null || rhs == null) return NOT_CHANGED;
              boolean changed = false;
              if (rhs.state != null) {
                if (lhs.state == null) lhs.state = HashSetFactory.make();
                for (TensorType t : rhs.state) changed |= lhs.state.add(this.refine(t));
              }
              if (!parameters.contains(this.destination)) {
                for (TensorOrigin origin : rhs.origins)
                  if (origin != TensorOrigin.PARAMETER
                      || !iterationProducts.contains(this.destination))
                    changed |= lhs.origins.add(origin);
              } else changed |= crossMarkers(lhs, rhs); // as at the parameter barrier
              return changed ? CHANGED : NOT_CHANGED;
            }

            /**
             * Refines one incoming member against the proven operand shape.
             *
             * @param t The incoming tensor type.
             * @return The refined type: the proven shape (with {@code t}'s dtype and layout) when
             *     {@code t}'s rank is unknown, {@code t} with each non-numeric axis filled from the
             *     constraint's known one when the ranks agree, and {@code t} itself otherwise.
             */
            private TensorType refine(TensorType t) {
              List<Dimension<?>> dims = t.getDims();
              if (dims == null) return TensorType.of(t.getDType(), this.constraint, t.layout());
              if (dims.size() != this.constraint.size()) return t;
              List<Dimension<?>> merged = new ArrayList<>(dims.size());
              boolean refined = false;
              for (int i = 0; i < dims.size(); i++) {
                Dimension<?> have = dims.get(i);
                Dimension<?> want = this.constraint.get(i);
                if (!(have instanceof NumericDim) && want instanceof NumericDim) {
                  merged.add(want);
                  refined = true;
                } else merged.add(have);
              }
              return refined ? TensorType.of(t.getDType(), merged, t.layout()) : t;
            }

            @Override
            public int hashCode() {
              return this.constraint.hashCode() * 31 + this.destination.hashCode();
            }

            @Override
            public boolean equals(Object o) {
              return o instanceof RefineShapeOp
                  && this.constraint.equals(((RefineShapeOp) o).constraint)
                  && this.destination.equals(((RefineShapeOp) o).destination);
            }

            @Override
            public String toString() {
              return "refine shape against einsum operand constraint " + this.constraint;
            }
          }

          /**
           * A transfer function for a {@code tf.while_loop}'s read of a loop variable
           * (wala/ML#1379), per {@link LoopVariable}. The read is recomputed from every member its
           * initial values and the body's returns have delivered, whichever arrives first: the
           * initial members as they are, and each returned member that no initial member equals
           * joined with every initial member of its rank, which it may have grown from, so that two
           * callers' initial values are not joined with each other. A returned member no initial
           * member of its rank has arrived for is held back, not added as it is: added before its
           * initial value, it would stay beside the joined member that covers it, as states only
           * grow. One that never pairs is restored after the solve ({@link
           * TensorTypeAnalysis#restoreUnpairedLoopReturns}). Where the loop may run traced, every
           * member is also relaxed to the invariant. Monotone, like {@code RefineShapeOp}: a member
           * is added, never discarded. Origins flow as {@code RefineShapeOp}'s do.
           */
          final class LoopVariableOp extends UnaryOperator<TensorVariable> {
            private final LoopVariable variable;
            private final PointsToSetVariable destination;
            private final boolean fromBody;

            public LoopVariableOp(
                LoopVariable variable, PointsToSetVariable destination, boolean fromBody) {
              this.variable = variable;
              this.destination = destination;
              this.fromBody = fromBody;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              if (lhs == null || rhs == null) return NOT_CHANGED;
              boolean changed = false;
              if (rhs.state != null) {
                if (lhs.state == null) lhs.state = HashSetFactory.make();
                // The members each kind of edge has delivered, kept per read so that the join is
                // recomputed whichever kind arrives first.
                Map<Boolean, Set<TensorType>> seen =
                    loopVariableMembers.computeIfAbsent(
                        this.destination, _ -> HashMapFactory.make());
                seen.computeIfAbsent(this.fromBody, _ -> HashSetFactory.make()).addAll(rhs.state);
                Set<TensorType> initial = seen.getOrDefault(false, Collections.emptySet());
                Set<TensorType> returned = seen.getOrDefault(true, Collections.emptySet());
                Set<TensorType> read = HashSetFactory.make();
                read.addAll(initial);
                for (TensorType b : returned) {
                  if (initial.contains(b)) continue;
                  for (TensorType m : initial) {
                    TensorType w = LoopVariable.widen(m, b);
                    if (w != null) read.add(w);
                  }
                }
                if (this.variable.invariant() != null) {
                  Set<TensorType> relaxed = HashSetFactory.make();
                  for (TensorType t : read) relaxed.add(this.variable.invariant().relax(t));
                  read.addAll(relaxed);
                }
                changed |= lhs.state.addAll(read);
              }
              if (!parameters.contains(this.destination)) {
                for (TensorOrigin origin : rhs.origins)
                  if (origin != TensorOrigin.PARAMETER
                      || !iterationProducts.contains(this.destination))
                    changed |= lhs.origins.add(origin);
              } else changed |= crossMarkers(lhs, rhs);
              return changed ? CHANGED : NOT_CHANGED;
            }

            @Override
            public int hashCode() {
              return (this.variable.hashCode() * 31 + this.destination.hashCode()) * 2
                  + (this.fromBody ? 1 : 0);
            }

            @Override
            public boolean equals(Object o) {
              return o instanceof LoopVariableOp op
                  && this.variable.equals(op.variable)
                  && this.destination.equals(op.destination)
                  && this.fromBody == op.fromBody;
            }

            @Override
            public String toString() {
              return "loop variable read " + this.variable + (this.fromBody ? " (body)" : "");
            }
          }

          /**
           * A transfer function for the synthetic type-feed edge from a generator's operand to its
           * result (wala/ML#736, wala/ML#682): the result variable, whose generator seed did not
           * resolve some axis, instead composes members from the operands' converged dataflow
           * state, which the PTS-based walks cannot see. Under {@link FeedMode#REPLACE} the whole
           * member composes per the declared kind: {@code DTYPE_ONLY} lifts each operand member's
           * dtype as an unknown-shape member; {@code PASS_THROUGH} forwards each member unchanged;
           * {@code BROADCAST} pairs each incoming member with the other operand's current members
           * and broadcasts their shapes (a pair whose shapes don't broadcast statically degrades to
           * an unknown shape, and no member composes until both operands carry state, so the result
           * is order-independent). The fill modes trust the axis the generator proved and compose
           * only the other (wala/ML#758): {@link FeedMode#DTYPE_FILL} keeps each retained seed
           * member's dims and takes the operand member's dtype; {@link FeedMode#SHAPE_FILL} retains
           * shape-resolved seed members verbatim and gives each ⊤-shape member the dims the
           * declared kind composes from the operand state, keeping a proven member dtype over the
           * operand's, which can be weaker.
           */
          final class TypeFeedOp extends UnaryOperator<TensorVariable> {
            private final FeedPlan plan;
            private final PointsToSetVariable source;

            public TypeFeedOp(FeedPlan plan, PointsToSetVariable source) {
              this.plan = plan;
              this.source = source;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              if (lhs == null || rhs == null || rhs.state == null || rhs.state.isEmpty())
                return NOT_CHANGED;
              // The members of a layout the operation refuses compose nothing (wala/ML#1418).
              rhs = this.plan.fedOperand(rhs);

              if (rhs.state.isEmpty()) return NOT_CHANGED;
              boolean changed = false;
              if (lhs.state == null) lhs.state = HashSetFactory.make();
              switch (this.plan.mode()) {
                case DTYPE_FILL:
                  // An unknown operand dtype composes the member as the seed asserted it, so the
                  // destination never loses the shape evidence. A proven seed dtype is kept, as
                  // SHAPE_FILL keeps one: only the members whose dtype is unknown borrow
                  // (wala/ML#862).
                  for (TensorType s : this.plan.seedMembers()) {
                    if (s.getDType() != DType.UNKNOWN) {
                      changed |= lhs.state.add(s);
                      continue;
                    }
                    for (TensorType t : rhs.state)
                      changed |=
                          lhs.state.add(
                              TensorType.of(
                                  this.plan.fedDType(t.getDType()), s.getDims(), s.layout()));
                  }
                  break;
                case SHAPE_FILL:
                  for (TensorType composed : this.composeOperandMembers(rhs))
                    for (TensorType s : this.plan.seedMembers()) {
                      if (s.getDims() != null) {
                        changed |= lhs.state.add(s);
                        continue;
                      }
                      // The seed's own dtype wins; only a ⊤-dtype seed borrows, and NEVER under
                      // SHAPE_ONLY, whose whole content is that the operand's dtype says nothing
                      // about the result's (wala/ML#481). Borrowing there would refill exactly
                      // the pass-through the declaration exists to refuse.
                      DType dtype =
                          s.getDType() != DType.UNKNOWN
                              ? s.getDType()
                              : this.plan.kind() == TensorGenerator.TypeFeedKind.SHAPE_ONLY
                                  ? DType.UNKNOWN
                                  : composed.getDType();
                      changed |=
                          lhs.state.add(
                              TensorType.of(dtype, composed.getDims(), composed.layout()));
                    }
                  break;
                case AXIS_FILL:
                  // A member the generator resolved on every axis is kept, and each other takes
                  // the extents the agreeing operands allow, read from their current states
                  // whichever operand's edge fired (wala/ML#1382).
                  for (TensorType s : this.plan.seedMembers()) {
                    if (!this.plan.axisFills(s)) {
                      changed |= lhs.state.add(s);
                      continue;
                    }
                    for (TensorType refined :
                        this.plan.axisRefinements(s, outAccessor.get(), false))
                      changed |= lhs.state.add(refined);
                  }
                  break;
                case REPLACE:
                  switch (this.plan.kind()) {
                    case DTYPE_ONLY:
                      for (TensorType t : rhs.state)
                        changed |=
                            lhs.state.add(new TensorType(this.plan.fedDType(t.getDType()), null));
                      break;
                    case RANK_PRESERVING:
                      // The operation guarantees its input's RANK and recomputes the extents from
                      // values the analysis cannot read (wala/ML#876). Shares its rule with the
                      // shape-composing path, so the two cannot drift apart.
                      for (TensorType composed : this.rankPreservingMembers(rhs))
                        changed |= lhs.state.add(composed);
                      break;
                    case TRANSFORM:
                      // The generator's own rule, the one its substrate arm applies, over the
                      // operand's dataflow state (wala/ML#905).
                      for (TensorType composed : this.transformedMembers(rhs))
                        changed |= lhs.state.add(composed);
                      break;
                    case SHAPE_ONLY:
                      // The mirror: take the shape, never the dtype. This is how a cast whose
                      // input is typed only by dataflow still recovers its SHAPE (the wala/ML#796
                      // class), which is why the engine withholds only the dtype-BORROWING mode
                      // from this kind rather than the whole channel.
                      for (TensorType t : rhs.state)
                        changed |=
                            lhs.state.add(TensorType.of(DType.UNKNOWN, t.getDims(), t.layout()));
                      break;
                    case PASS_THROUGH:
                    case BROADCAST:
                    case MATMUL:
                      for (TensorType composed : this.composeOperandMembers(rhs))
                        changed |= lhs.state.add(composed);
                      break;
                  }
                  break;
              }
              // The fed result carries the modeled operation's own origins regardless of what
              // produced the operand (wala/ML#724, wala/ML#772), plus the operand's provenance
              // markers when present: evidence resting on user-supplied facts stays auditable
              // through feeds (wala/ML#370), and an operation applied to a Keras symbolic tensor
              // yields one (wala/ML#1101).
              if (changed) {
                changed |= lhs.origins.addAll(this.plan.seedOrigins());
                changed |= crossMarkers(lhs, rhs);
              }
              return changed ? CHANGED : NOT_CHANGED;
            }

            /**
             * Lifts each operand member's dtype and RANK with every extent degraded, per the <a
             * href="https://github.com/wala/ML/issues/721">wala/ML#721</a> convention: {@code
             * Dynamic} where the axis carried run-time {@code None}-evidence and {@code Unresolved}
             * otherwise. A member with no rank stays rankless.
             *
             * <p>Shared by the replacing and the shape-composing paths so that one operation cannot
             * get two answers depending on which resolved it.
             *
             * @param rhs The incoming operand's variable.
             * @return The rank-preserving members.
             */
            private Set<TensorType> rankPreservingMembers(TensorVariable rhs) {
              Set<TensorType> ret = HashSetFactory.make();

              for (TensorType t : rhs.state) {
                List<Dimension<?>> inDims = t.getDims();

                if (inDims == null) {
                  ret.add(new TensorType(t.getDType(), null));
                  continue;
                }

                List<Dimension<?>> degraded = new ArrayList<>(inDims.size());

                for (Dimension<?> d : inDims)
                  degraded.add(
                      d instanceof DynamicDim ? DynamicDim.INSTANCE : UnresolvedDim.INSTANCE);

                ret.add(TensorType.of(t.getDType(), degraded, t.layout()));
              }

              return ret;
            }

            /**
             * Passes each operand member's shape through the plan's {@link
             * TensorGenerator.ShapeTransform}, the generator's own rule, with the dtype forwarded
             * (wala/ML#905). A rankless member stays rankless, and a member the rule cannot type
             * keeps its dtype with an unknown shape rather than vanishing: the feed replaces a
             * seed, so a dropped member would be a silently narrower union.
             *
             * <p>Shared by the replacing and the shape-composing paths so that one operation cannot
             * get two answers depending on which resolved it.
             *
             * @param rhs The incoming operand's variable.
             * @return The transformed members.
             */
            private Set<TensorType> transformedMembers(TensorVariable rhs) {
              Set<TensorType> ret = HashSetFactory.make();
              TensorGenerator.ShapeTransform rule = this.plan.transform();
              for (TensorType t : rhs.state) {
                List<Dimension<?>> inDims = t.getDims();
                Set<List<Dimension<?>>> outs = inDims == null ? null : rule.apply(inDims);
                if (outs == null) {
                  ret.add(new TensorType(t.getDType(), null));
                  continue;
                }
                for (List<Dimension<?>> out : outs)
                  ret.add(TensorType.of(t.getDType(), out, t.layout()));
              }
              return ret;
            }

            /**
             * Composes the incoming operand state into result members per the declared kind: {@code
             * PASS_THROUGH} forwards each member, {@code BROADCAST} pairs each incoming member with
             * the other operand's current members (empty until both operands carry state), and
             * {@code DTYPE_ONLY} composes no shape-bearing members (the engine never installs a
             * shape-consuming feed for it).
             *
             * <p>{@code SHAPE_ONLY} shares the {@code PASS_THROUGH} arm because the SHAPE forwards
             * identically, so the composed members carry the operand's dtype as a by-product: every
             * mode consuming this method MUST discard that dtype for {@code SHAPE_ONLY}, whose
             * declaration is precisely that the operand's dtype says nothing about the result's
             * (wala/ML#481).
             *
             * @param rhs The incoming operand's variable.
             * @return The composed members.
             */
            private Set<TensorType> composeOperandMembers(TensorVariable rhs) {
              Set<TensorType> composed = HashSetFactory.make();
              switch (this.plan.kind()) {
                case PASS_THROUGH:
                case SHAPE_ONLY:
                  // Both forward the operand's SHAPE; the dtype axis is settled by the caller
                  // (SHAPE_FILL keeps a proven seed dtype, and no dtype-borrowing mode is ever
                  // installed for SHAPE_ONLY).
                  composed.addAll(rhs.state);
                  break;
                case RANK_PRESERVING:
                  // Reached when a rank-preserving feed is installed in a shape-composing mode.
                  // Delegates to the same rule the REPLACE arm uses, so one operation cannot get
                  // two answers depending on which path resolved it (wala/ML#876).
                  composed.addAll(this.rankPreservingMembers(rhs));
                  break;
                case TRANSFORM:
                  // Likewise delegates to the REPLACE arm's rule (wala/ML#905).
                  composed.addAll(this.transformedMembers(rhs));
                  break;
                case BROADCAST:
                  PointsToSetVariable other =
                      this.plan.operands().get(0).equals(this.source)
                          ? this.plan.operands().get(1)
                          : this.plan.operands().get(0);
                  TensorVariable otherOut = outAccessor.get().apply(other);
                  if (otherOut == null || otherOut.state == null) break;
                  for (TensorType t : rhs.state)
                    for (TensorType u : otherOut.state) composed.add(this.broadcastMembers(t, u));
                  break;
                case MATMUL:
                  // Order-sensitive, unlike BROADCAST: the composition reads the operands as
                  // (a, b) in their declared order, so it must know whether this incoming operand
                  // is the first (a) or the second (b) (wala/ML#877).
                  boolean sourceIsA = this.plan.operands().get(0).equals(this.source);
                  PointsToSetVariable otherOperand =
                      sourceIsA ? this.plan.operands().get(1) : this.plan.operands().get(0);
                  TensorVariable otherState = outAccessor.get().apply(otherOperand);
                  if (otherState == null || otherState.state == null) break;
                  // A pair that cannot compose at run time contributes nothing rather than an
                  // unknown (wala/ML#878).
                  for (TensorType t : rhs.state)
                    for (TensorType u : otherState.state)
                      composed.addAll(
                          sourceIsA ? this.matmulMembers(t, u) : this.matmulMembers(u, t));
                  break;
                case DTYPE_ONLY:
                  break;
              }
              return composed;
            }

            /**
             * Composes one matmul member pair: {@code (..., m, k)} and {@code (..., k, n)} yield
             * {@code (..., m, n)}, after each operand the call's flags transpose has its last two
             * axes swapped, through the same {@code TensorShapeUtil.getMatMulShapes} the generator
             * calls over the same flag readings, so one operation cannot get two answers depending
             * on which path resolved it (wala/ML#877, wala/ML#878, wala/ML#1164). The batch
             * dimensions BROADCAST pairwise from the right. A member with an unknown shape composes
             * to an unknown shape, and a pair that cannot compose, such as a member of rank below 2
             * or batch prefixes that would fail to broadcast at run time, composes to nothing. The
             * dtype is the pair's proven one, taken from {@code a} first since the runtime requires
             * the operands to agree; a pair of two known, different dtypes raises at run time, so
             * it composes to nothing.
             *
             * @param a The first operand's member.
             * @param b The second operand's member.
             * @return The composed members, one per flag reading that composes, empty when the pair
             *     cannot execute.
             */
            private Set<TensorType> matmulMembers(TensorType a, TensorType b) {
              if (a.getDType() != DType.UNKNOWN
                  && b.getDType() != DType.UNKNOWN
                  && a.getDType() != b.getDType()) return Collections.emptySet();
              DType dtype = a.getDType() != DType.UNKNOWN ? a.getDType() : b.getDType();
              List<Dimension<?>> aDims = a.getDims();
              List<Dimension<?>> bDims = b.getDims();
              if (aDims == null || bDims == null) return Set.of(new TensorType(dtype, null));
              Set<TensorShapeUtil.MatMulReading> readings = this.plan.matmulReadings();
              Set<TensorType> ret = HashSetFactory.make();
              for (List<Dimension<?>> shape :
                  TensorShapeUtil.getMatMulShapes(
                      aDims,
                      bDims,
                      readings == null ? Set.of(TensorShapeUtil.MatMulReading.PLAIN) : readings))
                ret.add(new TensorType(dtype, shape));
              return ret;
            }

            /**
             * Broadcasts one member pair: the shapes broadcast right-aligned when both are known
             * and compatible, and degrade to unknown otherwise (an unmarked non-numeric dimension
             * or statically incompatible sizes). The dtype is the pair's proven one when either
             * member carries it.
             *
             * @param t The incoming operand's member.
             * @param u The other operand's member.
             * @return The composed member.
             */
            private TensorType broadcastMembers(TensorType t, TensorType u) {
              DType dtype = t.getDType() != DType.UNKNOWN ? t.getDType() : u.getDType();
              if (t.getDims() == null || u.getDims() == null) return new TensorType(dtype, null);
              try {
                return new TensorType(
                    dtype, TensorShapeUtil.getBroadcastedShapes(t.getDims(), u.getDims()));
              } catch (IllegalArgumentException e) {
                return new TensorType(dtype, null);
              }
            }

            @Override
            public int hashCode() {
              return this.plan.hashCode() * 31 + this.source.hashCode();
            }

            @Override
            public boolean equals(Object o) {
              return o instanceof TypeFeedOp
                  && this.plan.equals(((TypeFeedOp) o).plan)
                  && this.source.equals(((TypeFeedOp) o).source);
            }

            @Override
            public String toString() {
              return "feed " + this.plan.kind() + " types from the operand's dataflow state";
            }
          }

          final class ConvOp extends UnaryOperator<TensorVariable> {
            private final PointsToSetVariable v;
            private final int dimensions;

            public ConvOp(int dimensions, PointsToSetVariable v) {
              this.v = v;
              this.dimensions = dimensions;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              boolean changed = false;
              if (rhs != null && rhs.state != null) {
                for (TensorType t : rhs.state) {
                  int dims = 0;
                  for (Dimension<?> d : t) {
                    if (d != null) {
                      dims++;
                    }
                  }
                  if (dims == dimensions + 2) {
                    changed |= lhs.state.add(t);
                  } else {
                    Position pos = getTargetPos(v.getPointerKey());
                    errorLog.put(
                        v.getPointerKey(),
                        new ConvError(t, dimensions, pos, getTargetDef(v.getPointerKey())));
                  }
                }
                // A convolution is a TensorFlow operation; its result is TensorFlow-origin
                // whatever produced the input (wala/ML#724), plus the input's provenance markers:
                // the operation applied to a Keras symbolic tensor yields one (wala/ML#1101).
                changed |= lhs.origins.add(TensorOrigin.TENSORFLOW);
                changed |= crossMarkers(lhs, rhs);
              }
              // Never FIXED: the composition consumes the predecessor's members, so an edge fixed
              // on an early evaluation (e.g. against a suppressed seed whose feed delivers later,
              // wala/ML#758) would hold the pin's output stale at whatever the predecessor carried
              // first. The transfer only adds members, so re-evaluation is monotone.
              return changed ? CHANGED : NOT_CHANGED;
            }

            @Override
            public int hashCode() {
              return v.hashCode();
            }

            @Override
            public boolean equals(Object o) {
              return (o instanceof ConvOp) && ((ConvOp) o).v.equals(v);
            }

            @Override
            public String toString() {
              return "conv at " + v;
            }
          }

          final class ReshapeOp extends UnaryOperator<TensorVariable> {
            private final Set<TensorType> reshapeTos;
            private final PointsToSetVariable v;

            public ReshapeOp(Set<TensorType> reshapeTos, PointsToSetVariable v) {
              this.v = v;
              this.reshapeTos = reshapeTos;
            }

            @Override
            public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
              boolean changed = false;
              if (rhs != null && rhs.state != null) {
                for (TensorType t : rhs.state) {
                  // The target carries one pinned member per resolved shape possibility
                  // (wala/ML#748); each incoming member is reshaped against every one, and a
                  // mismatch is only an error when no target agrees.
                  boolean anyTargetAgrees = false;

                  for (TensorType reshapeTo : reshapeTos) {
                    int ssz = reshapeTo.symbolicDims();
                    int csz = reshapeTo.concreteSize();
                    TensorType newType = reshapeTo;
                    // If there is exactly one dynamic dimension (symbolic), try to resolve it by
                    // comparing the total size of the input tensor with the concrete size of the
                    // target shape.
                    if (ssz == 1 && t.symbolicDims() == 0 && t.concreteSize() != -1) {
                      int totalSize = t.concreteSize();
                      int partialSize = 1;
                      for (Dimension<?> d : reshapeTo.getDims()) {
                        if (d instanceof NumericDim) {
                          partialSize *= ((NumericDim) d).value();
                        }
                      }

                      if (partialSize > 0 && totalSize % partialSize == 0) {
                        int missingDim = totalSize / partialSize;
                        List<Dimension<?>> newDims = new ArrayList<>();
                        for (Dimension<?> d : reshapeTo.getDims()) {
                          if (d instanceof SymbolicDim) {
                            newDims.add(new NumericDim(missingDim));
                          } else {
                            newDims.add(d);
                          }
                        }
                        // Use the source tensor's cell type to ensure precision in the reshaped
                        // type.
                        newType = new TensorType(t.getCellType(), newDims);
                      } else {
                        newType = new TensorType(t.getCellType(), reshapeTo.getDims());
                      }
                    } else {
                      newType = new TensorType(t.getCellType(), reshapeTo.getDims());
                    }

                    // Process the reshape normally regardless of whether there is a shape mismatch
                    // so that tensor type propagation continues. The shape may be inaccurate, but
                    // users can inspect the error messages to find out about it. See
                    // https://github.com/wala/ML/issues/195.
                    if (lhs.state == null) {
                      lhs.state = HashSetFactory.make();
                    }
                    changed |= lhs.state.add(newType);

                    if (t.symbolicDims() == ssz && t.concreteSize() == csz) anyTargetAgrees = true;
                  }

                  if (!anyTargetAgrees && !reshapeTos.isEmpty()) {
                    Position pos = getTargetPos(v.getPointerKey());
                    assert pos != null;
                    errorLog.put(
                        v.getPointerKey(),
                        new ReshapeError(
                            t, reshapeTos.iterator().next(), pos, getTargetDef(v.getPointerKey())));
                  }
                }
                // `tf.reshape` is a TensorFlow operation; its result is TensorFlow-origin
                // whatever produced the input (wala/ML#724), plus the input's provenance markers:
                // the operation applied to a Keras symbolic tensor yields one (wala/ML#1101).
                changed |= lhs.origins.add(TensorOrigin.TENSORFLOW);
                changed |= crossMarkers(lhs, rhs);
              }
              // Never FIXED: the composition consumes the predecessor's members, so an edge fixed
              // on an early evaluation (e.g. against a suppressed seed whose feed delivers later,
              // wala/ML#758) would hold the pin's output stale at whatever the predecessor carried
              // first. The transfer only adds members, so re-evaluation is monotone.
              return changed ? CHANGED : NOT_CHANGED;
            }

            @Override
            public int hashCode() {
              return reshapeTos.hashCode();
            }

            @Override
            public boolean equals(Object o) {
              return this == o
                  || ((o instanceof ReshapeOp) && reshapeTos.equals(((ReshapeOp) o).reshapeTos));
            }

            @Override
            public String toString() {
              return "reshape to " + reshapeTos;
            }
          }

          private final UnaryOperator<TensorVariable> nodeOp =
              new UnaryOperator<TensorVariable>() {
                @Override
                public byte evaluate(TensorVariable lhs, TensorVariable rhs) {
                  // The solver constructs every node variable, so a null endpoint has nothing to
                  // update; the guard also keeps the null tests below honest (the previous
                  // `lhs == null || lhs.state == null` guard dereferenced `lhs` in its own arm).
                  if (lhs == null || rhs == null) return NOT_CHANGED;

                  if (rhs.state != null) {
                    if (lhs.state == null) {
                      lhs.copyState(rhs);
                      return CHANGED;
                    }
                    boolean changed = lhs.state.addAll(rhs.state);
                    changed |= lhs.origins.addAll(rhs.origins);
                    return changed ? CHANGED : NOT_CHANGED;
                  }

                  // A null-state (unknown tensor, ⊤) predecessor contributes no types, but its
                  // producing library is still evidence and must flow: provenance matters most
                  // exactly when the shape is unknown (wala/ML#724).
                  return lhs.origins.addAll(rhs.origins) ? CHANGED : NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return 817504253;
                }

                @Override
                public boolean equals(Object o) {
                  return o == this;
                }

                @Override
                public String toString() {
                  return "propagate node tensor types";
                }
              };

          @Override
          public UnaryOperator<TensorVariable> getNodeTransferFunction(PointsToSetVariable node) {
            if (drops.contains(node)) {
              return DropOp.INSTANCE;
            } else if (reshapeNodes.containsKey(node)) {
              return new ReshapeOp(reshapeNodes.get(node), node);
            } else if (conv2ds.contains(node)) {
              return new ConvOp(2, node);
            } else if (conv3ds.contains(node)) {
              return new ConvOp(3, node);
            } else if (dtypeCoercions.containsKey(node)) {
              return new CoerceDTypeOp(dtypeCoercions.get(node), false);
            } else if (computeDTypeCasts.contains(node)) {
              return ComputeDTypeCastOp.INSTANCE;
            } else if (parameters.contains(node)) {
              return ParameterBarrierOp.INSTANCE;
            } else if (iterationProducts.contains(node)) {
              return ParameterOriginFilterOp.INSTANCE;
            } else {
              return nodeOp;
            }
          }

          @Override
          public boolean hasNodeTransferFunctions() {
            return true;
          }

          @Override
          public UnaryOperator<TensorVariable> getEdgeTransferFunction(
              PointsToSetVariable src, PointsToSetVariable dst) {
            UnaryOperator<TensorVariable> op = destinationEdgeTransferFunction(src, dst);
            // An edge rather than a node transfer, since a node's own seed is not an inflow
            // (wala/ML#1134). The wrapper changes no state, so stateBlockedDestinations is
            // unaffected.
            if (kerasCallInputs.contains(dst)) op = new KerasCallInputOp(op);
            // An arm a dtype test rules a dtype out of brings no member of it (wala/ML#1443).
            Set<DType> excluded =
                dtypeExclusions.getOrDefault(dst, Collections.emptyMap()).get(src);
            return excluded == null ? op : new DTypeExclusionOp(op, excluded);
          }

          /**
           * The transfer for an edge by its destination's role, before a Keras {@code call} input
           * withholds the Keras symbolic origin (wala/ML#1134).
           *
           * @param src The edge's source.
           * @param dst The edge's destination.
           * @return The transfer.
           */
          private UnaryOperator<TensorVariable> destinationEdgeTransferFunction(
              PointsToSetVariable src, PointsToSetVariable dst) {
            // KEEP IN TANDEM with stateBlockedDestinations (wala/ML#838): the contamination
            // reach's stop set re-encodes which arms of this chain discard incoming state, so a
            // new state-rewriting arm here must be registered there (as a reach source if it
            // diverges from the runtime value, as a blocker if it discards inflow).
            if (drops.contains(dst)) {
              return DropOp.INSTANCE;
            } else if (armSuppressions.containsKey(dst) && armSuppressions.get(dst).contains(src)) {
              return ArmSuppressOp.INSTANCE;
            } else if (markerEdges.getOrDefault(dst, Collections.emptySet()).contains(src)) {
              return MarkerOp.INSTANCE;
            } else if (typeFeeds.containsKey(dst) && typeFeeds.get(dst).operands().contains(src)) {
              return new TypeFeedOp(typeFeeds.get(dst), src);
            } else if (set_shapes.containsKey(dst)) {
              return new SetShapeOp(set_shapes.get(dst));
            } else if (refinements.containsKey(dst)) {
              return new RefineShapeOp(refinements.get(dst), dst);
            } else if (loopVariables.containsKey(dst)) {
              LoopVariable variable = loopVariables.get(dst);
              return new LoopVariableOp(variable, dst, variable.bodyReturns().contains(src));
            } else if (dtypeCoercions.containsKey(dst)) {
              return new CoerceDTypeOp(dtypeCoercions.get(dst), true);
            } else if (computeDTypeCasts.contains(dst)) {
              return ComputeDTypeCastOp.INSTANCE;
            } else if (parameters.contains(dst)) {
              return ParameterBarrierOp.INSTANCE;
            } else if (iterationProducts.contains(dst)) {
              return ParameterOriginFilterOp.INSTANCE;
            } else {
              return nodeOp;
            }
          }

          @Override
          public boolean hasEdgeTransferFunctions() {
            return true;
          }

          @Override
          public AbstractMeetOperator<TensorVariable> getMeetOperator() {
            return new AbstractMeetOperator<TensorVariable>() {

              @Override
              public byte evaluate(TensorVariable lhs, TensorVariable[] rhs) {
                boolean changed = false;
                for (TensorVariable r : rhs) {
                  changed |= lhs.state.addAll(r.state);
                  changed |= lhs.origins.addAll(r.origins);
                }
                return changed ? CHANGED : NOT_CHANGED;
              }

              @Override
              public int hashCode() {
                return 413158523;
              }

              @Override
              public boolean equals(Object o) {
                return this == o;
              }

              @Override
              public String toString() {
                return "Tensor types set union";
              }
            };
          }
        };
      }
    };
  }

  private final Map<PointsToSetVariable, Set<TensorType>> init;

  private final Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins;

  /**
   * The coerced parameter destinations and their imposed dtypes (wala/ML#828), retained past
   * construction so {@link #getAppliedDTypeCoercions()} can pair them with the fed side after the
   * fixpoint (wala/ML#838).
   */
  private final Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions;

  /**
   * Destinations whose edge transfers discard incoming state ({@code drops} and {@code set_shapes}
   * pins): a coercion destination BEHIND one of these cannot contaminate a fed side downstream, so
   * the contamination reach stops at them (wala/ML#838).
   */
  private final Set<PointsToSetVariable> stateBlockedDestinations;

  /**
   * The flow-graph edges that carry only the provenance markers (wala/ML#1101), by destination; see
   * {@link MarkerOp}. They carry no tensor state, so the coercion reach does not walk them.
   */
  private final Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges;

  /** Whether {@link #solve} has completed at least once; gates the post-solve accessors. */
  private boolean solved;

  /**
   * The memoized post-solve coercion report; inputs are frozen once {@link #solved} is set.
   * Volatile, since a client may read the report from several threads at once: each computes the
   * same report from the frozen inputs, and none sees another's before it is complete.
   */
  private volatile Map<PointerKey, AppliedDTypeCoercion> appliedDTypeCoercions;

  /**
   * Constructs the tensor type dataflow analysis over the PA assignment graph.
   *
   * @param G The dataflow graph (the PA assignment graph including implicit constraints).
   * @param init The per-source seeded tensor types; a {@code null} value seeds an unknown tensor.
   * @param initOrigins The per-source seeded producing libraries (wala/ML#724), unioned along the
   *     same edges as the types.
   * @param reshapeTypes Destinations pinned by an explicit reshape target shape.
   * @param set_shapes Destinations pinned by an {@code x.set_shape(s)} assertion (wala/ML#509).
   * @param refinements Einsum-operand destinations refined against the shape the einsum equation
   *     proves for them (wala/ML#704); incoming members are refined, never discarded.
   * @param typeFeeds Destinations fed from their operands' dataflow state over synthetic edges
   *     (wala/ML#736, wala/ML#682), keyed to the composition plan; each replaces a suppressed
   *     unresolved-shape generator seed.
   * @param conv2ds Destinations of 2D convolutions, rank-checked by {@code ConvOp}.
   * @param conv3ds Destinations of 3D convolutions, rank-checked by {@code ConvOp}.
   * @param drops Destinations pinned to empty-and-fixed (wala/ML#409).
   * @param parameters Parameter destinations, whose types flow normally but whose origins are
   *     pinned to their {@link TensorOrigin#PARAMETER} seed by blocking caller-side origin inflow
   *     (wala/ML#726).
   * @param computeDTypeCasts Keras {@code call} first-argument destinations, whose incoming
   *     floating-point types are rewritten to the layer's compute dtype (wala/ML#821).
   * @param dtypeCoercions Parameter destinations whose consumers coerce them, keyed to the dtypes
   *     eager execution imposes there (wala/ML#828): a singleton where the consumers agree, the
   *     union over the imposed dtypes where they disagree (wala/ML#829).
   * @param iterationProducts Iteration-product destinations, whose types flow normally but whose
   *     origin inflow drops {@link TensorOrigin#PARAMETER} (wala/ML#729).
   * @param errorLog The sink for shape-mismatch diagnostics.
   */
  public TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointerKey, AnalysisError> errorLog) {
    this(
        G,
        init,
        initOrigins,
        reshapeTypes,
        set_shapes,
        refinements,
        typeFeeds,
        armSuppressions,
        conv2ds,
        conv3ds,
        drops,
        parameters,
        computeDTypeCasts,
        dtypeCoercions,
        iterationProducts,
        Collections.emptyMap(),
        errorLog);
  }

  /**
   * As the constructor without marker edges, with the flow-graph edges that carry only the
   * provenance markers (wala/ML#1101): from an argument of a TensorFlow call to the call's result,
   * where no other edge joins them, so an operation or layer applied to a Keras symbolic tensor
   * yields one. Such an edge carries no tensor state.
   *
   * @param markerEdges Each destination mapped to the sources whose edges into it carry only the
   *     markers; every pair is an edge of {@code G}.
   */
  public TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Map<PointerKey, AnalysisError> errorLog) {
    this(
        G,
        init,
        initOrigins,
        reshapeTypes,
        set_shapes,
        refinements,
        typeFeeds,
        armSuppressions,
        conv2ds,
        conv3ds,
        drops,
        parameters,
        computeDTypeCasts,
        dtypeCoercions,
        iterationProducts,
        markerEdges,
        Collections.emptySet(),
        errorLog);
  }

  /**
   * As the constructor without Keras {@code call} inputs, with the values a Keras {@code call} body
   * receives through {@code Layer.__call__}, whose inflow withholds {@link
   * TensorOrigin#KERAS_SYMBOLIC} (wala/ML#1134).
   *
   * @param kerasCallInputs The argument parameters of the Keras {@code call} bodies that {@code
   *     Layer.__call__} runs, and the elements the bodies read out of them.
   */
  public TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Set<PointsToSetVariable> kerasCallInputs,
      Map<PointerKey, AnalysisError> errorLog) {
    this(
        G,
        init,
        initOrigins,
        reshapeTypes,
        set_shapes,
        refinements,
        typeFeeds,
        armSuppressions,
        conv2ds,
        conv3ds,
        drops,
        parameters,
        computeDTypeCasts,
        dtypeCoercions,
        iterationProducts,
        markerEdges,
        kerasCallInputs,
        Collections.emptyMap(),
        errorLog);
  }

  /**
   * As the constructor without loop variables, with a {@code tf.while_loop}'s reads of its loop
   * variables (wala/ML#1379).
   *
   * @param loopVariables The summary's reads of the loop variables, each mapped to how it is read:
   *     joined with what the body returns, and relaxed to its invariant where the loop may run
   *     traced; incoming members are added, never discarded.
   */
  public TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Set<PointsToSetVariable> kerasCallInputs,
      Map<PointsToSetVariable, LoopVariable> loopVariables,
      Map<PointerKey, AnalysisError> errorLog) {
    this(
        G,
        init,
        initOrigins,
        reshapeTypes,
        set_shapes,
        refinements,
        typeFeeds,
        armSuppressions,
        conv2ds,
        conv3ds,
        drops,
        parameters,
        computeDTypeCasts,
        dtypeCoercions,
        iterationProducts,
        markerEdges,
        kerasCallInputs,
        loopVariables,
        Collections.emptyMap(),
        errorLog);
  }

  /**
   * As the constructor without dtype exclusions, with the dtypes a dtype test rules out of a φ's
   * arms (<a href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>).
   *
   * @param dtypeExclusions Each φ-defined destination mapped from the arm's variable to the dtypes
   *     the arm cannot bring; the edge transfers the destination's own transfer of the inflow
   *     without members of those dtypes.
   */
  public TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Set<PointsToSetVariable> kerasCallInputs,
      Map<PointsToSetVariable, LoopVariable> loopVariables,
      Map<PointsToSetVariable, Map<PointsToSetVariable, Set<DType>>> dtypeExclusions,
      Map<PointerKey, AnalysisError> errorLog) {
    this(
        G,
        init,
        initOrigins,
        reshapeTypes,
        set_shapes,
        refinements,
        typeFeeds,
        armSuppressions,
        conv2ds,
        conv3ds,
        drops,
        parameters,
        computeDTypeCasts,
        dtypeCoercions,
        iterationProducts,
        markerEdges,
        kerasCallInputs,
        loopVariables,
        dtypeExclusions,
        errorLog,
        new AtomicReference<>());
  }

  /**
   * Chained core constructor: the accessor holder must exist before the (static) problem is
   * created, since the broadcast feed's transfer reads the other operand's solver state through it,
   * and can only be bound to {@link #getOut} once construction completes.
   *
   * @param outAccessor The pre-created holder the transfer functions capture.
   */
  // The method reference escapes `this` by design: the holder is only dereferenced when the
  // solver evaluates a broadcast feed inside solve(), long after construction completes.
  @SuppressWarnings("this-escape")
  private TensorTypeAnalysis(
      Graph<PointsToSetVariable> G,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      Map<PointsToSetVariable, Set<TensorType>> reshapeTypes,
      Map<PointsToSetVariable, Set<TensorType>> set_shapes,
      Map<PointsToSetVariable, List<Dimension<?>>> refinements,
      Map<PointsToSetVariable, FeedPlan> typeFeeds,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions,
      Set<PointsToSetVariable> conv2ds,
      Set<PointsToSetVariable> conv3ds,
      Set<PointsToSetVariable> drops,
      Set<PointsToSetVariable> parameters,
      Set<PointsToSetVariable> computeDTypeCasts,
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions,
      Set<PointsToSetVariable> iterationProducts,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges,
      Set<PointsToSetVariable> kerasCallInputs,
      Map<PointsToSetVariable, LoopVariable> loopVariables,
      Map<PointsToSetVariable, Map<PointsToSetVariable, Set<DType>>> dtypeExclusions,
      Map<PointerKey, AnalysisError> errorLog,
      AtomicReference<Function<PointsToSetVariable, TensorVariable>> outAccessor) {
    super(
        createProblem(
            G,
            reshapeTypes,
            set_shapes,
            refinements,
            typeFeeds,
            armSuppressions,
            conv2ds,
            conv3ds,
            drops,
            parameters,
            computeDTypeCasts,
            dtypeCoercions,
            iterationProducts,
            markerEdges,
            kerasCallInputs,
            loopVariables,
            dtypeExclusions,
            outAccessor,
            errorLog));
    outAccessor.set(this::getOut);
    this.markerEdges = markerEdges;
    this.init = init;
    this.initOrigins = initOrigins;
    // A defensive deep copy (the wala/ML#753 aliasing class). CAVEAT, deliberate and documented:
    // the transfer-function closures capture the CALLER'S map (WALA builds equations lazily at
    // the first solve), so a caller mutating it between construction and solve() desynchronizes
    // the fixpoint from this report; the engine freezes the map before construction, and any
    // other caller must do the same.
    Map<PointsToSetVariable, EnumSet<DType>> retained = HashMapFactory.make();
    for (Map.Entry<PointsToSetVariable, EnumSet<DType>> e : dtypeCoercions.entrySet())
      retained.put(e.getKey(), EnumSet.copyOf(e.getValue()));
    this.dtypeCoercions = retained;
    // The stop set mirrors the EDGE DISPATCH ORDER below: drops always win their edges; a
    // set_shapes pin blocks state only where no type feed outranks it (typeFeeds is checked
    // first in getEdgeTransferFunction, and a TypeFeedOp edge passes operand state through).
    // KEEP IN TANDEM with getEdgeTransferFunction's chain, or the contamination reach declares
    // decontamination on a node that leaks.
    this.stateBlockedDestinations = HashSetFactory.make(drops);
    this.stateBlockedDestinations.addAll(set_shapes.keySet());
    this.stateBlockedDestinations.removeAll(typeFeeds.keySet());
  }

  @Override
  public boolean solve(com.ibm.wala.util.MonitorUtil.IProgressMonitor monitor)
      throws com.ibm.wala.util.CancelException {
    // A re-solve (the engine's own restore-seeds sequence re-solves) moves predecessor states,
    // so the memoized report is invalidated with it.
    this.appliedDTypeCoercions = null;
    boolean result = super.solve(monitor);
    this.solved = true;
    return result;
  }

  /**
   * The applied parameter dtype coercions, exposed for clients that need the FED side back
   * (wala/ML#838): the {@link CoerceDTypeOp} rewrite reports only the imposed dtypes, which is
   * correct for declaration writing but removes the value a bare-conversion safety check compares
   * against, since tracing materializes an argument at its fed dtype. The fed side is read off the
   * destination's flow-graph PREDECESSORS after the fixpoint: an edge statement reads a
   * predecessor's OUT, which the rewrite never touches, so predecessor states are the callers'
   * runtime feed — except where another coerced parameter sits upstream, whose analysis-side state
   * forwards its IMPOSED dtype where the runtime forwards the original value; the contamination
   * reach ({@link #coercionForwardReach}) degrades those records. A null or empty predecessor and a
   * dtype-⊤ member degrade completeness likewise, so ignorance never launders into safety.
   *
   * @return One record per coerced parameter destination, keyed by the destination's {@link
   *     PointerKey}.
   * @throws IllegalStateException if called before {@link #solve} has completed.
   */
  public Map<PointerKey, AppliedDTypeCoercion> getAppliedDTypeCoercions() {
    if (!this.solved)
      throw new IllegalStateException(
          "The applied coercions are a post-solve view; call solve() first (wala/ML#838).");
    if (this.appliedDTypeCoercions != null) return this.appliedDTypeCoercions;

    Graph<PointsToSetVariable> flowGraph = getProblem().getFlowGraph();
    Set<PointsToSetVariable> contaminated = this.coercionForwardReach(flowGraph);

    Map<PointerKey, AppliedDTypeCoercion> ret = HashMapFactory.make();
    for (Map.Entry<PointsToSetVariable, EnumSet<DType>> coercion : this.dtypeCoercions.entrySet()) {
      PointsToSetVariable destination = coercion.getKey();
      EnumSet<DType> fed = EnumSet.noneOf(DType.class);
      boolean incomplete = !flowGraph.containsNode(destination);

      if (!incomplete)
        for (Iterator<PointsToSetVariable> predecessors = flowGraph.getPredNodes(destination);
            predecessors.hasNext(); ) {
          Set<TensorType> state = this.getOutState(predecessors.next());
          // A null (⊤) or empty predecessor is an unaccounted caller: it must DEGRADE the record
          // rather than vanish, or an unknown feed reads as safety — an absence taken for
          // evidence of absence.
          if (state == null || state.isEmpty()) {
            incomplete = true;
            continue;
          }
          for (TensorType type : state) {
            if (type.getDType() == DType.UNKNOWN) incomplete = true;
            else fed.add(type.getDType());
          }
        }

      // A coercion destination strictly upstream contaminates the fed side: the runtime forwards
      // the caller's ORIGINAL value where the analysis forwards the rewritten state, so what the
      // predecessors carry may be an imposed dtype wearing a fed disguise (wala/ML#838). The
      // reach respects state-blocking edges, so a pin or drop between the two decontaminates.
      if (contaminated.contains(destination)) incomplete = true;

      ret.put(
          destination.getPointerKey(),
          new AppliedDTypeCoercion(fed, coercion.getValue(), !incomplete));
    }
    return this.appliedDTypeCoercions = Collections.unmodifiableMap(ret);
  }

  /**
   * One forward pass from every coercion destination over the flow graph: the nodes a rewritten
   * parameter state can reach through at least one edge. Propagation stops at state-blocking
   * destinations ({@code drops} and {@code set_shapes} pins), whose transfers discard incoming
   * state, so a coercion behind a pin does not contaminate what lies beyond it. A destination
   * reached by ITSELF through a cycle counts as contaminated, deliberately: its own rewritten state
   * re-feeding it is the same disguise.
   *
   * @param flowGraph The solved flow graph.
   * @return The forward-reachable set, excluding zero-length paths.
   */
  private Set<PointsToSetVariable> coercionForwardReach(Graph<PointsToSetVariable> flowGraph) {
    Set<PointsToSetVariable> reached = HashSetFactory.make();
    List<PointsToSetVariable> worklist = new ArrayList<>();
    for (PointsToSetVariable source : this.dtypeCoercions.keySet())
      if (flowGraph.containsNode(source)) worklist.add(source);

    while (!worklist.isEmpty()) {
      PointsToSetVariable node = worklist.remove(worklist.size() - 1);
      for (Iterator<PointsToSetVariable> successors = flowGraph.getSuccNodes(node);
          successors.hasNext(); ) {
        PointsToSetVariable successor = successors.next();
        // A marker edge carries no state (wala/ML#1101).
        if (this.markerEdges.getOrDefault(successor, Collections.emptySet()).contains(node))
          continue;
        if (!reached.add(successor)) continue;
        // A state-blocking destination absorbs the flow: it is marked reached (its own record, if
        // coerced, degrades) but nothing propagates past it.
        if (this.stateBlockedDestinations.contains(successor)) continue;
        worklist.add(successor);
      }
    }
    return reached;
  }

  /**
   * Read-only view of a variable's solved state, for post-solve diagnostics.
   *
   * @param variable The flow-graph variable.
   * @return The solved state, or {@code null} when the variable is unknown to the solver.
   */
  public Set<TensorType> getOutState(PointsToSetVariable variable) {
    TensorVariable out = getOut(variable);
    return out == null ? null : out.state;
  }

  /**
   * Adds a member to variables' states after a solve without propagating it (<a
   * href="https://github.com/wala/ML/issues/1040">wala/ML#1040</a>). A variable the solver does not
   * hold, or whose state is an unknown tensor (⊤), is left as it is.
   *
   * @param variables The variables.
   * @param member The member to add.
   * @return The number of variables whose state changed.
   */
  public int addMember(Set<PointsToSetVariable> variables, TensorType member) {
    int changed = 0;
    for (PointsToSetVariable variable : variables) {
      TensorVariable out = getOut(variable);
      if (out != null && out.state != null && out.state.add(member)) changed++;
    }
    return changed;
  }

  /**
   * Restores suppressed seeds on fed destinations whose dtype feed delivered no state
   * (wala/ML#736). A dtype feed replaces a pure-⊤ seed profitably only when some operand state
   * arrives; when none ever does, the destination would otherwise lose its tensor identity entirely
   * (the seed at least asserted an unknown tensor). Destinations whose feed delivered members are
   * left alone. Callers re-run {@link #solve} afterward so the restored members propagate.
   *
   * @param seeds The suppressed seeds, keyed by their fed destination.
   * @param origins The suppressed origin seeds, keyed the same way.
   * @return Whether any destination was restored.
   */
  public boolean restoreUnfedSeeds(
      Map<PointsToSetVariable, Set<TensorType>> seeds,
      Map<PointsToSetVariable, Set<TensorOrigin>> origins) {
    boolean changed = false;
    for (Map.Entry<PointsToSetVariable, Set<TensorType>> entry : seeds.entrySet()) {
      TensorVariable out = getOut(entry.getKey());
      if (out == null || (out.state != null && !out.state.isEmpty())) continue;
      if (out.state == null) out.state = HashSetFactory.make();
      boolean restored = out.state.addAll(entry.getValue());
      Set<TensorOrigin> seedOrigins = origins.get(entry.getKey());
      if (seedOrigins != null) restored |= out.origins.addAll(seedOrigins);
      if (restored) {
        changedVariable(out);
        changed = true;
      }
    }
    return changed;
  }

  /**
   * Restores, on each loop variable's read, each member the body returns that no initial member of
   * its rank, dtype and layout reached by the end of the solve (wala/ML#1379): {@code
   * LoopVariableOp} holds such a member back so that it is not added before the initial value it
   * joins with, and one that never pairs is what the loop passes on. A restored member reaches the
   * body, whose return may differ from it, so each such member is first joined with every member of
   * the read it shares a rank, dtype and layout with, restored ones included, as {@code
   * LoopVariableOp} joins one with the initial members. Only a member that joins with nothing is
   * restored as it is. Where the body's return may differ between iterations, such a member is a
   * rank the body changed the variable to, and the body's generators read only the initial value,
   * never that member, so they do not show what the next iteration gives (wala/ML#1385): the read
   * then also takes the dtype's unknown rank. A return built only from constants is the same on
   * every iteration, so its member stays exact. Each member is relaxed to the variable's invariant
   * where it has one. Callers re-run {@link #solve} afterward so the restored members propagate,
   * and call this again until it restores nothing. That ends: a join keeps each axis or reads it
   * {@code Unresolved} or {@code Dynamic}, so there are finitely many per member restored as it is;
   * a return that is the same on every iteration restores the same members each time; and the
   * unknown rank of a return that may differ covers every later member of its dtype and layout.
   *
   * @param loopVariables The loop variables' reads, each mapped to how it is read.
   * @return Whether any member was restored.
   */
  public boolean restoreUnpairedLoopReturns(Map<PointsToSetVariable, LoopVariable> loopVariables) {
    boolean changed = false;
    Graph<PointsToSetVariable> graph = getProblem().getFlowGraph();
    for (Map.Entry<PointsToSetVariable, LoopVariable> entry : loopVariables.entrySet()) {
      PointsToSetVariable read = entry.getKey();
      LoopVariable variable = entry.getValue();
      TensorVariable out = getOut(read);
      if (out == null || !graph.containsNode(read)) continue;
      Set<TensorType> initial = HashSetFactory.make();
      for (Iterator<PointsToSetVariable> it = graph.getPredNodes(read); it.hasNext(); ) {
        PointsToSetVariable predecessor = it.next();
        if (variable.bodyReturns().contains(predecessor)) continue;
        TensorVariable state = getOut(predecessor);
        if (state != null && state.state != null) initial.addAll(state.state);
      }
      if (out.state == null) out.state = HashSetFactory.make();
      Set<TensorType> restored = HashSetFactory.make();
      for (PointsToSetVariable returned : variable.bodyReturns()) {
        boolean fixed = variable.fixedReturns().contains(returned);
        TensorVariable state = getOut(returned);
        if (state == null || state.state == null) continue;
        for (TensorType b : state.state) {
          // The solve joined it with the initial members.
          if (initial.contains(b)) continue;
          if (initial.stream().anyMatch(m -> LoopVariable.widen(m, b) != null)) continue;
          if (out.state.contains(b)) continue;
          // An unknown rank of its dtype and layout already covers it.
          if (out.state.stream()
              .anyMatch(
                  m ->
                      m.getDims() == null
                          && m.getDType().equals(b.getDType())
                          && m.layout() == b.layout())) continue;
          boolean joined = false;
          for (TensorType m : out.state) {
            TensorType w = LoopVariable.widen(m, b);
            if (w != null) {
              restored.add(w);
              joined = true;
            }
          }
          if (joined) continue;
          restored.add(b);
          if (!fixed) {
            LOGGER.fine(
                () ->
                    "wala/ML#1385 the body's return "
                        + returned
                        + " gives the loop variable read "
                        + read
                        + " "
                        + b
                        + ", a rank no initial value has, and may differ between iterations, so"
                        + " the read also takes its dtype's unknown rank.");
            restored.add(TensorType.of(b.getDType(), null, b.layout()));
          }
        }
      }
      if (variable.invariant() != null)
        for (TensorType t : List.copyOf(restored)) restored.add(variable.invariant().relax(t));
      if (out.state.addAll(restored)) {
        changedVariable(out);
        changed = true;
      }
    }
    return changed;
  }

  /**
   * Restores, on each destination an {@link FeedMode#AXIS_FILL} feed serves, each seed member it
   * fills that the agreeing operands' final states refine into nothing (wala/ML#1382). Where the
   * reason is an operand that never received a member, the solve is over, so that operand
   * constrains nothing, and the member takes what the others allow. Otherwise, for extents no
   * execution has or more refinements than are kept, the member is what the generator read, so it
   * stands where the feed offers nothing in its place. Callers re-run {@link #solve} afterward so
   * the restored members propagate.
   *
   * @param typeFeeds The installed feeds, keyed by their destination.
   * @return Whether any member was restored.
   */
  public boolean restoreUnfilledAxisSeeds(Map<PointsToSetVariable, FeedPlan> typeFeeds) {
    boolean changed = false;
    for (Map.Entry<PointsToSetVariable, FeedPlan> entry : typeFeeds.entrySet()) {
      FeedPlan plan = entry.getValue();
      if (plan.mode() != FeedMode.AXIS_FILL) continue;
      TensorVariable out = getOut(entry.getKey());
      if (out == null || out.state == null) continue;
      boolean restored = false;
      for (TensorType s : plan.seedMembers())
        if (plan.axisFills(s) && plan.axisRefinements(s, this::getOut, false).isEmpty()) {
          // The solve is over, so an operand that never received a member constrains nothing.
          Set<TensorType> refined = plan.axisRefinements(s, this::getOut, true);
          restored |= refined.isEmpty() ? out.state.add(s) : out.state.addAll(refined);
        }
      if (restored) {
        out.origins.addAll(plan.seedOrigins());
        changedVariable(out);
        changed = true;
      }
    }
    return changed;
  }

  @Override
  protected TensorVariable makeNodeVariable(PointsToSetVariable n, boolean IN) {
    return new TensorVariable();
  }

  @Override
  protected TensorVariable makeEdgeVariable(PointsToSetVariable src, PointsToSetVariable dst) {
    return new TensorVariable();
  }

  @Override
  protected TensorVariable[] makeStmtRHS(int size) {
    return new TensorVariable[size];
  }

  @Override
  protected void initializeVariables() {
    super.initializeVariables();
    for (PointsToSetVariable src : init.keySet()) {
      Set<TensorType> types = init.get(src);
      if (types != null) {
        getOut(src).state.addAll(types);
      } else {
        getOut(src).state = null; // unknown tensor — distinguishable from empty (not-a-tensor)
      }
    }
    for (PointsToSetVariable src : initOrigins.keySet())
      getOut(src).origins.addAll(initOrigins.get(src));
  }

  public String toString() {
    StringBuffer sb = new StringBuffer("answer:\n");
    for (PointsToSetVariable var : getProblem().getFlowGraph()) {
      if (getOut(var) != null && getOut(var).state != null && !getOut(var).state.isEmpty()) {
        sb.append(var.getPointerKey()).append(getOut(var)).append("\n");
      }
    }
    return sb.toString();
  }

  @Override
  public Iterator<Pair<PointerKey, TensorVariable>> iterator() {
    Set<Pair<PointerKey, TensorVariable>> x = HashSetFactory.make();
    for (PointsToSetVariable var : getProblem().getFlowGraph()) {
      if (getOut(var) != null && getOut(var).state != null && !getOut(var).state.isEmpty()) {
        x.add(Pair.make(var.getPointerKey(), getOut(var)));
      }
    }
    return x.iterator();
  }
}
