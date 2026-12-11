package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.BOOL;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.FLOAT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT32;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.INT64;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Map;
import java.util.Set;

/**
 * The dtype TensorFlow converts a Python scalar to, always as a rank-0 tensor, for a client that
 * offers a function a scalar input signature for a parameter receiving Python numbers or bools (<a
 * href="https://github.com/wala/ML/issues/1459">wala/ML#1459</a>). A Python {@code int} converts to
 * {@code int32} when its value fits and to {@code int64} otherwise, a {@code float} to {@code
 * float32}, and a {@code bool} to {@code bool}.
 *
 * <p>The answer is read per points-to member ({@link #of}), and joined over a value's points-to set
 * ({@link #ofValue}). The set includes the type-level keys of Python scalars whose values are
 * unknown (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>), which the analysis
 * keeps for clients.
 */
public final class PythonScalarDTypes {

  /** What a value, or one of its points-to members, is as a Python scalar. */
  public enum Kind {
    /** Python scalars that all convert to a rank-0 tensor of the one dtype given. */
    SCALAR,

    /** Python scalars that convert to more than one dtype, all given. */
    MIXED,

    /**
     * A Python {@code int} whose value is unknown: it converts to {@code int32} if the value fits,
     * and to {@code int64} otherwise.
     */
    INT_OF_UNKNOWN_VALUE,

    /**
     * Not a Python {@code int}, {@code float} or {@code bool}: a string, {@code None}, a container,
     * a tensor, a NumPy array or scalar, or another object.
     */
    NOT_SCALAR,

    /** Not known: an empty points-to set, or a member that is none of the above. */
    UNKNOWN
  }

  /**
   * What a value, or one of its points-to members, is as a Python scalar.
   *
   * @param kind The kind.
   * @param dtypes The dtypes: one for {@link Kind#SCALAR}, every member's for {@link Kind#MIXED},
   *     and none otherwise.
   */
  public record ScalarDType(Kind kind, Set<DType> dtypes) {

    /** Not a Python scalar. */
    public static final ScalarDType NOT_SCALAR = new ScalarDType(Kind.NOT_SCALAR, Set.of());

    /** Not known. */
    public static final ScalarDType UNKNOWN = new ScalarDType(Kind.UNKNOWN, Set.of());

    /** A Python {@code int} of unknown value. */
    public static final ScalarDType INT_OF_UNKNOWN_VALUE =
        new ScalarDType(Kind.INT_OF_UNKNOWN_VALUE, Set.of());

    /**
     * A Python scalar converting to the given dtype.
     *
     * @param dtype The dtype.
     * @return The scalar.
     */
    public static ScalarDType scalar(DType dtype) {
      return new ScalarDType(Kind.SCALAR, Set.of(dtype));
    }
  }

  /** The dtypes a Python scalar of unknown value converts to, by its type, but for {@code int}. */
  private static final Map<TypeReference, DType> UNKNOWN_VALUE_DTYPES =
      Map.of(PythonTypes.PYTHON_FLOAT, FLOAT32, PythonTypes.PYTHON_BOOL, BOOL);

  private PythonScalarDTypes() {}

  /**
   * The dtype TensorFlow converts a Python literal to: {@code int32} for an integer that fits,
   * {@code int64} for one that does not, {@code float32} for a float, and {@code bool} for a bool.
   *
   * @param value The literal's value.
   * @return The dtype, or {@code null} when the value is not an integer, a float or a bool.
   */
  public static DType literalDType(Object value) {
    if (value instanceof Boolean) return BOOL;
    if (value instanceof Integer) return INT32;
    if (value instanceof Long l)
      return l >= Integer.MIN_VALUE && l <= Integer.MAX_VALUE ? INT32 : INT64;
    if (value instanceof Float || value instanceof Double) return FLOAT32;
    return null;
  }

  /**
   * What one points-to member is as a Python scalar.
   *
   * @param key The member.
   * @return {@link Kind#SCALAR} with the dtype for a literal number or bool, or for a {@code float}
   *     or {@code bool} of unknown value; {@link Kind#INT_OF_UNKNOWN_VALUE} for an {@code int} of
   *     unknown value; {@link Kind#UNKNOWN} for a literal of another kind of value that is not a
   *     string or {@code None}, such as a complex number; and {@link Kind#NOT_SCALAR} otherwise.
   */
  public static ScalarDType of(InstanceKey key) {
    if (key instanceof ConstantKey<?> constant) {
      Object value = constant.getValue();
      if (value == null || value instanceof String) return ScalarDType.NOT_SCALAR;
      DType dtype = literalDType(value);
      return dtype == null ? ScalarDType.UNKNOWN : ScalarDType.scalar(dtype);
    }
    if (Util.isPythonScalarKey(key)) {
      TypeReference type = key.concreteType().getReference();
      if (type.equals(PythonTypes.PYTHON_INT)) return ScalarDType.INT_OF_UNKNOWN_VALUE;
      DType dtype = UNKNOWN_VALUE_DTYPES.get(type);
      // A string of unknown value.
      return dtype == null ? ScalarDType.NOT_SCALAR : ScalarDType.scalar(dtype);
    }
    return ScalarDType.NOT_SCALAR;
  }

  /**
   * What a value is as a Python scalar, joining {@link #of} over its points-to set: {@link
   * Kind#UNKNOWN} when some member is, or the set is empty; otherwise {@link Kind#NOT_SCALAR} when
   * some member is; otherwise {@link Kind#INT_OF_UNKNOWN_VALUE} when some member is and every other
   * converts to an integer dtype; otherwise {@link Kind#SCALAR} when every member converts to one
   * dtype, and {@link Kind#MIXED} with every member's dtype when they convert to more than one. An
   * {@code int} of unknown value beside a member of another dtype, such as a {@code float}, is
   * {@link Kind#MIXED} with both integer dtypes it may convert to, so no member's dtype is lost.
   *
   * @param builder The builder, whose pointer analysis is complete.
   * @param node The node the value is in, such as a function's node in one of its contexts.
   * @param valueNumber The value, such as a parameter's value number.
   * @return What the value is.
   */
  public static ScalarDType ofValue(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> pointsTo =
        pointerAnalysis.getPointsToSet(
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, valueNumber));
    if (pointsTo == null || pointsTo.isEmpty()) return ScalarDType.UNKNOWN;
    Set<Kind> kinds = EnumSet.noneOf(Kind.class);
    Set<DType> dtypes = EnumSet.noneOf(DType.class);
    for (InstanceKey key : pointsTo) {
      ScalarDType member = of(key);
      kinds.add(member.kind());
      dtypes.addAll(member.dtypes());
    }
    for (Kind kind : new Kind[] {Kind.UNKNOWN, Kind.NOT_SCALAR})
      if (kinds.contains(kind)) return new ScalarDType(kind, Set.of());
    if (kinds.contains(Kind.INT_OF_UNKNOWN_VALUE)) {
      if (EnumSet.of(INT32, INT64).containsAll(dtypes)) return ScalarDType.INT_OF_UNKNOWN_VALUE;
      dtypes.add(INT32);
      dtypes.add(INT64);
    }
    return new ScalarDType(
        dtypes.size() == 1 ? Kind.SCALAR : Kind.MIXED, Collections.unmodifiableSet(dtypes));
  }
}
