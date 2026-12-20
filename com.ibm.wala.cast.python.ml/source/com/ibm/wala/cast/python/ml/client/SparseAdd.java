package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_TENSOR_TYPE;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.Layout;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public class SparseAdd extends ElementWiseOperation {

  @Override
  protected Layout producedLayout() {
    return Layout.SPARSE;
  }

  protected enum Parameters {
    A,
    B,
    THRESHOLD,
    NAME;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      return ordinal();
    }
  }

  protected SparseAdd(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected SparseAdd(CGNode node) {
    super(node);
  }

  @Override
  protected int getXParameterPosition() {
    return Parameters.A.getIndex();
  }

  @Override
  protected String getXParameterName() {
    return Parameters.A.getName();
  }

  @Override
  protected int getYParameterPosition() {
    return Parameters.B.getIndex();
  }

  @Override
  protected String getYParameterName() {
    return Parameters.B.getName();
  }

  @Override
  protected Set<List<Dimension<?>>> getShapesOfValue(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> valuePointsToSet) {

    if (valuePointsToSet == null || valuePointsToSet.isEmpty()) {
      return super.getShapesOfValue(builder, valuePointsToSet);
    }

    boolean hasSparseTensor = false;
    for (InstanceKey ik : valuePointsToSet) {
      if (ik.concreteType().getReference().equals(SPARSE_TENSOR_TYPE)) {
        hasSparseTensor = true;
        break;
      }
    }

    if (!hasSparseTensor) {
      return super.getShapesOfValue(builder, valuePointsToSet);
    }

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey ik : valuePointsToSet) {
      if (ik.concreteType().getReference().equals(SPARSE_TENSOR_TYPE)) {
        FieldReference denseShapeFieldRef =
            FieldReference.findOrCreate(Root, findOrCreateAsciiAtom("dense_shape"), Root);

        IField field = builder.getClassHierarchy().resolveField(denseShapeFieldRef);
        if (field != null) {
          PointerKey pk = builder.getPointerKeyForInstanceField(ik, field);
          OrdinalSet<InstanceKey> fieldPointsTo =
              excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
          // Soundness: empty `dense_shape` PTS is "shape unknown" (the field exists but the
          // analysis couldn't recover any concrete shape values), not "skip this SparseTensor".
          // Skipping would conflate ⊤ with ⊥ and under-approximate the result for the whole
          // sparse-tensor value.
          if (fieldPointsTo == null || fieldPointsTo.isEmpty()) return null;
          Set<List<Dimension<?>>> sub = this.getShapesFromShapeArgument(builder, fieldPointsTo);
          // Same rationale: if any dense_shape is unparseable, the overall shape is ⊤. Returning
          // a partial set would under-approximate (the unparseable component represents a real
          // possibility we can't ignore).
          if (sub == null) return null;
          ret.addAll(sub);
        }
      }
    }
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pointsToSet =
        this.getArgumentPointsToSet(builder, this.getXParameterPosition(), getXParameterName());

    if (pointsToSet == null || pointsToSet.isEmpty()) {
      return super.getDefaultDTypes(builder);
    }

    boolean hasSparseTensor = false;
    for (InstanceKey ik : pointsToSet) {
      if (ik.concreteType().getReference().equals(SPARSE_TENSOR_TYPE)) {
        hasSparseTensor = true;
        break;
      }
    }

    if (!hasSparseTensor) {
      return super.getDefaultDTypes(builder);
    }

    Set<DType> ret = EnumSet.noneOf(DType.class);
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (InstanceKey ik : pointsToSet) {
      if (ik.concreteType().getReference().equals(SPARSE_TENSOR_TYPE)) {
        FieldReference valuesFieldRef =
            FieldReference.findOrCreate(Root, findOrCreateAsciiAtom("values"), Root);

        IField field = builder.getClassHierarchy().resolveField(valuesFieldRef);
        if (field != null) {
          PointerKey pk = builder.getPointerKeyForInstanceField(ik, field);
          OrdinalSet<InstanceKey> fieldPointsTo =
              excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
          Set<DType> sub = this.getDTypesOfValue(builder, fieldPointsTo);
          // An empty or unreadable `values` contributes an unknown dtype beside the members that
          // resolved, leaving a partial union rather than erasing them (wala/ML#862,
          // wala/ML#1343).
          if (sub == null) {
            ret.add(DType.UNKNOWN);
            continue;
          }
          ret.addAll(sub);
        }
      }
    }
    return ret;
  }
}
