package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.RaggedFromNestedValueRowIds.Parameters.FLAT_VALUES;
import static com.ibm.wala.cast.python.ml.client.RaggedFromNestedValueRowIds.Parameters.NESTED_NROWS;
import static com.ibm.wala.cast.python.ml.client.RaggedFromNestedValueRowIds.Parameters.NESTED_VALUE_ROWIDS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONSTANT;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONSTANT_VALUE;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;
import static java.util.Collections.emptyList;
import static java.util.Collections.emptySet;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.RaggedDim;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A representation of the `tf.RaggedTensor.from_nested_value_rowids` API in TensorFlow.
 *
 * @see <a
 *     href="https://www.tensorflow.org/api_docs/python/tf/RaggedTensor#from_nested_value_rowids">tf.RaggedTensor.from_nested_value_rowids</a>.
 */
public class RaggedFromNestedValueRowIds extends RaggedTensorFromValues {

  private static final Logger LOGGER =
      Logger.getLogger(RaggedFromNestedValueRowIds.class.getName());

  protected enum Parameters {
    FLAT_VALUES,
    NESTED_VALUE_ROWIDS,
    NESTED_NROWS,
    NAME,
    VALIDATE;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }
  }

  protected RaggedFromNestedValueRowIds(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs anchored to a manual node.
   *
   * @param node The {@link CGNode} for the synthetic {@code do()} method.
   */
  protected RaggedFromNestedValueRowIds(CGNode node) {
    super(node);
  }

  @Override
  protected int getValuesParameterPosition() {
    return FLAT_VALUES.ordinal();
  }

  @Override
  protected String getValuesParameterName() {
    return FLAT_VALUES.getName();
  }

  protected int getNestedValueRowIdsParameterPosition() {
    return NESTED_VALUE_ROWIDS.ordinal();
  }

  protected String getNestedValueRowidsParameterName() {
    return NESTED_VALUE_ROWIDS.getName();
  }

  protected int getNestedNrowsParameterPosition() {
    return NESTED_NROWS.ordinal();
  }

  protected String getNestedNrowsParameterName() {
    return NESTED_NROWS.getName();
  }

  @Override
  protected Set<List<Dimension<?>>> getShapes(PropagationCallGraphBuilder builder) {
    LOGGER.fine("Calculating shapes for RaggedFromNestedValueRowIds.");
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    // 1. Determine `nrows`.
    Set<Long> nrowsArgs = HashSetFactory.make();

    // Check `nested_nrows` first.
    OrdinalSet<InstanceKey> nestedNrowsPts =
        this.getArgumentPointsToSet(
            builder, this.getNestedNrowsParameterPosition(), getNestedNrowsParameterName());

    if (nestedNrowsPts != null && !nestedNrowsPts.isEmpty()) {
      for (InstanceKey ik : getEffectiveInstances(builder, nestedNrowsPts)) {
        if (ik instanceof AllocationSiteInNode) {
          AllocationSiteInNode asin = getAllocationSiteInNode(ik);
          TypeReference reference = asin.concreteType().getReference();
          if (reference.equals(list) || reference.equals(tuple)) {
            // Get index 0
            FieldReference subscript =
                FieldReference.findOrCreate(Root, Atom.findOrCreateAsciiAtom("0"), Root);
            IField f = builder.getClassHierarchy().resolveField(subscript);
            if (f != null) {
              PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
              OrdinalSet<InstanceKey> firstElemPts =
                  excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));
              for (InstanceKey valKey : getEffectiveInstances(builder, firstElemPts)) {
                if (valKey instanceof ConstantKey) {
                  Object val = ((ConstantKey<?>) valKey).getValue();
                  if (val instanceof Integer) nrowsArgs.add(((Integer) val).longValue());
                  else if (val instanceof Long) nrowsArgs.add((Long) val);
                  else if (val instanceof String) {
                    try {
                      nrowsArgs.add(Long.parseLong((String) val));
                    } catch (NumberFormatException e) {
                      throw new IllegalStateException(
                          "nested_nrows element \"" + val + "\" is not a long.", e);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // 2. Determine K (ragged rank) and infer nrows if needed.
    OrdinalSet<InstanceKey> nestedValueRowIdsPts =
        this.getArgumentPointsToSet(
            builder,
            this.getNestedValueRowIdsParameterPosition(),
            getNestedValueRowidsParameterName());

    Set<Dimension<?>> possibleRowDims = HashSetFactory.make();
    Set<Integer> possibleK = HashSetFactory.make();

    if (nestedValueRowIdsPts != null && !nestedValueRowIdsPts.isEmpty()) {
      for (InstanceKey ik : getEffectiveInstances(builder, nestedValueRowIdsPts)) {
        if (ik instanceof AllocationSiteInNode) {
          AllocationSiteInNode asin = getAllocationSiteInNode(ik);
          TypeReference reference = asin.concreteType().getReference();

          if (reference.equals(list) || reference.equals(tuple)) {
            OrdinalSet<InstanceKey> objectCatalogPointsToSet =
                excludeClientOnlyCatalogKeys(
                    pointerAnalysis.getPointsToSet(
                        ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                            .getPointerKeyForObjectCatalog(asin)));
            int k = objectCatalogPointsToSet.size();
            possibleK.add(k);

            // Determine nrows if not explicit.
            if (nrowsArgs.isEmpty()) {
              if (k > 0) {
                // Get first element of nested_value_rowids
                FieldReference subscript =
                    FieldReference.findOrCreate(Root, Atom.findOrCreateAsciiAtom("0"), Root);
                IField f = builder.getClassHierarchy().resolveField(subscript);
                if (f != null) {
                  PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
                  OrdinalSet<InstanceKey> firstElemPts =
                      excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(pk));

                  Long max = null;
                  boolean foundAny = false;

                  for (InstanceKey innerIk : getEffectiveInstances(builder, firstElemPts)) {
                    if (innerIk instanceof AllocationSiteInNode) {
                      AllocationSiteInNode innerAsin = getAllocationSiteInNode(innerIk);
                      TypeReference innerRef = innerAsin.concreteType().getReference();
                      if (innerRef.equals(list) || innerRef.equals(tuple)) {
                        OrdinalSet<InstanceKey> innerObjectCatalog =
                            excludeClientOnlyCatalogKeys(
                                pointerAnalysis.getPointsToSet(
                                    ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                                        .getPointerKeyForObjectCatalog(innerAsin)));

                        for (InstanceKey catKey : innerObjectCatalog) {
                          ConstantKey<?> ck = (ConstantKey<?>) catKey;
                          Object idxObj = ck.getValue();
                          String idxStr = idxObj.toString();

                          FieldReference innerSub =
                              FieldReference.findOrCreate(
                                  Root, findOrCreateAsciiAtom(idxStr), Root);
                          IField innerF = builder.getClassHierarchy().resolveField(innerSub);
                          if (innerF != null) {
                            PointerKey valPk =
                                builder.getPointerKeyForInstanceField(innerAsin, innerF);
                            OrdinalSet<InstanceKey> valPts =
                                excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(valPk));
                            for (InstanceKey valKey : getEffectiveInstances(builder, valPts)) {
                              if (valKey instanceof ConstantKey) {
                                Object val = ((ConstantKey<?>) valKey).getValue();
                                long lVal = -1;
                                if (val instanceof Integer) lVal = ((Integer) val).longValue();
                                else if (val instanceof Long) lVal = (Long) val;
                                else if (val instanceof String) {
                                  try {
                                    lVal = Long.parseLong((String) val);
                                  } catch (NumberFormatException e) {
                                    throw new IllegalStateException(
                                        "nested_value_rowids inner element \""
                                            + val
                                            + "\" is not a long.",
                                        e);
                                  }
                                }

                                if (lVal >= 0) {
                                  if (max == null || lVal > max) max = lVal;
                                  foundAny = true;
                                }
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                  if (max != null) {
                    possibleRowDims.add(new NumericDim(max.intValue() + 1));
                  } else if (!foundAny) {
                    // Empty list of rowids?
                    possibleRowDims.add(new NumericDim(0));
                  } else {
                    possibleRowDims.add(DynamicDim.INSTANCE);
                  }
                } else {
                  possibleRowDims.add(DynamicDim.INSTANCE);
                }
              } else {
                possibleRowDims.add(DynamicDim.INSTANCE);
              }
            } else {
              for (Long n : nrowsArgs) {
                if (n != null) possibleRowDims.add(new NumericDim(n.intValue()));
                else possibleRowDims.add(DynamicDim.INSTANCE);
              }
            }
          }
        }
      }
    }

    if (possibleK.isEmpty()) possibleK.add(null);
    if (possibleRowDims.isEmpty()) possibleRowDims.add(DynamicDim.INSTANCE);

    // Values shape
    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, getValuesParameterPosition(), getValuesParameterName());
    Set<List<Dimension<?>>> valuesShapes = emptySet();
    if (valuesPts != null && !valuesPts.isEmpty()) {
      valuesShapes = this.getShapesOfValue(builder, valuesPts);
      // An unknown `values` shape (null, wala/ML#978) leaves the trailing dimensions unknown, so
      // the result is ⊤ rather than a dereference of null.
      if (valuesShapes == null) return null;
    } else {
      valuesShapes = new java.util.HashSet<>();
      valuesShapes.add(emptyList());
    }

    Set<List<Dimension<?>>> ret = HashSetFactory.make();

    for (Integer k : possibleK) {
      if (k == null) continue;

      for (Dimension<?> rowDim : possibleRowDims) {
        for (List<Dimension<?>> valShape : valuesShapes) {
          List<Dimension<?>> shape = new ArrayList<>();
          // First dimension
          shape.add(rowDim);

          // Then K ragged dimensions.
          for (int i = 0; i < k; i++) {
            shape.add(RaggedDim.INSTANCE);
          }

          // Then add values.shape[1:]
          if (valShape.size() > 1) {
            shape.addAll(valShape.subList(1, valShape.size()));
          }
          ret.add(shape);
        }
      }
    }

    // The shape rides on mandatory arguments (the nested value-row-ids and values); when they're
    // unresolvable the points-to sets are empty and no shape can be built. Floor to ⊤ (unknown
    // shape) rather than aborting the whole analysis. wala/ML#612.
    if (ret.isEmpty()) {
      LOGGER.fine("Could not calculate shapes for RaggedFromNestedValueRowIds; flooring to ⊤.");
      return null;
    }

    return ret;
  }

  private Set<InstanceKey> getEffectiveInstances(
      PropagationCallGraphBuilder builder, Iterable<InstanceKey> pts) {
    Set<InstanceKey> result = HashSetFactory.make();
    for (InstanceKey ik : pts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin != null
          && asin.getNode()
              .getMethod()
              .getDeclaringClass()
              .getReference()
              .equals(CONSTANT.getDeclaringClass())) {
        // Detect a `tf.constant(...)` result by checking the *containing method*
        // of the allocation (the `tensorflow/functions/constant.do()` CGNode), not
        // the alloc's concrete type. The latter is
        // `Ltensorflow/python/framework/constant_op/constant`,
        // a function-name duplicate that we want to be able to migrate to canonical
        // `Ltensorflow/python/framework/ops/Tensor` later (wala/ML#459 PR 2). Reading
        // the containing method's declaring class instead decouples this recognition
        // from the alloc-class convention; the two are functionally equivalent today
        // because the only place that allocates `CONSTANT_OP_CONSTANT` is inside `constant.do()`.
        //
        // Try the alloc's `value` field PTS first, then fall back to the
        // allocating call's value-arg PTS. The XML stopped binding the value
        // to the field (wala/ML#451 reopen) to keep Hybridize's
        // `Function.containsPrimitive` from finding primitives through the
        // alloc's instance-field chain; the fallback is the structural
        // CG-walk equivalent that recovers the same PTS.
        IField f = builder.getClassHierarchy().resolveField(CONSTANT_VALUE);
        PointerKey pk = builder.getPointerKeyForInstanceField(ik, f);
        OrdinalSet<InstanceKey> valuePts =
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
        if (valuePts == null || valuePts.isEmpty()) {
          valuePts = getConstantCallValueArgPTS(asin, builder);
        }
        result.addAll(getEffectiveInstances(builder, valuePts));
      } else {
        result.add(ik);
      }
    }
    return result;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> valuesPts =
        this.getArgumentPointsToSet(
            builder, getValuesParameterPosition(), getValuesParameterName());

    if (valuesPts != null && !valuesPts.isEmpty()) {
      return getDTypesOfValue(builder, valuesPts);
    }
    // The dtype comes from the mandatory `values` argument; when it's unresolvable, floor to ⊤
    // (unknown dtype) rather than aborting the whole analysis. wala/ML#612.
    LOGGER.fine("Could not determine dtypes for RaggedFromNestedValueRowIds; flooring to ⊤.");
    return Set.of(DType.UNKNOWN);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    return null;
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
