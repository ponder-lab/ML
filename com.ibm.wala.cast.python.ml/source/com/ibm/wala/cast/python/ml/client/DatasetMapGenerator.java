package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;

/**
 * A generator for {@code tf.data.Dataset.map(map_func)}. The default {@link DatasetGenerator}
 * inherits its element type from the receiver dataset, but a mapped dataset's element type is
 * {@code map_func}'s return type. The {@code map.do()} summary invokes {@code map_func} (passing
 * the receiver, whose tensor type is its element type) and stores the result in the mapped
 * dataset's {@code element} field; this generator reads that field. Falls back to
 * receiver-inheritance when the field is empty. Tracked by <a
 * href="https://github.com/wala/ML/issues/506">wala/ML#506</a>.
 */
public class DatasetMapGenerator extends DatasetGenerator {

  /** The field {@code map.do()} stores {@code map_func}'s return (the mapped element) into. */
  private static final String ELEMENT_FIELD = "element";

  /**
   * The specific mapped-dataset instance whose {@code element} field carries the mapped type, when
   * this generator is resolved from a receiver instance rather than a source variable (e.g. a
   * downstream {@code repeat}/{@code prefetch} inheriting from a {@code map} receiver). {@code
   * null} for the source- and node-based constructions.
   */
  private final AllocationSiteInNode mapResultInstance;

  /**
   * Whether this view takes only the values {@code map_func} returns that are no element structure
   * ({@link #overTensorReturns}).
   */
  private boolean tensorReturnsOnly;

  /**
   * {@inheritDoc}
   *
   * <p>A shallow copy suffices: {@link #mapResultInstance} is shared, as an allocation is, and
   * {@link #tensorReturnsOnly} is a primitive.
   */
  @Override
  protected DatasetMapGenerator clone() throws CloneNotSupportedException {
    return (DatasetMapGenerator) super.clone();
  }

  protected DatasetMapGenerator(PointsToSetVariable source) {
    super(source);
    this.mapResultInstance = null;
  }

  protected DatasetMapGenerator(CGNode node) {
    super(node);
    this.mapResultInstance = null;
  }

  /**
   * Constructs a generator for a specific mapped-dataset instance, used when a downstream
   * pass-through transform inherits its element type from a {@code map} receiver. The {@code
   * element} field is read off {@code mapResultInstance} directly, so the mapped type survives the
   * pass-through. wala/ML#649.
   *
   * @param node The {@code map.do()} node that allocated the instance.
   * @param mapResultInstance The mapped-dataset instance carrying the {@code element} field.
   */
  protected DatasetMapGenerator(CGNode node, AllocationSiteInNode mapResultInstance) {
    super(node);
    this.mapResultInstance = mapResultInstance;
  }

  /**
   * Returns the instances whose {@code element} field holds the mapped type: the source variable's
   * points-to set, or the single {@code mapResultInstance} when this generator was resolved from a
   * receiver instance.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The mapped-dataset instances, or {@code null} if neither is available.
   */
  private OrdinalSet<InstanceKey> selfInstances(PropagationCallGraphBuilder builder) {
    if (this.getSource() != null) {
      return excludeClientOnlyKeys(
          builder.getPointerAnalysis().getPointsToSet(this.getSource().getPointerKey()));
    }
    if (this.mapResultInstance != null) {
      return OrdinalSet.toOrdinalSet(
          Collections.singleton((InstanceKey) this.mapResultInstance),
          builder.getPointerAnalysis().getInstanceKeyMapping());
    }
    return null;
  }

  /**
   * Whether this dataset's element is unknown because its receiver's element is a tuple longer than
   * {@code map}'s calls spread into (wala/ML#164): no call bound its members as the function
   * receives them, so its returns say nothing about the element.
   *
   * @param builder The propagation call graph builder.
   * @return {@code true} iff an instance of this dataset is such a one.
   */
  private boolean overflows(PropagationCallGraphBuilder builder) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python)) return false;
    OrdinalSet<InstanceKey> self = selfInstances(builder);
    if (self == null) return false;
    for (InstanceKey ik : self) if (python.isMapOverflow(ik)) return true;
    return false;
  }

  /**
   * Returns the points-to set of the {@code element} field of the mapped dataset, i.e. of {@code
   * map_func}'s return value that {@code map.do()} stored there.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The points-to set of the mapped element, or {@code null} if it cannot be resolved.
   */
  private OrdinalSet<InstanceKey> getMappedElementPointsToSet(PropagationCallGraphBuilder builder) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    OrdinalSet<InstanceKey> selfPTS = selfInstances(builder);
    if (selfPTS == null || selfPTS.isEmpty()) return null;

    IField field =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(ELEMENT_FIELD), Root));
    if (field == null) return null;

    OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
    for (InstanceKey ik : selfPTS) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) continue;
      OrdinalSet<InstanceKey> fieldPTS =
          excludeClientOnlyKeys(
              pa.getPointsToSet(builder.getPointerKeyForInstanceField(asin, field)));
      if (fieldPTS != null) ret = OrdinalSet.unify(ret, fieldPTS);
    }
    if (!this.tensorReturnsOnly) return ret;
    List<InstanceKey> tensors = new ArrayList<>();
    for (InstanceKey ik : ret) if (!isStructure(builder, ik)) tensors.add(ik);
    return OrdinalSet.toOrdinalSet(tensors, pa.getInstanceKeyMapping());
  }

  /**
   * The allocations {@code map_func} returns that are no element structure, beside a structure it
   * returns on another path (wala/ML#997): the element is that tensor where the function returns
   * it.
   *
   * @param builder The propagation call graph builder.
   * @param elementPTS The mapped element's points-to set.
   * @return The allocations, empty when the function returns none.
   */
  private OrdinalSet<InstanceKey> getTensorReturns(
      PropagationCallGraphBuilder builder, OrdinalSet<InstanceKey> elementPTS) {
    List<InstanceKey> tensors = new ArrayList<>();
    for (InstanceKey ik : elementPTS)
      if (getAllocationSiteInNode(ik) != null && !isStructure(builder, ik)) tensors.add(ik);
    return OrdinalSet.toOrdinalSet(tensors, builder.getPointerAnalysis().getInstanceKeyMapping());
  }

  /**
   * Whether a value {@code map_func} returns is an element structure.
   *
   * @param builder The propagation call graph builder.
   * @param value The value.
   * @return {@code true} iff it is a tuple, dict or namedtuple, which the mirror copies as a
   *     structure; a list it copies as a leaf.
   */
  private static boolean isStructure(PropagationCallGraphBuilder builder, InstanceKey value) {
    return TupleElementProvider.holdsOnlyStructures(
        builder,
        OrdinalSet.toOrdinalSet(
            Collections.singleton(value), builder.getPointerAnalysis().getInstanceKeyMapping()));
  }

  /**
   * Whether {@code map_func} may return both an element structure and a value that is none, as a
   * function returning {@code (x, y)} on one path and {@code x} on another does.
   *
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the mapped element holds both.
   */
  boolean returnsStructureAndTensor(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS == null) return false;
    boolean structure = false;
    boolean tensor = false;
    for (InstanceKey ik : elementPTS)
      if (isStructure(builder, ik)) structure = true;
      else tensor = true;
    return structure && tensor;
  }

  /**
   * This dataset with only the values {@code map_func} returns that are no element structure for
   * its element, the element a mirrored leaf at the element's root comes from (wala/ML#997): the
   * leaf is the element where it is a tensor, so a member of a tuple the function returns on
   * another path is no part of it.
   *
   * @return The view.
   */
  DatasetMapGenerator overTensorReturns() {
    DatasetMapGenerator ret = (DatasetMapGenerator) this.copy();
    ret.tensorReturnsOnly = true;
    return ret;
  }

  @Override
  public boolean equals(Object obj) {
    return super.equals(obj)
        && this.tensorReturnsOnly == ((DatasetMapGenerator) obj).tensorReturnsOnly;
  }

  @Override
  public int hashCode() {
    return 31 * super.hashCode() + Boolean.hashCode(this.tensorReturnsOnly);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A view of the tensor returns ({@link #overTensorReturns}) is keyed apart from the
   *     whole dataset, whose element also holds the structures the view leaves out.
   */
  @Override
  protected Object operationDiscriminator() {
    Object discriminator = super.operationDiscriminator();
    return this.tensorReturnsOnly ? Pair.make(discriminator, "tensor returns") : discriminator;
  }

  /**
   * Returns the integer component indices of the mapped element, when {@code map_func} returns a
   * tuple or list: the union of the object-catalog indices across the element's container
   * allocations. Empty when the element is not a container (or its catalog is invisible), in which
   * case the whole-element walk applies.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The component indices; empty if the element is not a tuple or list.
   */
  private Set<Integer> getMappedElementTupleIndices(PropagationCallGraphBuilder builder) {
    Set<Integer> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS == null) return ret;
    for (InstanceKey ik : elementPTS) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) continue;
      TypeReference reference = asin.concreteType().getReference();
      if (!reference.equals(tuple) && !reference.equals(list)) continue;
      OrdinalSet<InstanceKey> catalogPTS =
          excludeClientOnlyCatalogKeys(
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(
                      ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                          .getPointerKeyForObjectCatalog(asin)));
      for (InstanceKey catalogIK : catalogPTS) {
        if (!(catalogIK instanceof ConstantKey)) continue;
        Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
        if (fieldIndex != null) ret.add(fieldIndex);
      }
    }
    return ret;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    if (overflows(builder)) return null;
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS != null && !elementPTS.isEmpty()) {
      // A tuple element is a bundle of independent per-index tensors, not a tensor whose leading
      // axis is the tuple's arity: the whole-element view is the union of the component types,
      // exactly what the per-index protocol reports position by position. Letting the walk below
      // see the container fabricates an (arity, ...) shape the runtime never produces
      // (wala/ML#847), the same walk the from_tensor_slices tuple handling retired on its own
      // path (wala/ML#366). An unknown component makes the whole union unknown: a union missing
      // a member it cannot express is a confident undercount, not a partial answer.
      Set<Integer> tupleIndices = getMappedElementTupleIndices(builder);
      if (!tupleIndices.isEmpty()) {
        Set<List<Dimension<?>>> union = HashSetFactory.make();
        for (int index : tupleIndices) {
          Set<List<Dimension<?>>> componentShapes = this.getShapesForIndex(builder, index);
          if (componentShapes == null || componentShapes.isEmpty()) return null;
          union.addAll(componentShapes);
        }
        // A tensor the function returns on another path is the element there (wala/ML#997).
        OrdinalSet<InstanceKey> tensors = this.getTensorReturns(builder, elementPTS);
        if (!tensors.isEmpty()) {
          Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, tensors);
          if (shapes == null) return null;
          union.addAll(shapes);
        }
        return union;
      }
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, elementPTS);
      if (shapes != null && !shapes.isEmpty()) return shapes;
    }
    // A computed callback return (e.g. a binary-op over the element) has no allocation, so the
    // element field's points-to set is empty; resolve the callback's return values at the SSA
    // level instead, the scalar analog of the wala/ML#688 tuple-component walk (wala/ML#803).
    Set<List<Dimension<?>>> ssaShapes = HashSetFactory.make();
    for (Pair<CGNode, Integer> returnValue : getCallbackReturnValueNumbers(builder)) {
      try {
        Set<List<Dimension<?>>> shapes = this.getShapes(builder, returnValue.fst, returnValue.snd);
        if (shapes != null) ssaShapes.addAll(shapes);
      } catch (IllegalArgumentException e) {
        // An unresolvable return contributes nothing; the floor below stays honest.
      }
    }
    if (!ssaShapes.isEmpty()) return ssaShapes;
    // Still nothing: the element is the callback's return, so the honest answer is an
    // unknown-shape tensor. Inheriting the receiver's element shape asserts that the callback
    // preserves its input's shape, which fabricates evidence once the receiver resolves (the
    // Pix2Pix decode chain typed its float32 images as filename strings, wala/ML#803).
    return null;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    if (overflows(builder)) return EnumSet.of(DType.UNKNOWN);
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS != null && !elementPTS.isEmpty()) {
      // The dtype counterpart of the tuple-element union in getDefaultShapes (wala/ML#847): the
      // whole-element view is the union of the component dtypes, and an unknown component makes
      // the whole union unknown.
      Set<Integer> tupleIndices = getMappedElementTupleIndices(builder);
      if (!tupleIndices.isEmpty()) {
        Set<DType> union = EnumSet.noneOf(DType.class);
        for (int index : tupleIndices) {
          Set<DType> componentDTypes = this.getDTypesForIndex(builder, index);
          if (componentDTypes == null
              || componentDTypes.isEmpty()
              || componentDTypes.contains(DType.UNKNOWN)) return EnumSet.of(DType.UNKNOWN);
          union.addAll(componentDTypes);
        }
        OrdinalSet<InstanceKey> tensors = this.getTensorReturns(builder, elementPTS);
        if (!tensors.isEmpty()) {
          Set<DType> dtypes = this.getDTypesOfValue(builder, tensors);
          if (dtypes == null || dtypes.contains(DType.UNKNOWN)) return EnumSet.of(DType.UNKNOWN);
          union.addAll(dtypes);
        }
        return union;
      }
      Set<DType> dtypes = this.getDTypesOfValue(builder, elementPTS);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }
    // The SSA fallback for computed callback returns; see getDefaultShapes (wala/ML#803).
    Set<DType> ssaDTypes = EnumSet.noneOf(DType.class);
    for (Pair<CGNode, Integer> returnValue : getCallbackReturnValueNumbers(builder)) {
      try {
        Set<DType> dtypes = this.getDTypes(builder, returnValue.fst, returnValue.snd);
        if (dtypes != null) ssaDTypes.addAll(dtypes);
      } catch (IllegalArgumentException e) {
        // An unresolvable return contributes nothing; the floor below stays honest.
      }
    }
    if (!ssaDTypes.isEmpty()) return ssaDTypes;
    // The dtype counterpart of the honest ⊤ above (wala/ML#803).
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * Finds the SSA return values of {@code map_func}, per callback node: for each mapped-dataset
   * allocation, the allocating {@code map.do()} node's user-code callees are the callback, and
   * their return instructions' results are the mapped element. Recovers computed returns (binary-op
   * results and other allocation-less values) whose points-to sets are empty, so the element type
   * composes from the callback's own dataflow instead of leaking the receiver's (wala/ML#803).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return The (node, value number) pairs of the callback's returns; empty if none resolve.
   */
  private Set<Pair<CGNode, Integer>> getCallbackReturnValueNumbers(
      PropagationCallGraphBuilder builder) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> selfPTS = selfInstances(builder);
    if (selfPTS == null) return ret;
    for (InstanceKey ik : selfPTS) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) continue;
      for (Iterator<CGNode> it = builder.getCallGraph().getSuccNodes(asin.getNode());
          it.hasNext(); ) {
        CGNode callee = it.next();
        if (!(callee.getMethod() instanceof AstMethod)) continue; // Callbacks are user code.
        IR ir = callee.getIR();
        if (ir == null) continue;
        for (SSAInstruction instruction : ir.getInstructions()) {
          if (instruction instanceof SSAReturnInstruction returnInstruction
              && returnInstruction.getResult() > 0)
            ret.add(Pair.make(callee, returnInstruction.getResult()));
        }
      }
    }
    return ret;
  }

  /**
   * Returns the points-to set of the {@code index}-th component of the mapped element, when {@code
   * map_func} returns a tuple (e.g. {@code return inputs, targets}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param index The 0-based tuple-component index.
   * @return The points-to set of that component, or {@code null} if it cannot be resolved.
   */
  private OrdinalSet<InstanceKey> getMappedElementComponentPointsToSet(
      PropagationCallGraphBuilder builder, int index) {
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS == null || elementPTS.isEmpty()) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    IField field =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(String.valueOf(index)), Root));
    if (field == null) return null;
    OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
    for (InstanceKey ik : elementPTS) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) continue;
      OrdinalSet<InstanceKey> componentPTS =
          excludeClientOnlyKeys(
              pa.getPointsToSet(builder.getPointerKeyForInstanceField(asin, field)));
      if (componentPTS != null) ret = OrdinalSet.unify(ret, componentPTS);
    }
    return ret;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote Where every value {@code map_func} returns is a tuple or a namedtuple allocation. A
   *     function returning a component of its argument, or anything else on some path, is not known
   *     to.
   */
  @Override
  public boolean yieldsOnlyTuples(PropagationCallGraphBuilder builder) {
    if (this.returnedComponent(builder) >= 0) return false;
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS == null || elementPTS.isEmpty()) return false;
    // A return the function computes without an allocation, which this generator still types
    // from the callback's own dataflow (wala/ML#803), may be a tensor the allocations do not show.
    for (Pair<CGNode, Integer> returnValue : getCallbackReturnValueNumbers(builder)) {
      PointerKey returned =
          builder
              .getPointerAnalysis()
              .getHeapModel()
              .getPointerKeyForLocal(returnValue.fst, returnValue.snd);
      if (excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(returned)).isEmpty())
        return false;
    }
    for (InstanceKey ik : elementPTS) {
      AllocationSiteInNode asin;
      try {
        asin = getAllocationSiteInNode(ik);
      } catch (IllegalArgumentException e) {
        return false;
      }
      if (asin == null) return false;
      TypeReference reference = asin.concreteType().getReference();
      if (!reference.equals(tuple)
          && !reference.equals(PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE))
        return false;
    }
    return true;
  }

  @Override
  public boolean yieldsTuple(PropagationCallGraphBuilder builder) {
    // A mapped element that is a component of the receiver's is a tuple where that component is.
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.isStructureAt(builder, List.of(returned));
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS != null && !elementPTS.isEmpty()) {
      for (InstanceKey ik : elementPTS) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin == null) continue;
        TypeReference reference = asin.concreteType().getReference();
        if (reference.equals(tuple) || reference.equals(list)) return true;
      }
    }
    return super.yieldsTuple(builder);
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForIndex(PropagationCallGraphBuilder builder, int index) {
    if (overflows(builder)) return null;
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.getShapesForPath(builder, List.of(returned, index));
    OrdinalSet<InstanceKey> componentPTS = getMappedElementComponentPointsToSet(builder, index);
    if (componentPTS != null && !componentPTS.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, componentPTS);
      if (shapes != null && !shapes.isEmpty()) return shapes;
    }

    // A computed tuple member (e.g. a binary-op result in `map_func`) has no allocation, so the
    // tuple field's points-to set is empty; walk the callback's store into the field at the SSA
    // level instead (wala/ML#688).
    Set<List<Dimension<?>>> ssaShapes = HashSetFactory.make();
    for (Pair<CGNode, Integer> componentValue :
        getMappedElementComponentValueNumbers(builder, index)) {
      Set<List<Dimension<?>>> shapes =
          this.getShapes(builder, componentValue.fst, componentValue.snd);
      if (shapes != null) ssaShapes.addAll(shapes);
    }
    if (!ssaShapes.isEmpty()) return ssaShapes;

    // The per-index counterpart of the honest ⊤ floor in getDefaultShapes: inheriting the
    // receiver's per-index shape asserts callback type preservation (wala/ML#803).
    return null;
  }

  @Override
  public Set<DType> getDTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    if (overflows(builder)) return EnumSet.of(DType.UNKNOWN);
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.getDTypesForPath(builder, List.of(returned, index));
    OrdinalSet<InstanceKey> componentPTS = getMappedElementComponentPointsToSet(builder, index);
    if (componentPTS != null && !componentPTS.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, componentPTS);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }

    // The SSA fallback for computed tuple members; see getShapesForIndex (wala/ML#688).
    Set<DType> ssaDTypes = EnumSet.noneOf(DType.class);
    for (Pair<CGNode, Integer> componentValue :
        getMappedElementComponentValueNumbers(builder, index)) {
      Set<DType> dtypes = this.getDTypes(builder, componentValue.fst, componentValue.snd);
      if (dtypes != null) ssaDTypes.addAll(dtypes);
    }
    if (!ssaDTypes.isEmpty()) return ssaDTypes;

    // The per-index counterpart of the honest ⊤ floor in getDefaultDTypes (wala/ML#803).
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * Whether {@code map_func} returns its input unchanged: every return is the callback's one
   * parameter, the whole element, and nothing in the callback could change it ({@link
   * #returnedParameter}). The mapped element is then the receiver's element, so the receiver
   * answers a path into it.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return {@code true} iff the callback has a return and each one passes its input through.
   */
  private boolean returnsInputUnchanged(PropagationCallGraphBuilder builder) {
    int[] returned = this.returnedParameter(builder);
    return returned != null && returned[1] == 1;
  }

  /**
   * The component of the receiver's element {@code map_func} returns unchanged, when it takes the
   * element's components as several parameters, as {@code lambda x, y: x} does a pair: the mapped
   * element is then the receiver's component at that position, not its element.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return The component's position, or {@code -1} unless every return passes the same one of
   *     several parameters through unchanged.
   */
  private int returnedComponent(PropagationCallGraphBuilder builder) {
    int[] returned = this.returnedParameter(builder);
    return returned != null && returned[1] > 1 ? returned[0] : -1;
  }

  /**
   * The parameter every return of {@code map_func} is, when nothing in the callback could change
   * it, neither a write of one of its properties nor a call it is passed to or whose method it
   * supplies, such as {@code e.update(...)}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return The parameter's position among the callback's own parameters, after its function
   *     object, and their number, or {@code null} unless the callback has a return and every one
   *     passes the same parameter through unchanged.
   */
  private int[] returnedParameter(PropagationCallGraphBuilder builder) {
    Set<Pair<CGNode, Integer>> returns = getCallbackReturnValueNumbers(builder);
    if (returns.isEmpty()) return null;
    int[] ret = null;
    for (Pair<CGNode, Integer> returnValue : returns) {
      IR ir = returnValue.fst.getIR();
      if (ir == null || !ir.getSymbolTable().isParameter(returnValue.snd)) return null;
      int input = returnValue.snd;
      // Parameter 0 is the function object; the element's are the ones after it, one for the
      // whole element or one per component. A bound method's own receiver, as for
      // `ds.map(obj.method)`, would sit among them and shift the position by one. A bound method
      // passed to `map` reads as an unknown tensor today; whoever makes it read its type must
      // discount the receiver here.
      int parameters = ir.getSymbolTable().getNumberOfParameters() - 1;
      int position = -1;
      for (int i = 1; i <= parameters; i++)
        if (ir.getSymbolTable().getParameter(i) == input) position = i - 1;
      if (position < 0) return null;
      if (ret == null) ret = new int[] {position, parameters};
      else if (ret[0] != position || ret[1] != parameters) return null;
      // The values read off the input, any of which may be a method of it.
      Set<Integer> readOffInput = HashSetFactory.make();
      for (SSAInstruction instruction : ir.getInstructions())
        if ((instruction instanceof AstPropertyRead read && read.getObjectRef() == input)
            || (instruction instanceof SSAGetInstruction get
                && !get.isStatic()
                && get.getRef() == input)) readOffInput.add(instruction.getDef());
      for (SSAInstruction instruction : ir.getInstructions()) {
        if ((instruction instanceof AstPropertyWrite write && write.getObjectRef() == input)
            || (instruction instanceof SSAPutInstruction put
                && !put.isStatic()
                && put.getRef() == input)) return null;
        if (instruction instanceof SSAAbstractInvokeInstruction invoke)
          for (int i = 0; i < invoke.getNumberOfUses(); i++)
            if (invoke.getUse(i) == input || (i == 0 && readOffInput.contains(invoke.getUse(i))))
              return null;
      }
    }
    return ret;
  }

  /** The path into the receiver's element of a path into the given component of it. */
  private static List<Object> withinComponent(int component, List<Object> path) {
    List<Object> ret = new ArrayList<>(path.size() + 1);
    ret.add(component);
    ret.addAll(path);
    return ret;
  }

  /**
   * Whether the mapped element is known: {@code map_func}'s return reaches the element field, or
   * its return instructions are found.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @return {@code true} iff the mapped element is known.
   */
  private boolean knowsMappedElement(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    return (elementPTS != null && !elementPTS.isEmpty())
        || !getCallbackReturnValueNumbers(builder).isEmpty();
  }

  /**
   * The values {@code map_func} returns at the given path of its element: the points-to set of the
   * component the path reaches and, for a single selector, the values the callback stores there
   * that the points-to set cannot hold, those without an allocation (<a
   * href="https://github.com/wala/ML/issues/688">wala/ML#688</a>). The element may be returned from
   * several sites, so both may be non-empty.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @param path The selectors, outermost first.
   * @return The component's points-to set, possibly empty, and the stored values without an
   *     allocation, possibly empty.
   * @implNote The component depends only on the mapped instances and the path, read off the pointer
   *     analysis and the call graph, which are final when generators run. So it is memoized per
   *     builder while an analysis resolves for it: a mirrored leaf's type read asks it again for
   *     every value holding the leaf (wala/ML#1269).
   */
  private Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> getMappedElementComponent(
      PropagationCallGraphBuilder builder, List<Object> path) {
    Object anchor =
        this.getSource() != null ? this.getSource().getPointerKey() : this.mapResultInstance;
    if (anchor == null || WorklistTypeResolver.active(builder) == null)
      return this.readMappedElementComponent(builder, path);
    Map<List<Object>, Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>>> components;
    synchronized (MAPPED_COMPONENTS) {
      components = MAPPED_COMPONENTS.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    }
    List<Object> key = List.of(anchor, this.tensorReturnsOnly, List.copyOf(path));
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> memoized = components.get(key);
    if (memoized != null) return memoized;
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.readMappedElementComponent(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> raced =
        components.putIfAbsent(key, component);
    return raced == null ? component : raced;
  }

  /**
   * The memoized components per builder ({@link #getMappedElementComponent}), keyed by the mapped
   * instances' anchor, whether the view takes only tensor returns, and the path. Each value holds
   * the builder's call-graph nodes, which keep the weak key reachable, so {@link
   * TensorGenerator#clearCaches} removes the entry.
   */
  private static final Map<
          PropagationCallGraphBuilder,
          Map<List<Object>, Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>>>>
      MAPPED_COMPONENTS = new WeakHashMap<>();

  /**
   * Drops a builder's memoized components.
   *
   * @param builder The builder.
   */
  static void clearMappedComponents(PropagationCallGraphBuilder builder) {
    synchronized (MAPPED_COMPONENTS) {
      MAPPED_COMPONENTS.remove(builder);
    }
  }

  /**
   * Whether a builder has memoized components, for tests of their release.
   *
   * @param builder The builder.
   * @return {@code true} iff the builder has an entry.
   */
  static boolean hasMappedComponents(PropagationCallGraphBuilder builder) {
    synchronized (MAPPED_COMPONENTS) {
      return MAPPED_COMPONENTS.containsKey(builder);
    }
  }

  /**
   * Reads the values {@code map_func} returns at a path of its element ({@link
   * #getMappedElementComponent}).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @param path The selectors, outermost first.
   * @return The component's points-to set and the stored values without an allocation.
   */
  private Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> readMappedElementComponent(
      PropagationCallGraphBuilder builder, List<Object> path) {
    OrdinalSet<InstanceKey> component =
        selectComponent(builder, getMappedElementPointsToSet(builder), path);
    Set<Pair<CGNode, Integer>> stored = HashSetFactory.make();
    if (path.size() == 1)
      for (Pair<CGNode, Integer> value :
          getMappedElementComponentValueNumbers(builder, path.get(0)))
        if (excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(
                        builder
                            .getPointerAnalysis()
                            .getHeapModel()
                            .getPointerKeyForLocal(value.fst, value.snd)))
            .isEmpty()) stored.add(value);
    return Pair.make(
        component == null ? OrdinalSet.empty() : component, Collections.unmodifiableSet(stored));
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A mapped dataset's element is {@code map_func}'s return, so a path reaches a
   *     component of that return, not of the receiver's element. The receiver answers only when the
   *     return is not known at all, or is the callback's input passed through unchanged.
   */
  @Override
  public boolean resolvesPath(PropagationCallGraphBuilder builder, List<Object> path) {
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.resolvesPath(builder, withinComponent(returned, path));
    if (!this.knowsMappedElement(builder) || this.returnsInputUnchanged(builder))
      return super.resolvesPath(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.getMappedElementComponent(builder, path);
    return !component.fst.isEmpty() || !component.snd.isEmpty();
  }

  /**
   * {@inheritDoc}
   *
   * @implNote As {@link #resolvesPath}, a component of {@code map_func}'s return: a structure when
   *     the return holds only tuples, dicts and namedtuples there, and no values the points-to set
   *     cannot hold.
   */
  @Override
  public boolean isStructureAt(PropagationCallGraphBuilder builder, List<Object> path) {
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.isStructureAt(builder, withinComponent(returned, path));
    if (!this.knowsMappedElement(builder) || this.returnsInputUnchanged(builder))
      return super.isStructureAt(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.getMappedElementComponent(builder, path);
    return component.snd.isEmpty()
        && TupleElementProvider.holdsOnlyStructures(builder, component.fst);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote As {@link #isStructureAt}: the length of the literal tuple {@code map_func} returns
   *     at the path, when its return holds no values the points-to set cannot hold; the receiver's
   *     at the returned component's path when the function returns one of its component parameters,
   *     and at the path itself when the return is not known at all or is the input passed through
   *     unchanged.
   */
  @Override
  public OptionalInt declaredArity(PropagationCallGraphBuilder builder, List<Object> path) {
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.declaredArity(builder, withinComponent(returned, path));
    if (!this.knowsMappedElement(builder) || this.returnsInputUnchanged(builder))
      return super.declaredArity(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.getMappedElementComponent(builder, path);
    return component.snd.isEmpty()
        ? TupleElementProvider.declaredArityOf(builder, component.fst)
        : OptionalInt.empty();
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The union of the shapes of the values {@code map_func} returns at the path, unknown
   *     when any of them is; the receiver's when the return is not known at all or is the input
   *     passed through unchanged.
   */
  @Override
  public Set<List<Dimension<?>>> getShapesForPath(
      PropagationCallGraphBuilder builder, List<Object> path) {
    if (overflows(builder)) return null;
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.getShapesForPath(builder, withinComponent(returned, path));
    if (!this.knowsMappedElement(builder) || this.returnsInputUnchanged(builder))
      return super.getShapesForPath(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.getMappedElementComponent(builder, path);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    if (!component.fst.isEmpty()) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, component.fst);
      if (shapes == null) return null;
      ret.addAll(shapes);
    }
    for (Pair<CGNode, Integer> value : component.snd) {
      Set<List<Dimension<?>>> shapes = this.getShapes(builder, value.fst, value.snd);
      if (shapes == null) return null;
      ret.addAll(shapes);
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The union of the dtypes of the values {@code map_func} returns at the path, unknown
   *     when any of them is; the receiver's when the return is not known at all or is the input
   *     passed through unchanged.
   */
  @Override
  public Set<DType> getDTypesForPath(PropagationCallGraphBuilder builder, List<Object> path) {
    if (overflows(builder)) return EnumSet.of(DType.UNKNOWN);
    int returned = this.returnedComponent(builder);
    if (returned >= 0) return super.getDTypesForPath(builder, withinComponent(returned, path));
    if (!this.knowsMappedElement(builder) || this.returnsInputUnchanged(builder))
      return super.getDTypesForPath(builder, path);
    Pair<OrdinalSet<InstanceKey>, Set<Pair<CGNode, Integer>>> component =
        this.getMappedElementComponent(builder, path);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    if (!component.fst.isEmpty()) {
      Set<DType> dtypes = this.getDTypesOfValue(builder, component.fst);
      if (dtypes == null || dtypes.contains(DType.UNKNOWN)) return EnumSet.of(DType.UNKNOWN);
      ret.addAll(dtypes);
    }
    for (Pair<CGNode, Integer> value : component.snd) {
      Set<DType> dtypes = this.getDTypes(builder, value.fst, value.snd);
      if (dtypes == null || dtypes.contains(DType.UNKNOWN)) return EnumSet.of(DType.UNKNOWN);
      ret.addAll(dtypes);
    }
    return ret.isEmpty() ? EnumSet.of(DType.UNKNOWN) : ret;
  }

  /**
   * Finds the SSA values stored into the given field of the mapped element, per containing node:
   * for each container allocation flowing out of {@code map_func}, locates its allocation's
   * definition and the instructions storing the field on it, and returns the stored value numbers.
   * This recovers computed members (binary-op results and other allocation-less values) whose
   * points-to sets are empty (<a href="https://github.com/wala/ML/issues/688">wala/ML#688</a>).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used for the analysis.
   * @param selector The tuple index or the dict key whose stores to find.
   * @return The (node, value number) pairs stored into the field; empty if none resolve.
   */
  private Set<Pair<CGNode, Integer>> getMappedElementComponentValueNumbers(
      PropagationCallGraphBuilder builder, Object selector) {
    Set<Pair<CGNode, Integer>> ret = HashSetFactory.make();
    Set<Pair<CGNode, Integer>> allocations = HashSetFactory.make();
    OrdinalSet<InstanceKey> elementPTS = getMappedElementPointsToSet(builder);
    if (elementPTS != null)
      for (InstanceKey ik : elementPTS) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin == null) continue;
        CGNode node = asin.getNode();
        IR ir = node.getIR();
        if (ir == null) continue;
        for (SSAInstruction inst : ir.getInstructions())
          if (inst instanceof SSANewInstruction newInst
              && newInst.getNewSite().equals(asin.getSite())) {
            allocations.add(Pair.make(node, newInst.getDef()));
            break;
          }
      }
    // An element field with no points-to evidence: derive the tuple allocations from the
    // callback's returns instead, so a tuple-returning callback's components still resolve
    // through this walk rather than leaking the receiver's per-index type (wala/ML#803).
    if (allocations.isEmpty())
      for (Pair<CGNode, Integer> returnValue : getCallbackReturnValueNumbers(builder)) {
        SSAInstruction def = returnValue.fst.getDU().getDef(returnValue.snd);
        if (def instanceof SSANewInstruction)
          allocations.add(Pair.make(returnValue.fst, returnValue.snd));
      }

    String fieldName = String.valueOf(selector);
    for (Pair<CGNode, Integer> allocation : allocations) {
      CGNode node = allocation.fst;
      IR ir = node.getIR();
      if (ir == null) continue;
      int allocVn = allocation.snd;

      // Find the stores into the field on that allocation.
      for (SSAInstruction inst : ir.getInstructions()) {
        if (inst instanceof SSAPutInstruction put
            && !put.isStatic()
            && put.getRef() == allocVn
            && put.getDeclaredField().getName().toString().equals(fieldName))
          ret.add(Pair.make(node, put.getVal()));
        else if (inst instanceof AstPropertyWrite write && write.getObjectRef() == allocVn) {
          SymbolTable symbolTable = ir.getSymbolTable();
          int memberVn = write.getMemberRef();
          // The member constant may live in the symbol table or flow as a ConstantKey through the
          // points-to set; check both, mirroring TensorGeneratorFactory.constantMemberEquals.
          if ((symbolTable.isConstant(memberVn)
                  && fieldName.equals(String.valueOf(symbolTable.getConstantValue(memberVn))))
              || (selector instanceof Integer index
                  && TensorGeneratorFactory.constantMemberEquals(node, memberVn, index, builder)))
            ret.add(Pair.make(node, write.getValue()));
        }
      }
    }
    return ret;
  }
}
