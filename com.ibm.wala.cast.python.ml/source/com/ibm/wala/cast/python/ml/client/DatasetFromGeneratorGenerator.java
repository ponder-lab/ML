package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.dict;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.OptionalInt;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A generator for tensors created by {@code tf.data.Dataset.from_generator}.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class DatasetFromGeneratorGenerator extends DatasetGenerator
    implements TupleElementProvider {

  private static final Logger LOGGER =
      Logger.getLogger(DatasetFromGeneratorGenerator.class.getName());

  /** Parameter indices for {@code tf.data.Dataset.from_generator}. */
  protected enum Parameters {
    /** The generator function. */
    GENERATOR,
    /** Legacy argument for output types. */
    OUTPUT_TYPES,
    /** Legacy argument for output shapes. */
    OUTPUT_SHAPES,
    /** Arguments to the generator function. */
    ARGS,
    /** Modern way to specify output properties. */
    OUTPUT_SIGNATURE,
    /** Operation name. */
    NAME;

    public String getName() {
      return name().toLowerCase(Locale.ROOT);
    }

    public int getIndex() {
      // The argument resolvers ({@code getArgumentPointsToSet} and the invoke-side
      // {@code getArgumentValueNumber}) take 0-based positions excluding the receiver, so the
      // ordinal maps directly; a former +1 "skip self" adjustment probed one slot too far and
      // silently emptied every positional read, leaving only keyword forms working (wala/ML#776).
      return ordinal();
    }
  }

  /**
   * Constructs a new {@code DatasetFromGeneratorGenerator}.
   *
   * @param source the points-to set variable representing the source of the dataset
   */
  protected DatasetFromGeneratorGenerator(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Constructs a new {@code DatasetFromGeneratorGenerator}.
   *
   * @param node the call graph node where the dataset is created
   */
  protected DatasetFromGeneratorGenerator(CGNode node) {
    super(node);
  }

  @Override
  public boolean yieldsTuple(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> outputSignaturePts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SIGNATURE.getIndex(), Parameters.OUTPUT_SIGNATURE.getName());

    if (outputSignaturePts != null && !outputSignaturePts.isEmpty()) {
      for (InstanceKey ik : outputSignaturePts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          return true;
        }
      }
    }

    OrdinalSet<InstanceKey> outputTypesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_TYPES.getIndex(), Parameters.OUTPUT_TYPES.getName());

    if (outputTypesPts != null && !outputTypesPts.isEmpty()) {
      for (InstanceKey ik : outputTypesPts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          return true;
        }
      }
    }

    return false;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation retrieves the shapes of the constituent element at the specified
   *     index by inspecting the {@code output_signature} or the legacy {@code output_shapes}.
   */
  @Override
  public Set<List<Dimension<?>>> getShapesForIndex(PropagationCallGraphBuilder builder, int index) {
    OrdinalSet<InstanceKey> outputSignaturePts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SIGNATURE.getIndex(), Parameters.OUTPUT_SIGNATURE.getName());

    if (outputSignaturePts != null && !outputSignaturePts.isEmpty()) {
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      for (InstanceKey ik : outputSignaturePts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            if (fieldIndex != null && fieldIndex == index) {
              FieldReference subscript =
                  FieldReference.findOrCreate(
                      Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
              IField f = builder.getClassHierarchy().resolveField(subscript);
              if (f != null) {
                PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
                if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
                OrdinalSet<InstanceKey> fieldPts =
                    excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
                // Soundness: empty field PTS would throw `IllegalArgumentException` from the
                // helper; treat as ⊤ for this index instead. Same for an unparseable result.
                if (fieldPts == null || fieldPts.isEmpty()) return null;
                Set<List<Dimension<?>>> sub = this.getShapesFromShapeArgument(builder, fieldPts);
                if (sub == null) return null;
                ret.addAll(sub);
              }
            }
          }
        }
      }
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    OrdinalSet<InstanceKey> outputShapesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SHAPES.getIndex(), Parameters.OUTPUT_SHAPES.getName());

    if (outputShapesPts != null && !outputShapesPts.isEmpty()) {
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      for (InstanceKey ik : outputShapesPts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            if (fieldIndex != null && fieldIndex == index) {
              FieldReference subscript =
                  FieldReference.findOrCreate(
                      Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
              IField f = builder.getClassHierarchy().resolveField(subscript);
              if (f != null) {
                PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
                if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
                OrdinalSet<InstanceKey> fieldPts =
                    excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
                // Same empty-PTS guard as the structured-signature path above.
                if (fieldPts == null || fieldPts.isEmpty()) return null;
                Set<List<Dimension<?>>> sub = this.getShapesFromShapeArgument(builder, fieldPts);
                if (sub == null) return null;
                ret.addAll(sub);
              }
            }
          }
        }
      }
      if (!ret.isEmpty()) {
        return ret;
      }
    }
    // Strategy 3: read the generator's own yields (wala/ML#903). The summary invokes the generator
    // argument so its body is in the call graph; a `yield a, b` there stores a tuple on the
    // generator's `__content__` field, and the component at `index` is that tuple's field store.
    // Per index: a component whose yielded value does not resolve stays unknown for this index
    // only, so a scalar label closes while an unmodelled sequence beside it does not.
    Set<List<Dimension<?>>> fromYields = this.shapesFromGeneratorYields(builder, index);
    if (fromYields != null) return fromYields;

    return this.getShapes(builder);
  }

  /**
   * Reads the shapes of the {@code index}-th component of every tuple the generator argument yields
   * (wala/ML#903): the generator bodies reached from this {@code from_generator}'s node, their
   * {@code __content__}-stored tuples' field-{@code index} values, resolved in the generator's own
   * frame. Shares its two halves with the direct-call generator peel of wala/ML#796, so one reader
   * serves both forms. Precondition, met by every caller: this anchor's node is the {@code
   * from_generator} synthetic, so its call-graph successors are the summary's call to the generator
   * argument.
   *
   * @param builder The propagation call graph builder.
   * @param index The component's index.
   * @return The component's shapes, or {@code null} (unknown) when no yielded value at that index
   *     resolves.
   */
  private Set<List<Dimension<?>>> shapesFromGeneratorYields(
      PropagationCallGraphBuilder builder, int index) {
    // Every caller of this method anchors it at the from_generator synthetic node itself: the
    // tuple-element delegation and the receiver walk both resolve to the synthetic, whether the
    // anchor is manual or source-based over the synthetic's return value or allocation. The
    // synthetic's call-graph successors are the summary's call to the generator argument, which
    // the shared walk expands to the generator bodies, as DatasetMapGenerator does for map_func.
    Set<CGNode> targets = HashSetFactory.make();
    for (Iterator<CGNode> it = builder.getCallGraph().getSuccNodes(this.getNode()); it.hasNext(); )
      targets.add(it.next());
    Set<CGNode> bodies = TensorGenerator.generatorBodiesReachedBy(builder, targets);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (Pair<CGNode, Integer> store :
        TensorGenerator.yieldTupleFieldStores(bodies, String.valueOf(index))) {
      ShapeResult shapes = this.getShapeResult(builder, store.fst, store.snd, false);
      ret.addAll(shapes.members());
    }
    LOGGER.fine(
        () ->
            "from_generator yields for index "
                + index
                + " of "
                + describe(this.getSource())
                + ": "
                + bodies.size()
                + " generator body(ies), members "
                + ret
                + " (wala/ML#903).");
    return ret.isEmpty() ? null : ret;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote For {@code tf.data.Dataset.from_generator}, shapes are inferred from the {@code
   *     output_signature} or the legacy {@code output_shapes} arguments.
   */
  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    // A dict-structured element is a dict, no tensor; its keys are read through the path reads.
    if (this.declaresDictElement(builder)) return Collections.emptySet();

    // Strategy 1: Check output_signature.
    // This is the modern way to specify output properties in from_generator.
    OrdinalSet<InstanceKey> outputSignaturePts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SIGNATURE.getIndex(), Parameters.OUTPUT_SIGNATURE.getName());

    if (outputSignaturePts != null && !outputSignaturePts.isEmpty()) {
      Set<List<Dimension<?>>> ret = HashSetFactory.make();
      for (InstanceKey ik : outputSignaturePts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        // Case 1.1: Structured signature (tuple or list of specs).
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          // We extract shapes from each component of the structure and union them.
          // This results in the dataset elements being identified as having any of
          // the types/shapes present in the signature.
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            FieldReference subscript =
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
            IField f = builder.getClassHierarchy().resolveField(subscript);
            if (f != null) {
              PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
              if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
              OrdinalSet<InstanceKey> fieldPts =
                  excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
              // Soundness: empty field PTS would throw `IllegalArgumentException` from the
              // helper; treat as ⊤ instead. Same for an unparseable result.
              if (fieldPts == null || fieldPts.isEmpty()) return null;
              Set<List<Dimension<?>>> sub = this.getShapesFromShapeArgument(builder, fieldPts);
              if (sub == null) return null;
              ret.addAll(sub);
            }
          }
        } else {
          // Case 1.2: Single spec object as signature.
          Set<List<Dimension<?>>> sub =
              this.getShapesFromShapeArgument(builder, Collections.singleton(ik));
          // Soundness: a present-but-unparseable signature is shape-unknown, not "no signature";
          // return ⊤ rather than falling through to later default-shape inference.
          if (sub == null) return null;
          ret.addAll(sub);
        }
      }
      // If we found any shapes in the output_signature, return them.
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    // Strategy 2: Check output_shapes (legacy).
    OrdinalSet<InstanceKey> outputShapesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SHAPES.getIndex(), Parameters.OUTPUT_SHAPES.getName());

    if (outputShapesPts != null && !outputShapesPts.isEmpty()) {
      Set<List<Dimension<?>>> ret = this.getShapesFromShapeArgument(builder, outputShapesPts);
      // Soundness: a `null` from the helper means the `output_shapes` argument was present but
      // unparseable — falling through to the scalar default would be unsound (the runtime shape
      // could be anything). Return ⊤ instead. Empty (helper recovered no shape values from a
      // recognized structure) still falls through to the scalar default.
      if (ret == null) return null;
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    // Default: no shape information could be extracted from the generator arguments. An absent
    // output_shapes means the element shapes are unknown (the runtime treats every component as
    // TensorShape(None)), so the sound default is ⊤; the former scalar default fabricated a
    // rank-0 claim that becomes signature-visible once the dtype resolves (wala/ML#776).
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation retrieves the dtypes of the constituent element at the specified
   *     index by inspecting the {@code output_signature} or the legacy {@code output_types}.
   */
  @Override
  public Set<DType> getDTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    OrdinalSet<InstanceKey> outputSignaturePts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SIGNATURE.getIndex(), Parameters.OUTPUT_SIGNATURE.getName());

    if (outputSignaturePts != null && !outputSignaturePts.isEmpty()) {
      Set<DType> ret = EnumSet.noneOf(DType.class);
      for (InstanceKey ik : outputSignaturePts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            if (fieldIndex != null && fieldIndex == index) {
              FieldReference subscript =
                  FieldReference.findOrCreate(
                      Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
              IField f = builder.getClassHierarchy().resolveField(subscript);
              if (f != null) {
                PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
                if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
                OrdinalSet<InstanceKey> entry =
                    excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
                // An entry whose value the analysis does not know is a dtype it cannot read, not
                // a missing one (wala/ML#989), as `tf.dtypes.string` is in some contexts of a
                // whole-project analysis (wala/ML#1464).
                if (entry == null || entry.isEmpty()) ret.add(DType.UNKNOWN);
                else ret.addAll(this.getDTypesFromDTypeArgument(builder, entry));
              }
            }
          }
        }
      }
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    OrdinalSet<InstanceKey> outputTypesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_TYPES.getIndex(), Parameters.OUTPUT_TYPES.getName());

    if (outputTypesPts != null && !outputTypesPts.isEmpty()) {
      Set<DType> ret = EnumSet.noneOf(DType.class);
      for (InstanceKey ik : outputTypesPts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            if (fieldIndex != null && fieldIndex == index) {
              FieldReference subscript =
                  FieldReference.findOrCreate(
                      Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
              IField f = builder.getClassHierarchy().resolveField(subscript);
              if (f != null) {
                PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
                if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
                OrdinalSet<InstanceKey> entry =
                    excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk));
                // An entry whose value the analysis does not know is a dtype it cannot read, not
                // a missing one (wala/ML#989), as `tf.dtypes.string` is in some contexts of a
                // whole-project analysis (wala/ML#1464).
                if (entry == null || entry.isEmpty()) ret.add(DType.UNKNOWN);
                else ret.addAll(this.getDTypesFromDTypeArgument(builder, entry));
              }
            }
          }
        }
      }
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    return this.getDTypes(builder);
  }

  /**
   * The component a path of selectors reaches within one of the structure arguments, each of which
   * mirrors the element's structure: a dict of dtypes, shapes or specs gives each key's own.
   *
   * @param builder The propagation call graph builder.
   * @param parameter The structure argument.
   * @param path The selectors, outermost first.
   * @return The component's points-to set, or {@code null} when the argument is absent or the path
   *     reaches nothing in it.
   */
  private OrdinalSet<InstanceKey> component(
      PropagationCallGraphBuilder builder, Parameters parameter, List<Object> path) {
    OrdinalSet<InstanceKey> component =
        selectComponent(
            builder,
            this.getArgumentPointsToSet(builder, parameter.getIndex(), parameter.getName()),
            path);
    return component == null || component.isEmpty() ? null : component;
  }

  @Override
  public boolean resolvesPath(PropagationCallGraphBuilder builder, List<Object> path) {
    return this.component(builder, Parameters.OUTPUT_SIGNATURE, path) != null
        || this.component(builder, Parameters.OUTPUT_TYPES, path) != null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The component is a structure when the {@code output_signature}, or else the legacy
   *     {@code output_types}, holds only tuples, dicts and namedtuples there.
   */
  @Override
  public boolean isStructureAt(PropagationCallGraphBuilder builder, List<Object> path) {
    OrdinalSet<InstanceKey> signature = this.component(builder, Parameters.OUTPUT_SIGNATURE, path);
    if (signature != null) return TupleElementProvider.holdsOnlyStructures(builder, signature);
    return TupleElementProvider.holdsOnlyStructures(
        builder, this.component(builder, Parameters.OUTPUT_TYPES, path));
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The length of the literal tuple the {@code output_signature}, or else the legacy
   *     {@code output_types}, holds at the path, as {@link #isStructureAt} reads it.
   */
  @Override
  public OptionalInt declaredArity(PropagationCallGraphBuilder builder, List<Object> path) {
    OrdinalSet<InstanceKey> signature = this.component(builder, Parameters.OUTPUT_SIGNATURE, path);
    if (signature != null) return TupleElementProvider.declaredArityOf(builder, signature);
    return TupleElementProvider.declaredArityOf(
        builder, this.component(builder, Parameters.OUTPUT_TYPES, path));
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A path reaching a spec in the {@code output_signature} gives the spec's shape, and
   *     one reaching an entry of the legacy {@code output_shapes} gives that entry. Without either
   *     the component's shape is unknown, as the runtime treats it.
   */
  @Override
  public Set<List<Dimension<?>>> getShapesForPath(
      PropagationCallGraphBuilder builder, List<Object> path) {
    for (Parameters parameter : List.of(Parameters.OUTPUT_SIGNATURE, Parameters.OUTPUT_SHAPES)) {
      OrdinalSet<InstanceKey> component = this.component(builder, parameter, path);
      if (component == null) continue;
      try {
        return this.getShapesFromShapeArgument(builder, component);
      } catch (IllegalArgumentException e) {
        // An entry that is no shape form: the component's shape is unknown.
        return null;
      }
    }
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A path reaching a spec in the {@code output_signature} gives the spec's dtype, and
   *     one reaching an entry of the legacy {@code output_types} gives that dtype.
   */
  @Override
  public Set<DType> getDTypesForPath(PropagationCallGraphBuilder builder, List<Object> path) {
    for (Parameters parameter : List.of(Parameters.OUTPUT_SIGNATURE, Parameters.OUTPUT_TYPES)) {
      OrdinalSet<InstanceKey> component = this.component(builder, parameter, path);
      if (component == null) continue;
      Set<DType> dtypes = this.getDTypesFromDTypeArgument(builder, component);
      if (dtypes != null && !dtypes.isEmpty()) return dtypes;
    }
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote This implementation retrieves the tensor types of the constituent element at the
   *     specified index by inspecting the {@code output_signature}.
   */
  @Override
  public Set<TensorType> getTensorTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    Set<List<Dimension<?>>> shapes = this.getShapesForIndex(builder, index);
    Set<DType> dTypes = this.getDTypesForIndex(builder, index);
    if (dTypes == null) return null;

    Set<TensorType> ret = HashSetFactory.make();

    // A null shape set is the ⊤ shape (unknown rank), not the absence of a tensor: compose
    // unknown-rank members so a dtype-resolved element with no declared shape still counts
    // (wala/ML#776).
    if (shapes == null) {
      for (DType dtype : dTypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), null));
      return ret;
    }

    for (List<Dimension<?>> dimensionList : shapes)
      for (DType dtype : dTypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), dimensionList));

    return ret;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote For {@code tf.data.Dataset.from_generator}, dtypes are inferred from the {@code
   *     output_signature} or the legacy {@code output_types} arguments.
   */
  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    // A dict-structured element is a dict, no tensor; its keys are read through the path reads.
    if (this.declaresDictElement(builder)) return Collections.emptySet();

    // Strategy 1: Check output_signature.
    // This is the modern way to specify output properties in from_generator.
    OrdinalSet<InstanceKey> outputSignaturePts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_SIGNATURE.getIndex(), Parameters.OUTPUT_SIGNATURE.getName());

    if (outputSignaturePts != null && !outputSignaturePts.isEmpty()) {
      Set<DType> ret = EnumSet.noneOf(DType.class);
      for (InstanceKey ik : outputSignaturePts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        // Case 1.1: Structured signature (tuple or list of specs).
        if (asin != null
            && (asin.concreteType().getReference().equals(tuple)
                || asin.concreteType().getReference().equals(list))) {
          // Extract dtypes from each component and union them.
          // This results in the dataset elements being identified as having any of
          // the dtypes present in the signature.
          OrdinalSet<InstanceKey> objectCatalogPointsToSet =
              excludeClientOnlyCatalogKeys(
                  builder
                      .getPointerAnalysis()
                      .getPointsToSet(
                          ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(asin)));

          for (InstanceKey catalogIK : objectCatalogPointsToSet) {
            Integer fieldIndex = getFieldIndex((ConstantKey<?>) catalogIK);
            FieldReference subscript =
                FieldReference.findOrCreate(
                    Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
            IField f = builder.getClassHierarchy().resolveField(subscript);
            if (f != null) {
              PointerKey pk = builder.getPointerKeyForInstanceField(asin, f);
              if (pk == null) continue; // No key for the None constant's fields (wala/ML#964).
              ret.addAll(
                  this.getDTypesFromDTypeArgument(
                      builder,
                      excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(pk))));
            }
          }
        } else {
          // Case 1.2: Single spec object as signature.
          ret.addAll(this.getDTypesFromDTypeArgument(builder, Collections.singleton(ik)));
        }
      }
      // If we found any dtypes in the output_signature, return them.
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    // Strategy 2: Check output_types (legacy).
    OrdinalSet<InstanceKey> outputTypesPts =
        this.getArgumentPointsToSet(
            builder, Parameters.OUTPUT_TYPES.getIndex(), Parameters.OUTPUT_TYPES.getName());

    if (outputTypesPts != null && !outputTypesPts.isEmpty()) {
      Set<DType> ret = this.getDTypesFromDTypeArgument(builder, outputTypesPts);
      // If we found any dtypes in the output_types, return them.
      if (!ret.isEmpty()) {
        return ret;
      }
    }

    // Default: dtype unknown. `tf.data.Dataset.from_generator` always produces a tensor
    // iterable; the dtype just isn't statically resolvable here. Per the dtype lattice,
    // return `DType.UNKNOWN` (⊤) rather than `emptySet()` (⊥/not-a-tensor), so downstream
    // analysis preserves the "this is a tensor source" signal. See wala/ML#408.
    return EnumSet.of(DType.UNKNOWN);
  }

  /**
   * Whether the element structure this dataset declares is a dict: every allocation passed as
   * {@code output_signature}, or else as the legacy {@code output_types}, is a dict (wala/ML#1088).
   * Such an element is a dict whose values are the tensors, so the element itself is no tensor;
   * each key's value is typed by {@link #getShapesForPath} and {@link #getDTypesForPath}.
   *
   * @param builder The {@link PropagationCallGraphBuilder} providing the pointer analysis.
   * @return {@code true} iff the declaring argument's points-to set is nonempty and holds dicts
   *     only.
   */
  private boolean declaresDictElement(PropagationCallGraphBuilder builder) {
    for (Parameters parameter : List.of(Parameters.OUTPUT_SIGNATURE, Parameters.OUTPUT_TYPES)) {
      OrdinalSet<InstanceKey> pts =
          this.getArgumentPointsToSet(builder, parameter.getIndex(), parameter.getName());
      if (pts == null || pts.isEmpty()) continue;
      for (InstanceKey ik : pts) {
        AllocationSiteInNode asin = getAllocationSiteInNode(ik);
        if (asin == null || !asin.concreteType().getReference().equals(dict)) return false;
      }
      return true;
    }
    return false;
  }
}
