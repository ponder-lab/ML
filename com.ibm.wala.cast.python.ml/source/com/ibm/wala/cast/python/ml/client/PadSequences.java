package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

/**
 * Generator for the Keras utility {@code pad_sequences(sequences, maxlen=None, dtype='int32',
 * padding='pre', truncating='pre', value=0.0)} (<a
 * href="https://github.com/wala/ML/issues/1390">wala/ML#1390</a>), exported as both {@code
 * tf.keras.preprocessing.sequence.pad_sequences} and {@code tf.keras.utils.pad_sequences}. It pads
 * or truncates each sequence in NumPy and returns a NumPy array of shape {@code (len(sequences),
 * maxlen)} followed by the sequences' trailing axes, of {@code dtype}.
 *
 * <p>The count is the length of a {@code sequences} list or tuple whose elements the analysis
 * indexes. {@code maxlen} is the argument's constant value, or, where it is omitted or {@code
 * None}, the longest sequence's length; a {@code maxlen} supplied but not read is unresolved, never
 * the longest length. A count or length the analysis cannot read is an {@link UnresolvedDim}: a
 * NumPy array's extents are fixed run-time integers, never {@code None}. Where a sequence's shape
 * is unknown, or the sequences' trailing axes are not one known list, the result's rank is unknown.
 *
 * @see <a
 *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/utils/pad_sequences">tf.keras.utils.pad_sequences</a>
 */
public class PadSequences extends TensorGenerator {

  /** The positional index of {@code sequences}, after the receiver. */
  private static final int SEQUENCES = 0;

  /** The positional index of {@code maxlen}, after the receiver. */
  private static final int MAXLEN = 1;

  /** The positional index of {@code dtype}, after the receiver. */
  private static final int DTYPE = 2;

  protected PadSequences(PointsToSetVariable source) {
    super(source);
  }

  protected PadSequences(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> sequences =
        this.getArgumentPointsToSet(builder, SEQUENCES, "sequences");
    if (sequences == null || sequences.isEmpty()) return null;

    // The `maxlen` argument's values, or `null` where it is omitted or `None` and the sequences'
    // lengths stand in.
    Set<Dimension<?>> maxlens = this.readMaxlen(builder);

    boolean containers = false;
    boolean others = false;
    for (InstanceKey ik : sequences) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      TypeReference ref = asin == null ? null : asin.concreteType().getReference();
      if (ref != null && (ref.equals(list) || ref.equals(tuple))) containers = true;
      else others = true;
    }
    if (containers && others) return null;
    if (others) return this.arrayShapes(builder, sequences, maxlens);

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (InstanceKey ik : sequences) {
      Set<List<Dimension<?>>> shapes =
          this.containerShapes(builder, getAllocationSiteInNode(ik), maxlens);
      if (shapes == null) return null;
      ret.addAll(shapes);
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * The shapes of padding a NumPy array or tensor of sequences, whose first axis counts them, whose
   * second is their length, and whose remaining axes are each sequence's trailing axes.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param sequences The {@code sequences} argument's points-to set.
   * @param maxlens The {@code maxlen} argument's values, or {@code null} where it is omitted.
   * @return The shapes, or {@code null} where the value's shape does not read or its rank is below
   *     two, so its sequences' trailing axes are not known.
   */
  private Set<List<Dimension<?>>> arrayShapes(
      PropagationCallGraphBuilder builder,
      OrdinalSet<InstanceKey> sequences,
      Set<Dimension<?>> maxlens) {
    Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, sequences);
    if (shapes == null || shapes.isEmpty()) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : shapes) {
      if (shape == null || shape.size() < 2) return null;
      for (Dimension<?> maxlen : maxlens != null ? maxlens : Set.of(shape.get(1))) {
        List<Dimension<?>> padded = new ArrayList<>(shape);
        padded.set(1, maxlen);
        ret.add(padded);
      }
    }
    return ret;
  }

  /**
   * The shapes of padding one list or tuple of sequences.
   *
   * <p>Where the container's elements are indexed by constant fields only, the count is their
   * number, and, with {@code maxlen} omitted, the length is the longest sequence's: given each
   * sequence's possible lengths, exactly those of them at least every sequence's shortest. Where it
   * also holds appended elements, or elements stored at an index the analysis cannot name, the
   * count is unresolved, and so is the omitted {@code maxlen}'s length, as the elements present in
   * a run are not known; those elements are read through the fields their keys name. The trailing
   * axes are every sequence's possible ones; sequences whose trailing axes differ in one run raise
   * instead, so the union is the join.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param container The list or tuple allocation.
   * @param maxlens The {@code maxlen} argument's values, or {@code null} where it is omitted.
   * @return The shapes, or {@code null} where the container holds no sequence the analysis reads,
   *     or a sequence whose shape does not read, so the result's rank is unknown.
   */
  private Set<List<Dimension<?>>> containerShapes(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode container,
      Set<Dimension<?>> maxlens) {
    AstPointerKeyFactory keys = (AstPointerKeyFactory) builder.getPointerKeyFactory();
    // The catalog's keys unfiltered: they are field names, not values, and the client-only filter
    // would drop every integer index beside the scalar-type key of a store at an unread index.
    OrdinalSet<InstanceKey> catalog =
        builder.getPointerAnalysis().getPointsToSet(keys.getPointerKeyForObjectCatalog(container));
    OrdinalSet<InstanceKey> appended = getAppendedContentsPts(builder, container);

    // Each indexed sequence's possible shapes, and whether the count is every index.
    List<Set<List<Dimension<?>>>> indexed = new ArrayList<>();
    List<Set<List<Dimension<?>>>> stored = new ArrayList<>();
    boolean counted = appended == null;
    for (InstanceKey key : catalog) {
      Integer index = key instanceof ConstantKey ? getFieldIndex((ConstantKey<?>) key) : null;
      if (index != null) {
        OrdinalSet<InstanceKey> element = this.elementPointsToSet(builder, container, index);
        if (element == null || element.isEmpty()) return null;
        Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, element);
        if (shapes == null || shapes.isEmpty()) return null;
        indexed.add(shapes);
        continue;
      }
      counted = false;
      // The appended sequences, read below.
      if (key instanceof ConstantKey
          && PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD.equals(
              ((ConstantKey<?>) key).getValue())) continue;
      // A store at an index this read cannot name, such as the scalar-type key of an unread `int`
      // index: its sequence may give the run's trailing axes, so it is read through the fields
      // the key names, and the rank is unknown where none holds a sequence.
      OrdinalSet<InstanceKey> contents = OrdinalSet.empty();
      for (Iterator<PointerKey> it = keys.getPointerKeysForReflectedFieldRead(container, key);
          it.hasNext(); ) {
        OrdinalSet<InstanceKey> values =
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(it.next()));
        if (values != null) contents = OrdinalSet.unify(contents, values);
      }
      if (contents.isEmpty()) return null;
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, contents);
      if (shapes == null || shapes.isEmpty()) return null;
      stored.add(shapes);
    }
    List<Set<List<Dimension<?>>>> sequences = new ArrayList<>(indexed);
    sequences.addAll(stored);
    if (appended != null) {
      Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, appended);
      if (shapes == null || shapes.isEmpty()) return null;
      sequences.add(shapes);
    }
    if (sequences.isEmpty()) return null;

    // Each sequence's possible lengths, and every possible trailing axes.
    List<Set<Dimension<?>>> lengths = new ArrayList<>();
    Set<List<Dimension<?>>> trailing = HashSetFactory.make();
    for (Set<List<Dimension<?>>> shapes : sequences) {
      Set<Dimension<?>> sequenceLengths = HashSetFactory.make();
      for (List<Dimension<?>> shape : shapes) {
        // A sequence is at least rank 1; a scalar cannot be padded.
        if (shape == null || shape.isEmpty()) return null;
        sequenceLengths.add(shape.get(0));
        trailing.add(new ArrayList<>(shape.subList(1, shape.size())));
      }
      lengths.add(sequenceLengths);
    }

    Dimension<?> count = counted ? new NumericDim(indexed.size()) : UnresolvedDim.INSTANCE;
    Set<Dimension<?>> padded =
        maxlens != null ? maxlens : counted ? longest(lengths) : Set.of(UnresolvedDim.INSTANCE);
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (Dimension<?> maxlen : padded)
      for (List<Dimension<?>> rest : trailing) {
        List<Dimension<?>> shape = new ArrayList<>(rest.size() + 2);
        shape.add(count);
        shape.add(maxlen);
        shape.addAll(rest);
        ret.add(shape);
      }
    return ret;
  }

  /**
   * Reads the {@code maxlen} argument.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The argument's possible values, with an {@link UnresolvedDim} for a value the analysis
   *     cannot read; {@code null} where the argument is omitted or every value is {@code None}, so
   *     the sequences' lengths stand in.
   */
  private Set<Dimension<?>> readMaxlen(PropagationCallGraphBuilder builder) {
    boolean present =
        this.isKeywordArgumentPresent(builder, "maxlen")
            || this.getNumberOfPossiblePositionalArguments(builder).stream()
                .anyMatch(n -> n > MAXLEN);
    if (!present) return null;
    OrdinalSet<InstanceKey> pts = this.getArgumentPointsToSet(builder, MAXLEN, "maxlen");
    if (pts == null || pts.isEmpty()) return Set.of(UnresolvedDim.INSTANCE);
    if (allNullConstants(pts)) return null;
    Set<Dimension<?>> ret = HashSetFactory.make();
    for (InstanceKey ik : pts) {
      // A `None` beside other values stands for a length this read does not have, the sequences'
      // own, so it reads as unresolved rather than being dropped, as does a value no `int` holds.
      Object value = ik instanceof ConstantKey ? ((ConstantKey<?>) ik).getValue() : null;
      ret.add(
          (value instanceof Integer || value instanceof Long)
                  && ((Number) value).longValue() == ((Number) value).intValue()
              ? new NumericDim(((Number) value).intValue())
              : UnresolvedDim.INSTANCE);
    }
    return ret;
  }

  /**
   * The longest sequence's possible lengths. Given each sequence's possible lengths, a longest
   * length is one of them that is at least every sequence's shortest: it is some sequence's length,
   * which no sequence can then be shorter than at its shortest, and each such length is the longest
   * where its sequence has it and every other sequence its shortest.
   *
   * @param lengths Each sequence's possible lengths.
   * @return The longest sequence's possible lengths, or {@link UnresolvedDim} alone where any
   *     length is not a number.
   */
  private static Set<Dimension<?>> longest(List<Set<Dimension<?>>> lengths) {
    int floor = Integer.MIN_VALUE;
    for (Set<Dimension<?>> sequence : lengths) {
      int shortest = Integer.MAX_VALUE;
      for (Dimension<?> length : sequence) {
        if (!(length instanceof NumericDim)) return Set.of(UnresolvedDim.INSTANCE);
        shortest = Math.min(shortest, ((NumericDim) length).value());
      }
      floor = Math.max(floor, shortest);
    }
    Set<Dimension<?>> ret = HashSetFactory.make();
    for (Set<Dimension<?>> sequence : lengths)
      for (Dimension<?> length : sequence)
        if (((NumericDim) length).value() >= floor) ret.add(length);
    return ret;
  }

  /**
   * Reads one indexed element of a list or tuple.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param container The list or tuple allocation.
   * @param index The element's index.
   * @return The element's points-to set, or {@code null} where the field does not resolve.
   */
  private OrdinalSet<InstanceKey> elementPointsToSet(
      PropagationCallGraphBuilder builder, AllocationSiteInNode container, int index) {
    FieldReference subscript =
        FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(String.valueOf(index)), Root);
    IField f = builder.getClassHierarchy().resolveField(subscript);
    if (f == null) return null;
    return excludeClientOnlyKeys(
        builder
            .getPointerAnalysis()
            .getPointsToSet(builder.getPointerKeyForInstanceField(container, f)));
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    return this.dTypeApiDefaultOrUnknown(builder, EnumSet.of(DType.INT32));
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
    return DTYPE;
  }

  @Override
  protected String getDTypeParameterName() {
    return "dtype";
  }
}
