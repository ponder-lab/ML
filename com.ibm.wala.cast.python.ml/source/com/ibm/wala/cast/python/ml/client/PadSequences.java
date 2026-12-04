package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.list;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.withoutClientOnlyKeys;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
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
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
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

    // The `maxlen` argument's values, or `null` where it is omitted or `None` and the longest
    // sequence's length stands in.
    Set<Dimension<?>> maxlens = this.readMaxlen(builder);

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (InstanceKey ik : sequences) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin == null) return null;
      TypeReference ref = asin.concreteType().getReference();
      if (!(ref.equals(list) || ref.equals(tuple))) return null;

      OrdinalSet<InstanceKey> catalog =
          withoutClientOnlyKeys(
              pa.getPointsToSet(
                  ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                      .getPointerKeyForObjectCatalog(asin)));
      int count = catalog.size();
      if (count == 0) return null;

      // Each sequence's length, and the trailing axes every sequence shares. A sequence with
      // several
      // possible lengths makes the longest one a choice per combination, so the maximum over all of
      // them could exceed the length the result has; it reads as unresolved instead.
      Set<Dimension<?>> lengths = HashSetFactory.make();
      boolean severalLengths = false;
      Set<List<Dimension<?>>> trailing = HashSetFactory.make();
      for (InstanceKey key : catalog) {
        if (!(key instanceof ConstantKey)) return null;
        Integer index = getFieldIndex((ConstantKey<?>) key);
        if (index == null) return null;
        OrdinalSet<InstanceKey> element = this.elementPointsToSet(builder, asin, index);
        if (element == null || element.isEmpty()) return null;
        Set<List<Dimension<?>>> shapes = this.getShapesOfValue(builder, element);
        if (shapes == null || shapes.isEmpty()) return null;
        Set<Dimension<?>> elementLengths = HashSetFactory.make();
        for (List<Dimension<?>> shape : shapes) {
          // A sequence is at least rank 1; a scalar cannot be padded.
          if (shape == null || shape.isEmpty()) return null;
          elementLengths.add(shape.get(0));
          trailing.add(new ArrayList<>(shape.subList(1, shape.size())));
        }
        if (elementLengths.size() > 1) severalLengths = true;
        lengths.addAll(elementLengths);
      }

      // Every sequence must share its trailing axes at run time, so where they disagree, or several
      // are possible, the analysis cannot say which the result has, and its rank is unknown.
      if (trailing.size() != 1) return null;

      Set<Dimension<?>> padded =
          maxlens != null
              ? maxlens
              : Set.of(severalLengths ? UnresolvedDim.INSTANCE : longest(lengths));
      for (Dimension<?> maxlen : padded)
        for (List<Dimension<?>> rest : trailing) {
          List<Dimension<?>> shape = new ArrayList<>(rest.size() + 2);
          shape.add(new NumericDim(count));
          shape.add(maxlen);
          shape.addAll(rest);
          ret.add(shape);
        }
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * Reads the {@code maxlen} argument.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return The argument's possible values, with an {@link UnresolvedDim} for a value the analysis
   *     cannot read; {@code null} where the argument is omitted or every value is {@code None}, so
   *     the longest sequence's length stands in.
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
      // A `None` beside other values stands for a length this read does not have, the longest
      // sequence's, so it reads as unresolved rather than being dropped.
      Object value = ik instanceof ConstantKey ? ((ConstantKey<?>) ik).getValue() : null;
      ret.add(
          value instanceof Integer || value instanceof Long
              ? new NumericDim(((Number) value).intValue())
              : UnresolvedDim.INSTANCE);
    }
    return ret;
  }

  /**
   * The longest of the sequences' lengths.
   *
   * @param lengths The lengths.
   * @return Their maximum, or an {@link UnresolvedDim} where any is not a number.
   */
  private static Dimension<?> longest(Set<Dimension<?>> lengths) {
    int max = 0;
    for (Dimension<?> length : lengths) {
      if (!(length instanceof NumericDim)) return UnresolvedDim.INSTANCE;
      max = Math.max(max, ((NumericDim) length).value());
    }
    return new NumericDim(max);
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
    return withoutClientOnlyKeys(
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
