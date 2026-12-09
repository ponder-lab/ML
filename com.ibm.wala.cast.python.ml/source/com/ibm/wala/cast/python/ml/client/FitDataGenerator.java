package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATA_PACKAGE_PREFIX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FIT_BATCH_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.FIT_DATA_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.UNPACKED_DATA_TYPE;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.types.PythonTypes;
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
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.OptionalInt;
import java.util.Set;

/**
 * The data a Keras {@code fit}, {@code evaluate} or {@code predict} summary packs for the model's
 * step, and the result of {@code tf.keras.utils.unpack_x_y_sample_weight} (wala/ML#997).
 *
 * <p>Each is a tuple whose components the step reads by constant index ({@code x, y = data}), so
 * this generator is a {@link TupleElementProvider}, and resolves no type of its own, except for a
 * pack whose call passes no targets: Keras then hands the step its inputs alone, unwrapped, so the
 * pack read whole is the batch of its inputs (wala/ML#1360). The pointer analysis already stores
 * the packed values in the allocation's numeric slots and the reads find them there; what the slots
 * cannot carry is a tensor type, because the dataflow seeds invoke results and parameters, not heap
 * stores, so a read of slot {@code i} is typed here from the slot's own values, the way a
 * structured batch tuple is (wala/ML#830).
 *
 * <p>A packed {@code fit(x, y)} has {@code x} in slot 0 and {@code y} in slot 1, and index {@code
 * i} is the type of the batches Keras cuts slot {@code i}'s value into along its first axis
 * (wala/ML#1360), except when {@code x} is a {@code tf.data.Dataset}: Keras then iterates it and
 * the step receives an element, so index {@code i} is the element's component {@code i} when the
 * element is a tuple and the whole element at index 0 otherwise. An unpack result has {@code data}
 * in slot 0, and index {@code i} is {@code data}'s component {@code i} when {@code data} is a tuple
 * (a pack, a dataset element, or a tuple literal) and {@code data} itself at index 0 otherwise,
 * which is what {@code unpack_x_y_sample_weight} returns.
 *
 * <p>An element's component that is itself a structure, as {@code (x, mask)} in a {@code ((x,
 * mask), y)} element, is the tuple or dict of the element's copy (wala/ML#1190), which the step's
 * data points to, so it is no tensor there, and its members are read at longer paths.
 *
 * <p>A pack's slot holds not the value itself but its batches, an allocation whose {@code source}
 * is the value, so that a reader of the step's points-to sets finds the batch, which this generator
 * types too, rather than the whole value (wala/ML#1367). The batches of a value that is no
 * structure are the batches of {@link #batched(Component)}; those of a list, a tuple or a dict are
 * no tensor, and their component {@code i} is the batches of the value's component {@code i}. The
 * pack's own reads look through the batches to the value.
 */
public class FitDataGenerator extends TensorGenerator implements TupleElementProvider {

  /** The allocation whose slots hold the packed values. */
  private final AllocationSiteInNode allocation;

  /** Whether this is an unpack result ({@code true}) or a pack ({@code false}). */
  private final boolean unpack;

  /** Whether this is the batches of a packed value (wala/ML#1367). */
  private final boolean batches;

  /**
   * Constructs the generator for a pack or unpack allocation.
   *
   * @param node The summary node that allocated the data.
   * @param allocation The allocation.
   */
  protected FitDataGenerator(CGNode node, AllocationSiteInNode allocation) {
    super(node);
    this.allocation = allocation;
    this.unpack = UNPACKED_DATA_TYPE.equals(allocation.concreteType().getReference());
    this.batches = FIT_BATCH_TYPE.equals(allocation.concreteType().getReference());
  }

  /**
   * A shallow copy, as {@link TensorGenerator#copy()} replays a memoized dispatch.
   *
   * <p>A shallow copy suffices: its fields are set at construction and never changed.
   */
  @Override
  protected FitDataGenerator clone() throws CloneNotSupportedException {
    return (FitDataGenerator) super.clone();
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The allocation: a {@code fit} summary allocates its pack and the batches of each
   *     value it packs in one node, so the node alone would let one's memoized result replay for
   *     another (wala/ML#830, wala/ML#1367).
   */
  @Override
  protected Object operationDiscriminator() {
    return this.allocation;
  }

  /**
   * Whether this generator describes allocations of the given type.
   *
   * @param type An allocation's type.
   * @return {@code true} iff the type is a pack, the batches of a packed value or an unpack result.
   */
  public static boolean describes(TypeReference type) {
    return FIT_DATA_TYPE.equals(type)
        || FIT_BATCH_TYPE.equals(type)
        || UNPACKED_DATA_TYPE.equals(type);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Component inputs = this.batches ? this.whole(builder) : this.untargetedInputs(builder);
    // The data is otherwise a tuple, not a tensor (⊥).
    if (inputs == null || inputs.dtypes(builder).isEmpty()) return Collections.emptySet();
    return inputs.shapes(builder);
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Component inputs = this.batches ? this.whole(builder) : this.untargetedInputs(builder);
    if (inputs == null) return EnumSet.noneOf(DType.class);
    return inputs.dtypes(builder);
  }

  /**
   * The inputs a step is handed in place of its data, when this is a pack whose call passes no
   * targets and whose inputs are no dataset: Keras then packs the batch of the inputs alone,
   * unwrapped, as {@code tf.keras.utils.pack_x_y_sample_weight} does, so the step's data is that
   * batch, as {@code predict}'s always is (wala/ML#1360). A call whose targets are {@code None}
   * passes none. Inputs that are a list, a tuple or a dict are several inputs, which Keras wraps in
   * a tuple of their own, so the data is then no tensor either.
   *
   * @param builder The builder.
   * @return The batched inputs, or {@code null} when the data is a tuple.
   */
  private Component untargetedInputs(PropagationCallGraphBuilder builder) {
    if (this.unpack || this.batches) return null;
    for (InstanceKey y : this.slot(builder, 1))
      if (!(y instanceof ConstantKey<?> constant && constant.getValue() == null)) return null;
    OrdinalSet<InstanceKey> x = this.slot(builder, 0);
    if (x.isEmpty()) return null;
    for (InstanceKey member : x) {
      AllocationSiteInNode asin = getAllocationSiteInNode(member);
      TypeReference type = asin == null ? null : asin.concreteType().getReference();
      if (isDataset(type) || isStructure(type)) return null;
    }
    return this.batched(this.ofValues(x));
  }

  /**
   * The batches read whole, when these are the batches of a packed value that is no structure:
   * those of the value, cut as {@link #batched(Component)} cuts it (wala/ML#1367).
   *
   * @param builder The builder.
   * @return The batches, or {@code null} when the value is a structure, or there is none.
   */
  private Component whole(PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> source = this.source(builder, this.allocation);
    if (source.isEmpty()) return null;
    for (InstanceKey member : source) {
      AllocationSiteInNode asin = getAllocationSiteInNode(member);
      TypeReference type = asin == null ? null : asin.concreteType().getReference();
      if (isDataset(type) || isStructure(type)) return null;
    }
    return this.batched(this.ofValues(source));
  }

  /** The data has no shape argument; its components are typed from the slots. */
  @Override
  protected int getShapeParameterPosition() {
    return -1;
  }

  @Override
  protected String getShapeParameterName() {
    return null;
  }

  @Override
  protected int getDTypeParameterPosition() {
    return -1;
  }

  @Override
  protected String getDTypeParameterName() {
    return null;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote The data is no tuple where it is the batch of its inputs alone, unwrapped (see {@link
   *     #untargetedInputs(PropagationCallGraphBuilder)}): a step override's subscript of it, as in
   *     {@code data[0]}, reads a row of that batch (wala/ML#1364). A summary's own read of the
   *     pack's slots does not ask this; it reads the slot. The batches of a packed value are a
   *     tuple only where the value is a structure (wala/ML#1367).
   */
  @Override
  public boolean yieldsTuple(PropagationCallGraphBuilder builder) {
    if (this.batches) return this.structures(builder) != null;
    Component inputs = this.untargetedInputs(builder);
    return inputs == null || inputs.dtypes(builder).isEmpty();
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForIndex(PropagationCallGraphBuilder builder, int index) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    boolean unknown = false;
    for (Component component : this.components(builder, List.of(index))) {
      Set<List<Dimension<?>>> shapes = component.shapes(builder);
      if (shapes == null) unknown = true;
      else ret.addAll(shapes);
    }
    return unknown && ret.isEmpty() ? null : ret;
  }

  @Override
  public Set<DType> getDTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (Component component : this.components(builder, List.of(index))) {
      Set<DType> dtypes = component.dtypes(builder);
      if (dtypes != null) ret.addAll(dtypes);
    }
    return ret;
  }

  @Override
  public Set<TensorType> getTensorTypesForIndex(PropagationCallGraphBuilder builder, int index) {
    Set<List<Dimension<?>>> shapes = this.getShapesForIndex(builder, index);
    Set<DType> dtypes = this.getDTypesForIndex(builder, index);
    Set<TensorType> ret = HashSetFactory.make();
    if (shapes == null) {
      for (DType dtype : dtypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), null));
      return ret;
    }
    for (List<Dimension<?>> shape : shapes)
      for (DType dtype : dtypes)
        ret.add(new TensorType(dtype.name().toLowerCase(Locale.ROOT), shape));
    return ret;
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A longer path selects within component {@code path[0]}, which this data reaches only
   *     through a dataset's element or another pack: the step reads {@code inputs, targets = data},
   *     and a model's {@code call} then reads within {@code inputs}, as in {@code x, mask =
   *     inputs}.
   */
  @Override
  public boolean resolvesPath(PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.size() == 1) return TupleElementProvider.super.resolvesPath(builder, path);
    List<Component> components = this.components(builder, path);
    return components != null && !components.isEmpty();
  }

  @Override
  public Set<List<Dimension<?>>> getShapesForPath(
      PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.size() == 1 && path.get(0) instanceof Integer index)
      return this.getShapesForIndex(builder, index);
    List<Component> components = this.components(builder, path);
    if (components == null) return null;
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    boolean unknown = false;
    for (Component component : components) {
      Set<List<Dimension<?>>> shapes = component.shapes(builder);
      if (shapes == null) unknown = true;
      else ret.addAll(shapes);
    }
    return unknown && ret.isEmpty() ? null : ret;
  }

  @Override
  public Set<DType> getDTypesForPath(PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.size() == 1 && path.get(0) instanceof Integer index)
      return this.getDTypesForIndex(builder, index);
    List<Component> components = this.components(builder, path);
    if (components == null) return EnumSet.of(DType.UNKNOWN);
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (Component component : components) {
      Set<DType> dtypes = component.dtypes(builder);
      if (dtypes != null) ret.addAll(dtypes);
    }
    return ret;
  }

  /**
   * The values a read of the given path resolves to, each with the way it is read.
   *
   * @param builder The builder.
   * @param path The selectors, outermost first; never empty.
   * @return The components, or {@code null} when the path is longer than one selector and a member
   *     of the data cannot be followed along it: only a dataset's element and another pack can. One
   *     such member makes the whole read unknown, though the others resolve, where a single index
   *     keeps the members that resolve.
   */
  private List<Component> components(PropagationCallGraphBuilder builder, List<Object> path) {
    if (this.batches) {
      // The batches of a structure's component are those of the component (wala/ML#1367); a
      // longer path is not followed.
      List<AllocationSiteInNode> structures = this.structures(builder);
      if (structures == null) return path.size() == 1 ? List.of() : null;
      if (path.size() > 1) return null;
      List<Component> ret = new ArrayList<>();
      for (AllocationSiteInNode structure : structures) {
        OrdinalSet<InstanceKey> member = this.field(builder, structure, path.get(0));
        if (!member.isEmpty()) ret.add(this.batched(this.ofValues(member)));
      }
      return ret;
    }
    if (!(path.get(0) instanceof Integer index)) return path.size() == 1 ? List.of() : null;
    boolean nested = path.size() > 1;
    List<Component> ret = new ArrayList<>();
    if (this.unpack) {
      // A dataset element read in a loop is the dataset object in the pointer analysis, whose set
      // also carries the object's field values (its method objects, its source tensors); the
      // dataset reading covers the element, and those members are not components of it. A tensor
      // unpacked at the same site as such an element would be read as that element too, an
      // imprecision accepted here, since the field values cannot be told from it by type.
      for (InstanceKey data : this.slot(builder, 0)) {
        AllocationSiteInNode asin = getAllocationSiteInNode(data);
        if (asin != null && isDataset(asin.concreteType().getReference())) {
          Component element =
              this.ofDataset(builder, this.slotVariable(builder, this.allocation, 0), path);
          return element == null ? null : List.of(element);
        }
      }
      for (InstanceKey data : this.slot(builder, 0)) {
        AllocationSiteInNode asin = getAllocationSiteInNode(data);
        TypeReference type = asin == null ? null : asin.concreteType().getReference();
        if (asin != null && describes(type)) {
          FitDataGenerator pack = new FitDataGenerator(asin.getNode(), asin);
          if (nested && !pack.resolvesPath(builder, path)) return null;
          ret.add(this.ofProvider(pack, path));
        } else if (nested) return null;
        else if (asin != null && PythonTypes.tuple.equals(type))
          ret.add(this.ofValues(this.field(builder, asin, index)));
        else if (index == 0) ret.add(this.ofValues(this.singleton(builder, data)));
      }
      return ret;
    }
    // A pack's slot holds the user's `x` as passed, so its members are the callers' own values: a
    // dataset member reads as the element's component through the slot's variable, and every other
    // member contributes its own type at index 0, so a step fed a tensor at one call and a dataset
    // at another, through one site, sees both.
    boolean dataset = false;
    for (InstanceKey x : this.slot(builder, 0)) {
      AllocationSiteInNode asin = getAllocationSiteInNode(x);
      if (asin != null && isDataset(asin.concreteType().getReference())) {
        if (!dataset) {
          Component element =
              this.ofDataset(builder, this.slotVariable(builder, this.allocation, 0), path);
          if (element == null) return null;
          ret.add(element);
        }
        dataset = true;
      } else if (nested) return null;
      else if (index == 0) ret.add(this.batched(this.ofValues(this.singleton(builder, x))));
    }
    if (nested) return ret;
    if (index > 0) {
      // The targets and weights of a tensor-fed call are the pack's own later slots; a dataset-fed
      // call's are the element's components, read above.
      OrdinalSet<InstanceKey> slot = this.slot(builder, index);
      if (!slot.isEmpty()) ret.add(this.batched(this.ofValues(slot)));
    }
    return ret;
  }

  /**
   * A component of a pack that is not a dataset, read as the batches Keras slices it into: an array
   * or a tensor given to {@code fit}, {@code evaluate} or {@code predict} is cut along its first
   * axis into batches of {@code batch_size} rows, the last holding the remainder, and the step is
   * called on each batch, never on the whole value (wala/ML#1360).
   *
   * @param component The component as passed.
   * @return The component as the step receives it.
   */
  private Component batched(Component component) {
    return new Component() {
      @Override
      public Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder b) {
        Set<List<Dimension<?>>> shapes = component.shapes(b);
        if (shapes == null || shapes.isEmpty()) return shapes;
        return batch(
            shapes,
            FitDataGenerator.this.batchSizes(b),
            !FitDataGenerator.this.mayTakeEffect(
                b, FitDataGenerator.this.validationSplitPosition(), VALIDATION_SPLIT));
      }

      @Override
      public Set<DType> dtypes(PropagationCallGraphBuilder b) {
        return component.dtypes(b);
      }
    };
  }

  /**
   * The shapes of the batches values of the given shapes are cut into, as {@link
   * DatasetBatchGenerator} batches a dataset of known size: a full batch where the rows are at
   * least the batch size, and a batch of the remainder where the batch size does not divide them.
   * Where the rows are not known, the remainder is not either, and where the batch size is not
   * known, a batch has an extent of its own that is not known.
   *
   * @param shapes The values' shapes, the rows along the first axis.
   * @param batchSizes The possible batch sizes, or {@code null} when they are not known.
   * @param whole Whether the values are batched whole, rather than split into a training part and a
   *     validation part, each batched on its own, whose rows are not known here.
   * @return The batches' shapes.
   */
  private static Set<List<Dimension<?>>> batch(
      Set<List<Dimension<?>>> shapes, Set<Long> batchSizes, boolean whole) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> shape : shapes) {
      // Keras cannot batch a scalar; it is kept as it is.
      if (shape.isEmpty()) {
        ret.add(shape);
        continue;
      }
      List<Dimension<?>> rest = shape.subList(1, shape.size());
      if (batchSizes == null) {
        ret.add(withRows(new SymbolicDim("?"), rest));
        continue;
      }
      for (long batchSize : batchSizes)
        if (whole && shape.get(0) instanceof NumericDim rows && rows.value() != null) {
          long count = rows.value();
          if (count >= batchSize) ret.add(withRows(new NumericDim((int) batchSize), rest));
          if (count % batchSize != 0)
            ret.add(withRows(new NumericDim((int) (count % batchSize)), rest));
        } else {
          ret.add(withRows(new NumericDim((int) batchSize), rest));
          ret.add(withRows(new SymbolicDim("?"), rest));
        }
    }
    return ret;
  }

  /** A shape of the given rows over the given remaining dimensions. */
  private static List<Dimension<?>> withRows(Dimension<?> rows, List<Dimension<?>> rest) {
    List<Dimension<?>> ret = new ArrayList<>(rest.size() + 1);
    ret.add(rows);
    ret.addAll(rest);
    return ret;
  }

  /** The batch size Keras slices an array or a tensor into when none is given, or {@code None}. */
  private static final long DEFAULT_BATCH_SIZE = 32;

  /**
   * The keyword name of the batch size argument of {@code fit}, {@code evaluate} and {@code
   * predict}.
   */
  private static final String BATCH_SIZE = "batch_size";

  /** The keyword name of the validation split argument of {@code fit}. */
  private static final String VALIDATION_SPLIT = "validation_split";

  /**
   * The batch sizes the call that packed this data gives, {@link #DEFAULT_BATCH_SIZE} where it
   * gives none or {@code None} and no number of steps.
   *
   * @param builder The builder.
   * @return The batch sizes, or {@code null} when they are not known: an argument whose value is
   *     not a constant, or one that may be supplied though no value of it is read, since only an
   *     argument that is surely absent is the default (wala/ML#865).
   */
  private Set<Long> batchSizes(PropagationCallGraphBuilder builder) {
    int position = this.argumentPosition(BATCH_SIZE);
    Set<Long> values;
    try {
      values =
          getPossibleLongValues(
              this.getArgumentPointsToSet(builder, this.getNode(), position, BATCH_SIZE));
    } catch (IllegalStateException e) {
      // A constant that is no number, which Keras rejects.
      return null;
    }
    if (values == null) return null;
    if (values.isEmpty())
      return Boolean.FALSE.equals(
              this.isArgumentSyntacticallySupplied(builder, position, BATCH_SIZE))
          ? this.defaultBatchSizes(builder)
          : null;
    Set<Long> ret = HashSetFactory.make();
    for (Long value : values) {
      if (value != null && value <= 0) return null;
      if (value != null) ret.add(value);
      else {
        Set<Long> defaults = this.defaultBatchSizes(builder);
        if (defaults == null) return null;
        ret.addAll(defaults);
      }
    }
    return ret;
  }

  /**
   * The batch sizes of a call that gives no batch size: {@link #DEFAULT_BATCH_SIZE}, unless the
   * call gives a number of steps, from which Keras derives the batch size as the rows over the
   * steps, rounded up.
   *
   * @param builder The builder.
   * @return The batch sizes, or {@code null} when the call may give a number of steps.
   */
  private Set<Long> defaultBatchSizes(PropagationCallGraphBuilder builder) {
    String steps = this.stepsName();
    return this.mayTakeEffect(builder, this.argumentPosition(steps), steps)
        ? null
        : Set.of(DEFAULT_BATCH_SIZE);
  }

  /**
   * Whether the call that packed this data may give the argument a value that takes effect: one
   * other than {@code None} or zero, which Keras reads as none.
   *
   * @param builder The builder.
   * @param position The argument's position, or {@code -1} when the call has no such argument.
   * @param name The argument's keyword name.
   * @return {@code false} iff the argument is surely absent, {@code None} or zero.
   */
  private boolean mayTakeEffect(PropagationCallGraphBuilder builder, int position, String name) {
    if (position < 0) return false;
    OrdinalSet<InstanceKey> values =
        this.getArgumentPointsToSet(builder, this.getNode(), position, name);
    if (values == null || values.isEmpty())
      return !Boolean.FALSE.equals(this.isArgumentSyntacticallySupplied(builder, position, name));
    for (InstanceKey value : values)
      if (!(value instanceof ConstantKey<?> constant
          && (constant.getValue() == null
              || constant.getValue() instanceof Number number && number.doubleValue() == 0)))
        return true;
    return false;
  }

  /** The keyword name of the number of steps of the Keras method that packed this data. */
  private String stepsName() {
    return this.method().equals("fit") ? "steps_per_epoch" : "steps";
  }

  /** The position of {@code fit}'s validation split, or {@code -1} for another method. */
  private int validationSplitPosition() {
    return this.argumentPosition(VALIDATION_SPLIT);
  }

  /**
   * The position of an argument among the arguments of the summary that packed this data, whose
   * node is the {@code do} method of a class per Keras method, with {@code x} at position 1.
   *
   * @param name The argument's keyword name.
   * @return The position, or {@code -1} when the packing method has no such argument.
   */
  private int argumentPosition(String name) {
    return switch (this.method() + "." + name) {
      case "fit.batch_size", "evaluate.batch_size" -> 3;
      case "predict.batch_size" -> 2;
      case "fit.validation_split" -> 7;
      case "fit.steps_per_epoch" -> 13;
      case "evaluate.steps" -> 6;
      case "predict.steps" -> 4;
      default -> -1;
    };
  }

  /** The name of the Keras method whose summary packed this data. */
  private String method() {
    String summary = this.getNode().getMethod().getDeclaringClass().getName().toString();
    return summary.substring(summary.lastIndexOf('/') + 1);
  }

  /**
   * The points-to variable of an allocation's numeric slot, or {@code null} if it has none. A
   * pack's slot holding the batches of a value is read through them, as the value's own variable
   * (wala/ML#1367).
   */
  private PointsToSetVariable slotVariable(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin, int index) {
    IField f = this.slotField(builder, index);
    if (f == null) return null;
    PointerKey key = builder.getPointerKeyForInstanceField(asin, f);
    if (builder.getPropagationSystem().isImplicit(key)) return null;
    AllocationSiteInNode batches = null;
    for (InstanceKey member :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key))) {
      AllocationSiteInNode held = getAllocationSiteInNode(member);
      if (held == null || !FIT_BATCH_TYPE.equals(held.concreteType().getReference())) {
        batches = null;
        break;
      }
      if (batches == null) batches = held;
      else if (!batches.equals(held)) {
        batches = null;
        break;
      }
    }
    if (batches != null) {
      IField source = this.namedField(builder, SOURCE);
      if (source == null) return null;
      key = builder.getPointerKeyForInstanceField(batches, source);
      if (builder.getPropagationSystem().isImplicit(key)) return null;
    }
    return builder.getPropagationSystem().findOrCreatePointsToSet(key);
  }

  /** The field of the batches of a packed value that holds the value (wala/ML#1367). */
  private static final String SOURCE = "source";

  /**
   * The values the batches of a packed value are cut from (wala/ML#1367).
   *
   * @param builder The builder.
   * @param batches The batches' allocation.
   * @return The points-to set of its {@code source}, empty when it has none.
   */
  private OrdinalSet<InstanceKey> source(
      PropagationCallGraphBuilder builder, AllocationSiteInNode batches) {
    return this.field(builder, batches, SOURCE);
  }

  /**
   * The structures, lists, tuples or dicts, the batches of a packed value are cut from, as Keras
   * cuts each of their components (wala/ML#1367).
   *
   * @param builder The builder.
   * @return The structures, or {@code null} when the value is none.
   */
  private List<AllocationSiteInNode> structures(PropagationCallGraphBuilder builder) {
    List<AllocationSiteInNode> ret = new ArrayList<>();
    for (InstanceKey member : this.source(builder, this.allocation)) {
      AllocationSiteInNode asin = getAllocationSiteInNode(member);
      if (asin != null && isStructure(asin.concreteType().getReference())) ret.add(asin);
    }
    return ret.isEmpty() ? null : ret;
  }

  /** The {@code Root} field of a numeric slot, or {@code null} if the hierarchy has none. */
  private IField slotField(PropagationCallGraphBuilder builder, int index) {
    return this.namedField(builder, Integer.toString(index));
  }

  /** The {@code Root} field of the given name, or {@code null} if the hierarchy has none. */
  private IField namedField(PropagationCallGraphBuilder builder, String name) {
    return builder
        .getClassHierarchy()
        .resolveField(
            FieldReference.findOrCreate(
                PythonTypes.Root, findOrCreateAsciiAtom(name), PythonTypes.Root));
  }

  /**
   * The points-to set of this allocation's numeric slot. The batches of a value a pack's slot holds
   * are read as the value (wala/ML#1367).
   */
  private OrdinalSet<InstanceKey> slot(PropagationCallGraphBuilder builder, int index) {
    OrdinalSet<InstanceKey> slot = this.field(builder, this.allocation, index);
    if (this.unpack) return slot;
    OrdinalSet<InstanceKey> ret = OrdinalSet.empty();
    for (InstanceKey member : slot) {
      AllocationSiteInNode asin = getAllocationSiteInNode(member);
      ret =
          OrdinalSet.unify(
              ret,
              asin != null && FIT_BATCH_TYPE.equals(asin.concreteType().getReference())
                  ? this.source(builder, asin)
                  : this.singleton(builder, member));
    }
    return ret;
  }

  /**
   * The points-to set of an allocation's field of the given key, a number or a name, empty when the
   * field does not resolve.
   */
  private OrdinalSet<InstanceKey> field(
      PropagationCallGraphBuilder builder, AllocationSiteInNode asin, Object key) {
    IField f = this.namedField(builder, key.toString());
    if (f == null) return OrdinalSet.empty();
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(builder.getPointerKeyForInstanceField(asin, f)));
    return pts == null ? OrdinalSet.empty() : pts;
  }

  /** A one-member points-to set over the builder's instance key numbering. */
  private OrdinalSet<InstanceKey> singleton(PropagationCallGraphBuilder builder, InstanceKey key) {
    return OrdinalSet.toOrdinalSet(
        Collections.singleton(key), builder.getPointerAnalysis().getInstanceKeyMapping());
  }

  private static boolean isDataset(TypeReference type) {
    return type != null && type.getName().toString().startsWith(DATA_PACKAGE_PREFIX);
  }

  /** Whether a type is a list, a tuple or a dict, which Keras reads as several inputs. */
  private static boolean isStructure(TypeReference type) {
    return PythonTypes.list.equals(type)
        || PythonTypes.tuple.equals(type)
        || PythonTypes.dict.equals(type);
  }

  /** One way a component is read. */
  private interface Component {
    Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder builder);

    Set<DType> dtypes(PropagationCallGraphBuilder builder);
  }

  /**
   * The generators of the datasets a slot is filled from.
   *
   * @param builder The builder.
   * @param slot The slot's variable, possibly {@code null}.
   * @return The creators' generators, unwrapped to the datasets', or {@code null} unless the walk
   *     reaches a creator other than the slot itself and each is a dataset yielding a tuple
   *     element.
   */
  private static List<TensorGenerator> datasetCreators(
      PropagationCallGraphBuilder builder, PointsToSetVariable slot) {
    if (slot == null) return null;
    Set<PointsToSetVariable> creators = TensorGeneratorFactory.findCreators(slot, builder);
    if (creators.isEmpty() || creators.contains(slot)) return null;
    List<TensorGenerator> ret = new ArrayList<>();
    for (PointsToSetVariable creator : creators) {
      TensorGenerator part;
      try {
        part = TensorGeneratorFactory.getGenerator(creator, builder);
      } catch (IllegalArgumentException e) {
        return null;
      }
      while (part instanceof DelegatingTensorGenerator dtg) {
        TensorGenerator next = dtg.getUnderlying();
        if (next == null || next == part) break;
        part = next;
      }
      if (!(part instanceof TupleElementProvider tep && tep.yieldsTuple(builder))) return null;
      ret.add(part);
    }
    return ret;
  }

  /**
   * The datasets the given ones are, with each transformation whose receiver may be several
   * datasets applied to each of them on its own ({@link DatasetGenerator#overReceiver}), through a
   * chain of such transformations, so that {@code (a if flag else b).shuffle(4).batch(2)} is the
   * batch of the shuffle of {@code a} and that of {@code b}: the join of both, never the first
   * (wala/ML#1009).
   *
   * @param builder The builder.
   * @param generators The datasets' generators.
   * @return The spread datasets, each yielding a tuple element, or {@code null} when none of the
   *     given ones is several, or when a spread one yields no tuple element or a chain is cyclic or
   *     deeper than {@link DatasetGenerator#SPREAD_DEPTH}, which the given reading keeps.
   */
  private static List<TensorGenerator> spreadOverReceivers(
      PropagationCallGraphBuilder builder, List<TensorGenerator> generators) {
    List<TensorGenerator> ret = new ArrayList<>();
    boolean spread = false;
    for (TensorGenerator generator : generators) {
      List<TensorGenerator> parts = DatasetGenerator.spread(builder, generator, new ArrayList<>());
      if (parts == null) return null;
      if (parts.size() != 1 || parts.get(0) != generator) spread = true;
      for (TensorGenerator part : parts)
        if (!(part instanceof TupleElementProvider tep && tep.yieldsTuple(builder))) return null;
        else if (!ret.contains(part)) ret.add(part);
    }
    return spread && ret.size() > 1 ? ret : null;
  }

  /**
   * The union of components: unknown when one is unknown and no other contributes.
   *
   * @param components The components.
   * @return The union.
   */
  private static Component union(List<Component> components) {
    return new Component() {
      @Override
      public Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder b) {
        Set<List<Dimension<?>>> ret = HashSetFactory.make();
        boolean unknown = false;
        for (Component component : components) {
          Set<List<Dimension<?>>> shapes = component.shapes(b);
          if (shapes == null) unknown = true;
          else ret.addAll(shapes);
        }
        return unknown && ret.isEmpty() ? null : ret;
      }

      @Override
      public Set<DType> dtypes(PropagationCallGraphBuilder b) {
        Set<DType> ret = EnumSet.noneOf(DType.class);
        for (Component component : components) {
          Set<DType> dtypes = component.dtypes(b);
          if (dtypes != null) ret.addAll(dtypes);
        }
        return ret;
      }
    };
  }

  /** A provider's component at the path. */
  private Component ofProvider(TupleElementProvider provider, List<Object> path) {
    return new Component() {
      @Override
      public Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder b) {
        return path.size() == 1
            ? provider.getShapesForIndex(b, (Integer) path.get(0))
            : provider.getShapesForPath(b, path);
      }

      @Override
      public Set<DType> dtypes(PropagationCallGraphBuilder b) {
        return path.size() == 1
            ? provider.getDTypesForIndex(b, (Integer) path.get(0))
            : provider.getDTypesForPath(b, path);
      }
    };
  }

  /**
   * A dataset's element component, read through the dataset generator the factory resolves for the
   * slot's variable, so a transformation chain resolves as it does for user code: the element's
   * tuple component at the index when the element is a tuple, the whole element at index 0
   * otherwise, and no tensor at any other index. A longer path selects within the element's
   * component, and reaches it only when the element's structure has it.
   *
   * @return The component, or {@code null} for a longer path the element does not resolve.
   */
  private Component ofDataset(
      PropagationCallGraphBuilder builder, PointsToSetVariable slot, List<Object> path) {
    int index = (Integer) path.get(0);
    Dataset dataset = dataset(builder, slot);
    TensorGenerator generator = dataset.generator();
    List<TensorGenerator> parts = dataset.parts();
    if (generator instanceof TupleElementProvider tep && tep.yieldsTuple(builder)) {
      if (path.size() > 1 && !tep.resolvesPath(builder, path)) return null;
      // Several joined datasets read their component each on its own.
      if (parts != null) {
        List<Component> components = new ArrayList<>();
        for (TensorGenerator part : parts)
          components.add(this.ofProvider((TupleElementProvider) part, path));
        return union(components);
      }
      return this.ofProvider(tep, path);
    }
    if (path.size() > 1) return null;
    TensorGenerator element = generator;
    return new Component() {
      @Override
      public Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder b) {
        if (index != 0 || element == null) return Collections.emptySet();
        return element.getShapes(b);
      }

      @Override
      public Set<DType> dtypes(PropagationCallGraphBuilder b) {
        if (index != 0 || element == null) return EnumSet.noneOf(DType.class);
        return element.getDTypes(b);
      }
    };
  }

  /**
   * The dataset a slot's variable holds, read as {@link #ofDataset} reads it.
   *
   * @param generator The dataset's generator, or a join of the slot's datasets.
   * @param parts The slot's datasets when there are several, or {@code null}.
   */
  private record Dataset(TensorGenerator generator, List<TensorGenerator> parts) {}

  /**
   * The dataset a slot's variable holds: the generator the factory resolves for it, unwrapped to
   * the dataset's own, or the slot's creators read in their own frame.
   *
   * @param builder The builder.
   * @param slot The slot's variable, possibly {@code null}.
   * @return The dataset.
   */
  private static Dataset dataset(PropagationCallGraphBuilder builder, PointsToSetVariable slot) {
    TensorGenerator generator = null;
    if (slot != null)
      try {
        generator = TensorGeneratorFactory.getGenerator(slot, builder);
      } catch (IllegalArgumentException e) {
        generator = null;
      }
    // A dataset element read in a loop resolves to an element generator delegating to its dataset;
    // unwrap to the dataset's own generator, as the factory does before its tuple-element dispatch.
    // A pass-through transformation's generator (`shuffle`, `prefetch`, ...) needs no unwrapping:
    // it
    // forwards every provider read to its receiver itself.
    while (generator instanceof DelegatingTensorGenerator dtg) {
      TensorGenerator next = dtg.getUnderlying();
      if (next == null || next == generator) break;
      generator = next;
    }
    // The slot's creators, the datasets the user's code may have passed, read the slot in its own
    // frame: a `fit` whose dataset is chosen as `a if flag else b` has, in a frame where the choice
    // is known, the chosen dataset as its one creator, which the factory's generator for the slot
    // may not be. Where the choice is either, the slot has a creator per dataset, and its element
    // is their join.
    List<TensorGenerator> parts = datasetCreators(builder, slot);
    // A transformation of a dataset that is itself either of several, as `(a if flag else
    // b).batch(2)`, is the slot's one creator, and its reads forward to one of its receiver's
    // datasets; applied to each of them on its own, it is a part of the join like a creator.
    List<TensorGenerator> spread =
        spreadOverReceivers(
            builder, parts != null ? parts : generator == null ? List.of() : List.of(generator));
    if (spread != null) parts = spread;
    if (parts != null && parts.size() == 1) {
      generator = parts.get(0);
      parts = null;
    } else if (parts != null) generator = new DatasetCreatorJoin(slot, parts);
    return new Dataset(generator, parts);
  }

  /**
   * {@inheritDoc}
   *
   * @implNote A dataset fed to the step declares the structure of its element: the selector picks
   *     the element's component, the inputs at {@code 0}, and the rest of the path is the
   *     dataset's. Datasets that the slot may hold either of must declare one length. A tensor fed
   *     to the step declares none.
   */
  @Override
  public OptionalInt declaredArity(PropagationCallGraphBuilder builder, List<Object> path) {
    if (path.isEmpty() || !(path.get(0) instanceof Integer)) return OptionalInt.empty();
    for (InstanceKey x : this.slot(builder, 0)) {
      AllocationSiteInNode asin = getAllocationSiteInNode(x);
      if (asin == null || !isDataset(asin.concreteType().getReference()))
        return OptionalInt.empty();
    }
    Dataset dataset = dataset(builder, this.slotVariable(builder, this.allocation, 0));
    List<TensorGenerator> providers =
        dataset.parts() != null ? dataset.parts() : Collections.singletonList(dataset.generator());
    int ret = -1;
    for (TensorGenerator provider : providers) {
      if (!(provider instanceof TupleElementProvider tep) || !tep.yieldsTuple(builder))
        return OptionalInt.empty();
      OptionalInt arity = tep.declaredArity(builder, path);
      if (arity.isEmpty() || (ret >= 0 && ret != arity.getAsInt())) return OptionalInt.empty();
      ret = arity.getAsInt();
    }
    return ret < 0 ? OptionalInt.empty() : OptionalInt.of(ret);
  }

  /** The values' own types. */
  private Component ofValues(OrdinalSet<InstanceKey> values) {
    return new Component() {
      @Override
      public Set<List<Dimension<?>>> shapes(PropagationCallGraphBuilder b) {
        if (values == null || values.isEmpty()) return Collections.emptySet();
        return FitDataGenerator.this.getShapesOfValue(b, values);
      }

      @Override
      public Set<DType> dtypes(PropagationCallGraphBuilder b) {
        if (values == null || values.isEmpty()) return EnumSet.noneOf(DType.class);
        return FitDataGenerator.this.getDTypesOfValue(b, values);
      }
    };
  }
}
