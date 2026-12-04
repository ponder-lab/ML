package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.types.PythonTypes.ELLIPSIS;
import static com.ibm.wala.cast.python.types.PythonTypes.Root;
import static com.ibm.wala.cast.python.types.PythonTypes.tuple;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyCatalogKeys;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode;
import static com.ibm.wala.core.util.strings.Atom.findOrCreateAsciiAtom;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * Modeling of numpy-style ndarray subscript for the special case of ellipsis + newaxis patterns
 * that add dimensions without removing any (e.g., {@code x[..., None]}, {@code x[None, ...]},
 * {@code x[None]}).
 *
 * <p>Only the dimension-adding subset of subscript semantics is modeled here. Subscripts that
 * consume dimensions (integer indices, slices, boolean masks) are left unhandled &mdash; this class
 * returns {@code null} (⊤ unknown shape) for those cases so downstream analyses can fall through to
 * existing behavior.
 *
 * <p>Ellipsis is distinguished from {@code None} via the {@code PythonTypes.ELLIPSIS} sentinel
 * emitted by the parser's {@code visitEllipsis}. Without that distinction the analysis would be
 * unable to tell {@code x[..., None]} from {@code x[None, None]} (see wala/ML#356).
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class NdarraySubscriptOperation extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(NdarraySubscriptOperation.class.getName());

  /**
   * {@inheritDoc}
   *
   * @implNote The anchoring source's pointer key: two different subscripts of the same kind in one
   *     function are different operations, and the class-plus-method comparison alone would cut the
   *     inner subscript of a chain (e.g., {@code a = x[:, 0]; b = a[:2]}) as false self-recursion,
   *     dropping its resolution to the receiver-aliased points-to union — the wala/ML#825 symptom
   *     one hop in. A genuine self-read still matches on its own key.
   */
  @Override
  protected Object operationDiscriminator() {
    return this.getSource() != null ? this.getSource().getPointerKey() : null;
  }

  protected NdarraySubscriptOperation(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Checks whether {@code source}'s defining instruction is a {@link PythonPropertyRead} whose
   * member ref is a tuple allocation that contains only ellipsis and {@code None} elements (i.e., a
   * dim-adding subscript). Callers use this to decide whether to dispatch to this generator.
   *
   * <p>Why the predicate is necessary even after the wala/WALA#1889 / wala/ML#401 work closes the
   * implicit-PTS gaps: the factory's default dispatch for a {@link PythonPropertyRead} that isn't a
   * method-field lookup is {@link TensorElementGenerator}, which peels the first dimension (correct
   * for iteration-element access like {@code for elt in x: ... elt[0]}, but **wrong** for
   * dim-adding patterns like {@code x[..., None]}). Class-type dispatch keyed on the callee's
   * declaring class does not apply here, because a {@code PythonPropertyRead} has no callee &mdash;
   * it is a direct SSA instruction, not an invoke. Some discriminator must pick between "peel first
   * dim" and "add new axis" semantics based on the subscript pattern, and this predicate is that
   * discriminator. The {@code ellipsis} / {@code None}-tuple extraction in {@link
   * #extractSubscriptFields} is the pattern match; class-type dispatch on a synthetic "newaxis
   * subscript" class, or pushing the discrimination into {@code TensorElementGenerator} itself,
   * would be alternatives but would require CAst-translator or XML changes. See wala/ML#402 for the
   * broader cleanup plan.
   *
   * @param source The {@link PointsToSetVariable} whose defining instruction is being inspected.
   * @param builder The propagation call graph builder used to resolve the subscript's member ref.
   * @return {@code true} if this generator's modeling applies to {@code source}, {@code false}
   *     otherwise.
   */
  public static boolean isApplicable(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    PythonPropertyRead propRead = getPropertyRead(source);
    if (propRead == null) return false;
    CGNode node = ((LocalPointerKey) source.getPointerKey()).getNode();
    List<SubscriptField> fields = extractSubscriptFields(propRead, node, builder);
    boolean applies = fields != null && !fields.isEmpty();
    LOGGER.fine(
        () ->
            "isApplicable: source="
                + describe(source)
                + " propRead="
                + propRead
                + " fields="
                + fields
                + " applies="
                + applies);
    return applies;
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    PythonPropertyRead propRead = getPropertyRead(source);
    if (propRead == null) return null;

    List<SubscriptField> fields = extractSubscriptFields(propRead, getNode(), builder);
    if (fields == null) {
      LOGGER.fine(
          () -> "NdarraySubscriptOperation: unsupported subscript pattern for " + describe(source));
      return null;
    }

    int objRef = propRead.getObjectRef();
    // The SSA-chain variant, not the plain read: the receiver may be a tuple-unpack read of a
    // value with no allocation (a destructured elementwise result, `x, y = a / 255.0, ...`), which
    // only the chain walk's tuple-field peel resolves (wala/ML#396).
    Set<List<Dimension<?>>> receiverShapes;
    try {
      receiverShapes = getShapes(builder, getNode(), objRef);
    } catch (IllegalArgumentException e) {
      LOGGER.fine(
          () -> "NdarraySubscriptOperation: receiver vn=" + objRef + " unresolved: " + e + ".");
      return null;
    }
    LOGGER.fine(
        () -> "NdarraySubscriptOperation: receiver vn=" + objRef + " shapes=" + receiverShapes);
    if (receiverShapes == null || receiverShapes.isEmpty()) return null;

    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (List<Dimension<?>> receiverShape : receiverShapes) {
      List<Dimension<?>> outputShape = applySubscript(receiverShape, fields);
      if (outputShape == null) return null;
      ret.add(outputShape);
    }
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    PythonPropertyRead propRead = getPropertyRead(source);
    if (propRead == null) return null;
    int objRef = propRead.getObjectRef();
    Set<DType> ret = getDTypes(builder, objRef);
    return ret.isEmpty() ? null : ret;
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

  /**
   * Applies the parsed subscript pattern to the input shape. Returns {@code null} for patterns that
   * consume existing dimensions (not in scope for this generator).
   *
   * <p>Semantics (matching numpy):
   *
   * <ul>
   *   <li>{@code None} (newaxis) at position p inserts a size-1 dim at p in the output.
   *   <li>{@code ...} (ellipsis) expands to fill the remaining unconsumed input dims at its
   *       position.
   *   <li>If no ellipsis is present, one is implicitly appended (i.e., {@code x[None]} behaves like
   *       {@code x[None, ...]}).
   * </ul>
   *
   * @param input The receiver's shape dims, in order.
   * @param fields The parsed subscript tuple elements, in order.
   * @return The output shape dims, or {@code null} if the subscript contains a dimension-consuming
   *     element (more than one ellipsis, or any shape not handled by this generator).
   */
  private static List<Dimension<?>> applySubscript(
      List<Dimension<?>> input, List<SubscriptField> fields) {
    int ellipsisCount = 0;
    for (SubscriptField f : fields) if (f == SubscriptField.ELLIPSIS) ellipsisCount++;
    if (ellipsisCount > 1) return null;

    List<Dimension<?>> out = new ArrayList<>();
    boolean ellipsisSeen = false;
    for (SubscriptField f : fields) {
      switch (f) {
        case ELLIPSIS:
          out.addAll(input);
          ellipsisSeen = true;
          break;
        case NEWAXIS:
          out.add(new NumericDim(1));
          break;
      }
    }
    if (!ellipsisSeen) {
      // Implicit trailing ellipsis: append any remaining input dims.
      out.addAll(input);
    }
    return out;
  }

  /**
   * Extracts the subscript tuple's fields if they are all ellipsis or {@code None}. Returns {@code
   * null} if the subscript contains anything else (integer index, slice, etc.), signaling that this
   * generator does not apply.
   *
   * @param propRead The subscript's {@link PythonPropertyRead} instruction.
   * @param node The {@link CGNode} containing {@code propRead}.
   * @param builder The propagation call graph builder used to resolve the subscript's member ref.
   * @return The parsed subscript tuple elements in order, or {@code null} if any element is
   *     unsupported (integer index, slice, variable, etc.).
   */
  private static List<SubscriptField> extractSubscriptFields(
      PythonPropertyRead propRead, CGNode node, PropagationCallGraphBuilder builder) {
    int memberVn = propRead.getMemberRef();
    PointerKey memberKey =
        builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, memberVn);
    OrdinalSet<InstanceKey> memberPts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey));

    AllocationSiteInNode tupleAsin = null;
    for (InstanceKey ik : memberPts) {
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin != null && asin.concreteType().getReference().equals(tuple)) {
        tupleAsin = asin;
        break;
      }
    }
    if (tupleAsin == null) {
      StringBuilder ptsDesc = new StringBuilder();
      for (InstanceKey ik : memberPts) {
        ptsDesc.append(" ").append(ik.getClass().getSimpleName());
        AllocationSiteInNode a = getAllocationSiteInNode(ik);
        if (a != null) ptsDesc.append("@").append(a.concreteType().getReference().getName());
      }
      LOGGER.fine(
          () ->
              "extractSubscriptFields: memberVn="
                  + memberVn
                  + " no tuple alloc in PTS (size="
                  + memberPts.size()
                  + ") — pts-kinds:"
                  + ptsDesc);
      return null;
    }

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    AstPointerKeyFactory pkf = (AstPointerKeyFactory) builder.getPointerKeyFactory();
    OrdinalSet<InstanceKey> catalog =
        excludeClientOnlyCatalogKeys(
            pa.getPointsToSet(pkf.getPointerKeyForObjectCatalog(tupleAsin)));
    int fieldCount = catalog.size();
    if (fieldCount == 0) return null;

    // The tuple's fields are indexed by name "0", "1", ...; we need them in order.
    List<SubscriptField> out = new ArrayList<>(fieldCount);
    for (int i = 0; i < fieldCount; i++) out.add(null);

    for (InstanceKey catalogIK : catalog) {
      ConstantKey<?> ck = (ConstantKey<?>) catalogIK;
      Integer fieldIndex = getFieldIndex(ck);
      if (fieldIndex == null || fieldIndex < 0 || fieldIndex >= fieldCount) return null;

      FieldReference subscriptField =
          FieldReference.findOrCreate(Root, findOrCreateAsciiAtom(fieldIndex.toString()), Root);
      IField f = builder.getClassHierarchy().resolveField(subscriptField);
      if (f == null) return null;

      PointerKey fieldPk = builder.getPointerKeyForInstanceField(tupleAsin, f);
      OrdinalSet<InstanceKey> fieldPts = excludeClientOnlyKeys(pa.getPointsToSet(fieldPk));

      SubscriptField classified = classifyField(fieldPts);
      if (classified == null) return null; // unsupported element
      out.set(fieldIndex, classified);
    }
    for (SubscriptField f : out) if (f == null) return null;
    return out;
  }

  /**
   * Classifies a single subscript tuple element as ellipsis, newaxis ({@code None} or {@code
   * tf.newaxis}), or an unsupported value (integer index, slice, variable, etc.).
   *
   * <p>Recognises {@code tf.newaxis} via its modeled type {@link TensorFlowTypes#NEWAXIS} (see
   * {@code tensorflow.xml}'s {@code <new def="newaxis" class="Ltensorflow/newaxis">}). At Python
   * runtime {@code tf.newaxis is None}, but WALA sees it as an attribute-access result with a
   * synthetic allocation rather than a {@code ConstantKey<null>} — hence the separate branch.
   *
   * @param pts The points-to set of the tuple element being classified.
   * @return {@link SubscriptField#ELLIPSIS} or {@link SubscriptField#NEWAXIS} for a supported
   *     value; {@code null} if the element is empty, non-constant, or any other unsupported value.
   */
  private static SubscriptField classifyField(OrdinalSet<InstanceKey> pts) {
    if (pts.isEmpty()) return null; // empty PTS is not None; unknown value
    boolean sawEllipsis = false;
    boolean sawNone = false;
    for (InstanceKey ik : pts) {
      if (ik instanceof ConstantKey) {
        Object v = ((ConstantKey<?>) ik).getValue();
        if (ELLIPSIS.equals(v)) {
          sawEllipsis = true;
          continue;
        }
        if (v == null) {
          sawNone = true;
          continue;
        }
        return null; // integer index, string, etc. — not supported
      }
      // Non-constant InstanceKey: accept it only if it's the modeled `tf.newaxis` allocation.
      AllocationSiteInNode asin = getAllocationSiteInNode(ik);
      if (asin != null && asin.concreteType().getReference().equals(TensorFlowTypes.NEWAXIS)) {
        sawNone = true;
        continue;
      }
      return null; // unknown non-constant — bail
    }
    if (sawEllipsis && sawNone) return null; // ambiguous; bail
    if (sawEllipsis) return SubscriptField.ELLIPSIS;
    if (sawNone) return SubscriptField.NEWAXIS;
    return null;
  }

  /**
   * Returns the {@link PythonPropertyRead} that defines {@code source}'s value number.
   *
   * @param source The {@link PointsToSetVariable} whose defining instruction is being inspected.
   * @return The defining {@link PythonPropertyRead}, or {@code null} if {@code source} isn't a
   *     {@link LocalPointerKey} or its defining instruction isn't a property read.
   */
  private static PythonPropertyRead getPropertyRead(PointsToSetVariable source) {
    if (!(source.getPointerKey() instanceof LocalPointerKey)) return null;
    LocalPointerKey lpk = (LocalPointerKey) source.getPointerKey();
    SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
    return def instanceof PythonPropertyRead ? (PythonPropertyRead) def : null;
  }

  private enum SubscriptField {
    ELLIPSIS,
    NEWAXIS
  }

  /**
   * Returns the producing library of the modeled value: an ndarray subscript, so the value is an
   * ndarray (wala/ML#724).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @return {@link TensorOrigin#NUMPY}, singleton.
   */
  @Override
  protected Set<TensorOrigin> getOrigins(PropagationCallGraphBuilder builder) {
    return EnumSet.of(TensorOrigin.NUMPY);
  }
}
