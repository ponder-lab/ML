package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_ARRAY_READ;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_ARRAY_READS;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_ARRAY_STACK;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;

import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.intset.OrdinalSet;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;

/**
 * A generator for the tensors a {@code tf.TensorArray} gives back: {@code stack}, {@code read},
 * {@code gather} and {@code concat}. Each has the dtype the array was built with. A {@code stack}
 * has the array's size as its leading dimension and the array's element shape after it, and a
 * {@code read} has the element shape (<a
 * href="https://github.com/wala/ML/issues/1035">wala/ML#1035</a>). Without a declared element
 * shape, or for {@code gather} and {@code concat}, whose shapes depend on their indices or on the
 * elements' extents, the shape is unknown.
 *
 * <p>The summary body of each method reads the array's {@code dtype} into a local of its own. That
 * local is read in the body's own frame, whether this generator is anchored at the call's result
 * or, for producer delegation, at the body itself.
 *
 * @see <a href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/TensorArray">
 *     tf.TensorArray</a>
 */
public class TensorArrayRead extends TensorGenerator {

  private static final Logger LOGGER = Logger.getLogger(TensorArrayRead.class.getName());

  protected TensorArrayRead(PointsToSetVariable source) {
    super(source);
  }

  /**
   * Manual (node-based) anchor, for producer delegation from the tensor a method's body allocates.
   *
   * @param node The method's summary body.
   */
  protected TensorArrayRead(CGNode node) {
    super(node);
  }

  @Override
  protected Set<List<Dimension<?>>> getDefaultShapes(PropagationCallGraphBuilder builder) {
    Set<List<Dimension<?>>> ret = HashSetFactory.make();
    for (CGNode body : getBodies(builder)) {
      TypeReference method = body.getMethod().getDeclaringClass().getReference();
      boolean stack = method.equals(TENSOR_ARRAY_STACK);
      if (!stack && !method.equals(TENSOR_ARRAY_READ)) return null;
      Set<List<Dimension<?>>> elements = this.getElementShapes(builder, body);
      if (elements == null) return null;
      if (!stack) {
        ret.addAll(elements);
        continue;
      }
      for (Dimension<?> size : getSizes(builder, body))
        for (List<Dimension<?>> element : elements) {
          List<Dimension<?>> shape = new ArrayList<>();
          shape.add(size);
          shape.addAll(element);
          ret.add(shape);
        }
    }
    return ret.isEmpty() ? null : ret;
  }

  /**
   * The shapes of the array's {@code element_shape} as a method's body reads it.
   *
   * @param builder The builder.
   * @param body The method's summary body.
   * @return The shapes, or {@code null} when the array may have been built without one, or with
   *     {@code None}, or with one that does not resolve.
   */
  private Set<List<Dimension<?>>> getElementShapes(
      PropagationCallGraphBuilder builder, CGNode body) {
    OrdinalSet<InstanceKey> pts = readField(builder, body, "element_shape");
    if (pts == null || pts.isEmpty()) return null;
    for (InstanceKey key : pts)
      if (key instanceof ConstantKey<?> constant && constant.getValue() == null) return null;
    Set<List<Dimension<?>>> ret;
    try {
      ret = this.getShapesFromShapeArgument(builder, pts);
    } catch (IllegalArgumentException e) {
      return null;
    }
    return ret == null || ret.isEmpty() ? null : ret;
  }

  /**
   * The array's sizes as a {@code stack} body reads them: a literal size; a dynamic one for an
   * array that grows ({@code dynamic_size=True}) or whose size is a tensor, whose static size
   * TensorFlow does not know; and an unresolved one for a size the analysis does not read, such as
   * a Python {@code int} of unknown value.
   *
   * @param builder The builder.
   * @param body The {@code stack} body.
   * @return The sizes.
   */
  private static Set<Dimension<?>> getSizes(PropagationCallGraphBuilder builder, CGNode body) {
    Set<Dimension<?>> ret = HashSetFactory.make();
    OrdinalSet<InstanceKey> dynamic = readField(builder, body, "dynamic_size");
    boolean fixed = dynamic == null || dynamic.isEmpty();
    if (dynamic != null)
      for (InstanceKey key : dynamic)
        if (key instanceof ConstantKey<?> constant && Boolean.TRUE.equals(constant.getValue()))
          ret.add(DynamicDim.INSTANCE);
        else fixed = true;
    if (!fixed) return ret;
    OrdinalSet<InstanceKey> sizes = readField(builder, body, "size");
    if (sizes == null || sizes.isEmpty()) {
      ret.add(UnresolvedDim.INSTANCE);
      return ret;
    }
    for (InstanceKey key : sizes)
      if (key instanceof ConstantKey<?> constant && constant.getValue() instanceof Number number)
        ret.add(new NumericDim(number.intValue()));
      else ret.add(DynamicDim.INSTANCE);
    return ret;
  }

  /**
   * The points-to set of the array field a method's body reads into a local.
   *
   * @param builder The builder.
   * @param body The body.
   * @param field The field's name.
   * @return The union over the body's reads of the field, or {@code null} when it reads none.
   */
  private static OrdinalSet<InstanceKey> readField(
      PropagationCallGraphBuilder builder, CGNode body, String field) {
    IR ir = body.getIR();
    if (ir == null) return null;
    OrdinalSet<InstanceKey> ret = null;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction instanceof SSAGetInstruction get
          && get.getDeclaredField().getName().toString().equals(field)) {
        OrdinalSet<InstanceKey> pts =
            excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(builder.getPointerKeyForLocal(body, get.getDef())));
        if (pts != null) ret = ret == null ? pts : OrdinalSet.unify(ret, pts);
      }
    return ret;
  }

  @Override
  protected Set<DType> getDefaultDTypes(PropagationCallGraphBuilder builder) {
    Set<DType> ret = EnumSet.noneOf(DType.class);
    for (CGNode body : getBodies(builder)) {
      IR ir = body.getIR();
      if (ir == null) continue;
      for (SSAInstruction instruction : ir.getInstructions()) {
        if (!(instruction instanceof SSAGetInstruction get)
            || !get.getDeclaredField().getName().toString().equals("dtype")) continue;
        OrdinalSet<InstanceKey> pts =
            excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(builder.getPointerKeyForLocal(body, get.getDef())));
        if (pts == null || pts.isEmpty()) {
          LOGGER.fine(() -> "TensorArrayRead: no dtype reaches " + body + ".");
          ret.add(DType.UNKNOWN);
          continue;
        }
        ret.addAll(getDTypesFromDTypeArgument(builder, pts));
      }
    }
    if (ret.isEmpty()) ret.add(DType.UNKNOWN);
    return ret;
  }

  /**
   * The summary bodies this generator reads: its own node when it is anchored at one, and otherwise
   * the bodies its call dispatches to.
   */
  private Set<CGNode> getBodies(PropagationCallGraphBuilder builder) {
    Set<CGNode> ret = new HashSet<>();
    CGNode node = getNode();
    if (TENSOR_ARRAY_READS.contains(node.getMethod().getDeclaringClass().getReference())) {
      ret.add(node);
      return ret;
    }
    SSAAbstractInvokeInstruction invoke = getInvokeInstruction();
    if (invoke == null) return ret;
    for (CGNode target : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (TENSOR_ARRAY_READS.contains(target.getMethod().getDeclaringClass().getReference()))
        ret.add(target);
    return ret;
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
