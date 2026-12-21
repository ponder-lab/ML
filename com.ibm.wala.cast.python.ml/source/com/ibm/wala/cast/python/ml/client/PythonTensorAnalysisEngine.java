package com.ibm.wala.cast.python.ml.client;

import static com.google.common.collect.Sets.newHashSet;
import static com.ibm.wala.cast.python.ml.client.Loggables.describe;
import static com.ibm.wala.cast.python.ml.client.TensorGeneratorFactory.getGenerator;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.CONVERT_TO_TENSOR;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATASET;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DATA_PACKAGE_PREFIX;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.EXTENSION_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_TENSOR_FUNCTIONS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.SPARSE_TENSOR_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_FUNCTIONS_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_SHAPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.TENSOR_TYPE;
import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.WHILE_LOOP;
import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.util.Util.excludeClientOnlyKeys;
import static com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode;
import static com.ibm.wala.cast.python.util.Util.sanitize;

import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ir.ssa.AssignInstruction;
import com.ibm.wala.cast.ir.ssa.AstAssertInstruction;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.lsp.AnalysisError;
import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.python.ipa.callgraph.ForwardingCallStringSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonConstructorTargetSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.CallInputKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.DescriptorAttribute;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.DescriptorKey;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.DescriptorSource;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.ElementMirrorKey;
import com.ibm.wala.cast.python.ipa.callgraph.TrampolineReceiverContextSelector;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.analysis.TensorVariable;
import com.ibm.wala.cast.python.ml.types.NoneType;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ml.types.TensorType.DynamicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.NumericDim;
import com.ibm.wala.cast.python.ml.types.TensorType.SymbolicDim;
import com.ibm.wala.cast.python.ml.types.TensorType.UnresolvedDim;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.PythonInterpreter;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.fixpoint.UnaryStatement;
import com.ibm.wala.ipa.callgraph.AnalysisOptions;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.Context;
import com.ibm.wala.ipa.callgraph.ContextKey;
import com.ibm.wala.ipa.callgraph.ContextSelector;
import com.ibm.wala.ipa.callgraph.IAnalysisCacheView;
import com.ibm.wala.ipa.callgraph.impl.ContextInsensitiveSelector;
import com.ibm.wala.ipa.callgraph.propagation.AbstractFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.HeapModel;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.PropagationSystem;
import com.ibm.wala.ipa.callgraph.propagation.cfa.CallString;
import com.ibm.wala.ipa.callgraph.propagation.cfa.CallStringContextSelector;
import com.ibm.wala.ipa.callgraph.propagation.cfa.CallerSiteContext;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.shrike.shrikeBT.IConditionalBranchInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.NullProgressMonitor;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.graph.Graph;
import com.ibm.wala.util.graph.dominators.Dominators;
import com.ibm.wala.util.graph.impl.SlowSparseNumberedGraph;
import com.ibm.wala.util.intset.IntSet;
import com.ibm.wala.util.intset.OrdinalSet;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Deque;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Predicate;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.regex.Pattern;

public class PythonTensorAnalysisEngine extends PythonAnalysisEngine<TensorTypeAnalysis> {

  public static final String TENSORFLOW = TensorFlowTypes.TENSORFLOW;

  /**
   * The default k-CFA depth applied to framework API methods (and user model subclasses). The
   * migration from {@code read_data} synthetic methods to inline {@code do()} allocations required
   * 2-CFA to keep framework-API precision; deeper context is occasionally needed when allocations
   * merge across call sites (wala/ML#379, wala/ML#530).
   */
  public static final int DEFAULT_TARGETED_CFA_DEPTH = 2;

  /**
   * The recommended targeted k-CFA depth for consumers analyzing the <em>model-forward
   * archetype</em>: {@code tf.keras.Model} subclasses whose {@code call}/{@code predict} chain
   * layer invocations ({@code x = self.layer1(x); x = self.layer2(x)}). Such a model invoked from
   * multiple call sites (e.g. train vs. test) needs enough call-string context to keep its
   * per-call-site layer-output allocations distinct; at the back-compat {@link
   * #DEFAULT_TARGETED_CFA_DEPTH} they merge and the per-context shapes collapse to &#8868;
   * (unknown). Depth 4 separates the typical two-to-four-layer chain &mdash; validated by {@code
   * testNeuralNetwork} through {@code testNeuralNetwork4}, which recover e.g. {@code accuracy}'s
   * {@code y_pred} as the per-context union {@code {(256, 10) float32, ? float32}} (wala/ML#379,
   * wala/ML#530).
   *
   * <p>This is a recommended default for the archetype, not a universal constant: the depth a model
   * needs scales with its layer-chain length and call-site nesting. The targeted context selector
   * applies deep context only to framework-API methods and {@code tf.keras.Model} forward methods
   * (all other code stays context-insensitive), so the cost stays bounded to that subgraph rather
   * than whole-program k-CFA; within it, context count still grows with depth. Deepen past this
   * only when per-context layer outputs still merge (the symptom: a shape that should be a
   * per-context union stays &#8868; or single-valued), and measure on the deepest model before
   * raising it.
   *
   * <p>Usage: {@code new PythonTensorAnalysisEngine(TENSORFLOW, MODEL_FORWARD_CFA_DEPTH)}.
   */
  public static final int MODEL_FORWARD_CFA_DEPTH = 4;

  private final String targetFramework;

  /**
   * The k-CFA depth applied to the targeted context selector. Unless it is 0, it is a floor: under
   * a program caller whose own string has two sites, the depth is at least 3 (wala/ML#1305). See
   * {@link #DEFAULT_TARGETED_CFA_DEPTH}.
   */
  private final int targetedCfaDepth;

  public PythonTensorAnalysisEngine() {
    this(TENSORFLOW);
  }

  public PythonTensorAnalysisEngine(List<File> pythonPath) {
    this(pythonPath, TENSORFLOW);
  }

  public PythonTensorAnalysisEngine(String targetFramework) {
    this(targetFramework, DEFAULT_TARGETED_CFA_DEPTH);
  }

  /**
   * Validates the requested k-CFA depth for the targeted context selector. The depth is the
   * call-string length of the targeted {@link CallStringContextSelector}, so it must be
   * non-negative (0 is context-insensitive; higher values are deeper).
   *
   * @param targetedCfaDepth The requested depth.
   * @return {@code targetedCfaDepth} unchanged when valid.
   * @throws IllegalArgumentException if {@code targetedCfaDepth} is negative.
   */
  private static int checkTargetedCfaDepth(int targetedCfaDepth) {
    if (targetedCfaDepth < 0)
      throw new IllegalArgumentException(
          "The targeted k-CFA depth must be non-negative: " + targetedCfaDepth + ".");
    return targetedCfaDepth;
  }

  /**
   * Constructs an engine with a configurable k-CFA depth for the targeted context selector.
   *
   * @param targetFramework The framework name prefix whose API methods receive deep context.
   * @param targetedCfaDepth The k-CFA depth for the targeted context selector; must be
   *     non-negative. Use {@link #DEFAULT_TARGETED_CFA_DEPTH} for framework-API precision, or
   *     {@link #MODEL_FORWARD_CFA_DEPTH} when analyzing chained-layer {@code tf.keras.Model}
   *     forward passes. Higher values increase precision at the cost of analysis time.
   * @throws IllegalArgumentException if {@code targetedCfaDepth} is negative.
   */
  public PythonTensorAnalysisEngine(String targetFramework, int targetedCfaDepth) {
    this.targetFramework = targetFramework;
    this.targetedCfaDepth = checkTargetedCfaDepth(targetedCfaDepth);
  }

  public PythonTensorAnalysisEngine(List<File> pythonPath, String targetFramework) {
    this(pythonPath, targetFramework, DEFAULT_TARGETED_CFA_DEPTH);
  }

  /**
   * Constructs an engine with an explicit Python path and a configurable k-CFA depth.
   *
   * @param pythonPath The additional Python path entries for module resolution.
   * @param targetFramework The framework name prefix whose API methods receive deep context.
   * @param targetedCfaDepth The k-CFA depth for the targeted context selector; must be
   *     non-negative. Use {@link #DEFAULT_TARGETED_CFA_DEPTH} for framework-API precision, or
   *     {@link #MODEL_FORWARD_CFA_DEPTH} when analyzing chained-layer {@code tf.keras.Model}
   *     forward passes. Higher values increase precision at the cost of analysis time.
   * @throws IllegalArgumentException if {@code targetedCfaDepth} is negative.
   */
  public PythonTensorAnalysisEngine(
      List<File> pythonPath, String targetFramework, int targetedCfaDepth) {
    super(pythonPath);
    this.targetFramework = targetFramework;
    this.targetedCfaDepth = checkTargetedCfaDepth(targetedCfaDepth);
    this.sidecarSearchPath = pythonPath;
  }

  /**
   * The Python-path roots searched for a type-annotation sidecar (wala/ML#370); retained here
   * because the base engine consumes its path without keeping it.
   */
  private List<File> sidecarSearchPath;

  /**
   * Whether a key is the holder of {@code map}'s function's arguments (wala/ML#164), whose fields
   * hold a mirrored element's keys and are seeded as a mirrored structure's are.
   *
   * @param key The key.
   * @return {@code true} iff the key is such a holder.
   */
  private static boolean isMapArguments(InstanceKey key) {
    return key.concreteType().getReference().equals(TensorFlowTypes.DATASET_MAP_ARGUMENTS);
  }

  /**
   * Whether a field holds a mirrored dataset element's keys (wala/ML#1190), and so is seeded by
   * {@link #seedElementMirrorFields}: a field of a mirrored structure, the {@code mirrored_element}
   * field of a dataset, a field of the holder of {@code map}'s function's arguments, or a field of
   * a window.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param fieldKey The field's key.
   * @return {@code true} iff the field is one of those.
   */
  private static boolean isElementMirrorField(
      PropagationCallGraphBuilder builder, InstanceFieldKey fieldKey) {
    InstanceKey holder = fieldKey.getInstanceKey();
    return holder instanceof ElementMirrorKey
        || (fieldKey.getField().getName().toString().equals("mirrored_element")
            && isDataset(builder, holder))
        || isMapArguments(holder)
        || windowOf(holder) != null;
  }

  /**
   * Adds to the analysis's dataflow graph each field of a mirrored dataset element ({@link
   * #isElementMirrorField}) that holds a leaf but that nothing reads (wala/ML#1190). The pointer
   * analysis gives such a field its leaves, but no constraint mentions it, so it is outside the
   * flow graph and {@link #seedElementMirrorFields} never reaches it. Added, it is seeded as the
   * element's other fields are, so the analysis types every member of the element, those a program
   * passes along without reading included, as a {@code fit} model's {@code call} does with a tuple
   * input it reads only the first member of. A field that holds no leaf is not added, so an unread
   * position of a mirrored structure that holds nothing gets no state, rather than the unknown type
   * a read one is seeded with.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dataflow The analysis's dataflow graph, which this adds the fields to.
   */
  private static void addUnreadElementMirrorFields(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder)) return;
    List<PointerKey> unread = new ArrayList<>();
    for (PointerKey key : builder.getPointerAnalysis().getPointerKeys()) {
      if (!(key instanceof InstanceFieldKey fieldKey)
          || !isElementMirrorField(builder, fieldKey)
          || builder.getPropagationSystem().isImplicit(key)) continue;
      for (InstanceKey value : builder.getPointerAnalysis().getPointsToSet(key))
        if (value instanceof ElementMirrorKey leaf && leaf.isLeaf()) {
          unread.add(key);
          break;
        }
    }
    for (PointerKey key : unread) {
      PointsToSetVariable var = builder.getPropagationSystem().findOrCreatePointsToSet(key);
      if (dataflow.containsNode(var)) continue;
      LOGGER.fine(() -> "Adding unread mirrored element field " + key + " to the dataflow graph.");
      dataflow.addNode(var);
    }
  }

  /**
   * Seeds each field a mirrored dataset element's leaf is stored in (wala/ML#1190): a field of a
   * mirrored structure, or the {@code mirrored_element} field of a dataset whose element is itself
   * a leaf. A leaf is typed by the generator of the dataset the mirror built it for, at each path
   * the mirror reached it by, so the element's members are typed where they are stored and reach
   * their readers through the fields, as any container's members do. A mirrored structure itself is
   * seeded nowhere: it is no tensor. A window of a dataset stored as a dataset's element, or as a
   * component's window in a window's field, is a dataset, typed as any dataset value is, by its
   * element (wala/ML#1201).
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dataflow The analysis's dataflow graph.
   * @param init The initial tensor-type seeding map.
   * @param initOrigins The initial origin seeding map.
   */
  private static void seedElementMirrorFields(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python)) return;
    Map<InstanceKey, Set<TensorType>> leafTypes = HashMapFactory.make();
    for (PointsToSetVariable var : dataflow) {
      if (!(var.getPointerKey() instanceof InstanceFieldKey fieldKey)) continue;
      if (!isElementMirrorField(builder, fieldKey)) continue;
      Set<TensorType> types = null;
      OrdinalSet<InstanceKey> values = builder.getPointerAnalysis().getPointsToSet(fieldKey);
      for (InstanceKey value : values) {
        Integer window = windowOf(value);
        if (window != null && value instanceof AllocationSiteInNode site) {
          Set<TensorType> windowTyped =
              leafTypes.computeIfAbsent(
                  value,
                  k -> new DatasetWindowGenerator(site.getNode(), window).getTensorTypes(builder));
          if (types == null) types = HashSetFactory.make();
          types.addAll(windowTyped);
          continue;
        }
        if (!(value instanceof ElementMirrorKey leaf) || !leaf.isLeaf()) continue;
        Set<TensorType> leafTyped =
            leafTypes.computeIfAbsent(leaf, k -> typesOfMirroredLeaf(python, leaf));
        if (types == null) types = HashSetFactory.make();
        types.addAll(leafTyped);
      }
      // A position of a mirrored structure that holds nothing copies a member the analysis has not
      // modeled, as one an operation without a summary makes: it is a tensor of unknown type, not
      // an absent one.
      if (types == null
          && values.isEmpty()
          && fieldKey.getInstanceKey() instanceof ElementMirrorKey structure
          && !structure.isLeaf()
          && isCataloguedPosition(builder, structure, fieldKey.getField()))
        types = HashSetFactory.make(Set.of(new TensorType(DType.UNKNOWN, null)));
      if (types == null) continue;
      final Set<TensorType> seeded = types;
      LOGGER.fine(() -> "Seeding mirrored element field " + fieldKey + " with " + seeded + ".");
      // A seed another path made for the variable stays beside this one.
      init.merge(
          var,
          seeded,
          (earlier, later) -> {
            Set<TensorType> joined = HashSetFactory.make(earlier);
            joined.addAll(later);
            return joined;
          });
      initOrigins.merge(
          var,
          EnumSet.of(TensorOrigin.TENSORFLOW),
          (earlier, later) -> {
            EnumSet<TensorOrigin> joined = EnumSet.copyOf(earlier);
            joined.addAll(later);
            return joined;
          });
    }
  }

  /**
   * Which part of its receiver's element a window holds (wala/ML#1201, wala/ML#1221).
   *
   * @param key A key.
   * @return {@link TensorFlowTypes#DATASET_WINDOW_WHOLE} for a window of the whole element, {@link
   *     TensorFlowTypes#DATASET_WINDOW_OF_COMPONENT} for a window of a component, whose generator
   *     reads its position, or {@code null} when the key is no window.
   */
  private static Integer windowOf(InstanceKey key) {
    return TensorFlowTypes.datasetWindowComponent(key.concreteType().getReference());
  }

  /**
   * Whether a field of a structure names one of its catalogued positions.
   *
   * @param builder The propagation call graph builder.
   * @param structure The structure.
   * @param field The field.
   * @return {@code true} iff the structure's catalog holds a constant naming the field.
   */
  private static boolean isCataloguedPosition(
      PropagationCallGraphBuilder builder, InstanceKey structure, IField field) {
    String name = field.getName().toString();
    for (InstanceKey key :
        builder
            .getPointerAnalysis()
            .getPointsToSet(
                ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                    .getPointerKeyForObjectCatalog(structure)))
      if (key instanceof ConstantKey<?> constant
          && String.valueOf(constant.getValue()).equals(name)) return true;
    return false;
  }

  /**
   * Whether an instance is a dataset, of {@link TensorFlowTypes#DATASET} or a subclass of it.
   *
   * @param builder The propagation call graph builder.
   * @param instance The instance.
   * @return {@code true} iff the instance's class is the dataset class or one of its subclasses.
   */
  static boolean isDataset(PropagationCallGraphBuilder builder, InstanceKey instance) {
    IClass dataset = builder.getClassHierarchy().lookupClass(TensorFlowTypes.DATASET);
    return dataset != null
        && builder.getClassHierarchy().isSubclassOf(instance.concreteType(), dataset);
  }

  /**
   * A mirrored leaf's types: its dataset's element at each path the mirror reached it by.
   *
   * @param builder The builder whose mirror allocated the leaf.
   * @param leaf The leaf.
   * @return The types, joined over the paths and the datasets.
   */
  private static Set<TensorType> typesOfMirroredLeaf(
      PythonSSAPropagationCallGraphBuilder builder, ElementMirrorKey leaf) {
    return TensorGeneratorFactory.mirroredLeafTypes(leaf, builder);
  }

  /**
   * Seeds each key a map function reads from the {@code dict} {@code map} hands it (wala/ML#1088).
   * The summary of {@code tf.data.Dataset.map} gives the function an argument, from the {@code
   * map_argument} summary, pointing to both the receiver dataset and a fresh {@code dict}; a key
   * read in the function is then a field of that {@code dict}, typed here as the key's component of
   * the receiver's element. A field whose key the element's structure does not resolve, such as any
   * field of a dataset whose element is no dict, is left untyped, so the {@code dict} holds tensors
   * exactly when the element is a dict of them.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dataflow The analysis's dataflow graph.
   * @param init The initial tensor-type seeding map.
   * @param initOrigins The initial origin seeding map.
   */
  private static void seedMapDictElementFields(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins) {
    for (PointsToSetVariable var : dataflow) {
      if (!(var.getPointerKey() instanceof InstanceFieldKey fieldKey)) continue;
      if (!(fieldKey.getInstanceKey() instanceof AllocationSiteInNode allocation)) continue;
      if (!allocation.concreteType().getReference().equals(PythonTypes.dict)) continue;
      CGNode node = allocation.getNode();
      if (!sanitize(node.getMethod().getDeclaringClass().getReference())
          .equals(TensorFlowTypes.MAP_ARGUMENT_TYPE)) continue;
      // The summary's parameters are its function object and the receiver dataset.
      PointerKey receiver = builder.getPointerKeyForLocal(node, node.getIR().getParameter(1));
      DatasetIteratorElementGenerator element =
          new DatasetIteratorElementGenerator(
              node,
              DatasetIteratorElementGenerator.datasetsIn(
                  excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(receiver)),
                  builder));
      List<Object> path = List.of(fieldKey.getField().getName().toString());
      if (!element.resolvesPath(builder, path)) continue;
      Set<TensorType> types = element.getTensorTypesForPath(builder, path);
      LOGGER.fine(() -> "Seeding map dict element field " + fieldKey + " with " + types + ".");
      init.put(var, HashSetFactory.make(types));
      initOrigins.put(var, EnumSet.of(TensorOrigin.TENSORFLOW));
    }
  }

  /**
   * Seeds user-supplied type annotations from the project's sidecar (wala/ML#370). Fill-only and
   * check-and-report: an entry seeds a binding only when inference produced no type for it; where
   * an inferred seed exists, a disagreeing annotation is reported and not applied, so annotations
   * can extend the analysis but never change or mask what it computes. Every applied seed carries
   * {@link TensorOrigin#ANNOTATION}, keeping user-supplied evidence auditable downstream. An entry
   * applies to every definition of the named binding that lacks an inferred type, so annotated
   * names should be single-purpose in their scope. Unmatched entries are reported, so stale anchors
   * surface instead of rotting.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dataflow The analysis's dataflow graph, gaining the seeded variables as needed.
   * @param init The initial tensor-type seeding map.
   * @param initOrigins The initial origin seeding map.
   */
  private void seedTypeAnnotationSidecarEntries(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins) {
    List<TypeAnnotationSidecar.Entry> entries = TypeAnnotationSidecar.load(this.sidecarSearchPath);
    for (TypeAnnotationSidecar.Entry entry : entries) {
      String target =
          "script "
              + entry.module().replace('/', '.')
              + (entry.function().isEmpty() ? "" : "." + entry.function())
              + ".do()LRoot;";
      boolean matched = false;
      // An entry that binds nothing is as silent as one that binds usefully, so a correctly formed
      // entry beside a correct-looking result reads as having produced it (wala/ML#887). Counted
      // per entry rather than per binding: an entry that fills one definition and is inert at
      // another has done its job, and only an entry that changed NOTHING is worth reporting.
      boolean applied = false;
      int boundCount = 0;
      int inertCount = 0;
      int conflictCount = 0;
      // Every binding is collected before any is merged, since whether a named axis may keep a
      // number depends on what all of them hold there (wala/ML#1506).
      List<PointsToSetVariable> bindings = new ArrayList<>();
      for (CGNode node : builder.getCallGraph()) {
        if (!node.getMethod().getSignature().equals(target)) continue;
        IR ir = node.getIR();
        if (ir == null) continue;
        SSAInstruction[] instructions = ir.getInstructions();
        // Every instruction index defining the named variable, kept beside its value number: the
        // index is what decides whether a binding survives to exit (wala/ML#890).
        Map<Integer, Integer> definitionIndices = new LinkedHashMap<>();
        for (int i = 0; i < instructions.length; i++) {
          SSAInstruction instruction = instructions[i];
          if (instruction == null) continue;
          for (int d = 0; d < instruction.getNumberOfDefs(); d++) {
            int def = instruction.getDef(d);
            String[] names = ir.getLocalNames(i, def);
            if (names == null) continue;
            for (String name : names)
              if (entry.variable().equals(name)) {
                definitionIndices.putIfAbsent(def, i);
                break;
              }
          }
        }
        Set<Integer> valueNumbers = terminalBindings(ir, definitionIndices);
        for (int vn : valueNumbers) {
          PointerKey pk =
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
          if (builder.getPropagationSystem().isImplicit(pk)) {
            LOGGER.warning(
                "Type annotation "
                    + entry.anchor()
                    + " addresses an implicit pointer key; not applied (wala/ML#370).");
            continue;
          }
          PointsToSetVariable var = builder.getPropagationSystem().findOrCreatePointsToSet(pk);
          matched = true;
          boundCount++;
          bindings.add(var);
        }
      }
      Set<Integer> varyingAxes = varyingAxes(bindings, init, entry.type());
      for (PointsToSetVariable var : bindings) {
        Set<TensorType> inferred = init.get(var);
        if (inferred != null && !inferred.isEmpty()) {
          // Fill-only, per axis (wala/ML#771): the annotation refines exactly the axes where
          // inference holds no information; a definite inferred axis wins, and a definite
          // disagreement is reported rather than applied.
          Set<TensorType> merged =
              mergeAnnotationIntoInferredTypes(inferred, entry.type(), varyingAxes);
          if (merged == null) {
            LOGGER.warning(
                "Type annotation "
                    + entry.anchor()
                    + " = "
                    + entry.type()
                    + " conflicts with the inferred "
                    + inferred
                    + "; the annotation is not applied (wala/ML#370)"
                    + entry.attributionSuffix()
                    + ".");
            conflictCount++;
            continue;
          }
          if (merged == inferred) {
            // Inert at this binding: the value is already typed and the annotation refines none
            // of its axes. Reported per entry below rather than here, since being inert at one
            // definition says nothing about the entry as a whole.
            inertCount++;
            continue;
          }
          init.put(var, HashSetFactory.make(merged));
          EnumSet<TensorOrigin> origins = EnumSet.of(TensorOrigin.ANNOTATION);
          Set<TensorOrigin> priorOrigins = initOrigins.get(var);
          if (priorOrigins != null) origins.addAll(priorOrigins);
          initOrigins.put(var, origins);
          mergeAnnotationIntoUpstreamSeeds(
              dataflow,
              init,
              initOrigins,
              var,
              entry.type(),
              varyingAxes,
              entry.anchor(),
              entry.attributionSuffix());
          mergeAnnotationIntoDownstreamSeeds(
              builder,
              dataflow,
              init,
              initOrigins,
              var,
              entry.type(),
              varyingAxes,
              entry.anchor(),
              entry.attributionSuffix());
          LOGGER.fine(
              () ->
                  "Refined the inferred "
                      + inferred
                      + " with type annotation "
                      + entry.anchor()
                      + " = "
                      + entry.type()
                      + " at "
                      + describe(var.getPointerKey())
                      + " (wala/ML#771)"
                      + entry.attributionSuffix()
                      + ".");
          applied = true;
          continue;
        }
        if (!dataflow.containsNode(var)) dataflow.addNode(var);
        init.put(var, HashSetFactory.make(Set.of(entry.type())));
        initOrigins.put(var, EnumSet.of(TensorOrigin.ANNOTATION));
        mergeAnnotationIntoUpstreamSeeds(
            dataflow,
            init,
            initOrigins,
            var,
            entry.type(),
            varyingAxes,
            entry.anchor(),
            entry.attributionSuffix());
        mergeAnnotationIntoDownstreamSeeds(
            builder,
            dataflow,
            init,
            initOrigins,
            var,
            entry.type(),
            varyingAxes,
            entry.anchor(),
            entry.attributionSuffix());
        LOGGER.fine(
            () ->
                "Applied type annotation "
                    + entry.anchor()
                    + " = "
                    + entry.type()
                    + " at "
                    + describe(var.getPointerKey())
                    + " (wala/ML#370)"
                    + entry.attributionSuffix()
                    + ".");
        applied = true;
      }
      if (!matched)
        LOGGER.warning(
            "Type annotation "
                + entry.anchor()
                + " matched no analyzed binding; check the module path and names (wala/ML#370).");
      else if (!applied) {
        int bound = boundCount;
        int inert = inertCount;
        int conflicted = conflictCount;
        LOGGER.warning(
            "Type annotation "
                + entry.anchor()
                + " = "
                + entry.type()
                + " matched "
                + bound
                + " binding(s) but contributed nothing: "
                + inert
                + " already typed and refined by none of its axes, "
                + conflicted
                + " in conflict. The entry is inert, so a result that looks correct beside it was"
                + " not produced by it (wala/ML#887)"
                + entry.attributionSuffix()
                + ".");
      }
    }
  }

  /**
   * Merges a sidecar annotation into an inferred type set axis-by-axis (wala/ML#771). For each
   * inferred member, the annotation fills the dtype only where the member's is {@link
   * DType#UNKNOWN} and the dims only where the member's are unknown ({@code null}); a definite
   * inferred axis is kept, and a definite inferred axis that disagrees with a definite annotation
   * axis is a conflict.
   *
   * @param inferred The inferred members at the annotated binding.
   * @param annotation The annotation's declared type.
   * @param varyingAxes The axes on which the entry's bindings hold more than one extent; see {@link
   *     #varyingAxes}.
   * @return The merged members; {@code inferred} itself (same reference) when the annotation adds
   *     no information; or {@code null} on an axis conflict.
   */
  private static Set<TensorType> mergeAnnotationIntoInferredTypes(
      Set<TensorType> inferred, TensorType annotation, Set<Integer> varyingAxes) {
    Set<TensorType> merged = HashSetFactory.make();
    boolean changed = false;
    for (TensorType member : inferred) {
      DType dtype = member.getDType();
      if (dtype == DType.UNKNOWN) dtype = annotation.getDType();
      else if (annotation.getDType() != DType.UNKNOWN && annotation.getDType() != dtype)
        return null;
      List<Dimension<?>> dims = member.getDims();
      if (dims == null) dims = annotation.getDims();
      else if (annotation.getDims() != null) {
        dims = mergeAnnotationDims(dims, annotation.getDims(), varyingAxes);
        if (dims == null) return null;
      }
      TensorType mergedMember = TensorType.of(dtype, dims, member.layout());
      changed |= !mergedMember.equals(member);
      merged.add(mergedMember);
    }
    return changed ? merged : inferred;
  }

  /**
   * Filters a named variable's definitions to its TERMINAL ones: those that reach the method's exit
   * without being redefined (<a href="https://github.com/wala/ML/issues/890">wala/ML#890</a>).
   *
   * <p>An entry names a variable, and a variable can be bound more than once, so matching every
   * definition of the name judges the entry against values it was never about. A binding that is
   * OVERWRITTEN before the method returns is not a value the variable holds at the end; it is an
   * intermediate the entry cannot have described.
   *
   * <p>This deliberately keeps ALL terminal bindings rather than selecting one. Where a variable is
   * assigned in mutually exclusive branches, each arm's definition reaches exit on its own path, so
   * each is a value the variable genuinely holds and a disagreement with any of them is a true
   * statement about a reachable path. Selecting the textually last would suppress a correct
   * conflict, and would do it by an accident of how the front end orders the arms.
   *
   * <p>Fails OPEN: an absent or unreadable control-flow graph returns every definition, which is
   * the behaviour before this filter existed.
   *
   * @param ir The IR of the method containing the definitions.
   * @param definitionIndices Each definition's value number, mapped to the instruction index
   *     defining it.
   * @return The value numbers of the terminal definitions.
   */
  private static Set<Integer> terminalBindings(IR ir, Map<Integer, Integer> definitionIndices) {
    if (definitionIndices.size() < 2) return new LinkedHashSet<>(definitionIndices.keySet());
    SSACFG cfg = ir.getControlFlowGraph();
    if (cfg == null) return new LinkedHashSet<>(definitionIndices.keySet());

    // The blocks that redefine the name, and the last redefining index within each.
    Map<ISSABasicBlock, Integer> lastDefinitionInBlock = HashMapFactory.make();
    for (int index : definitionIndices.values()) {
      ISSABasicBlock block = cfg.getBlockForInstruction(index);
      if (block == null) return new LinkedHashSet<>(definitionIndices.keySet());
      Integer prior = lastDefinitionInBlock.get(block);
      if (prior == null || index > prior) lastDefinitionInBlock.put(block, index);
    }

    Set<Integer> ret = new LinkedHashSet<>();
    for (Map.Entry<Integer, Integer> definition : definitionIndices.entrySet()) {
      int index = definition.getValue();
      ISSABasicBlock block = cfg.getBlockForInstruction(index);
      // Killed within its own block by a later definition of the same name.
      if (lastDefinitionInBlock.get(block) > index) continue;
      // Otherwise terminal when the exit is reachable without crossing a redefinition. A block
      // that redefines the name is a barrier: any path through it leaves the variable holding
      // that block's value instead.
      if (reachesExitWithoutRedefinition(cfg, block, lastDefinitionInBlock.keySet()))
        ret.add(definition.getKey());
    }
    return ret.isEmpty() ? new LinkedHashSet<>(definitionIndices.keySet()) : ret;
  }

  /**
   * Whether the exit is reachable from the given block without passing through a block that
   * redefines the variable (<a href="https://github.com/wala/ML/issues/890">wala/ML#890</a>).
   *
   * @param cfg The control-flow graph.
   * @param from The block holding the definition under test.
   * @param redefiningBlocks The blocks that define the same name, which act as barriers.
   * @return {@code true} when some path from {@code from} reaches the exit un-redefined.
   */
  private static boolean reachesExitWithoutRedefinition(
      SSACFG cfg, ISSABasicBlock from, Set<ISSABasicBlock> redefiningBlocks) {
    Set<ISSABasicBlock> visited = HashSetFactory.make();
    Deque<ISSABasicBlock> queue = new ArrayDeque<>();
    queue.add(from);
    visited.add(from);
    while (!queue.isEmpty()) {
      ISSABasicBlock current = queue.poll();
      if (current.equals(cfg.exit())) return true;
      // NORMAL successors only. An invoke splits its block and carries an exception edge, so
      // following exceptional edges would let a binding reach the exit by the path where the very
      // call that overwrites it threw, and every overwritten binding would count as terminal. An
      // annotation describes the value the variable holds on normal completion.
      for (Iterator<ISSABasicBlock> it = cfg.getNormalSuccessors(current).iterator();
          it.hasNext(); ) {
        ISSABasicBlock next = it.next();
        // A successor that redefines the name ends this path: past it the variable holds the
        // redefinition, not the value under test. The block the walk STARTS from is exempt,
        // since its own definition is the one being tested.
        if (redefiningBlocks.contains(next)) continue;
        if (visited.add(next)) queue.add(next);
      }
    }
    return false;
  }

  /**
   * Merges a matched annotation into the seeded values dataflow-upstream of the matched binding
   * (wala/ML#800). The at-binding merge alone cannot hold: the analysis state unions monotonically,
   * so a producer seed flowing into the annotated binding re-unions its unmerged member (an {@code
   * Unresolved}-axis twin of the filled member) into every downstream consumer, and the
   * whole-function signature consensus then re-wildcards the filled axis. Walking the dataflow
   * predecessors and applying the same fill-only merge at the first seed on each path removes the
   * twin at its source; a seed that conflicts is reported and left untouched (the fill-only
   * doctrine per seed), and the walk never descends past a seed, so sibling outputs of a shared
   * producer (e.g. the other {@code np.unique} slots) are never reached.
   *
   * @param dataflow The dataflow graph whose predecessor edges are walked.
   * @param init The seed map to merge into.
   * @param initOrigins The seed-origin map to stamp.
   * @param var The matched binding's variable.
   * @param annotation The annotation's type.
   * @param varyingAxes The axes on which the entry's bindings hold more than one extent; see {@link
   *     #varyingAxes}.
   * @param anchor The annotation's anchor, for logging.
   * @param attributionSuffix The annotation's attribution suffix, for logging.
   */
  private static void mergeAnnotationIntoUpstreamSeeds(
      Graph<PointsToSetVariable> dataflow,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      PointsToSetVariable var,
      TensorType annotation,
      Set<Integer> varyingAxes,
      String anchor,
      String attributionSuffix) {
    if (!dataflow.containsNode(var)) return;
    Deque<PointsToSetVariable> work = new ArrayDeque<>();
    Set<PointsToSetVariable> visited = HashSetFactory.make();
    work.add(var);
    visited.add(var);
    while (!work.isEmpty()) {
      PointsToSetVariable v = work.poll();
      for (Iterator<PointsToSetVariable> it = dataflow.getPredNodes(v); it.hasNext(); ) {
        PointsToSetVariable pred = it.next();
        if (!visited.add(pred)) continue;
        Set<TensorType> seed = init.get(pred);
        if (seed == null || seed.isEmpty()) {
          // An unseeded pass-through: keep walking, under a cap that bounds pathological graphs.
          if (visited.size() < UPSTREAM_ANNOTATION_MERGE_CAP) work.add(pred);
          continue;
        }
        Set<TensorType> merged = mergeAnnotationIntoInferredTypes(seed, annotation, varyingAxes);
        if (merged == null) {
          LOGGER.warning(
              "Type annotation "
                  + anchor
                  + " = "
                  + annotation
                  + " conflicts with the upstream seed "
                  + seed
                  + " at "
                  + describe(pred.getPointerKey())
                  + "; the seed is not refined (wala/ML#800)"
                  + attributionSuffix
                  + ".");
          continue; // Stop this path at the conflicting seed.
        }
        if (merged != seed) {
          init.put(pred, HashSetFactory.make(merged));
          EnumSet<TensorOrigin> origins = EnumSet.of(TensorOrigin.ANNOTATION);
          Set<TensorOrigin> priorOrigins = initOrigins.get(pred);
          if (priorOrigins != null) origins.addAll(priorOrigins);
          initOrigins.put(pred, origins);
          LOGGER.fine(
              () ->
                  "Refined the upstream seed "
                      + seed
                      + " with type annotation "
                      + anchor
                      + " = "
                      + annotation
                      + " at "
                      + describe(pred.getPointerKey())
                      + " (wala/ML#800)"
                      + attributionSuffix
                      + ".");
        }
        // A seed terminates the walk on this path either way.
      }
    }
  }

  /**
   * Merges a matched annotation into the seeds dataflow-downstream of the matched binding that hold
   * the same value (<a href="https://github.com/wala/ML/issues/1046">wala/ML#1046</a>). A caller
   * that receives the binding as a call result is seeded on its own, by delegating to the producer
   * that created the value, so the at-binding and upstream merges leave that seed holding the
   * unfilled type, and the caller reads it beside the filled one.
   *
   * <p>A downstream seed is the same value when its points-to set is non-empty and contained in the
   * binding's: every object it can hold is one the binding holds, so the annotation describes it.
   * An operation's result is a new allocation and fails the test, so the walk never refines a value
   * computed from the binding. The walk continues past a seed that holds the same value, since a
   * value returned again is seeded again, and stops at any other seed.
   *
   * @param builder The {@link PropagationCallGraphBuilder} whose pointer analysis decides sameness.
   * @param dataflow The dataflow graph whose successor edges are walked.
   * @param init The seed map to merge into.
   * @param initOrigins The seed-origin map to stamp.
   * @param var The matched binding's variable.
   * @param annotation The annotation's type.
   * @param varyingAxes The axes on which the entry's bindings hold more than one extent; see {@link
   *     #varyingAxes}.
   * @param anchor The annotation's anchor, for logging.
   * @param attributionSuffix The annotation's attribution suffix, for logging.
   */
  private static void mergeAnnotationIntoDownstreamSeeds(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointsToSetVariable, Set<TensorType>> init,
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins,
      PointsToSetVariable var,
      TensorType annotation,
      Set<Integer> varyingAxes,
      String anchor,
      String attributionSuffix) {
    if (!dataflow.containsNode(var)) return;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> held = HashSetFactory.make();
    for (InstanceKey ik : excludeClientOnlyKeys(pa.getPointsToSet(var.getPointerKey())))
      held.add(ik);
    if (held.isEmpty()) {
      // Nothing to compare against, as distinct from a walk that found no same-value seed.
      LOGGER.fine(
          () ->
              "Type annotation "
                  + anchor
                  + " binds a value with an empty points-to set at "
                  + describe(var.getPointerKey())
                  + "; no downstream seed can be shown to hold it (wala/ML#1046).");
      return;
    }
    Deque<PointsToSetVariable> work = new ArrayDeque<>();
    Set<PointsToSetVariable> visited = HashSetFactory.make();
    work.add(var);
    visited.add(var);
    while (!work.isEmpty()) {
      PointsToSetVariable v = work.poll();
      for (Iterator<PointsToSetVariable> it = dataflow.getSuccNodes(v); it.hasNext(); ) {
        PointsToSetVariable succ = it.next();
        if (!visited.add(succ)) continue;
        Set<TensorType> seed = init.get(succ);
        if (seed == null || seed.isEmpty()) {
          // An unseeded pass-through: keep walking, under the same cap as the upstream walk.
          if (visited.size() < UPSTREAM_ANNOTATION_MERGE_CAP) work.add(succ);
          continue;
        }
        if (!holdsOnly(pa, succ, held)) continue; // A different value: stop this path.
        Set<TensorType> merged = mergeAnnotationIntoInferredTypes(seed, annotation, varyingAxes);
        if (merged == null) {
          LOGGER.warning(
              "Type annotation "
                  + anchor
                  + " = "
                  + annotation
                  + " conflicts with the downstream seed "
                  + seed
                  + " at "
                  + describe(succ.getPointerKey())
                  + "; the seed is not refined (wala/ML#1046)"
                  + attributionSuffix
                  + ".");
          continue;
        }
        if (merged != seed) {
          init.put(succ, HashSetFactory.make(merged));
          EnumSet<TensorOrigin> origins = EnumSet.of(TensorOrigin.ANNOTATION);
          Set<TensorOrigin> priorOrigins = initOrigins.get(succ);
          if (priorOrigins != null) origins.addAll(priorOrigins);
          initOrigins.put(succ, origins);
          LOGGER.fine(
              () ->
                  "Refined the downstream seed "
                      + seed
                      + " with type annotation "
                      + anchor
                      + " = "
                      + annotation
                      + " at "
                      + describe(succ.getPointerKey())
                      + " (wala/ML#1046)"
                      + attributionSuffix
                      + ".");
        }
        if (visited.size() < UPSTREAM_ANNOTATION_MERGE_CAP) work.add(succ);
      }
    }
  }

  /**
   * Whether a variable can hold only objects in the given set, and holds at least one
   * (wala/ML#1046).
   *
   * @param pa The pointer analysis.
   * @param v The variable.
   * @param held The objects the annotated binding holds.
   * @return {@code true} when {@code v}'s points-to set is non-empty and contained in {@code held}.
   */
  private static boolean holdsOnly(
      PointerAnalysis<InstanceKey> pa, PointsToSetVariable v, Set<InstanceKey> held) {
    boolean any = false;
    for (InstanceKey ik : excludeClientOnlyKeys(pa.getPointsToSet(v.getPointerKey()))) {
      if (!held.contains(ik)) return false;
      any = true;
    }
    return any;
  }

  /** Visit cap for the annotation merges' predecessor and successor walks. */
  private static final int UPSTREAM_ANNOTATION_MERGE_CAP = 64;

  /**
   * The axes on which the bindings of a sidecar entry hold more than one extent (<a
   * href="https://github.com/wala/ML/issues/1506">wala/ML#1506</a>).
   *
   * <p>An entry names an axis whose size changes from call to call. The analysis can resolve such
   * an axis to a number at each call, as a batch read from configuration at two call sites, and
   * then no single binding shows the variation: each holds its own number, or a context-insensitive
   * one holds them all. So the variation is judged over every member of every binding the entry
   * matched, and an axis whose members do not all hold the same dimension is a varying one. A name
   * conflicts with a number only on evidence that the axis is one fixed size, every member holding
   * that number, since an entry applies unless the analysis contradicts it. An {@link
   * UnresolvedDim} beside a number is a fixed size the analysis could not compute (wala/ML#721),
   * which may or may not be that number, so it is no such evidence and the axis counts as varying.
   * Only members of the entry's rank count, as a member of another rank conflicts whatever its axes
   * hold.
   *
   * @param bindings The variables the entry matched.
   * @param init The seeds at those variables; a binding with none contributes nothing.
   * @param annotation The entry's declared type.
   * @return The indices of the varying axes; empty when the entry declares an unknown rank.
   */
  private static Set<Integer> varyingAxes(
      List<PointsToSetVariable> bindings,
      Map<PointsToSetVariable, Set<TensorType>> init,
      TensorType annotation) {
    List<Dimension<?>> annotated = annotation.getDims();
    if (annotated == null) return Collections.emptySet();
    List<Set<Dimension<?>>> held = new ArrayList<>(annotated.size());
    for (int i = 0; i < annotated.size(); i++) held.add(HashSetFactory.make());
    for (PointsToSetVariable var : bindings) {
      Set<TensorType> inferred = init.get(var);
      if (inferred == null) continue;
      for (TensorType member : inferred) {
        List<Dimension<?>> dims = member.getDims();
        if (dims == null || dims.size() != annotated.size()) continue;
        for (int i = 0; i < dims.size(); i++) held.get(i).add(dims.get(i));
      }
    }
    Set<Integer> varying = HashSetFactory.make();
    for (int i = 0; i < held.size(); i++) if (held.get(i).size() > 1) varying.add(i);
    return varying;
  }

  /**
   * Merges an annotation's dims into an inferred member's dims per axis (wala/ML#800). An axis
   * agrees when equal; an inferred {@link UnresolvedDim} accepts the annotation's {@link
   * NumericDim}, since {@code Unresolved} asserts precisely that the size is a fixed runtime
   * integer the analysis could not compute, which is the fact the annotation supplies (the
   * wala/ML#721 criterion). A {@link TensorType.DynamicDim} accepts one as well (wala/ML#888): its
   * runtime-{@code None} evidence says the size is FEED-DEPENDENT rather than unknowable, so an
   * author recording what their program is actually run with supplies a fact the analysis cannot
   * reach instead of contradicting one it holds. So does the {@code ?} placeholder a {@code -1}
   * reshape leaves (wala/ML#1043), which says only that the extent was not computed; a named
   * inferred symbolic dimension still conflicts. Where {@code ?} is a dataset's batch axis, whose
   * final batch can be partial, the number is the author's claim that every batch has that size, on
   * the same footing as a {@code Dynamic} fill. A named annotation axis asserts no extent, so each
   * of the three keeps its inferred axis against it (wala/ML#1045). Against an inferred {@link
   * NumericDim} a name still conflicts: an author names an axis whose size changes from call to
   * call, and the analysis holding one fixed extent there says the entry describes a different
   * value than the one it matched. That holds only where every binding of the entry holds that one
   * number: where they hold different extents, the axis is one whose size changes from call to call
   * and the name keeps each number (wala/ML#1506). Names are not checked against each other, so an
   * entry repeating a name across axes asserts no equality between them. Every other disagreement
   * still conflicts.
   *
   * <p>Rank mismatch remains a conflict under any rule. Filling an extent is recoverable; changing
   * a value's rank on a stale entry is not, and it is the change most likely to produce a shape no
   * execution can produce.
   *
   * @param inferred The inferred member's dims.
   * @param annotated The annotation's dims.
   * @param varyingAxes The axes on which the entry's bindings hold more than one extent; see {@link
   *     #varyingAxes}.
   * @return The merged dims, or {@code null} on a rank or axis conflict.
   */
  private static List<Dimension<?>> mergeAnnotationDims(
      List<Dimension<?>> inferred, List<Dimension<?>> annotated, Set<Integer> varyingAxes) {
    if (inferred.size() != annotated.size()) return null;
    List<Dimension<?>> out = new ArrayList<>(inferred.size());
    for (int i = 0; i < inferred.size(); i++) {
      Dimension<?> inf = inferred.get(i);
      Dimension<?> ann = annotated.get(i);
      if (inf.equals(ann)) out.add(inf);
      else if (inf instanceof UnresolvedDim && ann instanceof NumericDim) out.add(ann);
      // A `Dynamic` axis accepts a concrete extent too (wala/ML#888). `Dynamic` records that
      // TensorFlow's own static shape reports `None` there, which says the size is FEED-DEPENDENT,
      // not that it is unknowable: an author who knows what their program is run with is supplying
      // a fact the analysis cannot reach rather than contradicting one it holds. Refusing this was
      // the reason an annotation could not tighten any axis of a modeled content-dependent read.
      else if (inf instanceof DynamicDim && ann instanceof NumericDim) out.add(ann);
      // The `?` a `-1` reshape leaves accepts a concrete extent as well (wala/ML#1043): it says
      // only that the extent was not computed, so the annotation contradicts nothing it holds.
      else if (isExtentPlaceholder(inf) && ann instanceof NumericDim) out.add(ann);
      // A named annotation axis asserts no extent, so it cannot contradict an inferred axis that
      // holds none either (wala/ML#1045). An author names an axis whose size changes from call to
      // call; the inferred axis is kept, and the entry's other axes still merge.
      else if ((inf instanceof UnresolvedDim
              || inf instanceof DynamicDim
              || isExtentPlaceholder(inf))
          && ann instanceof SymbolicDim) out.add(inf);
      // A number the entry's bindings do not all agree on is a size that changes from call to
      // call, which is what a name says (wala/ML#1506), so the name keeps it. Only a number every
      // binding holds is one fixed extent that the name contradicts.
      else if (inf instanceof NumericDim && ann instanceof SymbolicDim && varyingAxes.contains(i))
        out.add(inf);
      else return null;
    }
    return out;
  }

  /**
   * Whether an inferred axis is the {@code ?} placeholder, the {@link SymbolicDim} a generator
   * leaves where it could not compute an extent (a {@code -1} reshape axis, a batch axis), as
   * opposed to a named symbolic dimension recording a relation between axes (wala/ML#1043).
   *
   * @param dim The inferred axis.
   * @return {@code true} when the axis is the {@code ?} placeholder.
   */
  private static boolean isExtentPlaceholder(Dimension<?> dim) {
    return dim instanceof SymbolicDim && "?".equals(dim.value());
  }

  @Override
  protected PythonSSAPropagationCallGraphBuilder getCallGraphBuilder(
      IClassHierarchy cha, AnalysisOptions options, IAnalysisCacheView cache2) {
    PythonSSAPropagationCallGraphBuilder builder = super.getCallGraphBuilder(cha, options, cache2);

    // TensorFlow's and NumPy's functions convert a Python list passed to them rather than change
    // it, so an unmodeled one resizes none; a summary that says otherwise takes precedence
    // (wala/ML#1182).
    builder.setNonResizingLibraries(
        Set.of(
            TensorFlowTypes.TENSORFLOW_TYPE.getName().toString(),
            NumpyTypes.NUMPY_TYPE.getName().toString()));

    // A tensor's and an array's `*` is elementwise, so a list times one is no repetition
    // (wala/ML#960, wala/ML#1259).
    builder.setTensorLikeLibraries(
        Set.of(
            TensorFlowTypes.TENSORFLOW_TYPE.getName().toString(),
            NumpyTypes.NUMPY_TYPE.getName().toString()));

    // A tensor's or an array's slice is an array of the same kind with an allocation of its own,
    // so a generator reading `x[:, :-1]` through the points-to set no longer sees the receiver's
    // pre-slice window (wala/ML#916). numpy.xml puts an array's methods (`astype`, `tolist`,
    // `reshape`, `transpose`) on each allocation as instance fields, which a fresh allocation alone
    // lacks (measured: four `tolist` nodes vanished from one whole-program call graph); the slice
    // therefore receives those methods as well, so dispatch through it survives (wala/ML#1009). The
    // ragged and sparse kinds and every general container keep the
    // pass-through; that is the named remainder. A dataset element's component, which the
    // iterator's `__next__` allocates under a class naming its index, is a tensor, so its slice is
    // one: `x[i * n : (i + 1) * n]` on a loop's batch used to alias the whole batch and read its
    // full extent (wala/ML#1010).
    Map<TypeReference, TypeReference> sliceResults = new HashMap<>();
    sliceResults.put(TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.TENSOR_TYPE);
    sliceResults.put(NumpyTypes.NDARRAY_TYPE, NumpyTypes.NDARRAY_TYPE);
    for (TypeReference component : TensorFlowTypes.DATASET_ELEMENT_COMPONENT_TYPES)
      sliceResults.put(component, TensorFlowTypes.TENSOR_TYPE);
    sliceResults.put(TensorFlowTypes.DATASET_ELEMENT_LEAF, TensorFlowTypes.TENSOR_TYPE);
    builder.setFreshSliceResultTypes(sliceResults);

    // A `tf.while_loop`'s result is a new list of its loop variables' last values, with the
    // positions the call's loop variables have rather than every position the summary writes
    // (wala/ML#1379).
    builder.setLoopResult(WHILE_LOOP.getDeclaringClass(), WHILE_LOOP_VARS_PARAMETER);

    // `tf.py_function` and `tf.numpy_function` return one tensor for a single `Tout` and a list of
    // one tensor per entry for a list or tuple `Tout`, so their results are supplied from `Tout`,
    // the receiver's fourth parameter (wala/ML#1436).
    builder.setFunctionResults(
        Map.of(
            TensorFlowTypes.PY_FUNCTION.getDeclaringClass(), 3,
            TensorFlowTypes.NUMPY_FUNCTION.getDeclaringClass(), 3));

    // A dataset's element mirrors the structure it was built from: tuples, dicts and namedtuples
    // are copied as structure, and anything else, a list or an array `tf.data` stacks, is a leaf
    // (wala/ML#1190).
    builder.setElementMirror(
        TensorFlowTypes.DATASET_ELEMENT_MIRROR,
        TensorFlowTypes.DATASET_ELEMENT_LEAF,
        TensorFlowTypes.DATASET_ELEMENT_STRUCTURE_TYPES);

    // `map` calls its function with an exact tuple element's members as positional arguments and
    // any other element whole, up to four positions, one call per arity (wala/ML#164).
    builder.setElementMap(TensorFlowTypes.DATASET_MAP_SPREAD, 4, "element");
    // Those calls pass exactly the element's members, so a variadic function's pack has their
    // count. `flat_map` and `interleave` call their functions the same way (wala/ML#1214).
    builder.setExactArityCallers(
        Set.of(
            TensorFlowTypes.DATASET_MAP_TYPE,
            TensorFlowTypes.DATASET_FLAT_MAP_TYPE,
            TensorFlowTypes.DATASET_INTERLEAVE_TYPE));

    // The element of an enumerated dataset is a tuple of its index and a copy of its receiver's
    // element (wala/ML#1190).
    builder.setElementEnumerate(TensorFlowTypes.DATASET_ELEMENT_ENUMERATE);

    // An arm a guard rules out adds no constraints, once the guard's operand is checked to take no
    // value the points-to sets do not hold (wala/ML#1256).
    builder.setGuardValidator(
        new PythonSSAPropagationCallGraphBuilder.GuardValidator() {
          @Override
          public void beginRound() {
            TensorGenerator.clearUnseenValueCaches(builder);
            // An object a summary that returns one of its arguments may return is tested as a
            // dense tensor too (wala/ML#1526).
            ReturnedArguments.of(builder).update();
          }

          @Override
          public boolean mayTakeUnseenValue(CGNode node, int vn) {
            return TensorGenerator.mayTakeUnseenValueDuringBuild(builder, node, vn);
          }

          @Override
          public boolean mayHoldUnseenEntry(CGNode node, int receiver, int key) {
            return TensorGenerator.mayHoldUnseenEntryDuringBuild(builder, node, receiver, key);
          }

          @Override
          public PythonSSAPropagationCallGraphBuilder.Truth isInstance(
              InstanceKey object,
              InstanceKey classObject,
              PythonSSAPropagationCallGraphBuilder.SetReader reader) {
            PythonSSAPropagationCallGraphBuilder.Truth truth =
                IsInstanceOracle.isInstance(object, classObject, reader);
            return ReturnedArguments.holds(builder, object)
                ? truth.or(IsInstanceOracle.isInstanceOfDenseTensor(classObject))
                : truth;
          }

          @Override
          public boolean isTensorPredicate(InstanceKey callee) {
            return IsTensorOracle.isTensorPredicate(callee);
          }

          @Override
          public PythonSSAPropagationCallGraphBuilder.Truth isTensor(InstanceKey object) {
            PythonSSAPropagationCallGraphBuilder.Truth truth = IsTensorOracle.isTensor(object);
            return ReturnedArguments.holds(builder, object)
                ? truth.or(PythonSSAPropagationCallGraphBuilder.Truth.TRUE)
                : truth;
          }
        });

    // A zip's element is the structure of datasets it is given, each replaced by its element
    // (wala/ML#164).
    // A dataset `tfds.load` returns is no subclass of `Dataset`, but writes both fields as one
    // does.
    builder.setElementZip(
        TensorFlowTypes.DATASET_ELEMENT_ZIP,
        Set.of(TensorFlowTypes.DATASET, TensorFlowTypes.TFDS_DATASET_TYPE),
        "mirrored_element",
        "legacy_element");

    // The element of `sample_from_datasets` and `choose_from_datasets` is any one of the elements
    // of the datasets they are given (wala/ML#1215).
    builder.setElementJoin(TensorFlowTypes.DATASET_ELEMENT_JOIN);

    // A Keras `RNN` hands its cell its initial state as a list: a list or tuple is the list itself,
    // and anything else is the one element of a fresh list (wala/ML#1265).
    builder.setListWrap(TensorFlowTypes.RNN_STATES);

    // The `tf.nest` functions read the leaves of a nested structure, through lists, tuples, dicts
    // and namedtuples (wala/ML#1067).
    builder.setStructureLeaves(TensorFlowTypes.NEST_LEAVES);
    // It calls the function with a leaf of each further structure only where the call passes that
    // structure.
    builder.setPresenceGate(TensorFlowTypes.NEST_WHEN_PRESENT);
    // They return a structure of the same nesting, with other values in the leaves' places
    // (wala/ML#1280).
    builder.setStructureRebuild(TensorFlowTypes.NEST_REBUILD);
    // A zip's method objects carry the nesting of the datasets it is given, each replaced by the
    // element structure its own `map` method object carries, so a zip of datasets whose elements
    // are not mirrored is described as a `map` of one is (wala/ML#1280).
    builder.setStructureProjection(
        TensorFlowTypes.DATASET_ZIP_STRUCTURE, List.of("map", "element_structure"));

    // A dataset's `element_spec` has the nesting of its element, with a `tf.TensorSpec` where the
    // element has a tensor (wala/ML#1280).
    builder.setDescriptorAttributes(DESCRIPTOR_ATTRIBUTES);

    // A dataset built from a generator mirrors the structure it declares, and a call declaring none
    // marks its element as not mirrored (wala/ML#164).
    builder.setElementDeclared(TensorFlowTypes.DATASET_ELEMENT_DECLARED, "legacy_element");

    // A dataset `tfds.load` returns under the literal `as_supervised=True` has a pair as its
    // element, and a call passing anything else, or nothing, marks its element as not mirrored
    // (wala/ML#164).
    builder.setElementSupervised(TensorFlowTypes.DATASET_ELEMENT_SUPERVISED, "legacy_element");

    // A subscript adding an axis is an array of its receiver's kind, as a slice is, and an array a
    // Keras dataset loader returns is a NumPy array, so `x_train[..., None]` is one (wala/ML#400).
    // A slice of the loader's array keeps aliasing the array, as before, and so does a subscript
    // with a slice and an added axis, `x_train[:2, ..., None]`, which lowers to the slice builtin:
    // allocated, its extent under a start-only bound reads unresolved (wala/ML#841), where the
    // alias reads the array's full one.
    Map<TypeReference, TypeReference> axisResults = new HashMap<>(sliceResults);
    for (TypeReference array : TensorFlowTypes.KERAS_DATASET_ARRAYS)
      axisResults.put(array, NumpyTypes.NDARRAY_TYPE);
    builder.setFreshAxisResultTypes(axisResults);

    // Arithmetic over an array yields an array the pointer analysis can see (wala/ML#1009): a
    // tensor or a variable operand yields a tensor and an ndarray operand an ndarray, so a
    // container that stores the result holds it. Its shape and dtype are the operator's own
    // generator's, which delegation reaches from the allocation's site.
    // An array a Keras dataset loader returns is a NumPy array, so arithmetic on it allocates one.
    Map<TypeReference, TypeReference> binaryOpResults = new HashMap<>();
    binaryOpResults.put(TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.TENSOR_TYPE);
    binaryOpResults.put(TensorFlowTypes.VARIABLES_VARIABLE, TensorFlowTypes.TENSOR_TYPE);
    binaryOpResults.put(NumpyTypes.NDARRAY_TYPE, NumpyTypes.NDARRAY_TYPE);
    // A leaf of a dataset's mirrored element is a tensor, so arithmetic on it, as a `map` function
    // does on its arguments, allocates one (wala/ML#164).
    binaryOpResults.put(TensorFlowTypes.DATASET_ELEMENT_LEAF, TensorFlowTypes.TENSOR_TYPE);
    for (TypeReference array : TensorFlowTypes.KERAS_DATASET_ARRAYS)
      binaryOpResults.put(array, NumpyTypes.NDARRAY_TYPE);
    builder.setFreshBinaryOpResultTypes(binaryOpResults);
    // `Layer.__call__` converts the arrays and the Python numbers in its first argument, at any
    // depth of nesting in lists, tuples and dicts, to tensors before it runs `call`, and copies the
    // containers (wala/ML#1428). A tensor or a variable passes as it is.
    Map<TypeReference, TypeReference> callInputs = new HashMap<>();
    callInputs.put(NumpyTypes.NDARRAY_TYPE, TensorFlowTypes.TENSOR_TYPE);
    for (TypeReference array : TensorFlowTypes.KERAS_DATASET_ARRAYS)
      callInputs.put(array, TensorFlowTypes.TENSOR_TYPE);
    builder.setCallInputConversions(
        callInputs,
        TensorFlowTypes.TENSOR_TYPE,
        Set.of(PythonTypes.list, PythonTypes.tuple, PythonTypes.dict));
    // The element of an array, bound by iterating it or by subscripting it with an index, is an
    // array of the receiver's kind one rank down (wala/ML#1009): the slices of the element and the
    // arithmetic over them then allocate as they do over the receiver, and the operators read
    // their operands where before every value downstream of the element was empty.
    Map<TypeReference, TypeReference> elementTypes = new HashMap<>();
    elementTypes.put(NumpyTypes.NDARRAY_TYPE, NumpyTypes.NDARRAY_TYPE);
    // A leaf of a dataset's mirrored element is a tensor, so its element is one too, as a `map`
    // function's return that is a leaf on one path and a tuple on another is read (wala/ML#164).
    elementTypes.put(TensorFlowTypes.DATASET_ELEMENT_LEAF, TensorFlowTypes.TENSOR_TYPE);
    for (TypeReference array : TensorFlowTypes.KERAS_DATASET_ARRAYS)
      elementTypes.put(array, NumpyTypes.NDARRAY_TYPE);
    // A static shape's element, `t.shape[k]`, is a Python int (wala/ML#1104), so arithmetic over
    // the sizes has an int's type-level key as its result (wala/ML#1149). An axis of unknown size
    // is `None` at run time, which the key does not cover.
    elementTypes.put(TensorFlowTypes.STATIC_TENSOR_SHAPE, PythonTypes.PYTHON_INT);
    // So is an ndarray's shape's element, `a.shape[k]` (wala/ML#1159).
    elementTypes.put(NumpyTypes.STATIC_ARRAY_SHAPE, PythonTypes.PYTHON_INT);
    builder.setFreshElementTypes(elementTypes);
    // An array's element, read by an index, and its slice are views sharing the array's memory, so
    // a store into one stores into the array (wala/ML#1491).
    Set<TypeReference> viewTypes = HashSetFactory.make();
    viewTypes.add(NumpyTypes.NDARRAY_TYPE);
    viewTypes.addAll(TensorFlowTypes.KERAS_DATASET_ARRAYS);
    builder.setViewTypes(viewTypes);
    // The `dict` that `tf.data.Dataset.map` hands its function beside the receiver exists only when
    // the receiver's element structure may be a dict, so a map function over a dataset of any other
    // element sees no container (wala/ML#1088).
    // `tf.GradientTape.gradient` returns a list of gradients for a list of sources, and a tuple
    // for a tuple, so its result holds the container exactly when `sources` may be one
    // (wala/ML#464).
    Map<TypeReference, List<PythonSSAPropagationCallGraphBuilder.ConditionalAllocation>>
        conditionalAllocations =
            new HashMap<>(
                Map.of(
                    TensorFlowTypes.MAP_ARGUMENT_TYPE,
                    List.of(
                        new PythonSSAPropagationCallGraphBuilder.ConditionalAllocation(
                            "element_structure", PythonTypes.dict)),
                    TensorFlowTypes.GRADIENT.getDeclaringClass(),
                    List.of(
                        new PythonSSAPropagationCallGraphBuilder.ConditionalAllocation(
                            "sources", PythonTypes.list),
                        new PythonSSAPropagationCallGraphBuilder.ConditionalAllocation(
                            "sources", PythonTypes.tuple))));
    // An iterator allocates the element only for a dataset whose producer marks it as not
    // mirrored (wala/ML#1190), so a mirrored dataset's element is its mirror alone.
    for (TypeReference next : TensorFlowTypes.DATASET_ITERATOR_NEXT_METHODS)
      conditionalAllocations.put(
          next,
          List.of(
              new PythonSSAPropagationCallGraphBuilder.ConditionalAllocation(
                  "legacy_element", TensorFlowTypes.DATASET_ELEMENT_TYPE)));
    // A Keras `fit`, `evaluate` or `predict` cuts a value it packs for the step into batches only
    // when `x` is no dataset, which it iterates instead (wala/ML#1367): the pack's `x` field leaves
    // datasets out, so the batches are allocated once that field may hold anything.
    for (TypeReference packing : TensorFlowTypes.MODEL_PACKING_METHODS)
      conditionalAllocations.put(
          packing,
          List.of(
              new PythonSSAPropagationCallGraphBuilder.ConditionalAllocation(
                  "x", TensorFlowTypes.FIT_BATCH_TYPE, true)));
    builder.setConditionalAllocations(conditionalAllocations);
    // A Keras `fit`, `evaluate` or `predict` packs `x` for the step only when it is not a dataset:
    // the step receives a dataset's element, which the summary iterates `x` for (wala/ML#997).
    // The classes are those whose summaries define `__iter__`. The step then takes its data
    // itself as its inputs only when the data is no tuple, list or pack, whose first member it
    // takes instead.
    // The pack's slots hold the batches of `x` and `y`, which are allocated only when the pack's
    // `x` field may hold something, and whose `source` is the value itself (wala/ML#1367).
    Set<TypeReference> datasets =
        Set.of(
            TensorFlowTypes.DATASET,
            TensorFlowTypes.TEXT_LINE_DATASET_TYPE,
            TensorFlowTypes.TFRECORD_DATASET_TYPE,
            TensorFlowTypes.TFDS_DATASET_TYPE);
    builder.setExcludingStores(
        Map.of(
            TensorFlowTypes.FIT_DATA_TYPE,
            Map.of("x", datasets),
            TensorFlowTypes.FIT_BATCH_TYPE,
            Map.of("source", datasets),
            TensorFlowTypes.STEP_INPUTS_TYPE,
            Map.of(
                "whole",
                Set.of(
                    PythonTypes.tuple,
                    PythonTypes.list,
                    PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE,
                    TensorFlowTypes.FIT_DATA_TYPE))));
    // A fresh array the builder allocates gets the methods the NumPy summaries attach to every
    // array they allocate (wala/ML#1009); wala/ML#551 moves them to the class.
    // A tensor's `shape` attribute reads its static shape, whose `as_list()` is a list of Python
    // ints, so a points-to client can tell those ints from a tensor (wala/ML#1104). The shape and
    // its method are for points-to clients only, as `TensorFlowTypes` registers them: the
    // generators read a shape structurally, as they did before, through
    // `Util.excludeClientOnlyKeys`.
    Map<TypeReference, TypeReference> shapeTypes = new HashMap<>();
    shapeTypes.put(TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.STATIC_TENSOR_SHAPE);
    shapeTypes.put(TensorFlowTypes.VARIABLES_VARIABLE, TensorFlowTypes.STATIC_TENSOR_SHAPE);
    for (TypeReference component : TensorFlowTypes.DATASET_ELEMENT_COMPONENT_TYPES)
      shapeTypes.put(component, TensorFlowTypes.STATIC_TENSOR_SHAPE);
    shapeTypes.put(TensorFlowTypes.DATASET_ELEMENT_LEAF, TensorFlowTypes.STATIC_TENSOR_SHAPE);
    // A tensor's `get_shape()` returns the same shape, so a read of `get_shape` off a tensor
    // allocates the method whose call allocates it (wala/ML#1280).
    Map<TypeReference, TypeReference> getShapeTypes = new HashMap<>();
    for (TypeReference tensor : shapeTypes.keySet())
      getShapeTypes.put(tensor, TensorFlowTypes.STATIC_TENSOR_SHAPE_GET_SHAPE);
    // A `tf.TensorSpec`'s `shape` is a tensor shape as well, and a spec has no `get_shape`
    // (wala/ML#1280).
    shapeTypes.put(TensorFlowTypes.TENSOR_SPEC, TensorFlowTypes.STATIC_TENSOR_SHAPE);
    // An ndarray's `shape` attribute reads its shape, a tuple of Python ints, for points-to clients
    // only, as a tensor's does (wala/ML#1159).
    shapeTypes.put(NumpyTypes.NDARRAY_TYPE, NumpyTypes.STATIC_ARRAY_SHAPE);
    for (TypeReference array : TensorFlowTypes.KERAS_DATASET_ARRAYS)
      shapeTypes.put(array, NumpyTypes.STATIC_ARRAY_SHAPE);
    builder.setFreshAttributeTypes(Map.of("shape", shapeTypes, "get_shape", getShapeTypes));
    builder.setFreshArrayAttributes(
        Map.of(
            NumpyTypes.NDARRAY_TYPE,
            NumpyTypes.NDARRAY_ATTRIBUTES,
            TensorFlowTypes.STATIC_TENSOR_SHAPE,
            Map.of("as_list", TensorFlowTypes.STATIC_TENSOR_SHAPE_AS_LIST)));

    final ContextSelector base = builder.getContextSelector();
    // A program function whose own string has two sites (it was called with one of its caller's
    // parameters, see `ForwardingCallStringSelector`) gives the framework methods it calls at
    // least three, so the second site still separates its callers after the call it makes
    // (wala/ML#1305).
    final ContextSelector targetedCFA =
        new CallStringContextSelector(new ContextInsensitiveSelector()) {
          @Override
          protected int getLength(CGNode caller, CallSiteReference site, IMethod target) {
            int depth = PythonTensorAnalysisEngine.this.targetedCfaDepth;
            // Depth 0 stays context-insensitive.
            return depth > 0
                    && ForwardingCallStringSelector.isProgramFunction(caller)
                    && ForwardingCallStringSelector.callStringLength(caller) >= 2
                ? Math.max(depth, 3)
                : depth;
          }
        };
    final IClass modelClass = cha.lookupClass(TensorFlowTypes.MODEL.getDeclaringClass());
    final IClass comprehensionClass = cha.lookupClass(PythonTypes.comprehension);
    final IClass filterClass = cha.lookupClass(PythonTypes.filter);

    // The trampoline-receiver rules must stay outermost: the targeted-CFA routing below matches
    // trampoline classes too (a `$Foo/call` trampoline ends in a forward-method segment), and
    // call strings re-collapse the per-receiver distinction those rules establish (wala/ML#679).
    builder.setContextSelector(
        new TrampolineReceiverContextSelector(
            new ContextSelector() {
              @Override
              public Context getCalleeTarget(
                  CGNode caller,
                  CallSiteReference site,
                  IMethod callee,
                  InstanceKey[] actualParameters) {
                // Apply k-CFA for any methods in the target framework, which includes internal
                // helpers, as well as methods declared on user-defined `tf.keras.Model` subclasses
                // (e.g. `NeuralNet.call`). Without the latter, a user model called from multiple
                // sites (train vs. test) merges into one context-insensitive node, collapsing its
                // layer-output allocations across callers and losing per-context shape
                // (wala/ML#530).
                //
                // A comprehension's machinery (its trampoline, element function and filters) takes
                // the context of the function the comprehension is written in (wala/ML#955).
                // Given a context of its own, one node served every caller, so a value computed
                // per element joined across all of them: a merger called by drivers whose loaders
                // yield int32 and int64 read both in every context. Inheriting, rather than
                // extending the call string, also keeps every call MADE from an element function
                // on the enclosing function's string, since a deeper string would still end in
                // the trampoline's and the element function's own sites and merge again.
                if (isComprehensionMachinery(callee, comprehensionClass, filterClass))
                  return caller.getContext();
                // The `iter` and `next` builtins a loop is lowered to (wala/ML#1010) are keyed on
                // the calling node and the site. The element read they replace was
                // intraprocedural, so it never merged across the callers of the function it is
                // in; under a call string they had one node per site, and a function called with
                // two iterables read both in every context. The site stays in the key, since one
                // node can iterate several values, and a node so keyed has the calls it makes (the
                // iteration protocol's methods) keyed on it in turn by the trampoline rules.
                if (isIterationBuiltin(callee)) return new CallerSiteContext(caller, site);
                if (receivesTargetedContext(callee, modelClass)) {
                  return targetedCFA.getCalleeTarget(caller, site, callee, actualParameters);
                }
                return base.getCalleeTarget(caller, site, callee, actualParameters);
              }

              @Override
              public IntSet getRelevantParameters(CGNode caller, CallSiteReference site) {
                return base.getRelevantParameters(caller, site);
              }
            }));

    return builder;
  }

  /**
   * Whether the given method belongs to a comprehension's machinery: the trampoline that drives it,
   * its element function, or one of its {@code if} filters. All three are declared on subclasses of
   * the front end's {@code comprehension} and {@code filter} code-body types.
   *
   * @param callee The method.
   * @param comprehensionClass The front end's comprehension type, or {@code null}.
   * @param filterClass The front end's filter type, or {@code null}.
   * @return Whether {@code callee} belongs to a comprehension's machinery.
   */
  private static boolean isComprehensionMachinery(
      IMethod callee, IClass comprehensionClass, IClass filterClass) {
    IClassHierarchy cha = callee.getClassHierarchy();
    IClass c = callee.getDeclaringClass();
    return (comprehensionClass != null && cha.isSubclassOf(c, comprehensionClass))
        || (filterClass != null && cha.isSubclassOf(c, filterClass));
  }

  /**
   * Whether the given method is one of the {@code iter} and {@code next} builtins a loop is lowered
   * to (wala/ML#1010).
   *
   * @param callee The method being dispatched.
   * @return Whether {@code callee} is declared by the {@code iter} or {@code next} builtin.
   */
  private static boolean isIterationBuiltin(IMethod callee) {
    TypeReference declaring = callee.getDeclaringClass().getReference();
    return declaring.equals(PythonTypes.ITER_BUILTIN) || declaring.equals(PythonTypes.NEXT_BUILTIN);
  }

  /**
   * Determines whether {@code callee} is declared on a user-defined subclass of {@code
   * tf.keras.Model}. Walks the declaring class's superclass chain looking for {@code modelClass}.
   * Methods on such classes (the forward-pass {@code call}/{@code predict}) receive deep context so
   * a model invoked from multiple call sites does not merge its layer-output allocations
   * (wala/ML#530).
   *
   * @param callee The method being dispatched.
   * @param modelClass The resolved {@code tf.keras.Model} class, or {@code null} if it is absent
   *     from the class hierarchy (in which case no method is treated as a model-subclass method).
   * @return {@code true} if {@code callee}'s declaring class transitively extends {@code
   *     modelClass}; {@code false} otherwise.
   */
  private static boolean isModelSubclassMethod(IMethod callee, IClass modelClass) {
    if (modelClass == null) return false;
    for (IClass c = callee.getDeclaringClass(); c != null; c = c.getSuperclass())
      if (c.equals(modelClass)) return true;
    return false;
  }

  /**
   * The class-name prefix of the numpy summaries. They receive the same targeted context as the
   * framework's own methods (wala/ML#955): a numpy summary such as {@code np.array} allocates a
   * tensor-like value whose generator reads its argument through the summary's callers, so one
   * context-insensitive node served every caller and a call made from one driver's data typed the
   * value for all of them.
   */
  private static final String NUMPY_SUMMARY_CLASS_PREFIX = "Lnumpy/";

  /**
   * Determines whether {@code method} receives deep ({@code targetedCfaDepth}) k-CFA context rather
   * than the context-insensitive base. This is the routing decision the call-graph builder's
   * context selector applies (framework-API methods and {@code tf.keras.Model} forward methods); it
   * is also the eligibility gate for the depth-too-short signal (wala/ML#601), since only these
   * methods' contexts are governed by {@code targetedCfaDepth} &mdash; a ⊤ elsewhere cannot be
   * resolved by deepening it.
   *
   * @param method The method whose context routing is being decided.
   * @param modelClass The resolved {@code tf.keras.Model} class, or {@code null} when absent.
   * @return {@code true} if {@code method} is routed through the targeted k-CFA selector.
   */
  private boolean receivesTargetedContext(IMethod method, IClass modelClass) {
    String declaringClass = method.getDeclaringClass().getName().toString();
    return declaringClass.contains(targetFramework)
        || declaringClass.startsWith(NUMPY_SUMMARY_CLASS_PREFIX)
        || isModelSubclassMethod(method, modelClass)
        || isUserModelForwardMethod(declaringClass);
  }

  /**
   * Heuristic fallback for {@link #isModelSubclassMethod}: the front-end does not yet record a user
   * model class's framework base class, so {@code class NeuralNet(Model)} has superclass {@code
   * Lobject} rather than {@code tf.keras.Model} and the CHA-subtype check above never matches (see
   * <a href="https://github.com/wala/ML/issues/571">wala/ML#571</a>). Until then, recognize a user
   * model's forward method structurally by its declaring class name: a script-defined class whose
   * final segment is a Keras forward-pass method ({@code call}, {@code __call__}, or {@code
   * predict}). Once wala/ML#571 lands, this heuristic can be removed in favor of {@link
   * #isModelSubclassMethod}.
   *
   * @param calleeClass The declaring class name of the dispatched method.
   * @return {@code true} if {@code calleeClass} names a user-defined model forward method.
   */
  private static boolean isUserModelForwardMethod(String calleeClass) {
    return calleeClass.contains("script ")
        && (calleeClass.endsWith("/" + PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS)
            || calleeClass.endsWith("/" + PythonTypes.CALLABLE_METHOD_NAME)
            || calleeClass.endsWith("/predict"));
  }

  /** A "fake" function name in the summaries that indicates that an API produces a new tensor. */
  public static final String TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME = "read_data";

  /**
   * System property naming the wala/ML#756 order-perturbation seed: a {@code long} that seeds a
   * deterministic shuffle of the demand-root order and the worklist engine's cycle-internal orders.
   * The {@link #SHUFFLE_CYCLES_VARIABLE} environment variable is its fallback.
   */
  public static final String SHUFFLE_CYCLES_PROPERTY = "ariadne.typeResolution.shuffleCycles";

  /** Environment-variable fallback of {@link #SHUFFLE_CYCLES_PROPERTY}. */
  public static final String SHUFFLE_CYCLES_VARIABLE = "ARIADNE_SHUFFLE_CYCLES";

  /**
   * System property naming the wala/ML#753 post-settlement replay filter: semicolon-separated
   * substrings selecting the settled shape queries whose transfers re-run read-only against the
   * settled state, logging each aggregation's per-member results. Plain segments match pure-⊤
   * queries by key string; {@code value:}-prefixed segments match any shape query by value string.
   * The {@link #REPLAY_FILTER_VARIABLE} environment variable is its fallback.
   */
  public static final String REPLAY_FILTER_PROPERTY = "ariadne.typeResolution.replayFilter";

  /** Environment-variable fallback of {@link #REPLAY_FILTER_PROPERTY}. */
  public static final String REPLAY_FILTER_VARIABLE = "ARIADNE_REPLAY_FILTER";

  private static final Logger LOGGER = Logger.getLogger(PythonTensorAnalysisEngine.class.getName());

  /**
   * The parameter of the {@code tf.while_loop} summary holding {@code loop_vars}, after {@code
   * self}, {@code cond} and {@code body} (wala/ML#1379).
   */
  private static final int WHILE_LOOP_VARS_PARAMETER = 3;

  /**
   * The position of {@code shape_invariants} in a {@code tf.while_loop} call, after the callee,
   * {@code cond}, {@code body} and {@code loop_vars} (wala/ML#1379).
   */
  private static final int WHILE_LOOP_SHAPE_INVARIANTS_POSITION = 4;

  /** The parameter of the {@code tf.while_loop} summary holding {@code body} (wala/ML#1379). */
  private static final int WHILE_LOOP_BODY_PARAMETER = 2;

  /** The package of the {@code tf.data} transformation summaries, whose callbacks run traced. */
  private static final String TF_DATA_PACKAGE = "Ltensorflow/data/";

  /** {@code Dataset.from_generator}'s summary, whose generator runs eagerly. */
  private static final String FROM_GENERATOR_TYPE = "Ltensorflow/data/Dataset/from_generator";

  /**
   * The Keras model summary class, whose {@code fit}, {@code evaluate} and {@code predict} methods
   * are its nested classes and run the model's steps traced.
   */
  private static final String KERAS_MODEL_TYPE = "Ltensorflow/keras/models/Model";

  /** {@code tf.function}'s summary. */
  private static final String TF_FUNCTION_TYPE = "Ltensorflow/class/function";

  /**
   * The {@code Function} {@code tf.function} returns, which its decorator-factory form applies to
   * the decorated function.
   */
  private static final String TF_FUNCTION_OBJECT_TYPE = "Ltensorflow/class/Function";

  /** {@code tf.py_function}'s summary, whose function runs eagerly. */
  private static final String PY_FUNCTION_TYPE = "Ltensorflow/functions/py_function";

  /** {@code tf.numpy_function}'s summary, whose function runs eagerly. */
  private static final String NUMPY_FUNCTION_TYPE = "Ltensorflow/functions/numpy_function";

  private static final MethodReference conv2d =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/conv2d")),
          AstMethodReference.fnSelector);

  private static final MethodReference conv3d =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/conv3d")),
          AstMethodReference.fnSelector);

  private static final MethodReference reshape =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.string2TypeName("Ltensorflow/functions/reshape")),
          AstMethodReference.fnSelector);

  private static final MethodReference placeholder =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/placeholder")),
          AstMethodReference.fnSelector);

  /** The Python attribute name for {@code tf.Tensor.set_shape}, used by the IR-syntactic scan. */
  private static final String SET_SHAPE_ATTRIBUTE = "set_shape";

  /**
   * The attributes whose read describes a structure their receiver holds (wala/ML#1280): a
   * dataset's {@code element_spec} is the structure of its element, with a {@code tf.TensorSpec} in
   * place of each component. A dataset {@code tfds.load} returns, a dataset of a file's lines or
   * records and a dataset of file names are no subclasses of {@code Dataset}, but hold their
   * elements as one does.
   *
   * <p>The structure has two sources. A dataset whose element is mirrored holds it in its {@code
   * mirrored_element} field. A dataset whose element is not mirrored holds the marker of that in
   * its {@code legacy_element} field, and its {@code map} method object carries the element's
   * structure: what the function of the {@code map} it descends from returns, or the marker for an
   * element that is one value. That structure is the same object for every dataset made from the
   * mapped one, a batch of it too, so its descriptions are located: each is read from its dataset,
   * at its path, by {@link TensorGeneratorFactory#describedElementTypes}.
   */
  private static final Map<String, DescriptorAttribute> DESCRIPTOR_ATTRIBUTES =
      Map.of(
          "element_spec",
          new DescriptorAttribute(
              Set.of(
                  TensorFlowTypes.DATASET,
                  TensorFlowTypes.TFDS_DATASET_TYPE,
                  TensorFlowTypes.TEXT_LINE_DATASET_TYPE,
                  TensorFlowTypes.TFRECORD_DATASET_TYPE,
                  TensorFlowTypes.LIST_FILES_DATASET_TYPE),
              List.of(
                  new DescriptorSource(null, List.of("mirrored_element"), false),
                  new DescriptorSource(
                      "legacy_element", List.of("map", "element_structure"), true)),
              TensorFlowTypes.DATASET_ELEMENT_STRUCTURE_TYPES,
              TensorFlowTypes.TENSOR_SPEC));

  /**
   * WALA allocation types whose Python counterparts expose a public {@code set_shape} method
   * ({@code tf.Tensor} and {@code tf.SparseTensor}). Used as a receiver-type whitelist by {@link
   * #getSetShapeCallsSyntactic} to filter out non-tensor receivers that happen to invoke {@code
   * set_shape}. {@code tf.RaggedTensor} and {@code tf.IndexedSlices} aren't included pending
   * verified test fixtures.
   */
  private static final Set<TypeReference> SET_SHAPE_RECEIVER_TYPES =
      Set.of(TENSOR_FUNCTIONS_TYPE, TENSOR_TYPE, SPARSE_TENSOR_FUNCTIONS_TYPE, SPARSE_TENSOR_TYPE);

  private static final MethodReference convert_to_tensor =
      MethodReference.findOrCreate(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader,
              TypeName.string2TypeName("Ltensorflow/functions/convert_to_tensor")),
          AstMethodReference.fnSelector);

  private static final MethodReference ENUMERATE =
      MethodReference.findOrCreate(PythonTypes.ENUMERATE_BUILTIN, AstMethodReference.fnSelector);

  private static final MethodReference NEXT =
      MethodReference.findOrCreate(PythonTypes.NEXT_BUILTIN, AstMethodReference.fnSelector);

  private final Map<PointerKey, AnalysisError> errorLog = HashMapFactory.make();

  /**
   * A tensor value that resolved to ⊤ (unknown) at a call-string context saturated to the
   * configured {@code targetedCfaDepth} (wala/ML#601). Because the value's node is routed through
   * the targeted k-CFA selector (see {@link #receivesTargetedContext}) and its call string was
   * truncated at the depth budget, a deeper {@code targetedCfaDepth} might separate the merged
   * caller contexts and resolve the value; a ⊤ at an unsaturated context (its call string reached
   * the call-graph root within the budget) cannot be helped by more depth, so it is not recorded.
   * The signal over-approximates: saturation is necessary but not sufficient for a depth-induced ⊤,
   * matching the warning (not error) semantics of the Java 8 Stream Refactoring precedent (see <a
   * href="https://github.com/wala/ML/issues/601">wala/ML#601</a>).
   *
   * @param pointerKey The local pointer key of the ⊤ value.
   * @param node The call-graph node holding the value.
   * @param valueNumber The value number within {@code node}.
   * @param callStringLength The (saturated) call-string length of {@code node}'s context, at least
   *     the configured {@code targetedCfaDepth}.
   */
  public record DepthLimitedResult(
      LocalPointerKey pointerKey, CGNode node, int valueNumber, int callStringLength) {}

  private final List<DepthLimitedResult> depthLimitedResults = new ArrayList<>();

  /**
   * An allocator whose shape argument did not resolve, with the classified reason (wala/ML#735).
   * The reason triages the wala/ML#370 annotation worklist: {@link
   * TensorGenerator.ShapeUnresolutionCause#CONTENT_DEPENDENT} is a genuine annotation candidate
   * (the shape depends on runtime content), while {@link
   * TensorGenerator.ShapeUnresolutionCause#RECOVERABLE_GAP} is an analyzer precision gap that a
   * #370 annotation would wrongly paper over.
   *
   * @param pointerKey The pointer key of the allocator's ⊤-shape result (a synthetic {@code do()}
   *     {@code ReturnValueKey} for a manually anchored allocator, or a local for a caller-site
   *     one).
   * @param cause The classified reason the shape argument did not resolve.
   */
  public record ShapeAnnotationCandidate(
      PointerKey pointerKey, TensorGenerator.ShapeUnresolutionCause cause) {}

  private final List<ShapeAnnotationCandidate> shapeAnnotationCandidates = new ArrayList<>();

  /**
   * Removes from the dataflow graph every isolated node whose only statements are the list
   * repetition and concatenation model's side effects (wala/ML#960). That model registers a side
   * effect on each binop operand's variable to learn whether a list key arrives; the propagation
   * system then lists the variable in its flow graph as a node with no edge, and this analysis
   * would count and dump it as a tensor variable of the function although nothing about its value
   * changed and, on the graph without the model, it was no node at all. A variable with any other
   * statement, or any edge, stays.
   *
   * @param builder The builder whose propagation system holds the statements.
   * @param dataflow The duplicated flow graph to prune.
   */
  private static void pruneListOperationOnlyNodes(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    PropagationSystem system = builder.getPropagationSystem();
    List<PointsToSetVariable> pruned = new ArrayList<>();
    for (PointsToSetVariable v : dataflow) {
      if (dataflow.getPredNodeCount(v) > 0 || dataflow.getSuccNodeCount(v) > 0) continue;
      if (system.getStatementsThatDef(v).hasNext()) continue;
      Iterator<?> uses = system.getStatementsThatUse(v);
      boolean any = false;
      boolean only = true;
      while (uses.hasNext()) {
        Object statement = uses.next();
        any = true;
        if (!(statement instanceof UnaryStatement)
            || !(((UnaryStatement<?>) statement).getOperator()
                instanceof PythonSSAPropagationCallGraphBuilder.ListOperationOperator)) {
          only = false;
          break;
        }
      }
      if (any && only) pruned.add(v);
    }
    for (PointsToSetVariable v : pruned) dataflow.removeNode(v);
    LOGGER.fine(
        () ->
            "wala/ML#960 list-operation-only nodes pruned from the dataflow graph: "
                + pruned.size());
  }

  /**
   * Whether a value may hold an element a dataset iterator allocates, or one of the element's
   * components (wala/ML#1010).
   *
   * @param value The value.
   * @param builder The builder whose pointer analysis holds the value's set.
   * @return {@code true} iff the value's set holds such an allocation.
   */
  private static boolean readsDatasetElement(
      PointsToSetVariable value, PropagationCallGraphBuilder builder) {
    for (InstanceKey key : builder.getPointerAnalysis().getPointsToSet(value.getPointerKey())) {
      TypeReference type = key.concreteType().getReference();
      if (type.equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)
          || TensorFlowTypes.DATASET_ELEMENT_COMPONENT_TYPES.contains(type)) return true;
    }
    return false;
  }

  /**
   * Whether a store that leaves out tuples, as a Keras step's unpacking of its data does, leaves
   * out every value a variable holds once a dataset's generic element is taken for the tuple its
   * generator says it is (wala/ML#997): the step takes such an element's first member, which its
   * read at position 0 supplies, not the element whole. A generic element of a dataset whose
   * element is not known to be a tuple passes, since the step may take it whole.
   *
   * @param operator The store's assignment.
   * @param from The variable stored.
   * @param builder The builder whose pointer analysis holds the variable's set.
   * @return {@code true} iff each value is left out or is such an element.
   */
  private static boolean excludesAsUnpacked(
      PythonSSAPropagationCallGraphBuilder.ExcludingAssignOperator operator,
      PointsToSetVariable from,
      PropagationCallGraphBuilder builder) {
    if (!operator.excludesClass(PythonTypes.tuple)) return false;
    OrdinalSet<InstanceKey> values =
        builder.getPointerAnalysis().getPointsToSet(from.getPointerKey());
    if (values.isEmpty()) return false;
    boolean element = false;
    for (InstanceKey key : values) {
      if (operator.excludes(key)) continue;
      if (!isTupleElement(key, builder)) return false;
      element = true;
    }
    return element;
  }

  /**
   * Whether a value is a dataset's generic element whose datasets' generators all say it is a tuple
   * on every path ({@link TupleElementProvider#yieldsOnlyTuples}), not only on some (wala/ML#997).
   *
   * @param key The value.
   * @param builder The builder.
   * @return {@code true} iff it is such an element.
   */
  private static boolean isTupleElement(InstanceKey key, PropagationCallGraphBuilder builder) {
    if (!key.concreteType().getReference().equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)
        || !(key instanceof AllocationSiteInNode allocation)) return false;
    List<TensorGenerator> datasets =
        DatasetIteratorElementGenerator.datasetsOf(List.of(allocation), builder);
    if (datasets.isEmpty()) return false;
    for (TensorGenerator dataset : datasets)
      if (!(dataset instanceof TupleElementProvider tep) || !tep.yieldsOnlyTuples(builder))
        return false;
    return true;
  }

  /**
   * Whether a read of a Keras step's unpacked inputs holds generic dataset elements that are all
   * tuples (wala/ML#997): the step takes such an element's first member, which flows into the
   * inputs from the data's read at position 0, so the read is no source of the whole element, which
   * would join the label's types into the inputs.
   *
   * @param get The read.
   * @param node The node holding it.
   * @param value The read's value.
   * @param builder The builder.
   * @return {@code true} iff the read is of the step's inputs and every generic element it holds is
   *     a tuple.
   */
  private static boolean readsUnpackedTupleElement(
      SSAGetInstruction get,
      CGNode node,
      PointsToSetVariable value,
      PropagationCallGraphBuilder builder) {
    if (get.isStatic()) return false;
    OrdinalSet<InstanceKey> holders =
        builder
            .getPointerAnalysis()
            .getPointsToSet(
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(node, get.getRef()));
    if (holders.isEmpty()) return false;
    for (InstanceKey holder : holders)
      if (!holder.concreteType().getReference().equals(TensorFlowTypes.STEP_INPUTS_TYPE))
        return false;
    boolean element = false;
    for (InstanceKey key : builder.getPointerAnalysis().getPointsToSet(value.getPointerKey())) {
      if (!key.concreteType().getReference().equals(TensorFlowTypes.DATASET_ELEMENT_TYPE)) continue;
      if (!isTupleElement(key, builder)) return false;
      element = true;
    }
    return element;
  }

  /**
   * Removes from the dataflow graph each edge of a field store that leaves out every value its
   * source holds (wala/ML#997); see {@link
   * PythonSSAPropagationCallGraphBuilder#setExcludingStores}. The store puts none of those values
   * into the field, but the flow graph lists it as an edge like an assignment, so the field would
   * take the source's tensor types: a Keras {@code fit} given a dataset would type its pack's slot
   * with the dataset's whole element, and the step's read of the slot with it. A source that also
   * holds a value the store keeps keeps its edge, which then carries the excluded values' types
   * too, an over-approximation.
   *
   * @param builder The builder whose propagation system holds the statements.
   * @param dataflow The duplicated flow graph to prune.
   */
  private static void pruneExcludedStores(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    PropagationSystem system = builder.getPropagationSystem();
    List<Pair<PointsToSetVariable, PointsToSetVariable>> pruned = new ArrayList<>();
    for (PointsToSetVariable v : dataflow) {
      Iterator<?> defs = system.getStatementsThatDef(v);
      while (defs.hasNext())
        if (defs.next() instanceof UnaryStatement<?> statement
            && statement.getOperator()
                instanceof PythonSSAPropagationCallGraphBuilder.ExcludingAssignOperator operator
            && statement.getRightHandSide() instanceof PointsToSetVariable from
            && (operator.excludesAll(from) || excludesAsUnpacked(operator, from, builder))
            && dataflow.hasEdge(from, v)) pruned.add(Pair.make(from, v));
    }
    for (Pair<PointsToSetVariable, PointsToSetVariable> edge : pruned)
      dataflow.removeEdge(edge.fst, edge.snd);
    LOGGER.fine(() -> "wala/ML#997 excluded store edges pruned from the dataflow graph: " + pruned);
  }

  /** How many φs {@link #addCondition} follows from a condition toward its comparisons. */
  private static final int CONDITION_PHI_HOPS = 4;

  /**
   * Adds to the dataflow graph, as nodes of their own, the comparison results that a conditional
   * branch or an {@code assert} tests and that the graph lacks (wala/ML#1074).
   *
   * <p>The graph is the pointer analysis's flow graph, and a comparison result takes part in no
   * points-to constraint, so it is a node there only when it flows on, into a call or another
   * variable. One that only an {@code if}, a {@code while} or an {@code assert} tests is no node,
   * so it was never a dataflow source, and a consumer asking whether the branch tests a tensor read
   * nothing. As a node it is a source like any comparison, and the factory's comparison gate types
   * it or declines it.
   *
   * <p>The criterion is syntactic: a value tested by a conditional branch or an assertion in a node
   * of the call graph, whose definition is one of the six comparison operators, or a φ of such
   * values ({@code a > 0 and b < 1}, which the front end lowers to a φ of the operand Python
   * selects, and a chained comparison). A φ gets an edge, in this copy of the flow graph, from each
   * operand that has a node, whether a new comparison node or one the graph already held, so it
   * holds the join of their types; an operand with no node, such as a constant, contributes none.
   * The operand of a negation, {@code not (t > 0)}, gets its node too, but the negation does not:
   * Python's {@code not} of a tensor is a Python {@code bool}, whatever a tracing rewrite makes of
   * it. Each node is keyed on its calling node and value number, so contexts stay apart, and they
   * are added after {@link #pruneListOperationOnlyNodes}, which therefore cannot remove them. The
   * pointer analysis is unchanged: the variables are not registered with the propagation system.
   *
   * @param builder The builder whose call graph and heap model name the values.
   * @param dataflow The duplicated flow graph to extend.
   */
  private static void addConditionOnlyComparisons(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    Map<PointerKey, PointsToSetVariable> byKey = HashMapFactory.make();
    for (PointsToSetVariable v : dataflow) byKey.put(v.getPointerKey(), v);
    int before = byKey.size();
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      for (SSAInstruction instruction : ir.getInstructions())
        if (instruction instanceof SSAConditionalBranchInstruction
            || instruction instanceof AstAssertInstruction)
          addCondition(builder, dataflow, byKey, node, instruction.getUse(0), CONDITION_PHI_HOPS);
    }
    int added = byKey.size() - before;
    LOGGER.fine(
        () -> "wala/ML#1074 condition-only comparisons added to the dataflow graph: " + added);
  }

  /**
   * Gives a tested value its node in the dataflow graph when it is a comparison or a φ of
   * comparisons, as {@link #addConditionOnlyComparisons} describes.
   *
   * @param builder The builder whose heap model names the value.
   * @param dataflow The duplicated flow graph to extend.
   * @param byKey The graph's nodes by pointer key, updated with the nodes added.
   * @param node The node whose IR defines the value.
   * @param vn The value number.
   * @param hops How many more φs to follow.
   * @return The value's node, or {@code null} when it has none and is not such a value.
   */
  private static PointsToSetVariable addCondition(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointerKey, PointsToSetVariable> byKey,
      CGNode node,
      int vn,
      int hops) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    PointsToSetVariable existing = byKey.get(key);
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSABinaryOpInstruction binop && isComparison(binop.getOperator())) {
      if (existing != null || !comparesTensorValue(builder, node, binop)) return existing;
      PointsToSetVariable variable = new PointsToSetVariable(key);
      dataflow.addNode(variable);
      byKey.put(key, variable);
      return variable;
    }
    if (def instanceof SSAUnaryOpInstruction negation && hops > 0) {
      // `not (t > 0)`: the comparison is a tensor, so it gets its node, while the negation is
      // Python's truth test of it, a Python `bool`, so it gets none.
      addCondition(builder, dataflow, byKey, node, negation.getUse(0), hops - 1);
      return existing;
    }
    if (def instanceof SSAPhiInstruction phi && hops > 0) {
      List<PointsToSetVariable> operands = new ArrayList<>();
      for (int i = 0; i < phi.getNumberOfUses(); i++) {
        PointsToSetVariable operand =
            addCondition(builder, dataflow, byKey, node, phi.getUse(i), hops - 1);
        if (operand != null) operands.add(operand);
      }
      if (operands.isEmpty()) return existing;
      PointsToSetVariable variable = existing;
      if (variable == null) {
        variable = new PointsToSetVariable(key);
        dataflow.addNode(variable);
        byKey.put(key, variable);
      }
      for (PointsToSetVariable operand : operands)
        if (!dataflow.hasEdge(operand, variable)) dataflow.addEdge(operand, variable);
      return variable;
    }
    return existing;
  }

  /**
   * Whether a condition-only comparison has an operand whose points-to set holds a tensor value, an
   * allocation of one of {@link TensorGeneratorFactory#TENSOR_VALUE_TYPES}.
   *
   * <p>A condition-only comparison is added to the graph only on this evidence, which is narrower
   * than the factory's comparison gate. The gate takes any allocation in a tensor library's
   * namespace, a dispatched generator or an implicit key as evidence, so it also accepts a {@code
   * tf.Graph}, a class object such as {@code tf.Tensor}, a dictionary literal, or an operand that a
   * generator already types although it is a Python value, such as {@code x.shape.as_list()}. A
   * comparison that only a condition tests was never a node, so those readings had never applied to
   * it, and an {@code assert type(a) == tf.Tensor} or an {@code assert labels.ndim == 2} would now
   * read as a tensor. Its operands would also become nodes, through the comparison's broadcast type
   * feed. A comparison of a value that reaches only through dataflow, with no allocation, is
   * therefore not added (wala/ML#1074).
   *
   * @param builder The builder whose pointer analysis holds the operands' points-to sets.
   * @param node The node whose IR holds the comparison.
   * @param comparison The comparison.
   * @return {@code true} iff an operand may be a tensor value by its points-to set.
   */
  private static boolean comparesTensorValue(
      PropagationCallGraphBuilder builder, CGNode node, SSABinaryOpInstruction comparison) {
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    for (int i = 0; i < comparison.getNumberOfUses(); i++) {
      if (node.getIR().getSymbolTable().isConstant(comparison.getUse(i))) continue;
      PointerKey key =
          pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, comparison.getUse(i));
      // An implicit key is one WALA's builder leaves unmaterialized: a local defined by a constant
      // or a `new`, which in a program's own code is a literal, or a value with no use the
      // builder deems interesting, such as a field read or a φ that only this comparison reads.
      // The first kind holds no tensor value. The second kind can, and is skipped all the same
      // rather than materialized after the pointer analysis has converged; a tensor field read in
      // a condition is still typed in the tests, by another route, but nothing shows that every
      // such operand is (wala/ML#1086).
      if (builder.getPropagationSystem().isImplicit(key)) continue;
      for (InstanceKey instance : excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(key))) {
        TypeReference allocated =
            instance instanceof AllocationSiteInNode site
                ? site.concreteType().getReference()
                : instance instanceof ConcreteTypeKey concrete
                    ? concrete.type().getReference()
                    : null;
        if (allocated != null && TensorGeneratorFactory.TENSOR_VALUE_TYPES.contains(allocated))
          return true;
      }
    }
    return false;
  }

  /**
   * Whether a binary operator is one of Python's six comparison operators, which the front end
   * lowers to {@link CAstBinaryOp}s.
   *
   * @param operator The operator.
   * @return {@code true} iff it is {@code ==}, {@code !=}, {@code <}, {@code <=}, {@code >} or
   *     {@code >=}.
   */
  private static boolean isComparison(IBinaryOpInstruction.IOperator operator) {
    if (!(operator instanceof CAstBinaryOp binaryOp)) return false;
    switch (binaryOp) {
      case EQ:
      case NE:
      case LT:
      case LE:
      case GT:
      case GE:
        return true;
      default:
        return false;
    }
  }

  /**
   * Identifies the dataflow sources for tensor analysis.
   *
   * @param builder The {@link PropagationCallGraphBuilder} containing analysis information.
   * @param dataflow The graph of {@link PointsToSetVariable}s representing the pointer analysis
   *     system's constraint graph, where nodes are variables (points-to sets) and edges represent
   *     data flow.
   * @return A {@link Set} of {@link PointsToSetVariable}s that are considered tensor dataflow
   *     sources.
   */
  private static Set<PointsToSetVariable> getDataflowSources(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    Set<PointsToSetVariable> sources = HashSetFactory.make();
    CallGraph callGraph = builder.getCallGraph();
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();

    for (PointsToSetVariable src : dataflow) {
      PointerKey k = src.getPointerKey();

      // A seed outside any node's locals (wala/ML#1437): an index field of the list a summary
      // returns, holding the piece the summary writes there, which it allocates with implicit
      // pointer keys and which no subscript of the call's result reads where the list reaches a
      // dataset's element.
      if (TensorGenerator.isListPieceField(builder, k)
          || TensorGenerator.functionResultSlot(builder, k) != null) {
        sources.add(src);
        LOGGER.fine(
            () -> "Added dataflow source from a list piece a summary writes: " + describe(src));
        continue;
      }

      if (k instanceof LocalPointerKey) {
        LocalPointerKey kk = (LocalPointerKey) k;
        int vn = kk.getValueNumber();
        CGNode localPointerKeyNode = kk.getNode();
        DefUse du = localPointerKeyNode.getDU();
        SSAInstruction inst = du.getDef(vn);

        // A value defined in an arm a guard rules out is never made (wala/ML#1256).
        if (inst != null
            && inst.iIndex() >= 0
            && builder instanceof PythonSSAPropagationCallGraphBuilder python
            && localPointerKeyNode.getIR() != null
            && python.isDeferred(
                localPointerKeyNode, localPointerKeyNode.getIR().getBasicBlockForInstruction(inst)))
          continue;

        if (inst instanceof SSAAbstractInvokeInstruction) {
          // We potentially have a function call that generates a tensor.
          SSAAbstractInvokeInstruction ni = (SSAAbstractInvokeInstruction) inst;
          processInstruction(
              builder, ni, du, localPointerKeyNode, src, vn, sources, pointerAnalysis);
        } else if (inst instanceof SSABinaryOpInstruction) {
          // Binary operations (e.g. +, *) on tensors are also sources.
          sources.add(src);
          LOGGER.fine("Added dataflow source from binary op: " + describe(src) + ".");
        } else if (inst instanceof SSAGetInstruction
            && TensorGeneratorFactory.packComponentRead(src, builder) != null) {
          // The default Keras step's read of the data it is given (wala/ML#997) is a source, so
          // the component it selects is pinned below, as a user step's `x, y = data` is.
          sources.add(src);
          LOGGER.fine("Added dataflow source from a step's data read: " + describe(src) + ".");
        } else if (inst == null && isUntargetedStepData(src, builder)) {
          // A Keras step whose call passes no targets is handed the batch of its inputs alone as
          // its data (wala/ML#1360), which nothing else seeds: the pack it is read from is an
          // allocation, whose variable the dataflow does not hold.
          sources.add(src);
          LOGGER.fine(
              () -> "Added dataflow source from a step's untargeted data: " + describe(src));
        } else if (inst instanceof SSAGetInstruction get
            && readsDatasetElement(src, builder)
            && !readsUnpackedTupleElement(get, localPointerKeyNode, src, builder)) {
          // A Keras step's inputs read from the element of the dataset it iterates (wala/ML#997)
          // are a source, as a loop variable bound to the element is.
          sources.add(src);
          LOGGER.fine(() -> "Added dataflow source from a dataset element read: " + describe(src));
        } else if (TensorGeneratorFactory.isAppliedDatasetRead(src)) {
          // The dataset `Dataset.apply` hands the function it applies is a source: no assignment
          // carries the receiver's type across the method object's field.
          sources.add(src);
          LOGGER.fine(() -> "Added dataflow source from an applied dataset read: " + describe(src));
        } else if (UnaryOperation.isTensorUnaryOperator(inst)) {
          // Unary `-` and `~` on tensors are sources too; the factory declines non-tensor operands.
          sources.add(src);
          LOGGER.fine(() -> "Added dataflow source from unary op: " + describe(src) + ".");
        } else if (inst instanceof EachElementGetInstruction) {
          // We are potentially pulling a tensor out of a tensor iterable.
          EachElementGetInstruction eachElementGetInstruction = (EachElementGetInstruction) inst;

          // Don't add the source if the container has elements in it. In that case, we want to add
          // the individual elements themselves as sources instead.
          if (definitionIsNonScalar(eachElementGetInstruction, du))
            LOGGER.fine(
                "Definition of instruction: "
                    + eachElementGetInstruction
                    + " is non-scalar. Skipping...");
          else {
            LOGGER.fine(
                "Definition of instruction: "
                    + eachElementGetInstruction
                    + " is scalar. Processing...");

            // Find the potential tensor iterable definition.
            processInstruction(
                eachElementGetInstruction,
                du,
                localPointerKeyNode,
                src,
                sources,
                callGraph,
                pointerAnalysis);
          }
        } else if (inst instanceof PythonPropertyRead) {
          // We are potentially pulling a tensor out of a non-scalar tensor iterable.
          PythonPropertyRead propertyRead = (PythonPropertyRead) inst;

          // The content read inside the `iter` builtin's summary (see
          // `BuiltinFunctions.iterSummary`; wala/ML#698) must not seed: the summary node is shared
          // across its call site's calling contexts (1-CFA keys on the call site), so the
          // argument's points-to set unions every caller's dataset, and a seed here injects that
          // union into the shared iterator's content field, poisoning every context's `next`
          // result. The element type is instead recovered context-sensitively at each `next`
          // result, by chasing `iter`'s argument in the caller's frame.
          if (localPointerKeyNode
              .getMethod()
              .getReference()
              .getDeclaringClass()
              .equals(PythonTypes.ITER_BUILTIN)) {
            LOGGER.fine(
                () ->
                    "Skipping seeding of content read: "
                        + describe(src)
                        + " in the shared iter summary.");
            continue;
          }

          // What describes a dataset's element is not the element, and neither is what is read
          // off the description (wala/ML#1280).
          if (readsDescriptorAttribute(propertyRead, localPointerKeyNode, pointerAnalysis)
              || readsOffDescriptor(propertyRead, localPointerKeyNode, du, pointerAnalysis)) {
            LOGGER.fine(
                () -> "Skipping seeding of a read that describes an element: " + describe(src));
            continue;
          }

          // Find the potential tensor iterable definition.
          int objectRef = propertyRead.getObjectRef();
          SSAInstruction def = du.getDef(objectRef);

          // A comprehension's function reads a value its enclosing function binds lexically, so the
          // receiver of `[f(t[i]) for i in range(n)]` has no local def either (wala/ML#1179).
          if (def == null
              || (def instanceof AstLexicalRead
                  && TensorGeneratorFactory.isComprehensionFunction(localPointerKeyNode))) {
            // definition is unavailable from the local DefUse. Use interprocedural analysis using
            // the PA.
            boolean added =
                processInstructionInterprocedurally(
                    propertyRead, objectRef, localPointerKeyNode, src, sources, pointerAnalysis);

            // The object may be a parameter carrying a structured batch tuple materialized by a
            // summary (e.g., `flow_from_directory`'s `(images, labels)`; wala/ML#830). The dataset
            // check above cannot see it — the tuple is not a `tensorflow/data` allocation — but
            // the factory can: it resolves the read through the tuple's producer to the
            // per-position element generator. Seed only on that structured-element resolution, so
            // an ordinary attribute read on an opaque object stays unseeded. Gated to
            // constant-integer member reads before dispatching: a tuple position is read by a
            // numeric key, while the ubiquitous `self.attr` reads this branch also visits would
            // otherwise each pay a full (uncached) creator walk whose common outcome is an
            // exception.
            // A constant integer index, or a constant string key on an object with NO points-to
            // set (wala/ML#993): a dataset element is no allocation, so a parameter it is passed
            // to has an empty set, where `self` and every other object always has one. The gate
            // keeps the ubiquitous `self.attr` read off the generator walk, whose cost the comment
            // above describes; the generator then decides whether the object is a dataset element.
            if (!added
                && (readsConstantIntegerMember(propertyRead, localPointerKeyNode, pointerAnalysis)
                    || (readsConstantStringMember(
                            propertyRead, localPointerKeyNode, pointerAnalysis)
                        && excludeClientOnlyKeys(
                                pointerAnalysis.getPointsToSet(
                                    pointerAnalysis
                                        .getHeapModel()
                                        .getPointerKeyForLocal(localPointerKeyNode, objectRef)))
                            .isEmpty()))) {
              try {
                TensorGenerator generator = getGenerator(src, builder);

                // A Keras step's read of data that joins its pack with the element of the pack's
                // dataset is such a read too (wala/ML#1213).
                if (generator instanceof DatasetTupleElementGenerator
                    || isFitComponentRead(generator, builder)) {
                  sources.add(src);
                  LOGGER.fine(
                      () ->
                          "Added dataflow source from tuple-element read: " + describe(src) + ".");
                  added = true;
                }
              } catch (IllegalArgumentException e) {
                LOGGER.log(Level.FINE, e, () -> "Not a tuple-element read: " + propertyRead + ".");
              }
            }

            // An integer subscript of a tensor that arrives as a parameter (`x[0]`, or `x[i]` in a
            // loop over `range`) reads one element along the receiver's leading axis. The receiver
            // has no def
            // in this node, so neither the def-chain walks below nor the dataset check above reach
            // it; the factory types it as an element of the receiver's own producer, found through
            // the parameter's creators, and seeds only on that resolution. A parameter holding a
            // Python list or tuple of tensors has no tensor producer, so its element read stays
            // unseeded and the pointer analysis carries the stored element to the result. Gated
            // to integer members, so the `self.attr` reads this branch also visits never pay the
            // generator walk.
            if (!added
                && TensorGeneratorFactory.readsIntegerIndex(
                    localPointerKeyNode, propertyRead.getMemberRef(), builder)) {
              if (readsTensorElement(src, builder)) {
                sources.add(src);
                LOGGER.fine(
                    () ->
                        "Added dataflow source from an integer subscript of a parameter: "
                            + describe(src)
                            + ".");
              }
            }
          } else if (def instanceof EachElementGetInstruction
              || def instanceof PythonPropertyRead
              || def instanceof PythonInvokeInstruction) {
            boolean added = false;

            // When the iterated object itself came from a container read (its def is a property
            // read, e.g. `d = [ds, other][0]`; wala/ML#648) or is the result of a call that
            // returns a dataset (`for e in loader.load_mapped():`; wala/ML#847), it may point
            // directly to a dataset. Check its points-to set before the def-chain walk below,
            // which would otherwise climb past the dataset (to the container, or through the
            // called function's own body) and miss it. A nullary call's invoke also fails the
            // `next()` arm's use-count gate below, so without this check a whole-element read of
            // a call-returned dataset never seeds. Gated to dataset instances inside, so
            // attribute reads on non-dataset objects are unaffected. wala/ML#648, wala/ML#847.
            if (def instanceof PythonPropertyRead || def instanceof PythonInvokeInstruction) {
              added =
                  processInstructionInterprocedurally(
                      propertyRead, objectRef, localPointerKeyNode, src, sources, pointerAnalysis);
            }

            // we may be invoking `next()` on a dataset.
            if (!added
                && def instanceof SSAAbstractInvokeInstruction
                && def.getNumberOfUses() > 1) {
              SSAAbstractInvokeInstruction invokeInstruction = (SSAAbstractInvokeInstruction) def;
              added =
                  processInstruction(
                      builder,
                      invokeInstruction,
                      du,
                      localPointerKeyNode,
                      src,
                      vn,
                      sources,
                      pointerAnalysis);
            }

            if (!added)
              added =
                  processInstruction(
                      def, du, localPointerKeyNode, src, sources, callGraph, pointerAnalysis);

            // A component two reads or more into a result a generator models by path, such as the
            // first sequence `tf.keras.backend.ctc_decode(...)[0][0]` reads, or a row of a
            // component, as `ctc_decode(...)[1][0]` reads of the log probabilities (wala/ML#1468):
            // the factory composes the reads into a path of the producer's result, so seed on that
            // resolution, as the tuple-element read of an object with no def does above. A single
            // read keeps its own route.
            if (!added
                && def instanceof PythonPropertyRead
                && readsConstantIntegerMember(propertyRead, localPointerKeyNode, pointerAnalysis))
              try {
                TensorGenerator generator = getGenerator(src, builder);
                boolean row = generator instanceof TensorElementGenerator;
                if (row) generator = ((TensorElementGenerator) generator).getUnderlying();
                if (generator instanceof DatasetTupleElementGenerator element
                    && element.getPath().size() > (row ? 0 : 1)) {
                  sources.add(src);
                  added = true;
                  LOGGER.fine(
                      () -> "Added dataflow source from a nested component read: " + describe(src));
                }
              } catch (IllegalArgumentException e) {
                LOGGER.log(
                    Level.FINE, e, () -> "Not a nested component read: " + propertyRead + ".");
              }

            // An integer subscript of a component unpacked from a parameter in this node (`a, gt =
            // inputs` then `gt[i]`): the receiver's def is the constant-index read of the
            // parameter, so the parameter arm above does not see it, and the def-chain walk stops
            // at the parameter. The factory types the subscript as an element of the component's
            // producer, as it does for a parameter receiver; seed only on that resolution, under
            // the same integer-index rule, so a list component's element and a slice or tuple
            // index stay unseeded.
            if (!added
                && def instanceof PythonPropertyRead receiverRead
                && du.getDef(receiverRead.getObjectRef()) == null
                && isConstantInteger(localPointerKeyNode, receiverRead.getMemberRef())
                && TensorGeneratorFactory.readsIntegerIndex(
                    localPointerKeyNode, propertyRead.getMemberRef(), builder)
                && readsTensorElement(src, builder)) {
              sources.add(src);
              LOGGER.fine(
                  () ->
                      "Added dataflow source from an integer subscript of a component of a"
                          + " parameter: "
                          + describe(src)
                          + ".");
            }

            // An integer subscript of a value a call returns, `w[0]` after `w = f()`, or of a
            // component unpacked from one, `v[0]` after `u, v = f()` (wala/ML#1478): the def-chain
            // walk stops at a call that is not a model's `do`, as a call of the program's own
            // function is, so neither arm above seeds it. The factory types the subscript as an
            // element of the
            // returned value's producer; seed only on that resolution, under the same
            // integer-index rule, so an element of a returned list stays unseeded.
            if (!added
                && isCallResultOrComponent(def, du, localPointerKeyNode)
                && TensorGeneratorFactory.readsIntegerIndex(
                    localPointerKeyNode, propertyRead.getMemberRef(), builder)
                && readsTensorElement(src, builder)) {
              sources.add(src);
              added = true;
              LOGGER.fine(
                  () ->
                      "Added dataflow source from an integer subscript of a returned value: "
                          + describe(src)
                          + ".");
            }

            // A subscript adding an axis to an array read off another value, such as one a Keras
            // dataset loader's tuple unpacks to, `x_train[..., None]`, is seeded as one over an
            // elementwise result is below (wala/ML#400).
            if (!added)
              try {
                if (NdarraySubscriptOperation.isApplicable(src, builder)) {
                  sources.add(src);
                  LOGGER.fine(
                      () ->
                          "Added dataflow source from a dim-adding subscript of a read value: "
                              + describe(src)
                              + ".");
                }
              } catch (IllegalArgumentException e) {
                LOGGER.log(
                    Level.FINE, e, () -> "Not a dim-adding subscript: " + propertyRead + ".");
              }
          } else if (def instanceof SSABinaryOpInstruction) {
            // The subscript's receiver is an elementwise result (`(x / 255.0)[..., tf.newaxis]`):
            // it carries dataflow state but no allocation, so no points-to walk reaches this
            // read. The factory dispatches the dim-adding subscript directly; seed only on that
            // resolution, so an arbitrary subscript over a non-tensor binary result stays
            // unseeded (wala/ML#396).
            try {
              TensorGenerator generator = getGenerator(src, builder);

              if (generator instanceof NdarraySubscriptOperation) {
                sources.add(src);
                LOGGER.fine(
                    () ->
                        "Added dataflow source from a dim-adding subscript over an elementwise"
                            + " result: "
                            + describe(src)
                            + ".");
              }
            } catch (IllegalArgumentException e) {
              LOGGER.log(Level.FINE, e, () -> "Not a dim-adding subscript: " + propertyRead + ".");
            }
          }
        }
      }
    }
    return sources;
  }

  /**
   * Processes the given {@link SSAAbstractInvokeInstruction}, adding the given {@link PointsToSetVariable} to the given {@link Set} of {@link PointsToSetVariable}s as a dataflow source if the given {@link SSAAbstractInvokeInstruction} results in a tensor value.
   *
   * @param instruction The {@link SSAAbstractInvokeInstruction} to consider.
   * @param du The {@link DefUse} for the given {@link SSAAbstractInvokeInstruction}.
   * @param node The {@link CGNode} containing the given {@link SSAAbstractInvokeInstruction}.
   * @param src The {@link PointsToSetVariable} to add to the given {@link Set} of {@link PointsToSetVariable}s if there a tensor flows from the given {@link SSAAbstractInvokeInstruction.
   * @param vn The value number in the given {@link CGNode} corresponding to the given {@link PointsToSetVariable}.
   * @param sources The {@link Set} of {@link PointsToSetVariable}s representing tensor dataflow sources.
   * @param pointerAnalysis The {@link PointerAnalysis} for the given {@link CGNode}.
   * @return True iff given the source was added to the set.
   */
  private static boolean processInstruction(
      PropagationCallGraphBuilder builder,
      SSAAbstractInvokeInstruction instruction,
      DefUse du,
      CGNode node,
      PointsToSetVariable src,
      int vn,
      Set<PointsToSetVariable> sources,
      PointerAnalysis<InstanceKey> pointerAnalysis) {
    boolean ret = false;

    // don't consider exceptions as a data source.
    if (instruction.getException() != vn) {
      String methodName = instruction.getCallSite().getDeclaredTarget().getName().toString();
      if (methodName.equals(TENSOR_GENERATOR_SYNTHETIC_FUNCTION_NAME)
          || methodName.equals(DO_METHOD_NAME)) {
        try {
          TensorGenerator generator = getGenerator(src, builder);
          LOGGER.fine(
              () -> "Found tensor generator: " + generator + " for source: " + describe(src) + ".");
          sources.add(src);
          LOGGER.fine("Added dataflow source from tensor generator: " + describe(src) + ".");
          ret = true;
        } catch (IllegalArgumentException e) {
          // not a tensor source.
          LOGGER.log(Level.FINE, "Not a tensor source: " + methodName, e);
        }
      } else if (instruction.getNumberOfUses() > 1) {
        // Get the invoked function from the PA.
        int target = instruction.getUse(0);
        PointerKey targetKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, target);

        for (InstanceKey ik : excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(targetKey))) {
          if (ik instanceof ConcreteTypeKey) {
            ConcreteTypeKey ctk = (ConcreteTypeKey) ik;
            IClass type = ctk.type();
            TypeReference reference = type.getReference();

            if (reference.equals(NEXT.getDeclaringClass())) {
              // it's a call to `next()`. Look up the iterator definition.
              int iterator = instruction.getUse(1);
              SSAInstruction iteratorDef = du.getDef(iterator);

              // Let's see if the iterator is over a tensor dataset. First, check the iterator
              // for a dataset source. `iter()` returns a fresh iterator that does not carry a
              // dataset's element flow (see `iterSummary`; wala/ML#698), so a dataset source is
              // recovered by chasing `iter()`'s argument below.
              if (iteratorDef != null && iteratorDef.getNumberOfUses() > 1) {
                boolean added =
                    processInstructionInterprocedurally(
                        iteratorDef, iteratorDef.getDef(), node, src, sources, pointerAnalysis);

                ret |= added;

                if (!added && iteratorDef instanceof SSAAbstractInvokeInstruction) {
                  // It may be a call to `iter()`. Get the argument.
                  int iterArg = iteratorDef.getUse(1);
                  ret |=
                      processInstructionInterprocedurally(
                          iteratorDef, iterArg, node, src, sources, pointerAnalysis);
                }

                // When the iterator definition is not a direct call (e.g., a property read on
                // a user-defined class field like `c.some_iter`), chase the PA to find iterator
                // allocations and check their creator's iter() argument for a dataset.
                if (!added && !ret) {
                  PointerKey iterPK =
                      pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, iterator);
                  for (InstanceKey iterIK :
                      excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(iterPK))) {
                    if (ret) break;
                    AllocationSiteInNode asin = findAllocationSiteInNode(iterIK);
                    if (asin != null) {
                      CGNode creatorNode = asin.getNode();
                      if (creatorNode
                          .getMethod()
                          .getReference()
                          .getDeclaringClass()
                          .equals(PythonTypes.ITER_BUILTIN)) {
                        int iterArgVn = 2;
                        ret |=
                            processInstructionInterprocedurally(
                                iteratorDef, iterArgVn, creatorNode, src, sources, pointerAnalysis);
                      }
                    }
                  }
                }
              } else
                // Use the original instruction to chase the iterator directly for a dataset
                // source (see `iterSummary`; wala/ML#698).
                ret |=
                    processInstructionInterprocedurally(
                        instruction, iterator, node, src, sources, pointerAnalysis);
            }
          }
        }
      }
    }

    return ret;
  }

  /**
   * Processes the given {@link SSAInstruction} to decide if the given {@link PointsToSetVariable}
   * is added to the given {@link Set} of {@link PointsToSetVariable}s as tensor dataflow sources.
   *
   * @param instruction The {@link SSAInstruction} to process.
   * @param du The {@link DefUse} corresponding to the given {@link SSAInstruction}.
   * @param node The {@link CGNode} containing the given {@link SSAInstruction}.
   * @param src The {@link PointsToSetVariable} under question as to whether it should be considered
   *     a tensor dataflow source.
   * @param sources The {@link Set} of tensor dataflow sources.
   * @param callGraph The {@link CallGraph} containing the given {@link SSAInstruction}.
   * @param pointerAnalysis The {@link PointerAnalysis} corresponding to the given {@link
   *     CallGraph}.
   * @return True iff the given {@link PointsToSetVariable} was added to the given {@link Set} of
   *     {@link PointsToSetVariable} dataflow sources.
   */
  private static boolean processInstruction(
      SSAInstruction instruction,
      DefUse du,
      CGNode node,
      PointsToSetVariable src,
      Set<PointsToSetVariable> sources,
      CallGraph callGraph,
      PointerAnalysis<InstanceKey> pointerAnalysis) {
    return processInstruction(
        instruction, du, node, src, sources, callGraph, pointerAnalysis, newHashSet());
  }

  /**
   * Processes the given {@link SSAInstruction} to decide if the given {@link PointsToSetVariable}
   * is added to the given {@link Set} of {@link PointsToSetVariable}s as tensor dataflow sources.
   *
   * @param instruction The {@link SSAInstruction} to process.
   * @param du The {@link DefUse} corresponding to the given {@link SSAInstruction}.
   * @param node The {@link CGNode} containing the given {@link SSAInstruction}.
   * @param src The {@link PointsToSetVariable} under question as to whether it should be considered
   *     a tensor dataflow source.
   * @param sources The {@link Set} of tensor dataflow sources.
   * @param callGraph The {@link CallGraph} containing the given {@link SSAInstruction}.
   * @param pointerAnalysis The {@link PointerAnalysis} corresponding to the given {@link
   *     CallGraph}.
   * @param seen A {@link Set} of previously processed {@link SSAInstruction}.
   * @return True iff the given {@link PointsToSetVariable} was added to the given {@link Set} of
   *     {@link PointsToSetVariable} dataflow sources.
   */
  private static boolean processInstruction(
      SSAInstruction instruction,
      DefUse du,
      CGNode node,
      PointsToSetVariable src,
      Set<PointsToSetVariable> sources,
      CallGraph callGraph,
      PointerAnalysis<InstanceKey> pointerAnalysis,
      Set<SSAInstruction> seen) {
    if (seen.contains(instruction))
      LOGGER.fine(() -> "Skipping instruction: " + instruction + ". We've seen it before.");
    else {
      LOGGER.fine(() -> "Processing instruction: " + instruction + ".");
      seen.add(instruction);

      if (instruction != null && instruction.getNumberOfUses() > 0) {
        int use = instruction.getUse(0);
        SSAInstruction def = du.getDef(use);

        // First try intraprocedural analysis.
        if (definesTensorIterable(def, node, callGraph, pointerAnalysis)) {
          sources.add(src);
          LOGGER.fine("Added dataflow source from tensor iterable: " + describe(src) + ".");
          return true;
        } else {
          // Use interprocedural analysis using the PA.
          boolean added =
              processInstructionInterprocedurally(
                  instruction, use, node, src, sources, pointerAnalysis);

          if (added) return true;
          else
            // keep going up.
            return processInstruction(
                def, du, node, src, sources, callGraph, pointerAnalysis, seen);
        }
      }
    }

    return false;
  }

  /**
   * Similar to processInstruction but does so using the given {@link PointerAnalysis}.
   *
   * @param instruction The {@link SSAInstruction} to be processed.
   * @param use The use in the {@link Instruction} to analyze.
   * @param node The {@link CGNode} containing the given {@link SSAInstruction}.
   * @param src The {@link PointsToSetVariable} being decided upon whether it should be considered
   *     as a tensor dataflow source.
   * @param sources The {@link Set} of all tensor dataflow sources, i.e., {@link
   *     PointsToSetVariable}s.
   * @param pointerAnalysis The {@link PointerAnalysis} built from the given {@link CGNode}'s {@link
   *     CallGraph}.
   * @return True iff the given {@link PointsToSetVariable} was added to the given set of tensor
   *     dataflow sources, i.e., the given {@link Set} of {@link PointsToSetVariable}s.
   */
  private static boolean processInstructionInterprocedurally(
      SSAInstruction instruction,
      int use,
      CGNode node,
      PointsToSetVariable src,
      Set<PointsToSetVariable> sources,
      PointerAnalysis<InstanceKey> pointerAnalysis) {
    LOGGER.fine(
        () ->
            "Using interprocedural analysis to find potential tensor definition for use: "
                + use
                + " of instruction: "
                + instruction
                + ".");

    // Look up the use in the pointer analysis to see if it points to a dataset.
    PointerKey usePointerKey = pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, use);

    for (InstanceKey ik : excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(usePointerKey))) {
      if (ik instanceof AllocationSiteInNode) {
        AllocationSiteInNode asin = (AllocationSiteInNode) ik;
        IClass concreteType = asin.concreteType();
        TypeReference reference = concreteType.getReference();

        if (isDatasetType(reference) && isDatasetTensorElement(src, use, pointerAnalysis)) {
          sources.add(src);
          LOGGER.fine("Added dataflow source from tensor dataset: " + describe(src) + ".");
          return true;
        }
      }
    }

    return false;
  }

  /**
   * Whether an allocation of the given type is read as a dataset by the element seeding.
   *
   * @param reference The allocation's type.
   * @return {@code true} iff the type is {@link TensorFlowTypes#DATASET} or one of the dataset
   *     package, other than the holder of a {@code map} function's arguments.
   */
  private static boolean isDatasetType(TypeReference reference) {
    // The holder of a `map` function's arguments is a summary object, no dataset (wala/ML#164).
    return (reference.equals(DATASET)
            || reference.getName().toString().startsWith(DATA_PACKAGE_PREFIX))
        && !reference.equals(TensorFlowTypes.DATASET_MAP_ARGUMENTS);
  }

  /**
   * Returns true iff the given {@link PointsToSetVariable} refers to a tensor dataset element of
   * the dataset defined by the given value number in the its associated {@link CGNode}.
   *
   * @param variable The {@link PointsToSetVariable} to consider.
   * @param val The value in the given {@link CGNode} representing the tensor dataset.
   * @param pointerAnalysis The {@link PointerAnalysis} that includes points-to information for the
   *     given {@link CGNode}.
   * @return True iff src refers to a tensor dataset element defined by the dataset represented by
   *     val in the node associated with src.
   */
  private static boolean isDatasetTensorElement(
      PointsToSetVariable variable, int val, PointerAnalysis<InstanceKey> pointerAnalysis) {
    if (variable.getPointerKey() instanceof LocalPointerKey) {
      LocalPointerKey localPointerKey = (LocalPointerKey) variable.getPointerKey();
      CGNode node = localPointerKey.getNode();
      SSAInstruction def = node.getDU().getDef(val);

      if (def instanceof PythonInvokeInstruction) {
        PythonInvokeInstruction invokeInstruction = (PythonInvokeInstruction) def;

        // Check whether we are calling enumerate(), as that returns a tuple.
        // Get the invoked function.
        int invocationUse = invokeInstruction.getUse(0);

        PointerKey invocationUsePointerKey =
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, invocationUse);

        for (InstanceKey functionInstance :
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(invocationUsePointerKey))) {
          if (functionInstance instanceof ConcreteTypeKey) {
            ConcreteTypeKey typeKey = (ConcreteTypeKey) functionInstance;
            IClass type = typeKey.type();
            TypeReference typeReference = type.getReference();

            if (typeReference.equals(ENUMERATE.getDeclaringClass())) {
              // it's a call to enumerate(), where the returned value is an iterator over
              // tuples. Each tuple consists of the enumeration number and the dataset
              // element. Check that we are not looking at the enumeration number.

              PythonPropertyRead srcDef =
                  (PythonPropertyRead)
                      node.getDU()
                          .getDef(((LocalPointerKey) variable.getPointerKey()).getValueNumber());

              // What does the member reference point to?
              PointerKey memberRefPointerKey =
                  pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, srcDef.getMemberRef());

              for (InstanceKey memberInstance :
                  excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(memberRefPointerKey))) {
                ConstantKey<?> constant = (ConstantKey<?>) memberInstance;
                Object value = constant.getValue();

                // if it's the first tuple element.
                if (value.equals(0)) {
                  // Now that we know it's the first tuple element, we now need to know whether it's
                  // the first tuple, i.e., the one returned by enumerate.
                  // To do that, we examine the object being referenced on the RHS.

                  SSAInstruction objRefDef = node.getDU().getDef(srcDef.getObjectRef());

                  LOGGER.finest(
                      () ->
                          "objRefDef is: "
                              + objRefDef.getClass().getName()
                              + " with use 0: "
                              + (objRefDef.getNumberOfUses() > 0 ? objRefDef.getUse(0) : "N/A")
                              + " and val: "
                              + val);

                  // If the object being read is that of the dataset, we know that this is the first
                  // tuple read of the result of enumerate() on the dataset.
                  if (objRefDef instanceof PythonPropertyRead
                      && ((PythonPropertyRead) objRefDef).getObjectRef() == val) return false;

                  // In Python iteration, the object being read may be an EachElementGetInstruction.
                  if (objRefDef instanceof EachElementGetInstruction && objRefDef.getUse(0) == val)
                    return false;
                }
              }
            }
          }
        }
      }
    }

    return true;
  }

  /**
   * Whether an instruction consumes a second operand beside the one being examined, and so could
   * impose an eager coercion on it (<a
   * href="https://github.com/wala/ML/issues/828">wala/ML#828</a>).
   *
   * <p>Used to decline a parameter whose consumers are not fully accounted for. A binary operator
   * always takes two; a call takes a second when it passes at least two positional arguments beside
   * the callee, which is what separates {@code tf.matmul(x, W)} from a sink like {@code consume(x)}
   * or a reduction over {@code x} alone.
   *
   * @param instruction The consuming instruction.
   * @return {@code true} iff the instruction consumes a second operand.
   */
  private static boolean takesSecondOperand(SSAInstruction instruction) {
    if (instruction instanceof SSABinaryOpInstruction) return true;
    if (instruction instanceof PythonInvokeInstruction invoke)
      // Keyword parameters count: `tf.tensordot(x, b=V, axes=0)` supplies its second operand by
      // keyword, and a positional-only count would let such a call slip past the
      // unaccounted-consumer guard — the sole protection against pinning or unioning from an
      // incomplete collection (wala/ML#829).
      return invoke.getNumberOfPositionalParameters() >= 3
          || invoke.getNumberOfKeywordParameters() > 0;
    return false;
  }

  /**
   * True iff the given property read's member key resolves to a constant integer — the shape of a
   * tuple-position read. Gates the tuple-element seeding fallback (wala/ML#830) so that ordinary
   * attribute reads do not pay a factory dispatch.
   *
   * @param read The property read in question.
   * @param node The {@link CGNode} containing the read.
   * @param pointerAnalysis The {@link PointerAnalysis} to resolve the member key against.
   * @return True iff some member-key constant is an integer.
   */
  private static boolean readsConstantIntegerMember(
      PythonPropertyRead read, CGNode node, PointerAnalysis<InstanceKey> pointerAnalysis) {
    PointerKey memberKey =
        pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getMemberRef());

    for (InstanceKey ik : excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(memberKey)))
      if (ik instanceof ConstantKey && ((ConstantKey<?>) ik).getValue() instanceof Number)
        return true;

    return false;
  }

  /**
   * Whether the factory types a subscript as an element of a tensor: as one element, or as a join
   * of elements, one per creator of the receiver.
   *
   * @param src The subscript's {@link PointsToSetVariable}.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the subscript's generator reads an element of a tensor.
   */
  private static boolean readsTensorElement(
      PointsToSetVariable src, PropagationCallGraphBuilder builder) {
    try {
      TensorGenerator generator = getGenerator(src, builder);
      return isTensorElement(generator)
          || (generator instanceof CreatorJoin join
              && join.getParts().stream().allMatch(PythonTensorAnalysisEngine::isTensorElement));
    } catch (IllegalArgumentException e) {
      LOGGER.log(Level.FINE, e, () -> "Not a tensor subscript: " + describe(src) + ".");
      return false;
    }
  }

  /**
   * Whether a receiver is the result of a call, or a constant-index component of one, as {@code w =
   * f()} or {@code u, v = f()} binds it (wala/ML#1478).
   *
   * @param def The receiver's definition.
   * @param du The def-use of the receiver's node.
   * @param node The receiver's node.
   * @return {@code true} iff the receiver is such a result or component.
   */
  private static boolean isCallResultOrComponent(SSAInstruction def, DefUse du, CGNode node) {
    if (def instanceof PythonInvokeInstruction) return true;
    return def instanceof PythonPropertyRead component
        && isConstantInteger(node, component.getMemberRef())
        && du.getDef(component.getObjectRef()) instanceof PythonInvokeInstruction;
  }

  /**
   * Whether a value is a constant integer, as the index of a tuple unpacking's read is.
   *
   * @param node The node of the value.
   * @param vn The value number.
   * @return {@code true} iff the value is an {@link Integer} or {@link Long} constant.
   */
  private static boolean isConstantInteger(CGNode node, int vn) {
    SymbolTable symtab = node.getIR().getSymbolTable();
    if (!symtab.isConstant(vn)) return false;
    Object value = symtab.getConstantValue(vn);
    return value instanceof Integer || value instanceof Long;
  }

  /**
   * Whether a generator reads an element of a tensor some generator types.
   *
   * @param generator The generator.
   * @return {@code true} iff it is a {@link TensorElementGenerator} with a container generator.
   */
  private static boolean isTensorElement(TensorGenerator generator) {
    return generator instanceof TensorElementGenerator element
        && element.getContainerGenerator() != null;
  }

  /**
   * Whether a property read reads an attribute of {@link #DESCRIPTOR_ATTRIBUTES} off a dataset
   * (wala/ML#1280): the member is the attribute's name, and the receiver is nothing but allocations
   * the element seeding reads as a dataset, so the read is of what describes the dataset's element
   * and not of the element. The test is the seeding's own, {@link #isDatasetType(TypeReference)},
   * so it holds for a dataset whose element has no description too. A receiver that may be
   * something else is left to the seeding: the parameter of a {@code map} function over an element
   * that is not mirrored holds the dataset beside a dict, and a member of that name read off it is
   * the element's.
   *
   * @param read The property read.
   * @param node The node containing the read.
   * @param pointerAnalysis The pointer analysis.
   * @return {@code true} iff the read describes its receiver's element.
   */
  private static boolean readsDescriptorAttribute(
      PythonPropertyRead read, CGNode node, PointerAnalysis<InstanceKey> pointerAnalysis) {
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    int member = read.getMemberRef();
    if (!symbolTable.isStringConstant(member)
        || !DESCRIPTOR_ATTRIBUTES.containsKey(symbolTable.getStringValue(member))) return false;

    PointerKey receiverKey =
        pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef());
    OrdinalSet<InstanceKey> receivers = pointerAnalysis.getPointsToSet(receiverKey);
    for (InstanceKey ik : receivers)
      if (!(ik instanceof AllocationSiteInNode allocation
          && isDatasetType(allocation.concreteType().getReference()))) return false;
    return !receivers.isEmpty();
  }

  /**
   * Whether a property read's receiver is what describes a dataset's element, or a member of it
   * (wala/ML#1280): a {@code tf.TensorSpec}, or a structure of them. What is read off one is a
   * shape, a dtype or another description, and no element.
   *
   * @param read The property read.
   * @param node The node containing the read.
   * @param du The node's def-use.
   * @param pointerAnalysis The pointer analysis.
   * @return {@code true} iff the receiver holds {@link DescriptorKey}s alone, or is read in this
   *     node, through property reads, off a read {@link #readsDescriptorAttribute} holds for. The
   *     second covers a dataset whose element has no description, where the receiver holds nothing.
   */
  private static boolean readsOffDescriptor(
      PythonPropertyRead read,
      CGNode node,
      DefUse du,
      PointerAnalysis<InstanceKey> pointerAnalysis) {
    PointerKey receiverKey =
        pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef());
    OrdinalSet<InstanceKey> receivers = pointerAnalysis.getPointsToSet(receiverKey);
    boolean descriptors = !receivers.isEmpty();
    for (InstanceKey ik : receivers) descriptors &= ik instanceof DescriptorKey;
    if (descriptors) return true;

    for (SSAInstruction def = du.getDef(read.getObjectRef());
        def instanceof PythonPropertyRead receiverRead;
        def = du.getDef(receiverRead.getObjectRef()))
      if (readsDescriptorAttribute(receiverRead, node, pointerAnalysis)) return true;
    return false;
  }

  /**
   * Whether a property read's member is a constant string key (wala/ML#993).
   *
   * @param read The property read.
   * @param node The node containing the read.
   * @param pointerAnalysis The pointer analysis.
   * @return {@code true} iff the member's points-to set holds a string constant.
   */
  private static boolean readsConstantStringMember(
      PythonPropertyRead read, CGNode node, PointerAnalysis<InstanceKey> pointerAnalysis) {
    PointerKey memberKey =
        pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, read.getMemberRef());

    for (InstanceKey ik : excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(memberKey)))
      if (ik instanceof ConstantKey<?> constant && constant.getValue() instanceof String)
        return true;

    return false;
  }

  /**
   * True iff the given {@link SSAInstruction} constitutes individual elements.
   *
   * @param instruction The {@link SSAInstruction} in question.
   * @param du The {@link DefUse} for the containing {@link CGNode}.
   * @return True iff the definition of the given {@link EachElementGetInstruction} is non-scalar.
   */
  private static boolean definitionIsNonScalar(SSAInstruction instruction, DefUse du) {
    int def = instruction.getDef();
    LOGGER.fine("Processing definition: " + def + " of instruction: " + instruction + ".");

    int numberOfUses = du.getNumberOfUses(def);
    LOGGER.fine(
        "Definition: "
            + def
            + " of instruction: "
            + instruction
            + " has "
            + numberOfUses
            + " uses.");

    for (Iterator<SSAInstruction> uses = du.getUses(def); uses.hasNext(); ) {
      SSAInstruction useInstruction = uses.next();
      LOGGER.fine("Processing use: " + useInstruction + ".");

      if (useInstruction instanceof PythonPropertyRead) {
        PythonPropertyRead read = (PythonPropertyRead) useInstruction;
        LOGGER.fine("Found property read use: " + read + ".");

        // if the definition appears on the LHS of the read.
        if (read.getObjectRef() == def) return true;
      }
    }
    return false;
  }

  /**
   * Returns true iff the given {@link SSAInstruction} defines an iterable of tensors.
   *
   * @param instruction The {@link SSAInstruction} in question.
   * @param node The {@link CGNode} of the function containing the given {@link SSAInstruction}.
   * @param callGraph The {@link CallGraph} that includes a node corresponding to the given {@link
   *     SSAInstruction}.
   * @param pointerAnalysis The {@link PointerAnalysis} built from the given {@link CallGraph}.
   * @return True iff the given {@link SSAInstruction} defines an iterable over tensors.
   */
  private static boolean definesTensorIterable(
      SSAInstruction instruction,
      CGNode node,
      CallGraph callGraph,
      PointerAnalysis<InstanceKey> pointerAnalysis) {
    if (instruction instanceof SSAAbstractInvokeInstruction) {
      SSAAbstractInvokeInstruction invocationInstruction =
          (SSAAbstractInvokeInstruction) instruction;

      LOGGER.fine(() -> "definesTensorIterable checking instruction: " + invocationInstruction);

      int defVn = invocationInstruction.getDef();

      if (defVn >= 0) {
        PointerKey defPointerKey =
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, defVn);
        OrdinalSet<InstanceKey> defPointsToSet =
            excludeClientOnlyKeys(pointerAnalysis.getPointsToSet(defPointerKey));

        for (InstanceKey ik : defPointsToSet) {
          AllocationSiteInNode asin = findAllocationSiteInNode(ik);

          if (asin != null) {
            TypeReference reference = asin.concreteType().getReference();

            if (reference.getName().toString().startsWith(DATA_PACKAGE_PREFIX)) {
              LOGGER.fine(
                  () ->
                      "Instruction: "
                          + instruction
                          + " defines a tensor iterable of type: "
                          + reference
                          + ".");
              return true;
            }
          }
        }
      }
    }
    return false;
  }

  @FunctionalInterface
  interface SourceCallHandler {
    void handleCall(CGNode src, SSAAbstractInvokeInstruction call);
  }

  private void getSourceCalls(
      MethodReference op, PropagationCallGraphBuilder builder, SourceCallHandler handler) {
    for (CGNode n : builder.getCallGraph()) {
      if (n.getMethod().getReference().equals(op)) {
        for (Iterator<CGNode> srcs = builder.getCallGraph().getPredNodes(n); srcs.hasNext(); ) {
          CGNode src = srcs.next();
          for (Iterator<CallSiteReference> sites = builder.getCallGraph().getPossibleSites(src, n);
              sites.hasNext(); ) {
            CallSiteReference site = sites.next();
            for (SSAAbstractInvokeInstruction call : src.getIR().getCalls(site)) {
              handler.handleCall(src, call);
            }
          }
        }
      }
    }
  }

  /**
   * Pointwise merge of the two literal-shape pin candidates (wala/ML#713): the generator-side type
   * and the {@code TensorType.shapeArg} type approximate the same shape, so each dimension takes
   * the more useful of the two. Numeric wins, and disagreeing numeric dimensions degrade to dynamic
   * rather than trusting either. Between the unresolved kinds, symbolic wins over dynamic only when
   * the generator resolved no numeric dimension at all: {@code SetShapeOp}'s reshape transfer later
   * fills a lone symbolic dimension from the input's element count (the {@code np.prod(...,
   * axis=0)} pin owes its precision to that), whereas when the generator did resolve structure, its
   * seeded member already carries it and a symbolic-flavored pin would only add a duplicate union
   * member. An unknown-rank generator result yields the {@code shapeArg} type, a rank mismatch
   * yields the generator type, and the cell type prefers the generator's unless it is unknown.
   *
   * @param generatorType The generator-side pin candidate.
   * @param shapeArgType The {@code shapeArg} pin candidate.
   * @return The merged pin type.
   */
  private static TensorType mergePinnedTypes(TensorType generatorType, TensorType shapeArgType) {
    LOGGER.fine(
        () -> "mergePinnedTypes: generator=" + generatorType + ", shapeArg=" + shapeArgType);
    List<Dimension<?>> generatorDims = generatorType.getDims();
    List<Dimension<?>> shapeArgDims = shapeArgType.getDims();
    if (generatorDims == null) return shapeArgType;
    if (shapeArgDims == null || shapeArgDims.size() != generatorDims.size()) return generatorType;

    boolean generatorHasNumeric = generatorDims.stream().anyMatch(d -> d instanceof NumericDim);
    List<Dimension<?>> merged = new ArrayList<>(generatorDims.size());
    for (int i = 0; i < generatorDims.size(); i++) {
      Dimension<?> fromGenerator = generatorDims.get(i);
      Dimension<?> fromShapeArg = shapeArgDims.get(i);
      if (fromGenerator instanceof NumericDim && fromShapeArg instanceof NumericDim)
        // Two concrete computations disagreeing means the size is fixed but the analysis cannot
        // tell which value holds — an unresolved size, not a runtime-varying one (wala/ML#721).
        merged.add(fromGenerator.equals(fromShapeArg) ? fromGenerator : UnresolvedDim.INSTANCE);
      else if (fromGenerator instanceof NumericDim) merged.add(fromGenerator);
      else if (fromShapeArg instanceof NumericDim) merged.add(fromShapeArg);
      else if (!generatorHasNumeric && fromShapeArg instanceof SymbolicDim)
        merged.add(fromShapeArg);
      else merged.add(fromGenerator);
    }

    String cellType =
        generatorType.getCellType() == null
                || TensorFlowTypes.DType.UNKNOWN
                    .name()
                    .toLowerCase(java.util.Locale.ROOT)
                    .equals(generatorType.getCellType())
            ? shapeArgType.getCellType()
            : generatorType.getCellType();
    return new TensorType(cellType, merged);
  }

  /**
   * Whether a shape operand has a non-empty points-to set (wala/ML#987): a computed list (a
   * concatenation's result, a list carried through a parameter) does, and the generator's
   * shape-vector walk may resolve it; an opaque runtime value has none.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param node The node whose IR defines the operand.
   * @param vn The operand's value number.
   * @return {@code true} iff the operand's points-to set is non-empty.
   */
  private static boolean shapeOperandHasPointsTo(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    if (builder.getPropagationSystem().isImplicit(key)) return true; // A constant or literal.
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key));
    return pts != null && !pts.isEmpty();
  }

  private Map<PointsToSetVariable, Set<TensorType>> getShapeSourceCalls(
      MethodReference op, PropagationCallGraphBuilder builder, int param) {
    Map<PointsToSetVariable, Set<TensorType>> targets = HashMapFactory.make();
    getSourceCalls(
        op,
        builder,
        (CGNode src, SSAAbstractInvokeInstruction call) -> {
          if (call.getNumberOfUses() > param) {
            // `TensorType.shapeArg` reads the shape operand's element writes, so it is only
            // meaningful for a literal container construction (a `new` list/tuple). A shape
            // vector (`t.shape.as_list()[-2:]` and friends) is resolved precisely by the
            // generator-side provenance walk, so pinning would only pollute its result — skip it
            // (wala/ML#703). Any other opaque operand — a `tf.shape(y)` tensor, a computed list,
            // or a parameter — has no element writes, and `shapeArg` would fabricate a scalar
            // type for it; pin a tensor of unknown rank instead, which keeps the result
            // tensor-classified without asserting a wrong shape.
            int shapeVn = call.getUse(param);
            boolean literalContainer = isLiteralContainer(src, shapeVn);
            PointerKey defKey =
                builder
                    .getPointerAnalysis()
                    .getHeapModel()
                    .getPointerKeyForLocal(src, call.getDef());
            // Materializing an implicitly-represented key would make WALA dump the entire call
            // graph's IR (an unconditional debug print), so skip it; implicit keys carry no
            // explicit dataflow variable to pin (wala/ML#573).
            if (builder.getPropagationSystem().isImplicit(defKey)) return;
            PointsToSetVariable defVariable =
                builder.getPropagationSystem().findOrCreatePointsToSet(defKey);
            // A chain-classified operand is the provenance walk's territory only when the
            // generator side actually types the result: any nonempty generator result already
            // tensor-classifies the destination (a precise resolution the pin would only pollute,
            // wala/ML#703, wala/ML#706; a dtype-only member says what the pin would say). The pin's
            // unique value is the chain the generator resolves to nothing at all, so only that
            // falls through to the unknown-rank pin below; the bare structural skip withdrew the
            // pin there too and starved consumers whose only tensor evidence it was (wala/ML#765).
            // The same holds for every other non-literal operand (wala/ML#987): a shape list
            // built by concatenation from `tf.shape(...)` subscripts and a stored attribute is
            // neither a literal container nor a recognized chain, yet the generator's shape-vector
            // walk resolves it; the unknown-rank pin below would replace that resolution with an
            // unknown rank, so it applies only when the generator resolves nothing.
            // Beyond a chain, the consult needs the operand to have a points-to set: an opaque
            // runtime value (an unmodeled call's result) has none, and the generator then falls
            // back to the input's shape, which the pin's unknown rank must keep overriding. A
            // chain has none either (a `.shape` read allocates nothing) and is consulted as before.
            if (!literalContainer
                && (TensorGenerator.isShapeVectorChain(builder, src, shapeVn)
                    || shapeOperandHasPointsTo(builder, src, shapeVn))) {
              Set<TensorType> generatorTypes = this.getTensorTypes(defVariable, builder);
              if (generatorTypes != null && !generatorTypes.isEmpty()) return;
            }
            Set<TensorType> pinned;
            if (literalContainer) {
              // Merge the generator-side computation into the pinned type so the pin agrees with
              // the seeded result instead of contributing a weaker parallel member (wala/ML#713).
              // Neither path subsumes the other: `shapeArg` folds literal source text through the
              // embedded interpreter (e.g. an `np.prod(..., axis=0)` the provenance walk refuses),
              // while the generator side also resolves field reads, shape-vector subscripts, and
              // `build`-computed attributes; the pointwise merge keeps the more precise dimension
              // from each. A multi-member generator result merges per member, so the pin carries
              // one member per resolved shape possibility instead of discarding the generator's
              // precision for the weaker interpreter type (wala/ML#748).
              TensorType shapeArgType = TensorType.shapeArg(src, shapeVn, builder);
              Set<TensorType> generatorTypes = this.getTensorTypes(defVariable, builder);
              if (generatorTypes != null && !generatorTypes.isEmpty()) {
                pinned = HashSetFactory.make();
                for (TensorType generatorType : generatorTypes)
                  pinned.add(mergePinnedTypes(generatorType, shapeArgType));
              } else pinned = Collections.singleton(shapeArgType);
            } else
              pinned =
                  Collections.singleton(
                      new TensorType(
                          TensorFlowTypes.DType.FLOAT32.name().toLowerCase(java.util.Locale.ROOT),
                          null));
            targets.put(defVariable, pinned);
          }
        });
    return targets;
  }

  /**
   * Finds {@code x.set_shape(shape)} call sites by scanning the IR directly for {@link
   * PythonPropertyRead}s of the {@code set_shape} attribute followed by an invoke on the
   * property-read result. Returns a map keyed by the *receiver's* points-to-set variable (the
   * {@code x}) to the shape-arg {@link TensorType}.
   *
   * <p>The legacy {@link #getShapeSourceCalls} path resolves the {@code set_shape} method via
   * WALA's call-graph dispatch on the {@code Ltensorflow/functions/set_shape} synthetic class. That
   * dispatch only fires when the receiver has the {@code set_shape} attribute attached via the
   * {@code FixedLenFeature.do} {@code <putfield>} chain — broken when {@code tf.cast}'s {@code
   * pass_through} alias is removed (the freshly-allocated {@code Tensor} has no {@code set_shape}
   * field). See wala/ML#509.
   *
   * <p>Syntactic recognition decouples the {@code set_shape} pin from the attribute-attachment
   * chain. False positives are possible—any Python class can define a {@code set_shape} method, and
   * a user-defined class that happens to do so would otherwise tip into the tensor analysis. The
   * {@link #SET_SHAPE_RECEIVER_TYPES} whitelist is a required safeguard: receivers whose PA
   * allocation type isn't in the whitelist are skipped, with the empty-PTS allowance documented
   * inline at the containment-check site. {@code testSetShapeNonTensorReceiver} is the regression
   * guard for this filtering.
   *
   * @param builder The propagation call graph builder.
   * @return Map from receiver {@link PointsToSetVariable} to the asserted {@link TensorType}, as a
   *     singleton set: an assertion pins exactly one shape, while the same pin mechanism carries
   *     multi-member sets for the subscript reroute (wala/ML#813).
   */
  private Map<PointsToSetVariable, Set<TensorType>> getSetShapeCallsSyntactic(
      PropagationCallGraphBuilder builder) {
    Map<PointsToSetVariable, Set<TensorType>> targets = HashMapFactory.make();
    for (CGNode caller : builder.getCallGraph()) {
      IR ir = caller.getIR();
      if (ir == null) continue;
      SymbolTable st = ir.getSymbolTable();
      DefUse du = caller.getDU();
      // Walk every SSA instruction in the caller's IR. We are looking for the two-instruction
      // pattern that a Python attribute-call lowers into: a `PythonPropertyRead` defining the
      // call target, followed by a `PythonInvokeInstruction` consuming that target.
      for (Iterator<SSAInstruction> it = ir.iterateAllInstructions(); it.hasNext(); ) {
        SSAInstruction inst = it.next();
        if (!(inst instanceof PythonInvokeInstruction)) continue;
        PythonInvokeInstruction call = (PythonInvokeInstruction) inst;
        // Python invoke uses are `[callTarget, arg1, arg2, ...]`; there is no explicit receiver
        // slot in the invoke. `use(0)` is the call target (the `PythonPropertyRead` result), and
        // `use(1)` is the first positional argument — for `x.set_shape(shape)`, that's the shape.
        // The receiver `x` is recovered separately below from the property-read's `objectRef`.
        // We need at least the call target plus one argument to identify an `x.set_shape(shape)`
        // site, so skip invokes with fewer than 2 uses.
        if (call.getNumberOfUses() < 2) continue;
        // Resolve the call target's defining instruction. If the target wasn't produced by a
        // property read, this isn't an attribute call (could be a function-typed local, a
        // closure, etc.) and we ignore it.
        SSAInstruction targetDef = du.getDef(call.getUse(0));
        if (!(targetDef instanceof PythonPropertyRead)) continue;
        PythonPropertyRead prop = (PythonPropertyRead) targetDef;
        // The property-read's `memberRef` value-number identifies the attribute name. We only
        // pin on the literal string `"set_shape"`; dynamic attribute names (rare in TF source)
        // can't be matched syntactically and are out of scope.
        int memberVn = prop.getMemberRef();
        if (!st.isStringConstant(memberVn)) continue;
        if (!SET_SHAPE_ATTRIBUTE.equals(st.getStringValue(memberVn))) continue;
        // The property-read's `objectRef` value-number is the receiver — the `x` in
        // `x.set_shape(shape)`. That's what we pin to the asserted shape.
        int receiverVn = prop.getObjectRef();
        PointerKey receiverKey =
            builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(caller, receiverVn);
        // Containment check: only pin when the receiver's PA allocation type is one that
        // supports `set_shape` in real TF. See `SET_SHAPE_RECEIVER_TYPES` for the whitelist.
        //
        // Receivers with empty PTS are still pinned. Empty PTS occurs when a TF API in the call
        // chain upstream of the `set_shape` site has no XML summary (or the summary doesn't
        // model its return as a fresh allocation) — see AGENTS.md, "PTS vs `TensorTypeAnalysis`".
        // The syntactic `set_shape` pattern itself is strong evidence in the TF source files
        // this analyzer targets, so pinning on empty PTS is correct-on-balance.
        OrdinalSet<InstanceKey> recvPts =
            excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(receiverKey));
        boolean receiverEligible = recvPts == null || recvPts.isEmpty();
        if (!receiverEligible) {
          for (InstanceKey ik : recvPts) {
            // Use the `getAllocationSiteInNode` helper to unwrap `ScopeMappingInstanceKey` /
            // `ConstantKey` wrappers — mirrors the pattern used at lines 386 and 714 of this
            // file and avoids missing tensor receivers that flow through closures or constants.
            AllocationSiteInNode asin = findAllocationSiteInNode(ik);
            if (asin != null
                && SET_SHAPE_RECEIVER_TYPES.contains(asin.concreteType().getReference())) {
              receiverEligible = true;
              break;
            }
          }
        }
        if (!receiverEligible) continue;
        // Skip implicitly-represented receivers: materializing one makes WALA dump the entire
        // call graph's IR via an unconditional debug print (wala/ML#573), and an implicit key has
        // no explicit dataflow variable to pin.
        if (builder.getPropagationSystem().isImplicit(receiverKey)) continue;
        // `TensorType.shapeArg` reads a literal list or tuple's element writes. Any other shape
        // argument, such as `y.shape` or a shape computed elsewhere, has none, and `shapeArg` would
        // read it as a rank-0 shape. Since `set_shape` never changes the value it is called on, the
        // receiver keeps the type that flows to it instead (wala/ML#1334).
        if (!isLiteralContainer(caller, call.getUse(1))) continue;
        targets.put(
            builder.getPropagationSystem().findOrCreatePointsToSet(receiverKey),
            Collections.singleton(TensorType.shapeArg(caller, call.getUse(1), builder)));
      }
    }
    return targets;
  }

  /**
   * Whether a value is a list or tuple a literal builds, the only shape argument whose elements
   * {@link TensorType#shapeArg} can read.
   *
   * @param node The node whose IR defines the value.
   * @param vn The value.
   * @return {@code true} iff a {@code new} of a list or tuple defines it.
   */
  private static boolean isLiteralContainer(CGNode node, int vn) {
    SSAInstruction def = node.getDU().getDef(vn);
    if (!(def instanceof SSANewInstruction)) return false;
    TypeReference type = ((SSANewInstruction) def).getNewSite().getDeclaredType();
    return type.equals(PythonTypes.list) || type.equals(PythonTypes.tuple);
  }

  /**
   * A {@code tf.while_loop}'s reads of its loop variables (wala/ML#1379), keyed by the summary's
   * read of each, which passes it to the condition and the body. Run eagerly, the loop calls them
   * once per iteration with the variable's current value, its initial value or what the body last
   * returned, so this adds a flow edge into each read from the body's returned value at that
   * position. Run traced, TensorFlow gives the variable its {@code shape_invariants} shape, so a
   * read in a loop that may run traced (see {@link #mayRunTraced}) is also relaxed to its
   * invariant, where every call of the summary's node gives the same one.
   *
   * @param builder The propagation call graph builder.
   * @param dataflow The flow graph the edges from the body's returns are added to.
   * @return Each read mapped to how it is read.
   */
  private static Map<PointsToSetVariable, TensorTypeAnalysis.LoopVariable> loopVariables(
      PropagationCallGraphBuilder builder, Graph<PointsToSetVariable> dataflow) {
    CallGraph cg = builder.getCallGraph();
    PropagationSystem system = builder.getPropagationSystem();
    HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
    Set<CGNode> traced = mayRunTraced(builder);
    // Every invariant a read's calls give it, with `Optional.empty()` for a call that gives none.
    Map<PointsToSetVariable, Set<Optional<TensorTypeAnalysis.LoopInvariant>>> given =
        HashMapFactory.make();
    Map<PointsToSetVariable, Set<PointsToSetVariable>> bodyReturns = HashMapFactory.make();
    Set<PointsToSetVariable> fixedReturns = HashSetFactory.make();
    for (CGNode loop : cg) {
      if (!loop.getMethod()
          .getDeclaringClass()
          .getReference()
          .equals(WHILE_LOOP.getDeclaringClass())) continue;
      Map<Integer, Integer> reads = loopVariableReads(loop.getIR());
      if (reads.isEmpty()) continue;
      int bodyResult = bodyResult(loop.getIR());
      for (Map.Entry<Integer, Integer> read : reads.entrySet()) {
        PointerKey key = heapModel.getPointerKeyForLocal(loop, read.getValue());
        if (system.isImplicit(key)) continue;
        PointsToSetVariable variable = system.findOrCreatePointsToSet(key);
        Set<PointsToSetVariable> returns =
            bodyReturns.computeIfAbsent(variable, _ -> HashSetFactory.make());
        if (bodyResult > 0)
          for (Map.Entry<PointsToSetVariable, Boolean> returned :
              returnedAt(builder, loop, bodyResult, read.getKey()).entrySet()) {
            if (!dataflow.containsNode(variable)) dataflow.addNode(variable);
            if (!dataflow.containsNode(returned.getKey())) dataflow.addNode(returned.getKey());
            dataflow.addEdge(returned.getKey(), variable);
            returns.add(returned.getKey());
            if (!returned.getValue()) fixedReturns.add(returned.getKey());
          }
      }
      LOGGER.fine(
          () ->
              "wala/ML#1379 while_loop node "
                  + describe(loop)
                  + (traced.contains(loop) ? " may run traced" : " runs eagerly"));
      if (!traced.contains(loop)) continue;
      for (Iterator<CGNode> callers = cg.getPredNodes(loop); callers.hasNext(); ) {
        CGNode caller = callers.next();
        for (Iterator<CallSiteReference> sites = cg.getPossibleSites(caller, loop);
            sites.hasNext(); )
          for (SSAAbstractInvokeInstruction call : caller.getIR().getCalls(sites.next())) {
            Map<Integer, TensorTypeAnalysis.LoopInvariant> invariants =
                shapeInvariants(builder, caller, call);
            for (Map.Entry<Integer, Integer> read : reads.entrySet()) {
              PointerKey key = heapModel.getPointerKeyForLocal(loop, read.getValue());
              if (system.isImplicit(key)) continue;
              given
                  .computeIfAbsent(system.findOrCreatePointsToSet(key), _ -> HashSetFactory.make())
                  .add(Optional.ofNullable(invariants.get(read.getKey())));
            }
          }
      }
    }
    Map<PointsToSetVariable, TensorTypeAnalysis.LoopVariable> ret = HashMapFactory.make();
    for (Map.Entry<PointsToSetVariable, Set<PointsToSetVariable>> e : bodyReturns.entrySet()) {
      Set<Optional<TensorTypeAnalysis.LoopInvariant>> invariants =
          given.getOrDefault(e.getKey(), Collections.emptySet());
      TensorTypeAnalysis.LoopInvariant invariant =
          invariants.size() == 1 ? invariants.iterator().next().orElse(null) : null;
      Set<PointsToSetVariable> fixed = HashSetFactory.make();
      for (PointsToSetVariable returned : e.getValue())
        if (fixedReturns.contains(returned)) fixed.add(returned);
      ret.put(e.getKey(), new TensorTypeAnalysis.LoopVariable(invariant, e.getValue(), fixed));
    }
    return ret;
  }

  /**
   * The value the {@code tf.while_loop} summary's call of the body defines.
   *
   * @param ir The summary node's IR.
   * @return The value, or {@code -1} where the summary calls no body.
   */
  private static int bodyResult(IR ir) {
    if (ir == null || ir.getNumberOfParameters() <= WHILE_LOOP_BODY_PARAMETER) return -1;
    int body = ir.getParameter(WHILE_LOOP_BODY_PARAMETER);
    for (SSAInstruction inst : ir.getInstructions())
      if (inst instanceof SSAAbstractInvokeInstruction call
          && call.getNumberOfUses() > 0
          && call.getUse(0) == body) return call.getDef();
    return -1;
  }

  /**
   * The variables holding a value's elements at a position: the instance field of that position on
   * each object the value may be, as a body's returned tuple or list holds its loop variables. Each
   * is mapped to whether what is written there may differ between the body's calls (wala/ML#1385;
   * see {@link #mayVary}).
   *
   * @param builder The propagation call graph builder.
   * @param node The node whose IR defines the value.
   * @param vn The value.
   * @param position The position.
   * @return The variables, not implicit, each mapped to whether its value may vary.
   */
  private static Map<PointsToSetVariable, Boolean> returnedAt(
      PropagationCallGraphBuilder builder, CGNode node, int vn, int position) {
    Map<PointsToSetVariable, Boolean> ret = HashMapFactory.make();
    IField field =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    PythonTypes.Root,
                    Atom.findOrCreateUnicodeAtom(String.valueOf(position)),
                    PythonTypes.Root));
    if (field == null) return ret;
    HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
    PropagationSystem system = builder.getPropagationSystem();
    PointerKey key = heapModel.getPointerKeyForLocal(node, vn);
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(key)) {
      PointerKey element = heapModel.getPointerKeyForInstanceField(ik, field);
      if (element == null || system.isImplicit(element)) continue;
      ret.put(
          system.findOrCreatePointsToSet(element), mayVaryAt(builder.getCallGraph(), ik, position));
    }
    return ret;
  }

  /**
   * Whether what an allocation in a loop's body holds at a position may differ between the body's
   * calls (wala/ML#1385): whether some write of that position stores a value that {@link #mayVary}.
   *
   * @param cg The call graph.
   * @param ik The allocation, the body's returned tuple or list.
   * @param position The position.
   * @return {@code false} only where the allocation is in a node and each write of the position
   *     there stores a value that does not vary, with at least one such write.
   */
  private static boolean mayVaryAt(CallGraph cg, InstanceKey ik, int position) {
    // A copy `Layer.__call__` makes of a structure in its input holds at each position the
    // conversion of what its source holds there (wala/ML#1428), so it varies where its source does.
    if (ik instanceof CallInputKey copy && !copy.isLeaf())
      return mayVaryAt(cg, copy.getSource(), position);
    if (!(ik instanceof AllocationSiteInNode allocation)) return true;
    CGNode node = allocation.getNode();
    IR ir = node.getIR();
    if (ir == null) return true;
    // `IR.getNew` fails on a site its IR does not hold, as for an allocation a summary makes.
    SSANewInstruction allocated = null;
    for (SSAInstruction inst : ir.getInstructions())
      if (inst instanceof SSANewInstruction n && n.getNewSite().equals(allocation.getSite()))
        allocated = n;
    if (allocated == null) return true;
    SymbolTable symtab = ir.getSymbolTable();
    boolean written = false;
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(allocated.getDef());
        uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      int value;
      if (use instanceof SSAPutInstruction put
          && put.getRef() == allocated.getDef()
          && put.getDeclaredField().getName().toString().equals(String.valueOf(position)))
        value = put.getVal();
      else if (use instanceof AstPropertyWrite write
          && write.getObjectRef() == allocated.getDef()
          && symtab.isConstant(write.getMemberRef())
          && String.valueOf(symtab.getConstantValue(write.getMemberRef()))
              .equals(String.valueOf(position))) value = write.getValue();
      else continue;
      written = true;
      if (mayVary(cg, node, value, HashSetFactory.make())) return true;
    }
    return !written;
  }

  /**
   * Whether a value in a loop's body may differ between the body's calls (wala/ML#1385): whether it
   * may depend on the body's parameters, the loop variables, or on anything else this does not
   * follow. It does not where it is built only from constants, operators over such values, literal
   * lists and tuples holding them, and calls of TensorFlow summaries on them, whose results' shapes
   * depend on their arguments alone; a call's callee is the function it names, not a value the call
   * computes on. A parameter, a lexical, global or field read, a call of anything else, and a list
   * or tuple used other than by writes into it and as such a call's argument may.
   *
   * @param cg The call graph.
   * @param node The body's node, or the node of the allocation it returns.
   * @param vn The value.
   * @param seen The values already visited, so a cycle through a phi ends.
   * @return {@code false} only where the value is the same on every call.
   */
  private static boolean mayVary(CallGraph cg, CGNode node, int vn, Set<Integer> seen) {
    IR ir = node.getIR();
    if (ir.getSymbolTable().isConstant(vn) || !seen.add(vn)) return false;
    DefUse du = node.getDU();
    SSAInstruction def = du.getDef(vn);
    if (def == null) return true;
    // An assignment is a unary operation.
    if (def instanceof SSAPhiInstruction
        || def instanceof SSABinaryOpInstruction
        || def instanceof SSAUnaryOpInstruction) {
      for (int i = 0; i < def.getNumberOfUses(); i++)
        if (mayVary(cg, node, def.getUse(i), seen)) return true;
      return false;
    }
    if (def instanceof SSANewInstruction allocated) {
      TypeReference type = allocated.getNewSite().getDeclaredType();
      if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return true;
      for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); ) {
        SSAInstruction use = uses.next();
        if (use instanceof SSAPutInstruction put && put.getRef() == vn) {
          if (mayVary(cg, node, put.getVal(), seen)) return true;
        } else if (use instanceof AstPropertyWrite write && write.getObjectRef() == vn) {
          if (mayVary(cg, node, write.getMemberRef(), seen)
              || mayVary(cg, node, write.getValue(), seen)) return true;
        } else if (use instanceof SSAAbstractInvokeInstruction call) {
          if (call.getUse(0) == vn || !callsTensorFlowOnly(cg, node, call)) return true;
        } else if (!(use instanceof SSAPutInstruction
            || use instanceof AstPropertyWrite
            || use instanceof SSAReturnInstruction
            || use instanceof SSAPhiInstruction)) return true;
      }
      return false;
    }
    if (def instanceof SSAAbstractInvokeInstruction call) {
      if (call.getDef() != vn || !callsTensorFlowOnly(cg, node, call)) return true;
      // Use 0 is the callee itself.
      for (int i = 1; i < call.getNumberOfUses(); i++)
        if (mayVary(cg, node, call.getUse(i), seen)) return true;
      return false;
    }
    return true;
  }

  /**
   * Whether every target of a call is a TensorFlow summary, with at least one.
   *
   * @param cg The call graph.
   * @param node The calling node.
   * @param call The call.
   * @return Whether the call reaches TensorFlow summaries only.
   */
  private static boolean callsTensorFlowOnly(
      CallGraph cg, CGNode node, SSAAbstractInvokeInstruction call) {
    Set<CGNode> targets = cg.getPossibleTargets(node, call.getCallSite());
    return !targets.isEmpty()
        && targets.stream().allMatch(PythonTensorAnalysisEngine::isTensorFlowSummary);
  }

  /**
   * The nodes that may run traced: those the call graph reaches from a function TensorFlow traces
   * (wala/ML#1379). A function is traced where {@code tf.function} wraps it; where it is a step
   * {@code fit}, {@code evaluate} or {@code predict} runs, unless the model is compiled with {@code
   * run_eagerly=True}; where it is the function a {@code tf.data} transformation applies; and where
   * it is the {@code call} body Keras runs on applying a layer, which a functional model traces on
   * symbolic inputs. The walk does not cross into the functions {@code tf.py_function}, {@code
   * tf.numpy_function} and {@code Dataset.from_generator} run, which run eagerly. An extra node
   * costs only precision, since a loop's invariant covers every value it takes; a missing one would
   * read a traced loop's variable as a fixed extent where TensorFlow gives {@code None}.
   *
   * @param builder The propagation call graph builder.
   * @return The nodes.
   */
  static Set<CGNode> mayRunTraced(PropagationCallGraphBuilder builder) {
    CallGraph cg = builder.getCallGraph();
    Deque<CGNode> worklist = new ArrayDeque<>();
    Set<CGNode> ret = HashSetFactory.make();
    Set<TypeReference> wrapped = tfFunctionWrapped(builder);
    for (CGNode node : cg) {
      boolean root =
          isAppliedKerasCallBody(node)
              || wrapped.contains(node.getMethod().getDeclaringClass().getReference());
      if (!root)
        for (Iterator<CGNode> callers = cg.getPredNodes(node); callers.hasNext(); ) {
          CGNode caller = callers.next();
          if (isTracingCaller(builder, caller)) {
            root = true;
            break;
          }
        }
      if (root && ret.add(node)) {
        worklist.add(node);
        LOGGER.fine(() -> "wala/ML#1379 traced root: " + describe(node));
      }
    }
    while (!worklist.isEmpty()) {
      CGNode node = worklist.removeFirst();
      if (runsEagerly(node)) continue;
      for (Iterator<CGNode> callees = cg.getSuccNodes(node); callees.hasNext(); ) {
        CGNode callee = callees.next();
        if (ret.add(callee)) worklist.add(callee);
      }
    }
    return ret;
  }

  /**
   * Whether a node is a summary whose callbacks TensorFlow traces: a {@code tf.data} transformation
   * other than {@code Dataset.from_generator}, or a model's {@code fit}, {@code evaluate} or {@code
   * predict} on a model not compiled with {@code run_eagerly=True}.
   *
   * @param builder The propagation call graph builder.
   * @param node The node.
   * @return Whether the functions the node calls run traced.
   */
  private static boolean isTracingCaller(PropagationCallGraphBuilder builder, CGNode node) {
    String type = node.getMethod().getDeclaringClass().getReference().getName().toString();
    if (type.startsWith(TF_DATA_PACKAGE) && !type.equals(FROM_GENERATOR_TYPE)) return true;
    if (!type.equals(KERAS_MODEL_TYPE + "/fit")
        && !type.equals(KERAS_MODEL_TYPE + "/evaluate")
        && !type.equals(KERAS_MODEL_TYPE + "/predict")) return false;
    return !compiledToRunEagerly(builder, node);
  }

  /**
   * Whether every model a {@code fit}, {@code evaluate} or {@code predict} summary node runs is
   * compiled with {@code run_eagerly=True}, which the {@code compile} summary stores on the model.
   *
   * @param builder The propagation call graph builder.
   * @param node The summary node, whose second parameter is the model.
   * @return Whether its models all run their steps eagerly.
   */
  private static boolean compiledToRunEagerly(PropagationCallGraphBuilder builder, CGNode node) {
    IR ir = node.getIR();
    if (ir == null || ir.getNumberOfParameters() < 2) return false;
    IField field =
        builder
            .getClassHierarchy()
            .resolveField(
                FieldReference.findOrCreate(
                    PythonTypes.Root,
                    Atom.findOrCreateUnicodeAtom("run_eagerly"),
                    PythonTypes.Root));
    if (field == null) return false;
    HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
    OrdinalSet<InstanceKey> models =
        builder
            .getPointerAnalysis()
            .getPointsToSet(heapModel.getPointerKeyForLocal(node, ir.getParameter(1)));
    if (models.isEmpty()) return false;
    for (InstanceKey model : models) {
      PointerKey flag = heapModel.getPointerKeyForInstanceField(model, field);
      if (flag == null) return false;
      OrdinalSet<InstanceKey> values = builder.getPointerAnalysis().getPointsToSet(flag);
      if (values.isEmpty()) return false;
      for (InstanceKey value : values)
        if (!(value instanceof ConstantKey<?> constant && Boolean.TRUE.equals(constant.getValue())))
          return false;
    }
    return true;
  }

  /**
   * The function types {@code tf.function} wraps: the {@code func} each of its summary's nodes is
   * passed, as a bare decorator or a direct call, and the function the {@code Function} it returns
   * is applied to, as the decorator factory {@code @tf.function(input_signature=...)} does.
   *
   * @param builder The propagation call graph builder.
   * @return The wrapped functions' types.
   */
  private static Set<TypeReference> tfFunctionWrapped(PropagationCallGraphBuilder builder) {
    Set<TypeReference> ret = HashSetFactory.make();
    HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
    for (CGNode node : builder.getCallGraph()) {
      String type = node.getMethod().getDeclaringClass().getReference().getName().toString();
      if (!type.equals(TF_FUNCTION_TYPE) && !type.equals(TF_FUNCTION_OBJECT_TYPE)) continue;
      IR ir = node.getIR();
      if (ir == null || ir.getNumberOfParameters() < 2) continue;
      for (InstanceKey ik :
          builder
              .getPointerAnalysis()
              .getPointsToSet(heapModel.getPointerKeyForLocal(node, ir.getParameter(1)))) {
        AllocationSiteInNode asin = findAllocationSiteInNode(ik);
        if (asin != null) ret.add(asin.concreteType().getReference());
      }
    }
    return ret;
  }

  /**
   * Whether a node is a summary whose callbacks run eagerly even under a traced caller: {@code
   * tf.py_function}, {@code tf.numpy_function} or {@code Dataset.from_generator}.
   *
   * @param node The node.
   * @return Whether the walk stops at it.
   */
  private static boolean runsEagerly(CGNode node) {
    String type = node.getMethod().getDeclaringClass().getReference().getName().toString();
    return type.equals(PY_FUNCTION_TYPE)
        || type.equals(NUMPY_FUNCTION_TYPE)
        || type.equals(FROM_GENERATOR_TYPE);
  }

  /**
   * The {@code tf.while_loop} summary's reads of its loop variables, by position.
   *
   * @param ir The summary node's IR.
   * @return Each position mapped to the value its read of {@code loop_vars} defines.
   */
  private static Map<Integer, Integer> loopVariableReads(IR ir) {
    Map<Integer, Integer> ret = HashMapFactory.make();
    if (ir == null || ir.getNumberOfParameters() <= WHILE_LOOP_VARS_PARAMETER) return ret;
    int loopVars = ir.getParameter(WHILE_LOOP_VARS_PARAMETER);
    for (SSAInstruction inst : ir.getInstructions())
      if (inst instanceof SSAGetInstruction get && !get.isStatic() && get.getRef() == loopVars) {
        Integer position = parsePosition(get.getDeclaredField().getName().toString());
        if (position != null) ret.put(position, get.getDef());
      }
    return ret;
  }

  /**
   * The shapes a {@code tf.while_loop} call's {@code shape_invariants} gives its loop variables
   * (wala/ML#1379): a list or tuple literal whose elements construct a {@code tf.TensorShape} from
   * a list or tuple literal or from {@code None}. An element of any other form, such as {@code
   * x.get_shape()}, gives no shape that this reads.
   *
   * @param builder The propagation call graph builder.
   * @param caller The node making the call.
   * @param call The call.
   * @return Each position mapped to the shape its invariant gives; empty where the call passes no
   *     invariants this reads.
   */
  private static Map<Integer, TensorTypeAnalysis.LoopInvariant> shapeInvariants(
      PropagationCallGraphBuilder builder, CGNode caller, SSAAbstractInvokeInstruction call) {
    Map<Integer, TensorTypeAnalysis.LoopInvariant> ret = HashMapFactory.make();
    if (!(call instanceof PythonInvokeInstruction invoke)) return ret;
    int invariants = argument(invoke, WHILE_LOOP_SHAPE_INVARIANTS_POSITION, "shape_invariants");
    if (invariants < 0 || !isLiteralContainer(caller, invariants)) return ret;
    Map<Integer, Integer> elements = literalElements(caller, invariants);
    if (elements == null) return ret;
    SymbolTable st = caller.getIR().getSymbolTable();
    for (Map.Entry<Integer, Integer> element : elements.entrySet()) {
      if (!constructsTensorShape(builder, caller, element.getValue())) continue;
      SSAInstruction def = caller.getDU().getDef(element.getValue());
      if (!(def instanceof PythonInvokeInstruction constructor)) continue;
      int dims = argument(constructor, 1, "dims");
      if (dims < 0) continue;
      if (st.isNullConstant(dims)) {
        ret.put(element.getKey(), new TensorTypeAnalysis.LoopInvariant(null));
        continue;
      }
      if (!isLiteralContainer(caller, dims)) continue;
      Map<Integer, Integer> axes = literalElements(caller, dims);
      if (axes == null) continue;
      List<Dimension<?>> shape = new ArrayList<>(axes.size());
      for (int i = 0; i < axes.size(); i++) {
        Integer axis = axes.get(i);
        if (axis == null) {
          shape = null;
          break;
        }
        shape.add(invariantAxis(builder, caller, axis));
      }
      if (shape != null) ret.put(element.getKey(), new TensorTypeAnalysis.LoopInvariant(shape));
    }
    return ret;
  }

  /**
   * One axis of a {@code tf.TensorShape} literal.
   *
   * @param builder The propagation call graph builder.
   * @param node The node whose IR defines the axis.
   * @param vn The axis's value.
   * @return {@link DynamicDim} for a value that may be {@code None}, the size for an integer the
   *     analysis reads, and {@link UnresolvedDim} for one it does not, which leaves the incoming
   *     axis as it is. That assumes a value with no {@code None} among its points-to set is an
   *     integer, which TensorFlow requires the incoming extent to match.
   */
  private static Dimension<?> invariantAxis(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    SymbolTable st = node.getIR().getSymbolTable();
    if (st.isNullConstant(vn) || mayBeNone(builder, node, vn)) return DynamicDim.INSTANCE;
    Integer size =
        st.isNumberConstant(vn)
            ? Integer.valueOf(((Number) st.getConstantValue(vn)).intValue())
            : TensorGenerator.resolveIntFlowSensitively(
                builder,
                node,
                vn,
                HashSetFactory.make(),
                TensorGenerator.FLOW_SENSITIVE_CONSTANT_DEPTH_CAP);
    return size != null && size >= 0 ? new NumericDim(size) : UnresolvedDim.INSTANCE;
  }

  /**
   * Whether a value may be {@code None}, as an invariant axis chosen at run time may be (<a
   * href="https://github.com/wala/ML/issues/1379">wala/ML#1379</a>).
   *
   * @param builder The propagation call graph builder.
   * @param node The node whose IR defines the value.
   * @param vn The value.
   * @return {@code true} iff the {@code None} constant is among the value's points-to set.
   */
  private static boolean mayBeNone(PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(key))
      if (ik instanceof ConstantKey<?> constant && constant.getValue() == null) return true;
    return false;
  }

  /**
   * Whether a value is a {@code tf.TensorShape} the program constructs.
   *
   * @param builder The propagation call graph builder.
   * @param node The node whose IR defines the value.
   * @param vn The value.
   * @return {@code true} iff an allocation of {@link TensorFlowTypes#TENSOR_SHAPE} is among the
   *     value's points-to set.
   */
  private static boolean constructsTensorShape(
      PropagationCallGraphBuilder builder, CGNode node, int vn) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, vn);
    for (InstanceKey ik : builder.getPointerAnalysis().getPointsToSet(key)) {
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin != null && asin.concreteType().getReference().equals(TENSOR_SHAPE)) return true;
    }
    return false;
  }

  /**
   * A call's argument by position, or else by keyword.
   *
   * @param call The call.
   * @param position The argument's position after the callee.
   * @param keyword The argument's keyword.
   * @return The argument's value, or a negative number where the call does not pass it or a starred
   *     argument may.
   */
  private static int argument(PythonInvokeInstruction call, int position, String keyword) {
    int starred = call.firstStarredPosition();
    if (starred != -1 && starred <= position) return -1;
    if (call.getNumberOfPositionalParameters() > position) return call.getUse(position);
    return call.getUse(keyword);
  }

  /**
   * The elements a list or tuple literal writes, by index.
   *
   * @param node The node whose IR defines the literal.
   * @param vn The literal.
   * @return Each index mapped to the value written there, or {@code null} where the literal writes
   *     at an index this cannot read, as a starred element does.
   */
  private static Map<Integer, Integer> literalElements(CGNode node, int vn) {
    Map<Integer, Integer> ret = HashMapFactory.make();
    SymbolTable st = node.getIR().getSymbolTable();
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(vn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      Integer index;
      int value;
      if (use instanceof SSAPutInstruction put && !put.isStatic() && put.getRef() == vn) {
        index = parsePosition(put.getDeclaredField().getName().toString());
        value = put.getVal();
      } else if (use instanceof PythonPropertyWrite write && write.getObjectRef() == vn) {
        int member = write.getMemberRef();
        index =
            st.isNumberConstant(member)
                ? Integer.valueOf(((Number) st.getConstantValue(member)).intValue())
                : st.isStringConstant(member) ? parsePosition(st.getStringValue(member)) : null;
        value = write.getValue();
      } else continue;
      if (index == null) return null;
      ret.put(index, value);
    }
    return ret;
  }

  /**
   * A field name read as a position.
   *
   * @param name The field name.
   * @return The position, or {@code null} where the name is not a non-negative integer.
   */
  private static Integer parsePosition(String name) {
    try {
      int position = Integer.parseInt(name);
      return position >= 0 ? position : null;
    } catch (NumberFormatException e) {
      return null;
    }
  }

  private Set<PointsToSetVariable> getKeysDefinedByCall(
      MethodReference op, PropagationCallGraphBuilder builder) {
    Set<PointsToSetVariable> lvals = HashSetFactory.make();
    getSourceCalls(
        op,
        builder,
        (CGNode src, SSAAbstractInvokeInstruction call) -> {
          PointerKey defKey =
              builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(src, call.getDef());
          // Skip implicitly-represented keys: materializing one makes WALA dump the entire call
          // graph's IR via an unconditional debug print (wala/ML#573), and an implicit key has no
          // explicit dataflow variable to track.
          if (!builder.getPropagationSystem().isImplicit(defKey))
            lvals.add(builder.getPropagationSystem().findOrCreatePointsToSet(defKey));
        });
    return lvals;
  }

  /**
   * Returns whether the given invoke is a slice <em>constructor</em> over non-tensor bounds whose
   * consumers subscript tensors: it resolves to the {@code slice} builtin, has constructor arity,
   * every argument is either a compile-time constant (the {@code slice(None, None, None)} form that
   * subscripts like {@code x[:, 0]} compile to, wala/ML#732) or a value whose points-to set carries
   * no allocation-site member (an integer-valued bound such as the shape-element read in {@code
   * x[:, :n, :]}, wala/ML#787), and no consuming slice application subscripts a list or tuple. The
   * subscript-application form never matches: it has application arity, and its arguments include
   * the sliced tensor or the previously constructed slice objects, which carry allocation sites.
   * The consumer check keeps shape-vector slicing unpinned, since the empty-and-fixed pin would
   * sever the reshape shape-vector flow such a slice feeds.
   *
   * @param node The {@link CGNode} containing the invoke.
   * @param invoke The invoke instruction to test.
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @return {@code true} iff the invoke constructs a slice object from non-tensor bounds and no
   *     consumer applies it to a list or tuple.
   */
  private static boolean isNonTensorSliceConstructor(
      CGNode node, SSAAbstractInvokeInstruction invoke, PropagationCallGraphBuilder builder) {
    if (!resolvesToSliceBuiltin(node, invoke, builder)) return false;
    // Arity separates the forms regardless of points-to resolution: a constructor is the callable
    // plus at most the three bounds, while an application is the callable plus the subscripted
    // object plus the padded three bounds (the front-end pads absent bounds with None), so a
    // five-use invoke is an application even when the subscripted object's points-to set is
    // implicit — the fused single-slice form `input_shape[:-n]` whose result IS the sliced shape
    // list (wala/ML#787).
    if (invoke.getNumberOfUses() > 4) return false;
    SymbolTable st = node.getIR().getSymbolTable();
    // A two-dimensional application has constructor arity (callable, subscripted object, one
    // argument per dimension), so arity alone cannot separate `content[:, 0]` from
    // `slice(None, n, None)`. Two syntactic markers finish the job without depending on
    // points-to resolution (an unmodeled receiver like `np.genfromtxt`'s result has an empty
    // points-to set): an application's arguments include results of other slice invokes (the
    // per-dimension slice objects), and an application's first argument is the computed
    // subscripted object whereas a constructor's first bound is a constant (`None` or a
    // literal).
    if (!st.isConstant(invoke.getUse(1))) return false;
    for (int i = 1; i < invoke.getNumberOfUses(); i++) {
      int use = invoke.getUse(i);
      SSAInstruction useDef = node.getDU().getDef(use);
      if (useDef instanceof SSAAbstractInvokeInstruction
          && resolvesToSliceBuiltin(node, (SSAAbstractInvokeInstruction) useDef, builder))
        return false;
      if (st.isConstant(use)) continue;
      PointerKey usePK =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, use);
      for (InstanceKey useIK :
          excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(usePK)))
        if (findAllocationSiteInNode(useIK) != null) return false;
    }
    // Classify by application context: a consumer that applies this slice to a list or tuple is
    // shape-vector machinery, not a tensor subscript, so the constructor stays unpinned. An empty
    // or unresolvable applied-to points-to set also keeps it unpinned, erring toward not fixing
    // state the analysis cannot classify.
    int result = invoke.getDef();
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(result); uses.hasNext(); ) {
      SSAInstruction consumer = uses.next();
      if (!(consumer instanceof SSAAbstractInvokeInstruction)) continue;
      SSAAbstractInvokeInstruction application = (SSAAbstractInvokeInstruction) consumer;
      if (!resolvesToSliceBuiltin(node, application, builder)) continue;
      if (application.getNumberOfUses() < 2) continue;
      int appliedTo = application.getUse(1);
      if (appliedTo == result) continue;
      PointerKey appliedToPK =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, appliedTo);
      boolean sawAllocation = false;
      for (InstanceKey appliedToIK :
          excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(appliedToPK))) {
        AllocationSiteInNode asin = findAllocationSiteInNode(appliedToIK);
        if (asin == null) continue;
        sawAllocation = true;
        TypeReference appliedToType = asin.concreteType().getReference();
        if (appliedToType.equals(PythonTypes.list) || appliedToType.equals(PythonTypes.tuple))
          return false;
      }
      if (!sawAllocation) return false;
    }
    return true;
  }

  /**
   * Returns whether the given invoke resolves to the {@code slice} builtin.
   *
   * @param node The {@link CGNode} containing the invoke.
   * @param invoke The invoke instruction to test.
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @return {@code true} iff a resolved callee is the {@code slice} builtin.
   */
  private static boolean resolvesToSliceBuiltin(
      CGNode node, SSAAbstractInvokeInstruction invoke, PropagationCallGraphBuilder builder) {
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (callee.getMethod().getReference().getDeclaringClass().equals(PythonTypes.SLICE_BUILTIN))
        return true;
    return false;
  }

  /** The Keras model package, whose allocations are callables rather than tensors (wala/ML#842). */
  private static final String KERAS_MODEL_PACKAGE_PREFIX = "Ltensorflow/keras/models/";

  /**
   * Whether every object this value may hold is a Keras model.
   *
   * <p>A model is a callable, never a tensor, so a value holding one carries no tensor type no
   * matter what the assignment graph offers it. The graph does offer one: modeling a layer call
   * lets the shape flow along the chain, which is intended, and the same edges also reach the slot
   * holding the model the layer is called through, which is not. A model passed as a function
   * argument then acquires a tensor type, and a declaration written from it would reject every call
   * the function receives (wala/ML#842).
   *
   * <p>Requires EVERY member to be a model rather than any: a value that may hold a model or a
   * tensor depending on the path is not one this can decide, and pinning it to empty would discard
   * the tensor arm.
   *
   * @param v The dataflow variable to classify.
   * @param builder The {@link PropagationCallGraphBuilder} whose PA is queried.
   * @return {@code true} iff the value's points-to set is non-empty and holds only Keras models.
   */
  private static boolean isKerasModelObject(
      PointsToSetVariable v, PropagationCallGraphBuilder builder) {
    OrdinalSet<InstanceKey> pts =
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(v.getPointerKey()));
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts) {
      // Only an allocation names a class here. A points-to set carrying anything else (a constant,
      // a concrete-type key for an exception) is not one this can prove holds only models.
      if (!(ik instanceof AllocationSiteInNode)) return false;
      if (!((AllocationSiteInNode) ik)
          .concreteType()
          .getReference()
          .getName()
          .toString()
          .startsWith(KERAS_MODEL_PACKAGE_PREFIX)) return false;
    }
    return true;
  }

  /**
   * Returns whether the given invoke resolves to the {@code enumerate} builtin. The declared target
   * is a generic trampoline ({@code LCodeBody}), so resolution goes through {@code
   * getPossibleTargets}, matching {@code isEnumerateFirstFieldRead}.
   *
   * @param node The {@link CGNode} containing the invoke.
   * @param invoke The invoke instruction to test.
   * @param builder The {@link PropagationCallGraphBuilder} whose call graph resolves the targets.
   * @return {@code true} iff a resolved callee is the {@code enumerate} builtin.
   */
  private static boolean isEnumerateCall(
      CGNode node, SSAAbstractInvokeInstruction invoke, PropagationCallGraphBuilder builder) {
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (callee
          .getMethod()
          .getReference()
          .getDeclaringClass()
          .equals(PythonTypes.ENUMERATE_BUILTIN)) return true;
    return false;
  }

  /**
   * The worklist resolver's end-of-analysis census (wala/ML#916): how many queries it resolved, how
   * many dependency edges and value growths the fixpoint took, how many queries sit in a nontrivial
   * strongly connected component of the final query-dependency graph, and how many distinct
   * slice-result generators have a shape or dtype evaluation among those (one per generator, not
   * one per evaluation). The last is the engine's view of a loop-carried slice, whether the loop is
   * written directly or carried through a helper: a cyclic slice query names a program to look at,
   * not a construct counted in its source.
   *
   * <p>Contract, since readers live outside this repository. LIFETIME: {@link #getResolverCensus}
   * returns the census of the most recent {@link #performAnalysis} on this engine, set in that
   * method's {@code finally} so an analysis that ended by exception still leaves its record, and
   * {@code null} before any analysis has run; {@code null} has no other meaning, since the resolver
   * is installed as the first statement of {@link #performAnalysis}, so an analysis without a
   * resolver, which would also yield no census, cannot occur. INVARIANTS: {@link
   * #cyclicSliceQueries} equals {@code cyclicSliceGenerators().size()} and {@link #sliceQueries}
   * equals {@code sliceGenerators().size()}, always; the integers exist as the cheap projection for
   * a one-cell column, the lists as the sites behind them. The list components are unmodifiable
   * copies. COMPLETENESS: {@link #complete()} is {@code true} only when that analysis ran to its
   * end; on an analysis that ended by exception the counts are of the partial solve and carry
   * {@code false}, so a reader never mistakes them for a result and a zero never stands in for "not
   * recorded". EVOLUTION: additive-only; components may be added, never removed or renamed, and a
   * reader must tolerate components it does not know.
   *
   * @param complete Whether the analysis the census describes ran to its end.
   * @param queries The number of resolved queries.
   * @param dependencyEdges The number of dependency edges recorded between queries.
   * @param valueGrowths The number of value growths over the fixpoint.
   * @param cyclicQueries The number of queries in a nontrivial strongly connected component.
   * @param cyclicSliceQueries The number of distinct slice-result generators with an evaluation
   *     among those.
   * @param cyclicSliceGenerators One line per such generator, sorted: the anchoring node's method,
   *     the value number, and the source file and line of the defining instruction where the method
   *     carries positions, then the size and composition of its component, so a non-zero count
   *     names its sites.
   * @param sliceQueries The number of distinct slice-result generators the resolver evaluated at
   *     all, cyclic or not: the denominator that makes a zero in {@code cyclicSliceQueries} a
   *     reading about cycles rather than an absence of slice queries.
   * @param sliceGenerators One line per evaluated slice generator, sorted, with the kinds of query
   *     each of its evaluations read, so a site expected to cycle that did not can be read.
   * @param caughtQueryExceptions How many query evaluations threw and were floored to unknown by
   *     the resolver's catch (wala/ML#925): the count that separates a value the analysis could not
   *     compute from one a generator failed to compute, which read identically otherwise.
   */
  public record ResolverCensus(
      boolean complete,
      int queries,
      int dependencyEdges,
      int valueGrowths,
      int cyclicQueries,
      int cyclicSliceQueries,
      List<String> cyclicSliceGenerators,
      int sliceQueries,
      List<String> sliceGenerators,
      int caughtQueryExceptions) {

    /** Copies the list components, so a reader cannot alter the census it was handed. */
    public ResolverCensus {
      cyclicSliceGenerators = List.copyOf(cyclicSliceGenerators);
      sliceGenerators = List.copyOf(sliceGenerators);
    }
  }

  /** The census of the most recent analysis; see {@link ResolverCensus}. */
  private volatile ResolverCensus resolverCensus;

  /**
   * Returns the worklist resolver's census of the most recent {@link #performAnalysis} on this
   * engine, or {@code null} before any analysis has run. See {@link ResolverCensus} for the
   * contract.
   *
   * @return The most recent census, or {@code null}.
   */
  public ResolverCensus getResolverCensus() {
    return this.resolverCensus;
  }

  /** The most rounds {@link #addNoneMembers} runs to follow {@code None} through parameters. */
  private static final int MAX_NONE_ROUNDS = 16;

  /**
   * Adds {@link NoneType#INSTANCE} to each parameter of the analyzed program that a live call
   * passes {@code None}, when the same parameter of the same function receives tensors in some
   * context (<a href="https://github.com/wala/ML/issues/1040">wala/ML#1040</a>). A call in a block
   * that is not decidably dead (as for wala/ML#968), of a node that runs (as for wala/ML#1315),
   * passes {@code None} to a parameter when the argument it binds there is:
   *
   * <ul>
   *   <li>the {@code None} constant, written at the call;
   *   <li>a parameter of the caller that a call passes {@code None}, so {@code None} is forwarded;
   *       or
   *   <li>absent, the call leaving the parameter to a {@code None} default.
   * </ul>
   *
   * <p>The parameter's points-to set alone cannot decide this: it also holds the null constant the
   * IR gives a variable on a path where it is unbound, which no call passes since reading it
   * raises, and a default that a {@code **} argument may cover. A call with a starred or {@code **}
   * argument at or before the parameter's position, or one reaching the function other than through
   * a method's trampoline, decides nothing.
   *
   * <p>The member is added after the solve and does not propagate, so no transfer function reads
   * it; it records what reaches the parameter, which a client reads with the parameter's types.
   *
   * @param builder The builder.
   * @param tt The solved analysis.
   * @param flowVarsByKey The dataflow variables by pointer key.
   * @param heapModel The heap model.
   * @param deadNodes The call-graph nodes that never run, whose calls pass nothing.
   */
  private static void addNoneMembers(
      PropagationCallGraphBuilder builder,
      TensorTypeAnalysis tt,
      Map<PointerKey, PointsToSetVariable> flowVarsByKey,
      HeapModel heapModel,
      Set<CGNode> deadNodes) {
    CallGraph cg = builder.getCallGraph();
    Set<Pair<InstanceKey, String>> noneStores = noneStores(builder);
    // The dominators of each IR the guard reads, for this pass only.
    Map<IR, Dominators<ISSABasicBlock>> dominators = HashMapFactory.make();
    Set<Pair<CGNode, Integer>> noneParams = HashSetFactory.make();
    for (int round = 0; round < MAX_NONE_ROUNDS; round++) {
      boolean changed = false;
      for (CGNode node : cg) {
        IR ir = node.getIR();
        if (ir == null || !isProgramCode(node) || deadNodes.contains(node)) continue;
        for (ISSABasicBlock block : ir.getControlFlowGraph()) {
          if (Boolean.FALSE.equals(TensorGenerator.computeBlockFeasibility(builder, node, block)))
            continue;
          for (SSAInstruction inst : block) {
            if (!(inst instanceof PythonInvokeInstruction call)) continue;
            for (CGNode target : cg.getPossibleTargets(node, call.getCallSite()))
              for (Pair<CGNode, Integer> callee : programCallees(cg, target))
                for (int p = 2; p <= callee.fst.getMethod().getNumberOfParameters(); p++)
                  if (passesNone(
                          builder,
                          node,
                          call,
                          callee.fst,
                          p,
                          callee.snd,
                          noneParams,
                          noneStores,
                          dominators)
                      && noneParams.add(Pair.make(callee.fst, p))) {
                    changed = true;
                    int parameter = p;
                    LOGGER.fine(
                        () ->
                            "wala/ML#1040: "
                                + node.getMethod().getSignature()
                                + " passes None to v"
                                + parameter
                                + " of "
                                + callee.fst
                                + " at "
                                + call.toString(ir.getSymbolTable()));
                  }
          }
        }
      }
      if (!changed) break;
      if (round == MAX_NONE_ROUNDS - 1)
        LOGGER.fine(
            "wala/ML#1040: stopped following None through parameters after "
                + MAX_NONE_ROUNDS
                + " rounds with changes pending.");
    }
    Set<Pair<IMethod, Integer>> tensorBearing = HashSetFactory.make();
    for (CGNode node : cg) {
      if (node.getIR() == null || !isProgramCode(node)) continue;
      for (int p = 2; p <= node.getMethod().getNumberOfParameters(); p++) {
        PointsToSetVariable var = flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, p));
        if (var == null) continue;
        Set<TensorType> state = tt.getOutState(var);
        if (state == null || state.stream().anyMatch(t -> !t.isNone()))
          tensorBearing.add(Pair.make(node.getMethod(), p));
      }
    }
    Set<PointsToSetVariable> targets = HashSetFactory.make();
    for (Pair<CGNode, Integer> parameter : noneParams) {
      if (!tensorBearing.contains(Pair.make(parameter.fst.getMethod(), parameter.snd))) continue;
      PointsToSetVariable var =
          flowVarsByKey.get(heapModel.getPointerKeyForLocal(parameter.fst, parameter.snd));
      if (var != null) targets.add(var);
    }
    int changed = tt.addMember(targets, NoneType.INSTANCE);
    LOGGER.fine(() -> "wala/ML#1040: None added to " + changed + " parameter variables.");
  }

  /**
   * The program functions a call reaches through a call target, each with the offset from a
   * parameter's value number to the call's positional slot that binds it. A program function the
   * call targets directly binds slot {@code p - 1} to parameter {@code p}, slot 0 being the callee;
   * a method reached through its trampoline binds slot {@code p - 2}, its receiver being bound by
   * the trampoline. Any other synthetic target is not followed.
   *
   * @param cg The call graph.
   * @param target The call's target.
   * @return The (program function, offset) pairs.
   */
  private static Set<Pair<CGNode, Integer>> programCallees(CallGraph cg, CGNode target) {
    Set<Pair<CGNode, Integer>> callees = HashSetFactory.make();
    if (isProgramCode(target)) {
      callees.add(Pair.make(target, 1));
      return callees;
    }
    if (!target.getMethod().getSignature().contains(".trampoline")) return callees;
    for (Iterator<CGNode> it = cg.getSuccNodes(target); it.hasNext(); ) {
      CGNode callee = it.next();
      IR ir = callee.getIR();
      if (ir == null || !isProgramCode(callee) || callee.getMethod().getNumberOfParameters() < 2)
        continue;
      String[] names = ir.getLocalNames(0, 2);
      if (names != null && names.length > 0 && "self".equals(names[0]))
        callees.add(Pair.make(callee, 2));
    }
    return callees;
  }

  /**
   * Whether a call passes {@code None} to a callee parameter, as {@link #addNoneMembers} describes.
   *
   * @param builder The builder.
   * @param caller The calling node.
   * @param call The call.
   * @param callee The called program function.
   * @param p The parameter's value number.
   * @param offset The offset from {@code p} to the positional slot that binds it.
   * @param noneParams The caller parameters already known to receive {@code None}.
   * @param noneStores The (object, field or key) pairs the program stores {@code None} to.
   * @param dominators The dominators of each IR read so far in this pass.
   * @return {@code true} iff the call passes {@code None} to the parameter.
   */
  private static boolean passesNone(
      PropagationCallGraphBuilder builder,
      CGNode caller,
      PythonInvokeInstruction call,
      CGNode callee,
      int p,
      int offset,
      Set<Pair<CGNode, Integer>> noneParams,
      Set<Pair<InstanceKey, String>> noneStores,
      Map<IR, Dominators<ISSABasicBlock>> dominators) {
    int slot = p - offset;
    if (slot < 1) return false;
    int starred = call.firstStarredPosition();
    if (starred >= 0 && starred <= slot) return false;
    int arg;
    if (slot < call.getNumberOfPositionalParameters()) arg = call.getUse(slot);
    else {
      String[] names = callee.getIR().getLocalNames(0, p);
      String name = names == null || names.length == 0 ? null : names[0];
      List<String> keywords = call.getKeywords();
      if (name != null && keywords.contains(name)) arg = call.getUse(name);
      // A `**` argument may supply the parameter.
      else if (starred >= 0 || keywords.contains(TensorGenerator.DOUBLE_STARRED_KEYWORD))
        return false;
      else return defaultIsNone(builder, callee, p);
    }
    if (!isWrittenNone(builder, caller, arg, noneParams, noneStores, dominators)) return false;
    // A parameter forwarded where a test of it against `None` has ruled `None` out does not pass
    // it.
    return !(arg <= caller.getIR().getNumberOfParameters()
        && !caller.getIR().getSymbolTable().isConstant(arg)
        && excludesNone(
            caller,
            // By index, not instance: the call may come from another IR of the node.
            caller.getIR().getControlFlowGraph().getBlockForInstruction(call.iIndex()),
            arg,
            dominators));
  }

  /** The value {@link #excludesNone} gives a value that is {@code None}. */
  private static final Object NONE_VALUE = new Object();

  /**
   * Whether a block runs to its end only when a value is not {@code None}: some block dominating it
   * ends in a branch that, were the value {@code None}, takes the edge away from it, as {@code if x
   * is None: ... else: f(x)} and {@code if x is not None: f(x)} do, or an assertion in the block or
   * in a block dominating it fails were the value {@code None}, as {@code assert x is not None}
   * does (<a href="https://github.com/wala/ML/issues/1040">wala/ML#1040</a>). A call ends its
   * block, so an assertion in a call's block precedes the call. An assertion is read as running,
   * which {@code python -O} does not do, and only outside a {@code try} or {@code with} (see {@link
   * #mayCatchAssertion}).
   *
   * @param node The node.
   * @param block The block, of any IR of {@code node}.
   * @param vn The value.
   * @param dominators The dominators of each IR read so far in this pass, which gains {@code
   *     node}'s.
   * @return {@code true} iff the end of {@code block} is not reached when {@code vn} is {@code
   *     None}.
   */
  private static boolean excludesNone(
      CGNode node, ISSABasicBlock block, int vn, Map<IR, Dominators<ISSABasicBlock>> dominators) {
    IR ir = node.getIR();
    SSACFG cfg = ir.getControlFlowGraph();
    Dominators<ISSABasicBlock> dominatorsOfIr =
        dominators.computeIfAbsent(ir, k -> Dominators.make(cfg, cfg.entry()));
    // This IR's block of that number: the block passed in may be another IR's (wala/ML#900).
    block = cfg.getNode(block.getNumber());
    for (Iterator<ISSABasicBlock> it = dominatorsOfIr.dominators(block); it.hasNext(); ) {
      ISSABasicBlock dominator = it.next();
      for (SSAInstruction inst : dominator)
        if (inst instanceof AstAssertInstruction assertion
            && isFalsy(valueIfNone(node, assertion.getUse(0), vn, 0))
            && !mayCatchAssertion(node.getMethod(), assertion)) return true;
      if (dominator.equals(block)
          || dominator.getLastInstructionIndex() < 0
          || dominator.getLastInstructionIndex() < dominator.getFirstInstructionIndex()) continue;
      if (!(dominator.getLastInstruction() instanceof SSAConditionalBranchInstruction branch))
        continue;
      Collection<ISSABasicBlock> successors = cfg.getNormalSuccessors(dominator);
      ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
      if (successors.size() != 2 || target == null) continue;
      Object left = valueIfNone(node, branch.getUse(0), vn, 0);
      Object right = valueIfNone(node, branch.getUse(1), vn, 0);
      Boolean taken = compare(left, right, branch.getOperator(), true);
      if (taken == null) continue;
      ISSABasicBlock notTaken = null;
      for (ISSABasicBlock successor : successors)
        if (successor.equals(target) != taken) notTaken = successor;
      if (notTaken != null
          && (notTaken.equals(block) || dominatorsOfIr.isDominatedBy(block, notTaken))) return true;
    }
    return false;
  }

  /**
   * Whether the edge from a block to a successor is taken only when a value is not {@code None}:
   * the block's end is reached only then ({@link #excludesNone}), or the block ends in a branch
   * that, were the value {@code None}, takes another successor. The second is how a default is
   * filled in, {@code if n is None: n = ...}, after which the φ joining the two paths has, on the
   * edge from the test, an {@code n} the test has ruled {@code None} out of.
   *
   * @param node The node.
   * @param block The block, of any IR of {@code node}.
   * @param successor The successor, of any IR of {@code node}.
   * @param vn The value.
   * @param dominators The dominators of each IR read so far in this pass, which gains {@code
   *     node}'s.
   * @return {@code true} iff the edge is not taken when {@code vn} is {@code None}.
   */
  private static boolean excludesNoneOnEdge(
      CGNode node,
      ISSABasicBlock block,
      ISSABasicBlock successor,
      int vn,
      Map<IR, Dominators<ISSABasicBlock>> dominators) {
    if (excludesNone(node, block, vn, dominators)) return true;
    SSACFG cfg = node.getIR().getControlFlowGraph();
    // This IR's blocks of those numbers, as in excludesNone (wala/ML#900).
    block = cfg.getNode(block.getNumber());
    successor = cfg.getNode(successor.getNumber());
    if (block.getLastInstructionIndex() < 0
        || block.getLastInstructionIndex() < block.getFirstInstructionIndex()
        || !(block.getLastInstruction() instanceof SSAConditionalBranchInstruction branch))
      return false;
    Collection<ISSABasicBlock> successors = cfg.getNormalSuccessors(block);
    ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
    if (successors.size() != 2 || target == null || !successors.contains(successor)) return false;
    Boolean taken =
        compare(
            valueIfNone(node, branch.getUse(0), vn, 0),
            valueIfNone(node, branch.getUse(1), vn, 0),
            branch.getOperator(),
            true);
    // The branch's two successors are distinct, so the edge is not taken when it goes to the
    // successor that the value's being `None` does not choose.
    return taken != null && successor.equals(target) != taken;
  }

  /**
   * A line opening a {@code try} statement or a {@code with} statement, whose context manager may
   * suppress an exception, as {@code contextlib.suppress} does.
   */
  private static final Pattern HANDLER_LINE =
      Pattern.compile("^\\s*(try\\s*:|(async\\s+)?with\\b)");

  /** The end of a block opener's header: a colon, then at most a comment. */
  private static final Pattern BLOCK_OPENER_END = Pattern.compile(":\\s*(#.*)?$");

  /**
   * Whether an assertion's failure may be caught in its function and execution go on after it: a
   * {@code try} or {@code with} statement encloses it, or its function's source cannot be read. The
   * IR drops a handler that only an assertion's failure reaches, since an assertion has no
   * exceptional edge, so the source is the only place it shows. A statement encloses the assertion
   * when it is the nearest line above it indented less than the lines between. A less indented line
   * that does not end a block opener's header with {@code :} leaves the structure unread, so the
   * failure may be caught.
   *
   * @param method The function.
   * @param assertion The assertion.
   * @return {@code true} unless the function's source is read and no {@code try} or {@code with}
   *     encloses the assertion.
   */
  private static boolean mayCatchAssertion(IMethod method, AstAssertInstruction assertion) {
    if (!(method instanceof AstMethod astMethod)) return true;
    Position function = astMethod.getSourcePosition();
    Position at = astMethod.getSourcePosition(assertion.iIndex());
    if (function == null || at == null || function.getFirstLine() <= 0) return true;
    List<String> lines;
    try (BufferedReader reader = new BufferedReader(function.getReader())) {
      lines =
          reader
              .lines()
              .skip(function.getFirstLine() - 1)
              .limit(at.getFirstLine() - function.getFirstLine() + 1)
              .toList();
    } catch (IOException | RuntimeException e) {
      LOGGER.log(Level.FINE, e, () -> "wala/ML#1040: cannot read the source of " + method + ".");
      return true;
    }
    if (lines.isEmpty()) return true;
    int indent = indentation(lines.get(lines.size() - 1));
    for (int i = lines.size() - 2; i >= 0 && indent > 0; i--) {
      String line = lines.get(i);
      if (line.isBlank() || line.strip().startsWith("#")) continue;
      int lineIndent = indentation(line);
      if (lineIndent >= indent) continue;
      if (HANDLER_LINE.matcher(line).find()) return true;
      // A less indented line that opens no block, such as a string's line or a dedented
      // continuation, hides the structure above it.
      if (!BLOCK_OPENER_END.matcher(line).find()) return true;
      indent = lineIndent;
    }
    return false;
  }

  /**
   * The number of leading whitespace characters of a line.
   *
   * @param line The line.
   * @return Its indentation.
   */
  private static int indentation(String line) {
    return line.length() - line.stripLeading().length();
  }

  /**
   * A value as it would be were {@code vn} {@code None}: {@link #NONE_VALUE} for {@code vn} and the
   * {@code None} constant, a constant's value, the outcome of an equality test over those, or
   * {@code null} when it does not fold.
   *
   * @param node The node.
   * @param value The value to fold.
   * @param vn The value assumed {@code None}.
   * @param depth The fold depth so far.
   * @return The folded value, or {@code null}.
   */
  private static Object valueIfNone(CGNode node, int value, int vn, int depth) {
    SymbolTable symtab = node.getIR().getSymbolTable();
    if (value == vn || symtab.isNullConstant(value)) return NONE_VALUE;
    if (symtab.isConstant(value)) return symtab.getConstantValue(value);
    if (depth > 4) return null;
    SSAInstruction def = node.getDU().getDef(value);
    if (def instanceof SSABinaryOpInstruction binop
        && binop.getOperator() instanceof CAstBinaryOp op
        && (op == CAstBinaryOp.EQ
            || op == CAstBinaryOp.NE
            // `x is None`, which the front end lowers to the strict operators (wala/ML#1078):
            // `None` is one object, so identity with it is equality with it.
            || op == CAstBinaryOp.STRICT_EQ
            || op == CAstBinaryOp.STRICT_NE)) {
      Boolean outcome =
          compare(
              valueIfNone(node, binop.getUse(0), vn, depth + 1),
              valueIfNone(node, binop.getUse(1), vn, depth + 1),
              op == CAstBinaryOp.EQ || op == CAstBinaryOp.STRICT_EQ
                  ? IConditionalBranchInstruction.Operator.EQ
                  : IConditionalBranchInstruction.Operator.NE,
              false);
      return outcome;
    }
    return null;
  }

  /**
   * Compares two folded values for equality. At a branch ({@code truthTest}), the IR tests a
   * condition by comparing it with {@code 0}, so {@link #NONE_VALUE} there equals {@code 0} and
   * {@code False}, a {@code None} being false; in an expression it equals only itself.
   *
   * @param left The left value.
   * @param right The right value.
   * @param operator The comparison.
   * @param truthTest Whether the comparison is a branch's test of a condition.
   * @return The outcome, or {@code null} when either side does not fold or the comparison is not an
   *     equality.
   */
  private static Boolean compare(
      Object left,
      Object right,
      IConditionalBranchInstruction.IOperator operator,
      boolean truthTest) {
    if (left == null || right == null) return null;
    boolean equal;
    if (left == NONE_VALUE && right == NONE_VALUE) equal = true;
    else if (left == NONE_VALUE || right == NONE_VALUE)
      equal = truthTest && isFalsy(left == NONE_VALUE ? right : left);
    else if (left instanceof Number l && right instanceof Number r)
      equal = l.doubleValue() == r.doubleValue();
    else if (left instanceof Boolean || right instanceof Boolean)
      equal = isFalsy(left) == isFalsy(right);
    else equal = left.equals(right);
    if (operator == IConditionalBranchInstruction.Operator.EQ) return equal;
    if (operator == IConditionalBranchInstruction.Operator.NE) return !equal;
    return null;
  }

  /**
   * Whether a folded value is {@code False} or zero.
   *
   * @param value The value.
   * @return {@code true} iff it is {@code False} or a zero number.
   */
  private static boolean isFalsy(Object value) {
    return Boolean.FALSE.equals(value)
        || (value instanceof Number number && number.doubleValue() == 0);
  }

  /**
   * Whether a value is {@code None} the program writes, rather than the null constant the IR gives
   * a variable on a path where it is unbound, which only a phi carries: the {@code None} constant
   * itself, a parameter a call passes {@code None}, the result of a call to a program function that
   * returns the {@code None} constant, a field or entry read where the program stores the {@code
   * None} constant, or a phi one of whose operands is such a value or a {@code None} written on the
   * operand's path (<a href="https://github.com/wala/ML/issues/1040">wala/ML#1040</a>).
   *
   * @param builder The builder.
   * @param node The node holding the value.
   * @param vn The value.
   * @param noneParams The parameters known to receive {@code None}.
   * @param noneStores The (object, field or key) pairs the program stores {@code None} to.
   * @param dominators The dominators of each IR read so far in this pass.
   * @return {@code true} iff the value may be {@code None} the program writes.
   */
  private static boolean isWrittenNone(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> noneParams,
      Set<Pair<InstanceKey, String>> noneStores,
      Map<IR, Dominators<ISSABasicBlock>> dominators) {
    return isWrittenNone(
        builder, node, vn, noneParams, noneStores, dominators, HashSetFactory.make());
  }

  /**
   * As {@link #isWrittenNone(PropagationCallGraphBuilder, CGNode, int, Set, Set, Map)}, carrying
   * the phis already being read, so a loop's phi that reaches itself decides nothing more.
   *
   * @param builder The builder.
   * @param node The node holding the value.
   * @param vn The value.
   * @param noneParams The parameters known to receive {@code None}.
   * @param noneStores The (object, field or key) pairs the program stores {@code None} to.
   * @param dominators The dominators of each IR read so far in this pass.
   * @param onWalk The phi values being read.
   * @return {@code true} iff the value may be {@code None} the program writes.
   */
  private static boolean isWrittenNone(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<Pair<CGNode, Integer>> noneParams,
      Set<Pair<InstanceKey, String>> noneStores,
      Map<IR, Dominators<ISSABasicBlock>> dominators,
      Set<Integer> onWalk) {
    IR ir = node.getIR();
    if (ir.getSymbolTable().isNullConstant(vn)) return true;
    if (vn <= ir.getNumberOfParameters()) return noneParams.contains(Pair.make(node, vn));
    SSAInstruction def = node.getDU().getDef(vn);
    if (def instanceof SSAPhiInstruction phi) {
      if (!onWalk.add(vn)) return false;
      ISSABasicBlock block = phiBlock(ir, phi);
      if (block == null) return false;
      List<ISSABasicBlock> predecessors = new ArrayList<>();
      ir.getControlFlowGraph().getPredNodes(block).forEachRemaining(predecessors::add);
      Set<String> names = HashSetFactory.make();
      for (int index = 0; index < ir.getInstructions().length; index++)
        names.addAll(localNames(ir, index, vn));
      for (int i = 0; i < phi.getNumberOfUses(); i++) {
        int use = phi.getUse(i);
        if (ir.getSymbolTable().isNullConstant(use)) {
          // A value no source variable names is an expression's, such as a conditional's, bound on
          // every path, so its null operand is a written `None`. A variable's is written on the
          // operand's path when the constant carries the variable's name at the end of the
          // predecessor it arrives from; on a path where the variable is unbound it carries none.
          if (names.isEmpty()) return true;
          Set<String> operandNames =
              localNames(ir, predecessors.get(i).getLastInstructionIndex(), use);
          operandNames.retainAll(names);
          if (!operandNames.isEmpty()) return true;
        } else if (!excludesNoneOnEdge(node, predecessors.get(i), block, use, dominators)
            // An operand a test against `None` has ruled out on its path, as `assert x is not None`
            // does, does not carry it, as for a forwarded parameter.
            && isWrittenNone(builder, node, use, noneParams, noneStores, dominators, onWalk))
          return true;
      }
      return false;
    }
    if (def instanceof SSAAbstractInvokeInstruction call) {
      for (CGNode target : builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
        if (!isProgramCode(target) || target.getIR() == null) continue;
        for (SSAInstruction inst : target.getIR().getInstructions())
          if (inst instanceof SSAReturnInstruction ret
              && ret.getNumberOfUses() > 0
              && target.getIR().getSymbolTable().isNullConstant(ret.getResult())) return true;
      }
      return false;
    }
    int ref;
    String member;
    if (def instanceof SSAGetInstruction get && !get.isStatic()) {
      ref = get.getRef();
      member = get.getDeclaredField().getName().toString();
    } else if (def instanceof PythonPropertyRead read) {
      ref = read.getObjectRef();
      member = memberName(ir, read.getMemberRef());
    } else return false;
    if (member == null) return false;
    // Flow-insensitive, so only a read every value of which is `None` counts: a field set to
    // `None` in `__init__` and to a tensor in `build` also reaches the read as the tensor, and the
    // read may run only after the reassignment.
    if (!onlyNone(
        excludeClientOnlyKeys(
            builder.getPointerAnalysis().getPointsToSet(builder.getPointerKeyForLocal(node, vn)))))
      return false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(
            builder.getPointerAnalysis().getPointsToSet(builder.getPointerKeyForLocal(node, ref))))
      if (noneStores.contains(Pair.make(ik, member))) return true;
    return false;
  }

  /**
   * The block of an IR holding a phi, matched by the value the phi defines rather than by identity:
   * the phi may come from a {@link DefUse} built over another IR of the same node, whose instances
   * this IR's blocks do not hold (as for {@link TensorGenerator#computePhiArmFeasibility}, <a
   * href="https://github.com/wala/ML/issues/900">wala/ML#900</a>).
   *
   * @param ir The IR.
   * @param phi The phi.
   * @return The block, or {@code null} when no block of {@code ir} holds a phi defining the value.
   */
  static ISSABasicBlock phiBlock(IR ir, SSAPhiInstruction phi) {
    for (ISSABasicBlock block : ir.getControlFlowGraph())
      for (Iterator<SSAPhiInstruction> it = block.iteratePhis(); it.hasNext(); )
        if (it.next().getDef() == phi.getDef()) return block;
    return null;
  }

  /**
   * The source names a value carries at an instruction index.
   *
   * @param ir The IR.
   * @param index The instruction index.
   * @param vn The value.
   * @return The names, empty when the value carries none there or the index is out of range.
   */
  private static Set<String> localNames(IR ir, int index, int vn) {
    Set<String> names = HashSetFactory.make();
    if (index < 0) return names;
    String[] localNames = ir.getLocalNames(index, vn);
    if (localNames != null) for (String name : localNames) if (name != null) names.add(name);
    return names;
  }

  /**
   * Whether a parameter's declared default is {@code None}: the global the builder binds an omitted
   * parameter from, {@code <entity>_defaults_<i>}, holds the {@code None} constant. The parameter's
   * own points-to set cannot decide this, since it also holds what other calls in the same context
   * pass.
   *
   * @param builder The builder.
   * @param callee The called program function.
   * @param p The parameter's value number.
   * @return {@code true} iff the parameter's default is {@code None}.
   */
  private static boolean defaultIsNone(PropagationCallGraphBuilder builder, CGNode callee, int p) {
    FieldReference global =
        FieldReference.findOrCreate(
            PythonTypes.Root,
            Atom.findOrCreateUnicodeAtom(
                "global "
                    + callee.getMethod().getDeclaringClass().getName()
                    + "_defaults_"
                    + (p - 1)),
            PythonTypes.Root);
    IField field = builder.getClassHierarchy().resolveField(global);
    if (field == null) return false;
    return holdsNone(
        excludeClientOnlyKeys(
            builder
                .getPointerAnalysis()
                .getPointsToSet(builder.getPointerKeyForStaticField(field))));
  }

  /**
   * Whether a points-to set holds only Python's {@code None}.
   *
   * @param pts The points-to set.
   * @return {@code true} iff it is non-empty and every member is the {@code None} constant.
   */
  private static boolean onlyNone(OrdinalSet<InstanceKey> pts) {
    if (pts == null || pts.isEmpty()) return false;
    for (InstanceKey ik : pts)
      if (!(ik instanceof ConstantKey<?> constant) || constant.getValue() != null) return false;
    return true;
  }

  /**
   * The (object, field or key) pairs the program stores the {@code None} constant to, directly as
   * the stored value (<a href="https://github.com/wala/ML/issues/1040">wala/ML#1040</a>).
   *
   * @param builder The builder.
   * @return The pairs.
   */
  private static Set<Pair<InstanceKey, String>> noneStores(PropagationCallGraphBuilder builder) {
    Set<Pair<InstanceKey, String>> stores = HashSetFactory.make();
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null || !isProgramCode(node)) continue;
      for (SSAInstruction inst : ir.getInstructions()) {
        int ref;
        String member;
        if (inst instanceof SSAPutInstruction put
            && !put.isStatic()
            && ir.getSymbolTable().isNullConstant(put.getVal())) {
          ref = put.getRef();
          member = put.getDeclaredField().getName().toString();
        } else if (inst instanceof PythonPropertyWrite write
            && ir.getSymbolTable().isNullConstant(write.getValue())) {
          ref = write.getObjectRef();
          member = memberName(ir, write.getMemberRef());
        } else continue;
        if (member == null) continue;
        for (InstanceKey ik :
            excludeClientOnlyKeys(
                builder
                    .getPointerAnalysis()
                    .getPointsToSet(builder.getPointerKeyForLocal(node, ref))))
          stores.add(Pair.make(ik, member));
      }
    }
    return stores;
  }

  /**
   * The name of a constant member a property read or write accesses: a string key or attribute, or
   * the decimal form of an integer index.
   *
   * @param ir The IR holding the access.
   * @param memberRef The member value.
   * @return The name, or {@code null} when the member is not a constant.
   */
  private static String memberName(IR ir, int memberRef) {
    SymbolTable symtab = ir.getSymbolTable();
    if (!symtab.isConstant(memberRef) || symtab.isNullConstant(memberRef)) return null;
    return String.valueOf(symtab.getConstantValue(memberRef));
  }

  /**
   * Whether a node is a function or method of the analyzed program, rather than a library summary
   * or a trampoline.
   *
   * @param node The node.
   * @return {@code true} iff the node's declaring class is a script's.
   */
  private static boolean isProgramCode(CGNode node) {
    return node.getMethod().getDeclaringClass().getName().toString().startsWith("Lscript ")
        && !node.getMethod().getSignature().contains(".trampoline");
  }

  /**
   * Whether a points-to set holds Python's {@code None}.
   *
   * @param pts The points-to set.
   * @return {@code true} iff some member is the {@code None} constant.
   */
  private static boolean holdsNone(OrdinalSet<InstanceKey> pts) {
    if (pts == null) return false;
    for (InstanceKey ik : pts)
      if (ik instanceof ConstantKey<?> constant && constant.getValue() == null) return true;
    return false;
  }

  /**
   * The flow-graph edges that carry only the provenance markers (wala/ML#1101), added to {@code
   * dataflow}: from each argument of a live call whose every target is a TensorFlow summary, or
   * whose every target is a Keras {@code call} body (wala/ML#1109), to the call's result, where no
   * edge joins them already. The result of such a call is typed by the call's own generator, so no
   * state edge reaches it from the arguments, yet an operation or layer applied to a Keras symbolic
   * tensor yields one. A call in a decidably dead block contributes no edge, as it contributes no
   * binding.
   *
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph.
   * @param dataflow The analysis's dataflow graph, gaining the edges.
   * @param flowVarsByKey The dataflow graph's variables, by pointer key.
   * @param heapModel The heap model.
   * @return Each destination mapped to the sources of its marker edges.
   */
  private static Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointerKey, PointsToSetVariable> flowVarsByKey,
      HeapModel heapModel) {
    Map<PointsToSetVariable, Set<PointsToSetVariable>> ret = HashMapFactory.make();
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      for (ISSABasicBlock block : ir.getControlFlowGraph()) {
        if (Boolean.FALSE.equals(TensorGenerator.computeBlockFeasibility(builder, node, block)))
          continue;
        for (SSAInstruction inst : block) {
          if (!(inst instanceof SSAAbstractInvokeInstruction call) || !call.hasDef()) continue;
          Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, call.getCallSite());
          if (targets.isEmpty()
              || !(targets.stream().allMatch(PythonTensorAnalysisEngine::isTensorFlowSummary)
                  || targets.stream().allMatch(PythonTensorAnalysisEngine::isKerasCallBody)))
            continue;
          PointsToSetVariable result =
              flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, call.getDef()));
          if (result == null) continue;
          // Use 0 is the callee itself.
          for (int i = 1; i < call.getNumberOfUses(); i++) {
            PointsToSetVariable argument =
                flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, call.getUse(i)));
            if (argument == null || argument == result || dataflow.hasEdge(argument, result))
              continue;
            dataflow.addEdge(argument, result);
            ret.computeIfAbsent(result, k -> HashSetFactory.make()).add(argument);
          }
        }
      }
    }
    LOGGER.fine(() -> "Marker edges: " + ret.values().stream().mapToInt(Set::size).sum() + ".");
    return ret;
  }

  /**
   * Whether a Keras {@code call} body's node was reached by invoking the {@code call} method
   * itself, {@code layer.call(x)}, rather than by applying the layer, {@code layer(x)}
   * (wala/ML#1114). The dispatch keys the body on its receiver: an application's is the layer
   * instance, and a direct invocation's is the bound {@code call} method object. A direct
   * invocation bypasses {@code Layer.__call__}, so its input is neither cast to the compute dtype
   * nor made a graph tensor.
   *
   * @param node The {@code call} body's node.
   * @return Whether the node's receiver is a {@code call} method object.
   */
  private static boolean isDirectlyInvoked(CGNode node) {
    if (!(node.getContext().get(ContextKey.RECEIVER) instanceof InstanceKey receiver)) return false;
    IClass type = receiver.concreteType();
    if (type == null) return false;
    String name = type.getName().toString();
    return name.startsWith("L$")
        && name.endsWith("/" + PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS);
  }

  /**
   * Whether a call-graph node is a Keras {@code call} body that {@code Layer.__call__} runs, by the
   * name of its declaring class (wala/ML#821), and not one the program invokes directly
   * (wala/ML#1114).
   *
   * @param node The node.
   * @return Whether the node is a Keras {@code call} body reached by applying its layer.
   */
  private static boolean isAppliedKerasCallBody(CGNode node) {
    if (node.getIR() == null || node.getMethod().isStatic()) return false;
    String declaringClass =
        node.getMethod().getDeclaringClass().getReference().getName().toString();
    return declaringClass.endsWith("/" + PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS)
        && !isDirectlyInvoked(node);
  }

  /**
   * Whether a value can only be a named tuple, a {@code typing.NamedTuple} or a {@code
   * collections.namedtuple}, so that a read of one of its attributes reads a field (wala/ML#1134).
   *
   * <p>A {@code typing.NamedTuple} class is recognized by its direct base, so a subclass of one is
   * not, and its fields keep the Keras symbolic origin. That errs toward a function receiving a
   * symbolic tensor.
   *
   * @param builder The builder whose pointer analysis gives the value's instances.
   * @param node The value's node.
   * @param value The value number.
   * @return Whether the value has instances and every one is a named tuple.
   */
  private static boolean isNamedTuple(PropagationCallGraphBuilder builder, CGNode node, int value) {
    PointerKey key = builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(node, value);
    boolean any = false;
    for (InstanceKey instance :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(key))) {
      IClass type = instance.concreteType();
      if (type == null) return false;
      if (!type.getReference().equals(PythonSSAPropagationCallGraphBuilder.NAMED_TUPLE_INSTANCE)) {
        // A class's instance is allocated as an object in the class's synthetic constructor, so
        // the class is the constructor's.
        if (!(instance instanceof AllocationSiteInNode site)) return false;
        IClass constructed =
            builder
                .getClassHierarchy()
                .lookupClass(site.getNode().getMethod().getDeclaringClass().getReference());
        if (constructed == null
            || !PythonConstructorTargetSelector.isPositionalFieldClass(constructed)) return false;
      }
      any = true;
    }
    return any;
  }

  /**
   * The values of a Keras {@code call} body that {@code Layer.__call__} has converted from a Keras
   * symbolic tensor to a graph tensor (wala/ML#1134): its argument parameters, every one after
   * {@code self}, and the values the body reads out of them as elements, through a subscript, a
   * tuple unpacking, an iteration or a named tuple's field, at any depth. The conversion maps over
   * a nested structure, which a named tuple is, and not over an object's attributes, so any other
   * attribute read is left out.
   *
   * <p>A subscript or an iteration of an opaque object whose {@code __getitem__} or {@code
   * __iter__} returns a symbolic tensor it holds is included though the conversion does not enter
   * the object. That is rare, and it errs toward a function receiving no symbolic tensor.
   *
   * @param builder The builder whose pointer analysis tells a named tuple receiver.
   * @param node A Keras {@code call} body's node.
   * @return The value numbers.
   */
  private static Set<Integer> kerasCallInputValues(
      PropagationCallGraphBuilder builder, CGNode node) {
    IR ir = node.getIR();
    DefUse du = node.getDU();
    Set<Integer> ret = HashSetFactory.make();
    Deque<Integer> work = new ArrayDeque<>();
    // The first parameter is the function object, and the second is `self`.
    for (int i = 2; i < ir.getNumberOfParameters(); i++)
      if (ret.add(ir.getParameter(i))) work.add(ir.getParameter(i));
    while (!work.isEmpty()) {
      int value = work.remove();
      for (Iterator<SSAInstruction> uses = du.getUses(value); uses.hasNext(); ) {
        SSAInstruction use = uses.next();
        boolean element =
            use instanceof AstPropertyRead read
                    && read.getObjectRef() == value
                    && ((read instanceof PythonPropertyRead python && python.isSubscript())
                        || !ir.getSymbolTable().isStringConstant(read.getMemberRef())
                        || isNamedTuple(builder, node, value))
                || use instanceof EachElementGetInstruction
                || use instanceof AssignInstruction
                // The iterator a loop takes with `iter`, then each element `next` takes from it.
                || use instanceof PythonInvokeInstruction call
                    && call.isIterationProtocol()
                    && call.getNumberOfPositionalParameters() > 1
                    && call.getUse(1) == value;
        if (element && use.hasDef() && ret.add(use.getDef())) work.add(use.getDef());
      }
    }
    return ret;
  }

  /**
   * Whether a call-graph node is a Keras {@code call} body or a trampoline into one, by the name of
   * its declaring class, as the Keras call input destinations are recognized (wala/ML#821).
   * Applying a layer whose {@code call} the program defines is such a call: {@code Layer.__call__}
   * runs the body on a graph tensor it makes for a Keras symbolic input, so the symbolic fact does
   * not enter the body, and the application's result is a Keras symbolic tensor (wala/ML#1109).
   *
   * @param node The node.
   * @return Whether the node's class is a Keras {@code call} method's.
   */
  private static boolean isKerasCallBody(CGNode node) {
    return node.getMethod()
        .getDeclaringClass()
        .getName()
        .toString()
        .endsWith("/" + PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS);
  }

  /**
   * Whether a call-graph node is a TensorFlow summary or a trampoline into one, by the namespace of
   * its declaring class (wala/ML#1101).
   *
   * @param node The node.
   * @return Whether the node's class is in the TensorFlow namespace.
   */
  private static boolean isTensorFlowSummary(CGNode node) {
    String name = node.getMethod().getDeclaringClass().getName().toString();
    return name.startsWith("Ltensorflow/") || name.startsWith("L$tensorflow/");
  }

  /**
   * The call-graph nodes that never run: those the root reaches only through call sites in
   * decidably dead blocks (<a href="https://github.com/wala/ML/issues/1315">wala/ML#1315</a>). A
   * function has a node for each context it is called in. Where a guard is false in one context of
   * a caller, the node that only the dead arm calls stands for a call that never happens, and so
   * does each node that only such a node calls. The pointer analysis still builds those nodes, and
   * a value that the dead arm alone would supply has an empty points-to set in them.
   *
   * <p>A node runs when it has no caller, or when a node that runs reaches it: from a call site in
   * a block that is not decidably dead, or by an edge that none of the caller's invoke instructions
   * makes, such as the call that a subscript makes of {@code __getitem__}.
   *
   * @param builder The builder.
   * @return The nodes that never run.
   */
  private static Set<CGNode> deadNodes(PropagationCallGraphBuilder builder) {
    CallGraph cg = builder.getCallGraph();
    Set<CGNode> live = HashSetFactory.make();
    Deque<CGNode> work = new ArrayDeque<>();
    for (CGNode node : cg)
      if (cg.getPredNodeCount(node) == 0) {
        live.add(node);
        work.push(node);
      }
    while (!work.isEmpty()) {
      CGNode node = work.pop();
      Set<CGNode> unreached = targetsOfDeadSitesAlone(builder, node);
      for (Iterator<CGNode> it = cg.getSuccNodes(node); it.hasNext(); ) {
        CGNode successor = it.next();
        if (!unreached.contains(successor) && live.add(successor)) work.push(successor);
      }
    }
    Set<CGNode> dead = HashSetFactory.make();
    for (CGNode node : cg) if (!live.contains(node)) dead.add(node);
    return dead;
  }

  /**
   * The callees that a node calls from decidably dead blocks and from no other block.
   *
   * @param builder The builder.
   * @param node The caller.
   * @return The callees that the node does not reach when it runs, empty if it has no IR.
   */
  private static Set<CGNode> targetsOfDeadSitesAlone(
      PropagationCallGraphBuilder builder, CGNode node) {
    IR ir = node.getIR();
    if (ir == null) return Collections.emptySet();
    CallGraph cg = builder.getCallGraph();
    Set<CGNode> targets = HashSetFactory.make();
    List<ISSABasicBlock> liveBlocks = new ArrayList<>();
    for (ISSABasicBlock block : ir.getControlFlowGraph()) {
      if (!Boolean.FALSE.equals(TensorGenerator.computeBlockFeasibility(builder, node, block))) {
        liveBlocks.add(block);
        continue;
      }
      for (SSAInstruction inst : block)
        if (inst instanceof SSAAbstractInvokeInstruction call)
          targets.addAll(cg.getPossibleTargets(node, call.getCallSite()));
    }
    if (targets.isEmpty()) return targets;
    for (ISSABasicBlock block : liveBlocks)
      for (SSAInstruction inst : block)
        if (inst instanceof SSAAbstractInvokeInstruction call)
          targets.removeAll(cg.getPossibleTargets(node, call.getCallSite()));
    return targets;
  }

  /**
   * Suppresses the edges a store in a decidably dead block adds, from its value into the fields of
   * the objects it writes (wala/ML#1399). A store that never runs writes nothing, but the dataflow
   * union has no branch sensitivity: a {@code get_shape_list} utility's store of {@code tf.shape}
   * elements at the axes a {@code None} test collected otherwise reaches every size read off the
   * list, where no axis is {@code None} and the store does not run. The dataflow graph holds one
   * edge per variable pair, so a value with a use in a block that may run keeps its edges: that use
   * may write the same field.
   *
   * @param builder The builder.
   * @param dataflow The dataflow graph.
   * @param flowVarsByKey The dataflow variables by pointer key.
   * @param heapModel The heap model.
   * @param deadNodes The call-graph nodes that never run, every block of which is dead.
   * @param suppressions The suppressed edges, by destination, which gain the store edges.
   * @return The number of edges suppressed.
   */
  private static int suppressDeadStores(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      Map<PointerKey, PointsToSetVariable> flowVarsByKey,
      HeapModel heapModel,
      Set<CGNode> deadNodes,
      Map<PointsToSetVariable, Set<PointsToSetVariable>> suppressions) {
    int count = 0;
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null || node.getDU() == null) continue;
      SSACFG cfg = ir.getControlFlowGraph();
      boolean deadNode = deadNodes.contains(node);
      Predicate<ISSABasicBlock> dead =
          block ->
              deadNode
                  || Boolean.FALSE.equals(
                      TensorGenerator.computeBlockFeasibility(builder, node, block));
      for (ISSABasicBlock block : cfg) {
        if (!dead.test(block)) continue;
        for (SSAInstruction inst : block) {
          if (!(inst instanceof AstPropertyWrite store)) continue;
          int value = store.getValue();
          PointsToSetVariable valueVar =
              value > 0 ? flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, value)) : null;
          if (valueVar == null || mayFlowFromLiveUse(node, cfg, value, dead)) continue;
          OrdinalSet<InstanceKey> objects =
              builder
                  .getPointerAnalysis()
                  .getPointsToSet(heapModel.getPointerKeyForLocal(node, store.getObjectRef()));
          for (PointsToSetVariable field : Iterator2Iterable.make(dataflow.getSuccNodes(valueVar)))
            if (field.getPointerKey() instanceof AbstractFieldPointerKey key
                && objects.contains(key.getInstanceKey())
                && suppressions.computeIfAbsent(field, k -> HashSetFactory.make()).add(valueVar)) {
              count++;
              LOGGER.fine(
                  () ->
                      "Suppressing the dead store edge into "
                          + describe(key)
                          + " in "
                          + describe(node)
                          + " (wala/ML#1399).");
            }
        }
      }
    }
    return count;
  }

  /**
   * Whether a value has a use that may run: a use in a block not decidably dead, or a φ, whose arm
   * is not read here.
   *
   * @param node The node.
   * @param cfg The node's control-flow graph.
   * @param value The value.
   * @param dead Whether a block is decidably dead.
   * @return {@code true} iff such a use exists.
   */
  private static boolean mayFlowFromLiveUse(
      CGNode node, SSACFG cfg, int value, Predicate<ISSABasicBlock> dead) {
    for (Iterator<SSAInstruction> uses = node.getDU().getUses(value); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (use instanceof SSAPhiInstruction || use.iIndex() < 0) return true;
      if (!dead.test(cfg.getBlockForInstruction(use.iIndex()))) return true;
    }
    return false;
  }

  /**
   * The argument bindings a call site induces in the dataflow graph: its positional argument {@code
   * i} flows into parameter {@code i + 1} of each possible callee (the builder's calling
   * constraints bind positionally; a keyword call binds through its trampoline, whose parameters
   * are positional in turn). Only bindings whose two variables exist are returned.
   *
   * @param builder The builder.
   * @param node The caller.
   * @param call The call.
   * @param flowVarsByKey The dataflow variables by pointer key.
   * @param heapModel The heap model.
   * @return The (argument variable, parameter variable) pairs.
   */
  private static Set<Pair<PointsToSetVariable, PointsToSetVariable>> callBindings(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSAAbstractInvokeInstruction call,
      Map<PointerKey, PointsToSetVariable> flowVarsByKey,
      HeapModel heapModel) {
    Set<Pair<PointsToSetVariable, PointsToSetVariable>> bindings = HashSetFactory.make();
    int positional =
        call instanceof PythonInvokeInstruction python
            ? python.getNumberOfPositionalParameters()
            : call.getNumberOfUses();
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
      IR calleeIr = callee.getIR();
      if (calleeIr == null) continue;
      int parameters = calleeIr.getNumberOfParameters();
      for (int i = 0; i < positional && i + 1 <= parameters; i++) {
        PointsToSetVariable argVar =
            flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, call.getUse(i)));
        PointsToSetVariable paramVar =
            flowVarsByKey.get(heapModel.getPointerKeyForLocal(callee, i + 1));
        if (argVar != null && paramVar != null) bindings.add(Pair.make(argVar, paramVar));
      }
    }
    return bindings;
  }

  /**
   * Whether an instruction calls the given builtin, resolved through the call graph since the
   * declared target of a call is a generic trampoline.
   *
   * @param builder The propagation call graph builder.
   * @param node The node holding the instruction.
   * @param def The instruction, possibly {@code null}.
   * @param builtin The builtin's type.
   * @return {@code true} iff {@code def} is a call with at least one argument some target of which
   *     is {@code builtin}.
   */
  private static boolean callsBuiltin(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction def, TypeReference builtin) {
    if (!(def instanceof PythonInvokeInstruction invoke) || invoke.getNumberOfUses() < 2)
      return false;
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite()))
      if (callee.getMethod().getReference().getDeclaringClass().equals(builtin)) return true;
    return false;
  }

  /**
   * Whether an invoke is {@code iter} of an {@code enumerate} result, the iterator a loop over
   * {@code enumerate(...)} takes (wala/ML#1010).
   *
   * @param node The node whose IR holds the invoke.
   * @param invoke The invoke.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the invoke calls {@code iter} on a value an {@code enumerate} call
   *     defines.
   */
  private static boolean isIterOfEnumerate(
      CGNode node, SSAAbstractInvokeInstruction invoke, PropagationCallGraphBuilder builder) {
    if (!callsBuiltin(builder, node, invoke, PythonTypes.ITER_BUILTIN)) return false;
    SSAInstruction argDef = node.getDU().getDef(invoke.getUse(1));
    return argDef instanceof SSAAbstractInvokeInstruction argInvoke
        && isEnumerateCall(node, argInvoke, builder);
  }

  /**
   * Whether an invoke is {@code next} of the iterator a loop takes of an {@code enumerate} result
   * (wala/ML#1010): its result is an {@code (index, element)} tuple.
   *
   * @param node The node whose IR holds the invoke.
   * @param invoke The invoke.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff the invoke calls {@code next} on a value {@link #isIterOfEnumerate}
   *     defines.
   */
  private static boolean isNextOfEnumerate(
      CGNode node, SSAAbstractInvokeInstruction invoke, PropagationCallGraphBuilder builder) {
    if (!callsBuiltin(builder, node, invoke, PythonTypes.NEXT_BUILTIN)) return false;
    SSAInstruction argDef = node.getDU().getDef(invoke.getUse(1));
    return argDef instanceof SSAAbstractInvokeInstruction argInvoke
        && isIterOfEnumerate(node, argInvoke, builder);
  }

  /**
   * Reports whether {@code v}'s defining instruction is the first-field read of the tuple yielded
   * by Python's {@code enumerate} builtin &mdash; i.e., the {@code step} slot in {@code for step, x
   * in enumerate(iterable)}. Such variables are integer indices, not tensors, even though the
   * underlying PA graph aliases their field-0 pointer key with the iterable's element type. See
   * wala/ML#409.
   *
   * <p>Structural detection, matching the dispatch pattern in {@link
   * TensorGeneratorFactory#getGenerator}:
   *
   * <ol>
   *   <li>{@code v}'s def is a {@link PythonPropertyRead} whose {@code memberRef} PTS contains the
   *       integer constant {@code 0}.
   *   <li>Its {@code objectRef}'s def is itself a {@link PythonPropertyRead} (the iterator-element
   *       fetch).
   *   <li>That inner read's {@code objectRef}'s def is an invoke of {@link
   *       PythonTypes#ENUMERATE_BUILTIN}.
   * </ol>
   *
   * @param v The candidate points-to-set variable.
   * @param builder The propagation call graph builder.
   * @return {@code true} iff {@code v} is the enumerate-first-field read.
   */
  private static boolean isEnumerateFirstFieldRead(
      PointsToSetVariable v, PropagationCallGraphBuilder builder) {
    if (!(v.getPointerKey() instanceof LocalPointerKey)) return false;
    LocalPointerKey lpk = (LocalPointerKey) v.getPointerKey();
    CGNode node = lpk.getNode();
    SSAInstruction def = node.getDU().getDef(lpk.getValueNumber());
    if (!(def instanceof PythonPropertyRead)) return false;
    PythonPropertyRead outer = (PythonPropertyRead) def;

    // Member ref must be constant 0.
    PointerKey memberKey =
        builder
            .getPointerAnalysis()
            .getHeapModel()
            .getPointerKeyForLocal(node, outer.getMemberRef());
    boolean isFirstElement = false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(memberKey))) {
      if (ik instanceof ConstantKey
          && Integer.valueOf(0).equals(((ConstantKey<?>) ik).getValue())) {
        isFirstElement = true;
        break;
      }
    }
    if (!isFirstElement) return false;

    // Object ref must be the iterator-element fetch: another PropertyRead, or, as a loop now lowers
    // (wala/ML#1010), `next` of the iterator `iter` makes over the `enumerate` result.
    SSAInstruction objDef = node.getDU().getDef(outer.getObjectRef());
    if (callsBuiltin(builder, node, objDef, PythonTypes.NEXT_BUILTIN)) {
      SSAInstruction iterDef = node.getDU().getDef(objDef.getUse(1));
      return callsBuiltin(builder, node, iterDef, PythonTypes.ITER_BUILTIN)
          && callsBuiltin(
              builder, node, node.getDU().getDef(iterDef.getUse(1)), PythonTypes.ENUMERATE_BUILTIN);
    }
    if (!(objDef instanceof PythonPropertyRead)) return false;
    PythonPropertyRead inner = (PythonPropertyRead) objDef;

    // Inner's object ref must be an invoke of `enumerate`. The declared target is a generic
    // trampoline (`LCodeBody`), so resolve via `getPossibleTargets` — matching the factory's
    // dispatch pattern in `TensorGeneratorFactory.getGenerator`.
    SSAInstruction innerObjDef = node.getDU().getDef(inner.getObjectRef());
    if (!(innerObjDef instanceof PythonInvokeInstruction)) return false;
    PythonInvokeInstruction invoke = (PythonInvokeInstruction) innerObjDef;
    for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite())) {
      if (callee
          .getMethod()
          .getReference()
          .getDeclaringClass()
          .equals(PythonTypes.ENUMERATE_BUILTIN)) {
        return true;
      }
    }
    return false;
  }

  /**
   * {@inheritDoc}
   *
   * <p>Once this returns, a query on the builder, such as {@link TensorFlowApis#of} or a
   * generator's tensor types, only reads its points-to map, so a client may make such queries from
   * several threads, or while another thread walks the pointer keys (<a
   * href="https://github.com/wala/ML/issues/1173">wala/ML#1173</a>). This holds for a {@link
   * PythonSSAPropagationCallGraphBuilder}, whose points-to map stops growing here. A client reading
   * the pointer analysis directly, through {@link PointerAnalysis#getPointsToSet}, reads only for
   * an unfiltered key: WALA upgrades the held key of a set read through a {@link
   * com.ibm.wala.ipa.callgraph.propagation.FilteredPointerKey}, which writes to the map.
   */
  @Override
  public TensorTypeAnalysis performAnalysis(PropagationCallGraphBuilder builder)
      throws CancelException {
    // The wala/ML#365 worklist engine is installed for the whole analysis, not just the seeding
    // loop: post-seeding passes (origin classification, the set_shape/subscript recognizers)
    // dispatch generators whose evidence gates read shapes and dtypes, and those reads need the
    // engine's memoization and cycle convergence just as the seeds do (an unguarded read recurses
    // unboundedly through producer delegation on cyclic subjects).
    WorklistTypeResolver.install(builder);
    // What the call-graph builder's guard checks read was read off a growing analysis
    // (wala/ML#1256).
    TensorGenerator.clearUnseenValueCaches(builder);
    boolean completed = false;
    try {
      Graph<PointsToSetVariable> dataflow =
          SlowSparseNumberedGraph.duplicate(
              builder.getPropagationSystem().getFlowGraphIncludingImplicitConstraints());
      pruneListOperationOnlyNodes(builder, dataflow);
      pruneExcludedStores(builder, dataflow);
      addConditionOnlyComparisons(builder, dataflow);

      Set<PointsToSetVariable> sources = getDataflowSources(builder, dataflow);

      // Resolve the per-source types with the wala/ML#365 worklist engine: a single fixpoint over
      // the recorded query-dependency graph replaces the historical round-based resolution
      // (retired in Phase 3), the memo layers divert to the engine, and the seeding reads
      // stabilized values, so the results are independent of the seeding order.
      Map<PointsToSetVariable, Set<TensorType>> init = HashMapFactory.make();

      // The engine's results are order-independent; the reverse-seeds property exists so the
      // invariance is a tested property rather than a design claim (wala/ML#365, Phase 2).
      List<PointsToSetVariable> ordered = new ArrayList<>(sources);
      if (Boolean.getBoolean("ariadne.typeResolution.reverseSeeds")
          || "true".equals(System.getenv("ARIADNE_REVERSE_SEEDS"))) Collections.reverse(ordered);

      // The wala/ML#756 perturbation knob also permutes the demand roots: reversal alone leaves
      // most of the root order's multiplicity unexercised (the source set's iteration order is
      // identity-hash-seeded, so a JVM rerun is an arbitrary permutation, not a reversal), and the
      // root order decides where the evaluation first enters each dependency cycle.
      Long shuffleSeed = WorklistTypeResolver.parseCycleShuffleSeed();
      if (shuffleSeed != null) Collections.shuffle(ordered, new Random(shuffleSeed));

      // A field of a comprehension-built dict is resolved beside the sources and pinned below
      // (wala/ML#1331).
      Map<PointsToSetVariable, DictComprehensionComponent> comprehensionFields =
          HashMapFactory.make();
      for (PointsToSetVariable v : dataflow) {
        DictComprehensionComponent field = DictComprehensionComponent.ofField(v, builder, dataflow);
        if (field != null) comprehensionFields.put(v, field);
      }
      Map<PointsToSetVariable, Set<TensorType>> comprehensionFieldTypes = HashMapFactory.make();

      for (PointsToSetVariable v : ordered) init.put(v, getTensorTypes(v, builder));
      for (Map.Entry<PointsToSetVariable, DictComprehensionComponent> field :
          comprehensionFields.entrySet())
        comprehensionFieldTypes.put(field.getKey(), field.getValue().getTensorTypes(builder));

      // Second pass: a seed materialized early in the first pass predates the constraints
      // later roots add, and the engine's state converges monotonically across the whole
      // loop — the early snapshot can carry half-resolved members (e.g. an unknown-dtype
      // twin of a member the converged state types fully). After the first pass every query
      // is evaluated, so this pass adds no keys, edges, or evaluations; it only re-reads
      // each seed's composition against the final fixpoint.
      for (PointsToSetVariable v : ordered) init.put(v, getTensorTypes(v, builder));
      for (Map.Entry<PointsToSetVariable, DictComprehensionComponent> field :
          comprehensionFields.entrySet())
        comprehensionFieldTypes.put(field.getKey(), field.getValue().getTensorTypes(builder));

      // Seed each source's producing library beside its types (wala/ML#724). Origins ride the
      // same dataflow edges as the types, so the seeds are the only generator-side contribution;
      // everything downstream (operators, merges) is the analysis's union.
      Map<PointsToSetVariable, Set<TensorOrigin>> initOrigins = HashMapFactory.make();
      for (PointsToSetVariable v : sources) {
        Set<TensorType> types = init.get(v);
        if (types != null && types.isEmpty()) continue; // ⊥: not a tensor, no origin to record
        Set<TensorOrigin> origins = getTensorOrigins(v, builder);
        if (!origins.isEmpty()) initOrigins.put(v, origins);
      }

      Map<PointsToSetVariable, Set<TensorType>> placeholders =
          handleShapeSourceOp(builder, dataflow, placeholder, 2);
      LOGGER.fine("Placeholders: " + placeholders);

      for (Map.Entry<PointsToSetVariable, Set<TensorType>> e : placeholders.entrySet()) {
        init.put(e.getKey(), e.getValue());
        // `tf.compat.v1.placeholder` is a TensorFlow API (wala/ML#724).
        initOrigins.put(e.getKey(), EnumSet.of(TensorOrigin.TENSORFLOW));
      }

      seedMapDictElementFields(builder, dataflow, init, initOrigins);

      addUnreadElementMirrorFields(builder, dataflow);

      seedElementMirrorFields(builder, dataflow, init, initOrigins);

      this.seedTypeAnnotationSidecarEntries(builder, dataflow, init, initOrigins);

      // wala/ML#509: recognize `x.set_shape(s)` via IR scanning rather than call-graph dispatch on
      // the `Ltensorflow/functions/set_shape` synthetic class. The legacy dispatch path requires
      // the receiver to have the `set_shape` attribute attached (via FixedLenFeature.do's
      // <putfield>) and breaks when the cast pass_through alias is removed.
      Map<PointsToSetVariable, Set<TensorType>> setCalls = getSetShapeCallsSyntactic(builder);

      // wala/ML#509: `set_shape` is a user-supplied OVERRIDE of any per-op-generator init seed on
      // the receiver. Remove receivers from `init` so the SetShapeOp edge transfer is the sole
      // source of state for those variables; otherwise the meet-time union re-introduces the
      // generator-seeded type (e.g., Cast generator's (?, float32) on the cast-result variable).
      for (PointsToSetVariable recv : setCalls.keySet()) {
        init.remove(recv);
        // The SetShapeOp edge transfer pins the receiver's origin too (wala/ML#724).
        initOrigins.remove(recv);
      }

      // Route subscript results through `setCalls` so `TensorTypeAnalysis`'s edge-transfer replaces
      // predecessor types rather than unioning them — the receiver's pre-subscript shape would
      // otherwise leak in via the PA assignment graph (wala/ML#405).
      for (PointsToSetVariable src : sources) {
        if (!(src.getPointerKey() instanceof LocalPointerKey)) continue;
        TensorGenerator generator;
        try {
          generator = getGenerator(src, builder);
        } catch (IllegalArgumentException e) {
          continue;
        }
        // A component read of the data a Keras `fit` packs for its step, or of an unpacked step
        // data, is pinned for the same reason (wala/ML#997): the pack's slot holds the user's
        // `x`, and when that is a dataset, its whole-element type would otherwise leak into the
        // component the step reads from it.
        boolean fitComponent = isFitComponentRead(generator, builder);
        // A key read of a comprehension-built dict is pinned too (wala/ML#1071): the dict is
        // written
        // under a key the analysis does not know, so its fields join every key's value, and the
        // read's own re-derivation for its key would otherwise be joined with all of them. That
        // join used to be empty when a dataset element's components had no points-to set; a
        // mirrored element's do (wala/ML#1190).
        // So is an index read of a comprehension-built list whose re-derivation applied
        // (wala/ML#1486): the list holds every element's value without a position, and the read
        // re-derives its own index's. A declined read keeps its ordinary dataflow, per context.
        boolean comprehensionRead =
            generator instanceof DictComprehensionComponent
                || generator instanceof ListComprehensionElement element
                    && element.appliesBindings(builder);
        if (!(generator instanceof SliceBuiltinOperation)
            && !(generator instanceof NdarraySubscriptOperation)
            && !fitComponent
            && !comprehensionRead) continue;
        Set<TensorType> types = init.get(src);
        if (types == null || types.isEmpty()) continue;
        // Every member must carry dimensions. A ⊤-shape member says nothing about the subscript's
        // result, so pinning a set containing one would assert "the receiver's shape does not flow
        // here" while offering no replacement, and the destination is better served by whatever the
        // predecessors contribute.
        boolean allRanked = true;
        for (TensorType type : types) if (type.getDims() == null) allRanked = false;
        // A step's component read is the step's selection whole, so its set replaces the pack
        // slot's
        // values even with an unknown member, which marks a component that may be a structure.
        if (!allRanked && !fitComponent) continue;
        // Pin the whole set, not just a singleton (wala/ML#813). A subscript evaluated in several
        // calling contexts legitimately resolves to one member per context — `x[:, 0]` over a
        // padded batch yields both the concrete-batch and the unresolved-batch column — and
        // requiring a singleton left exactly those results unpinned. The receiver's pre-subscript
        // shape then leaked back in through the assignment graph, so a rank-1 column carried its
        // rank-2 container alongside it, and a signature written from that union OVER-RANKS the
        // parameter: a rank-1 argument is not a subtype of a rank-2 specification, so the signature
        // rejects every call the function actually receives.
        setCalls.put(src, types);
      }

      // A field of a comprehension-built dict is pinned to its own key's re-derivation, as a key
      // read of it is above (wala/ML#1331): the comprehension writes every key's value into every
      // field, and a value taken from a field directly, by a `**` spread binding a keyword
      // parameter or by a key read no generator consumes, would otherwise carry all of them. A
      // field the re-derivation leaves without dimensions keeps today's join.
      for (Map.Entry<PointsToSetVariable, Set<TensorType>> e : comprehensionFieldTypes.entrySet()) {
        Set<TensorType> types = e.getValue();
        if (types == null || types.isEmpty()) continue;
        boolean allRanked = true;
        for (TensorType type : types) if (type.getDims() == null) allRanked = false;
        if (!allRanked) continue;
        setCalls.put(e.getKey(), types);
        init.remove(e.getKey());
        initOrigins.remove(e.getKey());
      }

      // A shape-constraining consumer proves operand shapes its call alone fixes: an einsum
      // equation fixes each operand's rank and shared-label extents (wala/ML#704), and a constant
      // transpose permutation fixes its input's rank (wala/ML#734). Refine — rather than pin —
      // the operand destinations, so unknown-shape members recover the proven axes while concrete
      // members pass through untouched. An operand whose call sites prove disagreeing constraints
      // is left alone.
      Map<PointsToSetVariable, List<Dimension<?>>> refinements = HashMapFactory.make();
      Set<PointsToSetVariable> conflictingRefinements = HashSetFactory.make();
      for (PointsToSetVariable src : sources) {
        TensorGenerator generator;
        try {
          generator = getGenerator(src, builder);
        } catch (IllegalArgumentException e) {
          continue;
        }
        if (!(generator instanceof OperandShapeConstraining constraining)) continue;
        for (Map.Entry<PointerKey, List<Dimension<?>>> entry :
            constraining.getOperandShapeConstraints(builder).entrySet()) {
          if (builder.getPropagationSystem().isImplicit(entry.getKey())) continue;
          PointsToSetVariable operand =
              builder.getPropagationSystem().findOrCreatePointsToSet(entry.getKey());
          List<Dimension<?>> previous = refinements.putIfAbsent(operand, entry.getValue());
          if (previous != null && !previous.equals(entry.getValue()))
            conflictingRefinements.add(operand);
        }
      }
      refinements.keySet().removeAll(conflictingRefinements);

      // A `tf.while_loop`'s loop variables are what the body returns as well as their initial
      // values, and, where the loop may run traced, the shapes its `shape_invariants` gives them
      // (wala/ML#1379).
      Map<PointsToSetVariable, TensorTypeAnalysis.LoopVariable> loopVariables =
          loopVariables(builder, dataflow);
      LOGGER.fine(() -> "wala/ML#1379 loop-variable reads: " + loopVariables.size());
      LOGGER.fine(() -> "wala/ML#704 einsum operand refinements: " + refinements.size());
      for (Map.Entry<PointsToSetVariable, List<Dimension<?>>> r : refinements.entrySet())
        LOGGER.fine(
            () -> "  refine: " + describe(r.getKey().getPointerKey()) + " -> " + r.getValue());

      // A generator whose shape walk fails seeds an unresolved-shape member that no later
      // evidence can remove, although the operands' types often exist in dataflow state the
      // PTS-based walks cannot see (wala/ML#736, wala/ML#682; the wala/ML#661/wala/ML#570
      // substrate). Replace such a seed with synthetic dataflow edges from the operands the
      // generator declares: the result composes from the operands' converged members per the
      // feed's kind, and the unresolved seed member is never born.
      Map<PointsToSetVariable, TensorTypeAnalysis.FeedPlan> typeFeeds = HashMapFactory.make();
      Map<PointsToSetVariable, Set<TensorType>> suppressedSeeds = HashMapFactory.make();
      Map<PointsToSetVariable, Set<TensorOrigin>> suppressedOrigins = HashMapFactory.make();
      for (PointsToSetVariable src : sources) {
        Set<TensorType> types = init.get(src);
        // Three eligible seed classes. Entirely dtype-unproven seeds: a single pure-⊤ member is
        // replaced by the generator-declared composition, and any other all-unknown-dtype seed
        // (shape-resolved members, several members, or a mix) keeps its members with only the
        // dtype fed (wala/ML#758's DTYPE_FILL, the class the einsum producer registration
        // surfaces, wala/ML#757). A seed with a PROVEN dtype and a ⊤-shape member takes the
        // mirror SHAPE_FILL: its members are retained — the shape-resolved ones verbatim — and
        // only the ⊤-shape members' dims compose from the operands, per the declared kind, so
        // the proven-dtype evidence the engine-side pin computations read is never lost (the
        // vendored Conv1d and gather probes are wala/ML#682's witnesses for wholesale
        // suppression). DTYPE_ONLY declares no operand→result shape relation, so proven-dtype
        // seeds under it stay untouched.
        if (types == null) continue;
        boolean anyProvenDType = types.stream().anyMatch(t -> t.getDType() != DType.UNKNOWN);
        boolean anyUnknownDType = types.stream().anyMatch(t -> t.getDType() == DType.UNKNOWN);
        boolean anyTopShape = types.stream().anyMatch(t -> t.getDims() == null);
        TensorTypeAnalysis.FeedMode mode;
        if (types.isEmpty())
          // A ⊥ seed (nothing provable at evaluation time) still registers its declared feed:
          // operand evidence arriving during the fixpoint replaces the empty state, or the
          // variable stays ⊥ exactly as before. Without this, a schedule artifact at seed time
          // permanently excludes the variable from the feed channel (the merge-frame binops of
          // wala/ML#796, whose operand states only exist after the reader generators evaluate).
          mode = TensorTypeAnalysis.FeedMode.REPLACE;
        else if (!anyProvenDType)
          mode =
              types.size() == 1 && anyTopShape
                  ? TensorTypeAnalysis.FeedMode.REPLACE
                  : TensorTypeAnalysis.FeedMode.DTYPE_FILL;
        else if (anyTopShape) mode = TensorTypeAnalysis.FeedMode.SHAPE_FILL;
        // A partial dtype union (wala/ML#862): the proven-dtype members are retained and only the
        // unknown-dtype ones take their dtype from the operands, as an all-unknown seed's do.
        else if (anyUnknownDType) mode = TensorTypeAnalysis.FeedMode.DTYPE_FILL;
        // Both axes proven on every member, but an axis the generator could not size may still be
        // sized by operands that agree with the result there (wala/ML#1382); a feed declaring none
        // leaves the seed as it is.
        else if (types.stream().anyMatch(TensorTypeAnalysis::hasUnsizedAxis))
          mode = TensorTypeAnalysis.FeedMode.AXIS_FILL;
        else continue; // Both axes proven on every member: nothing to fill.
        TensorGenerator generator;
        try {
          generator = getGenerator(src, builder);
        } catch (IllegalArgumentException e) {
          continue;
        }
        // An operation that cannot execute is no tensor, so nothing feeds its result: a ⊥ seed's
        // feed would otherwise refill it from the operands (wala/ML#961, wala/ML#1009).
        if (generator.cannotExecute(builder)) continue;
        // A feed is declared here, outside the worklist resolver, which takes what a generator's
        // reads throw as no reading. A feed whose reads throw declares none, so the seed stays as
        // read rather than the analysis failing (wala/ML#1357).
        TensorGenerator.TypeFeed feed;
        try {
          feed = generator.getTypeFeed(builder);
        } catch (IllegalArgumentException e) {
          LOGGER.log(Level.FINE, e, () -> "No type feed for " + describe(src) + ".");
          continue;
        }
        if (feed == null) continue;
        if (mode == TensorTypeAnalysis.FeedMode.AXIS_FILL && feed.agreement() == null) continue;
        // A dtype fill of a ranked seed whose operands share the result's dtype becomes an axis
        // fill,
        // which takes the dtypes every operand allows rather than any one's, and fills the extents
        // too (wala/ML#1382).
        if (mode == TensorTypeAnalysis.FeedMode.DTYPE_FILL
            && feed.agreement() != null
            && feed.agreement().dtype()
            && types.stream().allMatch(t -> t.getDims() != null))
          mode = TensorTypeAnalysis.FeedMode.AXIS_FILL;
        if (mode == TensorTypeAnalysis.FeedMode.SHAPE_FILL
            && feed.kind() == TensorGenerator.TypeFeedKind.DTYPE_ONLY) continue;
        // The mirror carve-out (wala/ML#481): a SHAPE_ONLY declaration has no operand-to-result
        // dtype relation, so the mode that BORROWS a dtype from the operand must not fire for it.
        // Without this, a shape-resolved seed whose dtype did not resolve takes DTYPE_FILL and is
        // written back carrying the operand's dtype, reinstating the very pass-through the
        // generator's default exists to refuse. REPLACE is deliberately still allowed, exactly as
        // the DTYPE_ONLY guard above still allows it: under SHAPE_ONLY it writes the operand's
        // shape with an unknown dtype, which is how a cast whose input is typed only by dataflow
        // keeps recovering its shape.
        if (mode == TensorTypeAnalysis.FeedMode.DTYPE_FILL
            && feed.kind() == TensorGenerator.TypeFeedKind.SHAPE_ONLY) continue;
        List<PointsToSetVariable> feedSources = new ArrayList<>();
        for (PointerKey operandKey : feed.operands()) {
          if (builder.getPropagationSystem().isImplicit(operandKey)) continue;
          PointsToSetVariable operand =
              builder.getPropagationSystem().findOrCreatePointsToSet(operandKey);
          if (operand.equals(src)) continue; // A self-loop feeds nothing.
          feedSources.add(operand);
        }
        // A broadcast composes pairs, so any mode that consumes the composed shape needs both
        // operands; the other kinds need at least one located operand. Otherwise keep the seed.
        // A dtype fill always fills from any located operand, since only the dtype is borrowed.
        if (feedSources.isEmpty()
            || (mode != TensorTypeAnalysis.FeedMode.DTYPE_FILL
                && (feed.kind() == TensorGenerator.TypeFeedKind.BROADCAST
                    || feed.kind() == TensorGenerator.TypeFeedKind.MATMUL)
                && feedSources.size() != 2)) continue;
        // An axis fill reads every agreeing operand's state, so each must be a located operand
        // with its own variable (wala/ML#1382).
        List<PointsToSetVariable> agreeing = null;
        if (mode == TensorTypeAnalysis.FeedMode.AXIS_FILL) {
          agreeing = new ArrayList<>();
          for (PointerKey operandKey : feed.agreement().operands()) {
            if (builder.getPropagationSystem().isImplicit(operandKey)) break;
            PointsToSetVariable operand =
                builder.getPropagationSystem().findOrCreatePointsToSet(operandKey);
            if (!feedSources.contains(operand)) break;
            agreeing.add(operand);
          }
          if (agreeing.size() != feed.agreement().operands().size()) continue;
        }
        for (PointsToSetVariable operand : feedSources) {
          if (!dataflow.containsNode(operand)) dataflow.addNode(operand);
          if (!dataflow.hasEdge(operand, src)) dataflow.addEdge(operand, src);
        }
        Set<TensorOrigin> origins = initOrigins.get(src);
        typeFeeds.put(
            src,
            new TensorTypeAnalysis.FeedPlan(
                feed.kind(),
                mode,
                feedSources,
                mode == TensorTypeAnalysis.FeedMode.REPLACE ? Collections.emptySet() : types,
                origins != null ? origins : generator.getOrigins(builder),
                feed.transform(),
                feed.dtypeTransform(),
                feed.matmulReadings(),
                agreeing,
                agreeing == null ? 0 : feed.agreement().axis(),
                agreeing != null && feed.agreement().dtype()));
        suppressedSeeds.put(src, types);
        if (origins != null) suppressedOrigins.put(src, origins);
        init.remove(src);
        initOrigins.remove(src);
        // A subscript result pinned by the wala/ML#405 reroute above keeps its pin's blocking but
        // not its contribution once a feed serves it. The pin writes the seed's members, with their
        // unresolved dtype, as a fixed value on every edge the feed does not own, and the join
        // would carry that unknown-dtype member beside the dtype the feed delivers: a same-shape
        // twin from one subscript (wala/ML#957). Pinning the empty set there still clears whatever
        // those edges bring (the receiver's pre-subscript type, the leak the pin exists to block)
        // while only the feed's composed member lands.
        if (setCalls.containsKey(src)) setCalls.put(src, Collections.emptySet());
      }
      LOGGER.fine(() -> "wala/ML#736 type feeds: " + typeFeeds.size());
      for (Map.Entry<PointsToSetVariable, TensorTypeAnalysis.FeedPlan> f : typeFeeds.entrySet())
        LOGGER.fine(
            () ->
                "  feed "
                    + f.getValue().mode()
                    + "/"
                    + f.getValue().kind()
                    + ": "
                    + describe(f.getKey().getPointerKey()));

      Map<PointsToSetVariable, Set<TensorType>> shapeOps = HashMapFactory.make();
      shapeOps.putAll(handleShapeSourceOp(builder, dataflow, reshape, 2));

      handlePassThroughOp(builder, dataflow, convert_to_tensor, 1);

      Set<PointsToSetVariable> conv2ds = getKeysDefinedByCall(conv2d, builder);

      Set<PointsToSetVariable> conv3ds = getKeysDefinedByCall(conv3d, builder);

      // Detect enumerate-first-field reads (the `step` slot of `for step, x in enumerate(...)`) and
      // pin their tensor-type state to empty via a `DropOp` edge transfer. Without this, the
      // PA assignment graph leaks the underlying dataset's field-0 tensor type into the integer
      // index slot, which then propagates to any function that receives `step` as an argument.
      // The factory already throws `IllegalArgumentException` for these PropertyReads in
      // `TensorGeneratorFactory.getGenerator`, but that only prevents generator-level seeding; it
      // doesn't block the PTS-graph edge. See wala/ML#409.
      Set<PointsToSetVariable> drops = HashSetFactory.make();
      for (PointsToSetVariable v : dataflow) {
        if (isEnumerateFirstFieldRead(v, builder)) drops.add(v);
        // A value holding only Keras models is a callable rather than a tensor, and the assignment
        // graph offers it a tensor type once a layer call in its chain is modeled (wala/ML#842).
        else if (isKerasModelObject(v, builder)) drops.add(v);
      }
      // Semantically non-tensor iteration machinery pins to empty-and-fixed too (wala/ML#732):
      // a slice constructor over non-tensor bounds (all-constant `slice(None, None, None)` under
      // `x[:, 0]`, or a dynamic integer bound like the shape-element read under `x[:, :n, :]`,
      // wala/ML#787) is a runtime slice object, and an enumerate result is an iterator object
      // whose element typing the element generators serve; both otherwise read cross-caller
      // tensor state through shared builtin frames and count as tensor defs downstream. The
      // subscript-application form is untouched: its arguments carry allocation sites (the
      // sliced tensor or the constructed slice objects). The iterator a loop takes with `iter`
      // (wala/ML#1010) is an iterator object, never a tensor, and what `next` takes from the
      // iterator of an enumerate result is an `(index, element)` tuple, which a loop unpacks; the
      // element generators serve the element.
      for (PointsToSetVariable v : dataflow) {
        if (!(v.getPointerKey() instanceof LocalPointerKey)) continue;
        LocalPointerKey lpk = (LocalPointerKey) v.getPointerKey();
        if (lpk.getNode().getDU() == null || lpk.getNode().getIR() == null) continue;
        SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
        if (!(def instanceof SSAAbstractInvokeInstruction)) continue;
        SSAAbstractInvokeInstruction invoke = (SSAAbstractInvokeInstruction) def;
        if (isEnumerateCall(lpk.getNode(), invoke, builder)
            || isNonTensorSliceConstructor(lpk.getNode(), invoke, builder)
            || callsBuiltin(builder, lpk.getNode(), invoke, PythonTypes.ITER_BUILTIN)
            || isNextOfEnumerate(lpk.getNode(), invoke, builder)) drops.add(v);
      }

      LOGGER.fine(() -> "wala/ML#409 drops (enumerate-first-field): " + drops.size());
      for (PointsToSetVariable d : drops)
        LOGGER.fine(
            () -> {
              String def = "";
              if (d.getPointerKey() instanceof LocalPointerKey) {
                LocalPointerKey dropLpk = (LocalPointerKey) d.getPointerKey();
                if (dropLpk.getNode().getDU() != null)
                  def = " def: " + dropLpk.getNode().getDU().getDef(dropLpk.getValueNumber());
              }
              return "  drop: " + describe(d.getPointerKey()) + def;
            });

      // User-code parameter destinations get the hybridization-frame origin and a barrier against
      // caller-side origin inflow (wala/ML#726): under `tf.function` tracing a tensor parameter is
      // a symbolic tensor regardless of the library that produced its eager feeds, so its
      // provenance is first-class rather than inherited. Types still flow into parameters; only
      // provenance stops at the boundary. Seeding every user parameter unconditionally is safe:
      // non-tensor parameters never surface, since the solution iterator filters empty-state
      // variables. Only user code bodies (AstMethods) are hybridization frames, so synthetic
      // parameters (builtin summaries, XML API summaries, trampolines) neither seed nor barrier:
      // seeding them exported the parameter constant through shared builtin frames onto every
      // caller's derived values (the slice builtin under `edges[:, 0]` was the wala/ML#731
      // witness), and values crossing pass-through API summaries lost their true provenance.
      Set<PointsToSetVariable> parameters = HashSetFactory.make();
      for (PointsToSetVariable v : dataflow)
        if (v.getPointerKey() instanceof LocalPointerKey
            && ((LocalPointerKey) v.getPointerKey()).isParameter()
            && ((LocalPointerKey) v.getPointerKey()).getNode().getMethod() instanceof AstMethod)
          parameters.add(v);
      LOGGER.fine(() -> "wala/ML#726 parameter destinations: " + parameters.size());
      // A plain put, not a merge: it cannot clobber an annotation's ANNOTATION origin, because an
      // annotation anchor can never name a parameter. The anchor resolver
      // (seedTypeAnnotationSidecar
      // Entries) matches only variables DEFINED by an SSA instruction, and a parameter is the IR's
      // entry value, defined by no instruction, so an entry naming a parameter matches nothing
      // (measured: matched=false, boundCount=0). This must become a merge if the anchor grammar
      // ever
      // gains parameter support; TestMisc.testTypeAnnotationCannotAnchorOnParameter is the tripwire
      // that fails at that point and refers back here (wala/ML#901).
      for (PointsToSetVariable p : parameters)
        initOrigins.put(p, EnumSet.of(TensorOrigin.PARAMETER));

      // A Keras layer casts its first floating-point argument to the layer's compute dtype before
      // the body runs (wala/ML#821), so the caller's dtype is not the parameter's and propagating
      // it names a dtype no call ever passes. Collected here are those first arguments; the cast
      // itself is the edge transfer, which also does the parameter barrier's job.
      //
      // The recognizer is the class-name suffix `explicitBuildContractShapes` already uses for a
      // Keras call body, and the parameter is `getParameter(2)` as `contractSeedForCallInput`
      // already indexes it. `call` and not `__call__`: the cast happens inside Keras's own
      // `Layer.__call__`, which a user-written `__call__` replaces rather than passes through.
      Set<PointsToSetVariable> computeDTypeCasts = HashSetFactory.make();
      for (PointsToSetVariable v : parameters) {
        LocalPointerKey lpk = (LocalPointerKey) v.getPointerKey();
        CGNode owner = lpk.getNode();
        if (!isAppliedKerasCallBody(owner)) continue;
        if (owner.getIR().getNumberOfParameters() < 3) continue;
        if (owner.getIR().getParameter(2) == lpk.getValueNumber()) computeDTypeCasts.add(v);
      }
      LOGGER.fine(() -> "wala/ML#821 Keras call input destinations: " + computeDTypeCasts.size());

      // `Layer.__call__` makes a graph tensor for every Keras symbolic tensor it is given, in every
      // argument and nested in any of them, before it runs `call` (wala/ML#1134), so none of the
      // values `call` receives that way is a symbolic tensor. Collected here are a `call` body's
      // argument parameters and the values it reads out of them as elements; the transfer into
      // each withholds the Keras symbolic origin. The cast to the compute dtype is a different
      // rule and stays on the first argument alone, above.
      Map<CGNode, Set<Integer>> callInputValues = HashMapFactory.make();
      for (PointsToSetVariable v : parameters) {
        CGNode owner = ((LocalPointerKey) v.getPointerKey()).getNode();
        if (!callInputValues.containsKey(owner) && isAppliedKerasCallBody(owner))
          callInputValues.put(owner, kerasCallInputValues(builder, owner));
      }
      Set<PointsToSetVariable> kerasCallInputs = HashSetFactory.make();
      for (PointsToSetVariable v : dataflow)
        if (v.getPointerKey() instanceof LocalPointerKey lpk
            && callInputValues
                .getOrDefault(lpk.getNode(), Collections.emptySet())
                .contains(lpk.getValueNumber())) kerasCallInputs.add(v);
      LOGGER.fine(() -> "wala/ML#1134 Keras call input values: " + kerasCallInputs.size());

      // A parameter's consumers coerce it (wala/ML#828): TensorFlow converts a NumPy argument
      // through the dtype of the operand beside it, so the dtype a parameter is fed is not the
      // dtype its body computes with, and only the latter survives tracing. Collected here are the
      // coercions the coercing operations declare over their own operands; the rewrite itself is
      // the transfer, which also does the parameter barrier's job.
      //
      // Conflicting declarations union (wala/ML#829): a parameter consumed by `W32 * x` beside
      // `V64 * x` has no single eager-effective dtype — both consumptions succeed alone and the
      // body computes with a different dtype at each — so the imposed set carries both. Only
      // direct operands are declared, which is sound because a chain cannot widen the set — past
      // the first consumer the value is a tensor, and a tensor-tensor mismatch raises eagerly. A
      // consumption mediated by a container (the operand packed into a tuple and splatted into a
      // call) is outside the direct-use walk below and so outside this account, the same scope
      // the rule is defined over.
      //
      // Restricted to parameter destinations. The coercion is real wherever it happens, but a
      // non-parameter operand's own dtype is a fact about the value the program holds, while a
      // parameter's is a question about the signature to write, and only the latter is decided by
      // what the body computes with.
      //
      // Driven from the parameters rather than from the seeded sources. A consumer's own result is
      // a source only when something assigns from it, and an operand of a further operation is
      // assigned from by nothing: in `W * x + b` the product carries no assignment edge, so it is
      // absent from the dataflow graph while being exactly the consumer that coerces `x`. Walking
      // the parameter's uses reaches every direct consumer by construction, which is also the set
      // the rule is defined over.
      //
      // The two ways a parameter's imposed set can be plural are not the same, and only one
      // unions (wala/ML#829). DISAGREEMENT — consumers imposing different dtypes — unions: the
      // analysis knows the parameter has several eager-effective dtypes, at different ops, and the
      // union states exactly that, where declining to the fed dtype would report a dtype no op in
      // the body computes with. An UNACCOUNTED consumer — one that takes a second operand but
      // declares no coercion (matmul, the tensordot/einsum shapes) — declines the whole
      // parameter: the collection is incomplete, a union would attach a confident-looking answer
      // to ignorance, and the fed dtype is the right conservative keep. The rule reads the WHOLE
      // set of direct consumptions, so an unaccounted consumer cannot simply be skipped: it could
      // leave a lone `float32` unopposed beside a `float64` it cannot see, turning an incomplete
      // collection into a wrong pin instead of a missing one.
      Map<PointsToSetVariable, EnumSet<DType>> dtypeCoercions = HashMapFactory.make();
      Set<PointsToSetVariable> unaccountedCoercions = HashSetFactory.make();
      for (PointsToSetVariable parameter : parameters) {
        LocalPointerKey lpk = (LocalPointerKey) parameter.getPointerKey();
        CGNode owner = lpk.getNode();
        if (owner.getIR() == null || owner.getDU() == null) continue;
        for (Iterator<SSAInstruction> uses = owner.getDU().getUses(lpk.getValueNumber());
            uses.hasNext(); ) {
          SSAInstruction use = uses.next();
          if (!use.hasDef()) continue;
          PointerKey consumerKey =
              builder
                  .getPointerAnalysis()
                  .getHeapModel()
                  .getPointerKeyForLocal(owner, use.getDef());
          if (builder.getPropagationSystem().isImplicit(consumerKey)) continue;
          TensorGenerator generator;
          try {
            generator =
                getGenerator(
                    builder.getPropagationSystem().findOrCreatePointsToSet(consumerKey), builder);
          } catch (IllegalArgumentException e) {
            generator = null;
          }
          if (!(generator instanceof OperandDTypeCoercing coercing)) {
            if (takesSecondOperand(use)) unaccountedCoercions.add(parameter);
            continue;
          }
          // A declared consumer that could not establish this operand's imposed dtype (the
          // partner is itself a parameter, or does not resolve to a single definite dtype) is
          // just as unaccounted as an undeclared one: skipping it would let the remaining
          // consumers pin or union with false confidence (wala/ML#829).
          if (coercing.getUnresolvedCoercionOperands(builder).contains(lpk)) {
            unaccountedCoercions.add(parameter);
            continue;
          }
          DType imposed = coercing.getOperandDTypeCoercions(builder).get(lpk);
          if (imposed == null) continue;
          dtypeCoercions.computeIfAbsent(parameter, p -> EnumSet.noneOf(DType.class)).add(imposed);
        }
      }
      // The counts answer different questions and are reported apart (wala/ML#829): the
      // disagreement count is the population the union affects — parameters otherwise reported
      // with a dtype no op in their body computes with — while the unaccounted count is coverage
      // debt against the operations (or operand resolutions) that do not yet account. The removed
      // figure counts only parameters that actually LOST a collected coercion; an unaccounted
      // parameter with no collected coercion was never a candidate.
      long removed = unaccountedCoercions.stream().filter(dtypeCoercions::containsKey).count();
      dtypeCoercions.keySet().removeAll(unaccountedCoercions);
      long disagreements = dtypeCoercions.values().stream().filter(s -> s.size() > 1).count();
      LOGGER.fine(
          () ->
              "wala/ML#828 parameter dtype coercions: "
                  + dtypeCoercions.size()
                  + " ("
                  + disagreements
                  + " unioned over disagreeing consumers; "
                  + unaccountedCoercions.size()
                  + " with unaccounted consumers, "
                  + removed
                  + " of them declined from a collected coercion)");
      for (Map.Entry<PointsToSetVariable, EnumSet<DType>> c : dtypeCoercions.entrySet())
        LOGGER.fine(
            () -> "  coerce: " + describe(c.getKey().getPointerKey()) + " -> " + c.getValue());

      // Iteration products do not inherit the hybridization-frame origin (wala/ML#729): iterating
      // a symbolic tensor raises under tf.function tracing, so a value iterated out of a parameter
      // is an eager-only product of the fed data, whose provenance comes from its own seed's
      // creator walk. The PA aliases iteration results with their iterables, so without a filter
      // the parameter constant crosses onto the products. Collected here are the aliased
      // destinations: enumerate results, each-element reads, the `next` results a loop lowers its
      // element read to (wala/ML#1010), and their tuple-field unwraps.
      Set<PointsToSetVariable> iterationProducts = HashSetFactory.make();
      for (PointsToSetVariable v : dataflow) {
        if (!(v.getPointerKey() instanceof LocalPointerKey)) continue;
        LocalPointerKey lpk = (LocalPointerKey) v.getPointerKey();
        if (lpk.getNode().getDU() == null || lpk.getNode().getIR() == null) continue;
        SSAInstruction def = lpk.getNode().getDU().getDef(lpk.getValueNumber());
        if (def instanceof EachElementGetInstruction
            || callsBuiltin(builder, lpk.getNode(), def, PythonTypes.NEXT_BUILTIN)) {
          iterationProducts.add(v);
          continue;
        }
        if (def instanceof PythonPropertyRead) {
          SSAInstruction objDef =
              lpk.getNode().getDU().getDef(((PythonPropertyRead) def).getObjectRef());
          if (objDef instanceof EachElementGetInstruction
              || callsBuiltin(builder, lpk.getNode(), objDef, PythonTypes.NEXT_BUILTIN))
            iterationProducts.add(v);
          continue;
        }
        if (def instanceof SSAAbstractInvokeInstruction
            && isEnumerateCall(lpk.getNode(), (SSAAbstractInvokeInstruction) def, builder))
          iterationProducts.add(v);
      }
      LOGGER.fine(() -> "wala/ML#729 iteration-product destinations: " + iterationProducts.size());

      // A call site whose constant bindings decide a callee guard must not receive the callee's
      // merged return flow: the merged return-value key unions every arm, including those the
      // site's constants prove untaken (wala/ML#746). Suppress the merged edge per such site and
      // wire the feasible returns' values directly to the call result instead. Sites whose
      // bindings prune nothing, or whose feasible returns the propagation system cannot
      // represent, keep the merged edge untouched.
      Map<PointsToSetVariable, Set<PointsToSetVariable>> armSuppressions = HashMapFactory.make();
      HeapModel heapModel = builder.getPointerAnalysis().getHeapModel();
      // Resolve pointer keys against the duplicated flow graph itself: the graph includes
      // implicit-constraint nodes (synthetic-method locals and returns have implicit pointer
      // keys), which the propagation system's find-or-create cannot represent.
      Map<PointerKey, PointsToSetVariable> flowVarsByKey = HashMapFactory.make();
      for (PointsToSetVariable flowVar : dataflow)
        flowVarsByKey.putIfAbsent(flowVar.getPointerKey(), flowVar);
      for (CGNode caller : builder.getCallGraph()) {
        IR callerIR = caller.getIR();
        if (callerIR == null) continue;
        for (Iterator<SSAInstruction> it = callerIR.iterateAllInstructions(); it.hasNext(); ) {
          SSAInstruction inst = it.next();
          // Synthetic forwarding invokes (trampoline bodies) are not PythonInvokeInstructions but
          // still carry the hop whose callee holds the guard; the bindings computation declines
          // them and the reachability fold still decides via node-wide points-to singletons and
          // constant instance attributes (wala/ML#761).
          if (!(inst instanceof SSAAbstractInvokeInstruction)) continue;
          SSAAbstractInvokeInstruction call = (SSAAbstractInvokeInstruction) inst;
          if (call.getNumberOfReturnValues() == 0) continue;
          PointsToSetVariable dest =
              flowVarsByKey.get(heapModel.getPointerKeyForLocal(caller, call.getReturnValue(0)));
          if (dest == null) continue;
          for (CGNode callee :
              builder.getCallGraph().getPossibleTargets(caller, call.getCallSite())) {
            if (callee.getIR() == null) continue;
            Map<Integer, Object> bindings =
                TensorGenerator.computeCallSiteConstantBindings(builder, caller, call, callee);
            Set<ISSABasicBlock> reachable =
                TensorGenerator.computeReachableBlocksUnderBindings(builder, callee, bindings);
            List<Integer> feasibleReturns = new ArrayList<>();
            boolean prunedReturn = false;
            boolean unrepresentable = false;
            for (ISSABasicBlock block : callee.getIR().getControlFlowGraph()) {
              for (SSAInstruction member : block) {
                if (!(member instanceof SSAReturnInstruction)) continue;
                int retVn = ((SSAReturnInstruction) member).getResult();
                if (!reachable.contains(block)) {
                  prunedReturn = true;
                  continue;
                }
                if (retVn < 0) continue;
                if (flowVarsByKey.get(heapModel.getPointerKeyForLocal(callee, retVn)) == null) {
                  unrepresentable = true;
                  continue;
                }
                feasibleReturns.add(retVn);
              }
            }
            {
              boolean prunedF = prunedReturn;
              boolean unrepF = unrepresentable;
              int feasF = feasibleReturns.size();
              CGNode calleeF = callee;
              LOGGER.fine(
                  () ->
                      "ARM-SWEEP callee "
                          + describe(calleeF)
                          + ": pruned="
                          + prunedF
                          + " feasible="
                          + feasF
                          + " unrepresentable="
                          + unrepF
                          + " bindings="
                          + bindings.size()
                          + ".");
            }
            if (!prunedReturn || feasibleReturns.isEmpty() || unrepresentable) continue;
            PointsToSetVariable merged =
                flowVarsByKey.get(heapModel.getPointerKeyForReturnValue(callee));
            if (merged == null || !dataflow.hasEdge(merged, dest)) continue;
            for (int retVn : feasibleReturns) {
              PointsToSetVariable retVar =
                  flowVarsByKey.get(heapModel.getPointerKeyForLocal(callee, retVn));
              if (!dataflow.hasEdge(retVar, dest)) dataflow.addEdge(retVar, dest);
            }
            armSuppressions.computeIfAbsent(dest, k -> HashSetFactory.make()).add(merged);
            LOGGER.fine(
                () ->
                    "Suppressing the merged return edge into "
                        + describe(dest.getPointerKey())
                        + " from "
                        + describe(callee)
                        + " under the site bindings "
                        + bindings
                        + " (wala/ML#746).");
          }
        }
      }
      LOGGER.fine(() -> "wala/ML#746 arm-suppressed call results: " + armSuppressions.size());

      // A φ whose governing branch folds must not receive its infeasible arm's flow either: the
      // dataflow union has no branch sensitivity, so a decided guard's dead arm (a helper call
      // that never runs, a dead reassignment) leaks its members into the φ and onward
      // (wala/ML#763). Suppress the dead arm's edge, keeping at least one live arm.
      int phiSuppressions = 0;
      for (CGNode node : builder.getCallGraph()) {
        IR ir = node.getIR();
        if (ir == null) continue;
        for (Iterator<? extends SSAInstruction> it = ir.iteratePhis(); it.hasNext(); ) {
          SSAInstruction phi = it.next();
          if (!(phi instanceof SSAPhiInstruction)) continue;
          PointsToSetVariable phiVar =
              flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, phi.getDef()));
          if (phiVar == null) continue;
          List<PointsToSetVariable> infeasible = new ArrayList<>();
          Set<PointsToSetVariable> liveArmVars = HashSetFactory.make();
          boolean liveArm = false;
          for (int i = 0; i < phi.getNumberOfUses(); i++) {
            int useVn = phi.getUse(i);
            PointsToSetVariable armVar =
                useVn > 0 ? flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, useVn)) : null;
            if (Boolean.FALSE.equals(
                TensorGenerator.computePhiArmFeasibility(
                    builder, node, (SSAPhiInstruction) phi, i))) {
              if (armVar != null && dataflow.hasEdge(armVar, phiVar)) infeasible.add(armVar);
            } else {
              liveArm = true;
              if (armVar != null) liveArmVars.add(armVar);
            }
          }
          // The dataflow graph has one edge per variable pair, so a value that also leaves
          // through a live arm (a φ over `a, b, a` whose first `a` arm is dead) shares the dead
          // arm's edge; suppressing it would cut the live arm too (wala/ML#970).
          infeasible.removeAll(liveArmVars);
          if (!liveArm || infeasible.isEmpty()) continue;
          for (PointsToSetVariable armVar : infeasible) {
            armSuppressions.computeIfAbsent(phiVar, k -> HashSetFactory.make()).add(armVar);
            phiSuppressions++;
          }
        }
      }
      int phiCount = phiSuppressions;
      LOGGER.fine(() -> "wala/ML#763 arm-suppressed phi edges: " + phiCount);
      // A call site in a decidably dead block never runs, so its arguments must not reach its
      // callees' parameters, nor its callees' returns its result: a helper dispatched on a string
      // argument (`if mode == "embedding": ... elif mode == "projection": ...`) otherwise receives
      // the other arm's inputs from every caller that selects the other mode, since the dataflow
      // union has no branch sensitivity. Same criterion as the phi-arm fold, applied to the call's
      // edges. The dataflow graph holds one edge per variable pair, so a binding a LIVE site in the
      // same node also induces (`if mode == "a": helper(x)` above an unconditional `helper(x)`)
      // must stay: only the dead site's own positional bindings that no live site shares go.
      // Every call site of a node that never runs is dead, whatever its block (wala/ML#1315).
      Set<CGNode> deadNodes = deadNodes(builder);
      LOGGER.fine(() -> "Call-graph nodes that never run: " + deadNodes.size());
      int callSuppressions = 0;
      for (CGNode node : builder.getCallGraph()) {
        IR ir = node.getIR();
        if (ir == null) continue;
        Set<Pair<PointsToSetVariable, PointsToSetVariable>> liveBindings = HashSetFactory.make();
        List<SSAAbstractInvokeInstruction> deadCalls = new ArrayList<>();
        boolean deadNode = deadNodes.contains(node);
        for (ISSABasicBlock block : ir.getControlFlowGraph()) {
          boolean dead =
              deadNode
                  || Boolean.FALSE.equals(
                      TensorGenerator.computeBlockFeasibility(builder, node, block));
          for (SSAInstruction inst : block) {
            if (!(inst instanceof SSAAbstractInvokeInstruction call)) continue;
            if (dead) deadCalls.add(call);
            else liveBindings.addAll(callBindings(builder, node, call, flowVarsByKey, heapModel));
          }
        }
        for (SSAAbstractInvokeInstruction call : deadCalls) {
          for (Pair<PointsToSetVariable, PointsToSetVariable> binding :
              callBindings(builder, node, call, flowVarsByKey, heapModel)) {
            if (liveBindings.contains(binding) || !dataflow.hasEdge(binding.fst, binding.snd))
              continue;
            armSuppressions
                .computeIfAbsent(binding.snd, k -> HashSetFactory.make())
                .add(binding.fst);
            callSuppressions++;
          }
          if (!call.hasDef()) continue;
          PointsToSetVariable defVar =
              flowVarsByKey.get(heapModel.getPointerKeyForLocal(node, call.getDef()));
          if (defVar == null) continue;
          for (CGNode callee :
              builder.getCallGraph().getPossibleTargets(node, call.getCallSite())) {
            PointsToSetVariable retVar =
                flowVarsByKey.get(heapModel.getPointerKeyForReturnValue(callee));
            if (retVar == null || !dataflow.hasEdge(retVar, defVar)) continue;
            armSuppressions.computeIfAbsent(defVar, k -> HashSetFactory.make()).add(retVar);
            callSuppressions++;
          }
        }
      }
      int callCount = callSuppressions;
      LOGGER.fine(() -> "Dead-call-site suppressed argument and result edges: " + callCount);
      int storeCount =
          suppressDeadStores(
              builder, dataflow, flowVarsByKey, heapModel, deadNodes, armSuppressions);
      LOGGER.fine(() -> "Dead-store suppressed field edges: " + storeCount + " (wala/ML#1399).");

      Map<PointsToSetVariable, Set<PointsToSetVariable>> markerEdges =
          markerEdges(builder, dataflow, flowVarsByKey, heapModel);

      // A Keras call input's inflow withholds the Keras symbolic origin (wala/ML#1134), and so does
      // its own seed, so that no seed reaching a caller-side producer gives the origin back. The
      // seeds a type feed suppressed are restored after the first solve, past the edge wrapper, so
      // they withhold it too.
      BiFunction<PointsToSetVariable, Set<TensorOrigin>, Set<TensorOrigin>> withoutKerasSymbolic =
          (k, origins) -> {
            Set<TensorOrigin> ret = EnumSet.noneOf(TensorOrigin.class);
            ret.addAll(origins);
            ret.remove(TensorOrigin.KERAS_SYMBOLIC);
            return ret;
          };
      for (PointsToSetVariable v : kerasCallInputs) {
        initOrigins.computeIfPresent(v, withoutKerasSymbolic);
        suppressedOrigins.computeIfPresent(v, withoutKerasSymbolic);
      }

      // The dtypes a dtype test rules out of a φ's arms (wala/ML#1443): the edge from such an arm
      // brings no member of them. A variable several arms bring is ruled out of a dtype only when
      // every one of those arms is, since the edge is the variable's, not the arm's.
      Map<PointsToSetVariable, Map<PointsToSetVariable, Set<DType>>> dtypeExclusions =
          HashMapFactory.make();
      Map<PointerKey, PointsToSetVariable> variablesByKey = HashMapFactory.make();
      for (PointsToSetVariable v : dataflow) variablesByKey.put(v.getPointerKey(), v);
      for (PointsToSetVariable v : dataflow) {
        if (!(v.getPointerKey() instanceof LocalPointerKey lpk)
            || lpk.getNode().getDU() == null
            || !(lpk.getNode().getDU().getDef(lpk.getValueNumber())
                instanceof SSAPhiInstruction phi)) continue;
        Map<Integer, Set<DType>> byArm = HashMapFactory.make();
        for (int i = 0; i < phi.getNumberOfUses(); i++) {
          Set<DType> excluded = DTypeGuards.excludedOnArm(builder, lpk.getNode(), phi, i);
          byArm.merge(
              phi.getUse(i),
              EnumSet.copyOf(excluded.isEmpty() ? EnumSet.noneOf(DType.class) : excluded),
              (a, b) -> {
                a.retainAll(b);
                return a;
              });
        }
        byArm.forEach(
            (vn, excluded) -> {
              if (excluded.isEmpty()) return;
              PointsToSetVariable arm =
                  variablesByKey.get(
                      builder
                          .getPointerAnalysis()
                          .getHeapModel()
                          .getPointerKeyForLocal(lpk.getNode(), vn));
              if (arm != null)
                dtypeExclusions.computeIfAbsent(v, k -> HashMapFactory.make()).put(arm, excluded);
            });
      }
      LOGGER.fine(() -> "wala/ML#1443 dtype-excluding arms: " + dtypeExclusions.size());

      TensorTypeAnalysis tt =
          new TensorTypeAnalysis(
              dataflow,
              init,
              initOrigins,
              shapeOps,
              setCalls,
              refinements,
              typeFeeds,
              armSuppressions,
              conv2ds,
              conv3ds,
              drops,
              parameters,
              computeDTypeCasts,
              dtypeCoercions,
              iterationProducts,
              markerEdges,
              kerasCallInputs,
              loopVariables,
              dtypeExclusions,
              errorLog);

      tt.solve(new NullProgressMonitor());

      // A member a loop's body returns that no initial value of its rank pairs with is passed on,
      // once the solve shows none does (wala/ML#1379). A restored member reaches the body, whose
      // return may differ from it, so this repeats until none is restored; the restore joins what
      // the body returns with the read, so it ends. It runs first, so the restores below see the
      // loops' complete states.
      while (tt.restoreUnpairedLoopReturns(loopVariables)) {
        LOGGER.fine("wala/ML#1379 restored unpaired loop-body returns.");
        tt.solve(new NullProgressMonitor());
      }

      // A seed member an axis fill refined into nothing takes what the operands that did receive
      // members allow, or stands as the generator read it (wala/ML#1382). This runs first, so a
      // destination it serves is not restored wholesale below.
      if (tt.restoreUnfilledAxisSeeds(typeFeeds)) tt.solve(new NullProgressMonitor());

      // A dtype feed that never delivered any operand state left its destination stateless,
      // although the suppressed seed at least asserted an unknown tensor; restore those seeds
      // and continue the (monotone) fixpoint so the restored members propagate (wala/ML#736).
      if (tt.restoreUnfedSeeds(suppressedSeeds, suppressedOrigins))
        tt.solve(new NullProgressMonitor());

      // A parameter's types are all the parameter receives only when a None that reaches it is
      // among them (wala/ML#1040).
      addNoneMembers(builder, tt, flowVarsByKey, heapModel, deadNodes);
      for (Map.Entry<PointsToSetVariable, TensorTypeAnalysis.FeedPlan> fed : typeFeeds.entrySet()) {
        LOGGER.fine(
            () ->
                "post-feed state for "
                    + describe(fed.getKey().getPointerKey())
                    + ": "
                    + tt.getOutState(fed.getKey()));
        if (fed.getValue().agreeing() != null)
          for (PointsToSetVariable operand : fed.getValue().agreeing())
            LOGGER.fine(
                () ->
                    "  agreeing operand "
                        + describe(operand.getPointerKey())
                        + ": "
                        + tt.getOutState(operand)
                        + " (wala/ML#1382)");
      }

      recordDepthLimitedResults(tt, builder.getClassHierarchy());
      recordShapeAnnotationCandidates(builder);
      retractCopyViews(builder);

      // The wala/ML#753 replay diagnostic runs last, when every demanded query has settled, so
      // its recomputations read only final values and cannot perturb the evaluation order under
      // measurement.
      String replayFilter = System.getProperty(REPLAY_FILTER_PROPERTY);
      if (replayFilter == null) replayFilter = System.getenv(REPLAY_FILTER_VARIABLE);
      if (replayFilter != null) {
        WorklistTypeResolver engine = WorklistTypeResolver.active(builder);
        if (engine != null) engine.replaySettled(replayFilter);
      }

      completed = true;
      return tt;
    } finally {
      // The engine (with its query state) is uninstalled and the remaining per-builder memos are
      // cleared now that the analysis is done rather than waiting for the builder to be
      // garbage-collected &mdash; this keeps memory predictable in long-running clients (LSP
      // server, repeated-analysis daemons) where builders may be held in other caches after their
      // analysis completes. The `finally` ensures the state is released and the interpreter-miss
      // counter is reset even when the analysis exits early via `CancelException`, so neither
      // leaks into the next run.
      this.resolverCensus = WorklistTypeResolver.uninstall(builder, completed);
      TensorGenerator.clearCaches(builder);
      // From here on a client's query only reads the points-to map, so queries on several threads,
      // or one beside a walk over the pointer keys, cannot race on it (wala/ML#1173).
      if (builder instanceof PythonSSAPropagationCallGraphBuilder python) python.freezePointsTo();
      reportAndResetInterpreterUnavailableMisses();
    }
  }

  /**
   * Retracts the bases of the element reads that copy (wala/ML#1493). The call-graph builder takes
   * a read of an array by an index held in a value for a view of the array, since the index may be
   * an integer, or an integer array of rank zero, either of which selects a row; a store into the
   * view is then a store into the array (wala/ML#1491). A read by an integer array of rank one or
   * more, or by a mask, which has the rank of the array it is made from, copies instead. A read is
   * taken for a copy only on proof: every key its index may be is an array or a tensor, and an
   * exact read of the index's shapes resolves every one of them to a rank of one or more. An index
   * whose shape is unknown, partly unknown or empty stays a view.
   *
   * @param builder The builder.
   */
  private static void retractCopyViews(PropagationCallGraphBuilder builder) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python)) return;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    List<InstanceKey> copies = new ArrayList<>();
    for (Map.Entry<InstanceKey, Set<Pair<CGNode, Integer>>> view :
        python.getViewIndices().entrySet()) {
      boolean copy = true;
      for (Pair<CGNode, Integer> index : view.getValue()) {
        OrdinalSet<InstanceKey> keys =
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(index.fst, index.snd));
        if (!isArrayIndex(builder, index.fst, keys)) {
          copy = false;
          break;
        }
      }
      if (copy) copies.add(view.getKey());
    }
    for (InstanceKey view : copies) {
      LOGGER.fine(() -> "Retracting the bases of " + view + ", a copy (wala/ML#1493).");
      python.retractViewBases(view);
    }
  }

  /**
   * Whether an index is proven an array of rank one or more: every key it may be is an array or a
   * tensor, and an exact read of its shapes resolves every one of them to a rank of one or more.
   *
   * @param builder The builder.
   * @param node The node of the read.
   * @param index The index's points-to set.
   * @return {@code true} iff the read by the index copies.
   */
  private static boolean isArrayIndex(
      PropagationCallGraphBuilder builder, CGNode node, OrdinalSet<InstanceKey> index) {
    if (index == null || index.isEmpty()) return false;
    for (InstanceKey key : index) {
      TypeReference type = key.concreteType().getReference();
      if (!type.equals(NumpyTypes.NDARRAY_TYPE)
          && !TensorFlowTypes.KERAS_DATASET_ARRAYS.contains(type)
          && !type.equals(TensorFlowTypes.TENSOR_TYPE)) return false;
    }
    ShapeResult shapes = new IndexShapeReader(node).read(builder, index);
    if (shapes.hasUnknown() || shapes.members().isEmpty()) return false;
    for (List<Dimension<?>> shape : shapes.members()) if (shape.isEmpty()) return false;
    return true;
  }

  /**
   * Emits the wala/ML#444 end-of-analysis summary when the interpreter was unavailable for one or
   * more shape expressions during the run, then atomically resets the counter for the next run.
   * Surfacing the aggregate precision loss once is easier to notice than the single early WARNING
   * the interpreter emits on its first miss (easily lost in build noise).
   */
  static void reportAndResetInterpreterUnavailableMisses() {
    final int interpreterMisses = PythonInterpreter.getAndResetInterpreterUnavailableMisses();
    if (interpreterMisses > 0) {
      LOGGER.warning(
          () ->
              interpreterMisses
                  + " shape expression(s) could not be evaluated because the Jython interpreter was"
                  + " unavailable; the affected tensor dimensions fell back to symbolic, so shape"
                  + " precision is reduced for this run.");
    }
  }

  /**
   * Returns the set of possible {@link TensorType}s that the given {@link PointsToSetVariable} can
   * take on, or {@code null} if the variable is a recognized tensor source but its type cannot be
   * determined (unknown / ⊤). An empty set means the variable is not a recognized tensor source
   * (⊥).
   *
   * @param source The dataflow source to analyze.
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph and pointer
   *     analysis.
   * @return A set of {@link TensorType}s, or {@code null} if the tensor type is unknown.
   */
  private Set<TensorType> getTensorTypes(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    LOGGER.fine("Getting tensor types for source: " + describe(source) + ".");

    try {
      TensorGenerator generator = getGenerator(source, builder);
      LOGGER.fine("Using tensor generator: " + generator + ".");

      // `getGenerator` returns `null` when the cycle guard added in
      // `wala/ML#435` / `ponder-lab/ML#192` re-encounters a `PointsToSetVariable`
      // along a single dispatch chain. `null` means "unknown / ⊤"; return
      // `null` here to preserve this method's documented semantics
      // (`null` = unknown / ⊤; empty set = ⊥ / not a recognized tensor source)
      // and avoid NPE-ing on the subsequent `getTensorTypes` dispatch.
      if (generator == null) return null;

      Set<TensorType> tensorTypes = generator.getTensorTypes(builder);
      LOGGER.fine(() -> "Found tensor types: " + tensorTypes + " for " + describe(source) + ".");

      if (tensorTypes != null && tensorTypes.stream().anyMatch(t -> t.getDims() == null))
        LOGGER.fine(
            () ->
                "NULLDIMS-SEED generator="
                    + generator.getClass().getSimpleName()
                    + " source="
                    + describe(source));

      return tensorTypes;
    } catch (IllegalArgumentException e) {
      LOGGER.log(
          Level.FINER,
          e,
          () -> "Source " + describe(source) + " is not a recognized tensor generator.");
      return HashSetFactory.make();
    }
  }

  /**
   * Returns the libraries whose operations produce the given dataflow source's value (wala/ML#724),
   * classified by the source's dispatched {@link TensorGenerator}.
   *
   * @param source The dataflow source to classify.
   * @param builder The {@link PropagationCallGraphBuilder} used to build the call graph and pointer
   *     analysis.
   * @return The producing libraries; empty when the source dispatches to no generator (so there is
   *     no origin evidence to seed).
   */
  private Set<TensorOrigin> getTensorOrigins(
      PointsToSetVariable source, PropagationCallGraphBuilder builder) {
    try {
      TensorGenerator generator = getGenerator(source, builder);
      if (generator == null) return EnumSet.noneOf(TensorOrigin.class);
      return generator.getOrigins(builder);
    } catch (IllegalArgumentException e) {
      return EnumSet.noneOf(TensorOrigin.class);
    }
  }

  private Map<PointsToSetVariable, Set<TensorType>> handleShapeSourceOp(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      MethodReference op,
      int shapeSrcOperand) {
    Map<PointsToSetVariable, Set<TensorType>> reshapeTypes =
        getShapeSourceCalls(op, builder, shapeSrcOperand);
    for (PointsToSetVariable to : reshapeTypes.keySet()) {
      assert to.getPointerKey() instanceof LocalPointerKey;
      int toVn = ((LocalPointerKey) to.getPointerKey()).getValueNumber();
      CGNode srcNode = ((LocalPointerKey) to.getPointerKey()).getNode();
      int srcVn = srcNode.getDU().getDef(toVn).getUse(1);
      PointerKey from =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(srcNode, srcVn);

      final PropagationSystem system = builder.getPropagationSystem();

      // If the source is not implicit, we add an edge from the points-to set of the source to the
      // target https://github.com/wala/ML/issues/268.
      if (!system.isImplicit(from)) dataflow.addEdge(system.findOrCreatePointsToSet(from), to);
    }
    return reshapeTypes;
  }

  private void handlePassThroughOp(
      PropagationCallGraphBuilder builder,
      Graph<PointsToSetVariable> dataflow,
      MethodReference op,
      int inputOperand) {
    Set<PointsToSetVariable> lvals = getKeysDefinedByCall(op, builder);
    for (PointsToSetVariable to : lvals) {
      assert to.getPointerKey() instanceof LocalPointerKey;
      int toVn = ((LocalPointerKey) to.getPointerKey()).getValueNumber();
      CGNode srcNode = ((LocalPointerKey) to.getPointerKey()).getNode();
      int srcVn = srcNode.getDU().getDef(toVn).getUse(inputOperand);
      PointerKey from =
          builder.getPointerAnalysis().getHeapModel().getPointerKeyForLocal(srcNode, srcVn);

      final PropagationSystem system = builder.getPropagationSystem();

      if (!system.isImplicit(from)) dataflow.addEdge(system.findOrCreatePointsToSet(from), to);
    }
  }

  public Map<PointerKey, AnalysisError> getErrors() {
    return errorLog;
  }

  /**
   * The tensor values that resolved to ⊤ at a call-string context saturated to the configured
   * {@code targetedCfaDepth} (wala/ML#601). A non-empty result signals that the depth may be too
   * short: increasing {@code targetedCfaDepth} and re-analyzing to the point where this result is
   * empty tunes the depth to the subject's fixed point, past which every remaining ⊤ is a genuine
   * unknown rather than a merged-context artifact. Cleared and recomputed by each {@link
   * #performAnalysis} run.
   *
   * @return The depth-limited ⊤ values from the most recent analysis; empty when the depth reached
   *     the subject's fixed point or is {@code 0} (context-insensitive, no call-string budget to
   *     deepen).
   */
  public List<DepthLimitedResult> getDepthLimitedResults() {
    return depthLimitedResults;
  }

  /**
   * Returns the triaged wala/ML#370 shape-annotation worklist from the most recent {@link
   * #performAnalysis} run (wala/ML#735): each allocator whose shape argument did not resolve, with
   * the classified reason. A consumer filters to {@link
   * TensorGenerator.ShapeUnresolutionCause#CONTENT_DEPENDENT} for the genuine annotation
   * candidates.
   *
   * @return The shape-annotation triage records; empty when no allocator shape went unresolved.
   */
  public List<ShapeAnnotationCandidate> getShapeAnnotationCandidates() {
    return shapeAnnotationCandidates;
  }

  /**
   * Records the ⊤ values whose nodes sit at a call-string context saturated to {@code
   * targetedCfaDepth}, the wala/ML#601 depth-too-short signal. Scans the solved analysis for ⊤
   * tensor variables at local pointer keys, keeps those whose node is routed through the targeted
   * k-CFA selector (only those depths are governed by {@code targetedCfaDepth}) and whose call
   * string is saturated at the depth budget, and logs a single summary warning when any are found.
   *
   * @param tt The solved tensor-type analysis.
   * @param cha The class hierarchy, used to resolve the {@code tf.keras.Model} class for the
   *     targeted-context test.
   */
  private void recordDepthLimitedResults(TensorTypeAnalysis tt, IClassHierarchy cha) {
    depthLimitedResults.clear();
    // Depth 0 is context-insensitive: there is no call-string budget to deepen, so no ⊤ is
    // attributable to a truncated call string.
    if (targetedCfaDepth < 1) return;

    IClass modelClass = cha.lookupClass(TensorFlowTypes.MODEL.getDeclaringClass());
    for (Iterator<Pair<PointerKey, TensorVariable>> it = tt.iterator(); it.hasNext(); ) {
      Pair<PointerKey, TensorVariable> pair = it.next();
      if (!(pair.fst instanceof LocalPointerKey)) continue;
      if (!hasTopShape(pair.snd)) continue;
      LocalPointerKey key = (LocalPointerKey) pair.fst;
      CGNode node = key.getNode();
      if (!receivesTargetedContext(node.getMethod(), modelClass)) continue;
      int length = measureCallStringLength(node.getContext());
      // A string may be longer than the depth under a program caller with two sites
      // (wala/ML#1305), and is then saturated at its own budget.
      if (length >= targetedCfaDepth)
        depthLimitedResults.add(new DepthLimitedResult(key, node, key.getValueNumber(), length));
    }

    if (!depthLimitedResults.isEmpty())
      LOGGER.warning(
          () ->
              depthLimitedResults.size()
                  + " tensor value(s) resolved to an unknown shape at a call string saturated to"
                  + " the targeted CFA depth of "
                  + targetedCfaDepth
                  + "; a deeper depth may resolve them. See wala/ML#601.");
  }

  /**
   * The logger of the per-source annotation-candidate lines, apart from the engine's own, so the
   * deduplicated candidate set can be compared between runs.
   */
  private static final Logger ANNOTATION_CANDIDATES =
      Logger.getLogger(PythonTensorAnalysisEngine.class.getName() + ".annotationCandidates");

  /**
   * Records the triaged wala/ML#370 shape-annotation worklist (wala/ML#735): the allocators whose
   * shape argument did not resolve, classified content-dependent vs recoverable-gap. The generators
   * accumulate the raw {@code (source, cause)} pairs during the run (see {@link
   * TensorGenerator#recordShapeAnnotationCandidate}); this reads them before {@link
   * TensorGenerator#clearCaches} drops them, dedups per pointer key (a memoized shape read may
   * record a source more than once), and keeps the strongest classification per key. Every recorded
   * key is an allocator whose shape did not resolve at its ⊤ floor; the floor is taken as the
   * signal rather than intersected with the solved ⊤ set, since a manually anchored allocator's
   * synthetic-return key is absent from the analysis's seeded pointer keys and intersecting would
   * drop exactly those.
   *
   * @param builder The builder whose per-run generator records to read.
   */
  private void recordShapeAnnotationCandidates(PropagationCallGraphBuilder builder) {
    shapeAnnotationCandidates.clear();

    // Keep the strongest classification per source key: a content-dependent finding for any read of
    // a source overrides a recoverable or undetermined finding for the same source. The generators
    // record only at their ⊤ floor, so every recorded key is an allocator whose shape did not
    // resolve; a manually anchored allocator's synthetic-return key is absent from the analysis's
    // seeded pointer keys, so intersecting with the solved ⊤ set would drop exactly those, and the
    // recorded floor is taken as the signal instead.
    Map<PointerKey, TensorGenerator.ShapeUnresolutionCause> byKey = new HashMap<>();
    for (Pair<PointerKey, TensorGenerator.ShapeUnresolutionCause> record :
        TensorGenerator.getShapeAnnotationCandidates(builder)) {
      PointerKey key = record.fst;
      byKey.merge(
          key,
          record.snd,
          (a, b) ->
              a == TensorGenerator.ShapeUnresolutionCause.CONTENT_DEPENDENT
                      || b == TensorGenerator.ShapeUnresolutionCause.CONTENT_DEPENDENT
                  ? TensorGenerator.ShapeUnresolutionCause.CONTENT_DEPENDENT
                  : a == TensorGenerator.ShapeUnresolutionCause.RECOVERABLE_GAP ? a : b);
    }

    byKey.forEach(
        (key, cause) -> shapeAnnotationCandidates.add(new ShapeAnnotationCandidate(key, cause)));
    if (ANNOTATION_CANDIDATES.isLoggable(Level.FINE))
      byKey.entrySet().stream()
          .map(e -> e.getKey() + " " + e.getValue())
          .sorted()
          .forEach(line -> ANNOTATION_CANDIDATES.fine("Annotation candidate: " + line));

    long contentDependent =
        shapeAnnotationCandidates.stream()
            .filter(c -> c.cause() == TensorGenerator.ShapeUnresolutionCause.CONTENT_DEPENDENT)
            .count();
    if (contentDependent > 0)
      LOGGER.fine(
          () ->
              contentDependent
                  + " content-dependent allocator shape(s) are wala/ML#370 annotation candidates; "
                  + (shapeAnnotationCandidates.size() - contentDependent)
                  + " unresolved allocator shape(s) are recoverable/undetermined precision gaps"
                  + " (wala/ML#735).");
  }

  /**
   * Determines whether a tensor variable carries a ⊤ (unknown-rank) shape: a type whose dimension
   * list is {@code null}. A ⊤ shape is distinct from ⊥ (not a tensor, an empty type set) and from a
   * known-rank shape with unknown sizes.
   *
   * @param variable The tensor variable to test.
   * @return {@code true} if any of {@code variable}'s types has a {@code null} dimension list.
   */
  private static boolean hasTopShape(TensorVariable variable) {
    for (TensorType type : variable.getTypes())
      // The `None` member has no dims; it is not a tensor whose shape is unknown (wala/ML#1040).
      if (!type.isNone() && type.getDims() == null) return true;
    return false;
  }

  /**
   * Returns the call-string length of a context, or {@code -1} when the context exposes no call
   * string (e.g. a receiver-instance context, whose separation is not governed by {@code
   * targetedCfaDepth}).
   *
   * @param context The context to inspect.
   * @return The number of call sites in the context's call string, or {@code -1} when absent.
   */
  private static int measureCallStringLength(Context context) {
    Object callString = context.get(CallStringContextSelector.CALL_STRING);
    return callString instanceof CallString
        ? ((CallString) callString).getCallSiteRefs().length
        : -1;
  }

  /**
   * The summaries this engine loads after the base engine's, in order. Load numpy before tensorflow
   * so tensorflow-level generators can reference numpy types via `NumpyTypes` constants without
   * depending on load order side effects. scipy.xml's sparse product allocates a `numpy/ndarray`,
   * so it loads after numpy too. SentencePiece's id encodings are lists of Python ints a text
   * model's prompt is built from. scikit-learn's `train_test_split` halves are lists of the input's
   * elements. TensorFlow Addons' optimizers are Keras optimizers (wala/ML#1050). TensorFlow
   * Datasets' `load` returns datasets of `tensorflow.xml` (wala/ML#1155). The `tf_sparse` library's
   * `SparseMatrix` is a class an `isinstance` test names (wala/ML#1053). `librosa.load`'s waveform
   * is a `numpy/ndarray`, so it loads after numpy (wala/ML#1434). The `pycocotools` `COCO` class's
   * annotations are dictionaries of Python numbers a data loader builds its boxes from
   * (wala/ML#1478). OpenCV's `cv2` images are `numpy/ndarray`s, so `opencv.xml` loads after numpy,
   * and after the base engine's `cv2.xml`, whose module object it replaces (wala/ML#1478). The
   * `tflite_runtime` package's `Interpreter` is `tensorflow.xml`'s `tf.lite.Interpreter`, so it
   * loads after tensorflow (wala/ML#1489).
   */
  private static final List<String> SUMMARIES =
      List.of(
          "numpy.xml",
          "scipy.xml",
          "tensorflow.xml",
          "sentencepiece.xml",
          "sklearn.xml",
          "tensorflow_addons.xml",
          "tensorflow_datasets.xml",
          "tf_sparse.xml",
          "librosa.xml",
          "pycocotools.xml",
          "opencv.xml",
          "tflite_runtime.xml");

  protected void addBypassLogic(IClassHierarchy cha, AnalysisOptions options) {
    super.addBypassLogic(cha, options);
    for (String summary : SUMMARIES) addSummaryBypassLogic(options, summary);
  }

  /**
   * {@inheritDoc}
   *
   * <p>A subclass of {@code tf.experimental.ExtensionType} gets a constructor its metaclass
   * generates, which stores each field the subclass declares, converting the field's argument as
   * the field's declared type decides: a tensor field's by {@code tf.convert_to_tensor}
   * (wala/ML#1524). That type is not read (wala/ML#205), so a field holds its argument as well as
   * what {@code tf.convert_to_tensor} makes of it.
   */
  @Override
  protected PythonConstructorTargetSelector.FieldConversion getFieldConversion() {
    return new PythonConstructorTargetSelector.FieldConversion(
        Set.of(EXTENSION_TYPE.getName()), List.of(CONVERT_TO_TENSOR.getDeclaringClass()));
  }

  @Override
  protected Collection<String> getLibrarySummaries() {
    List<String> ret = new ArrayList<>(super.getLibrarySummaries());
    ret.addAll(SUMMARIES);
    return ret;
  }

  /**
   * {@inheritDoc}
   *
   * <p>{@code tensorflow.xml} declares class shells (via {@code <class super="...">}) for the
   * subclassable Keras framework bases (e.g. {@code tf.keras.layers.Layer}), so user subclasses
   * resolve their base in the class hierarchy (wala/ML#118).
   */
  @Override
  protected Collection<String> getSummaryClassShellSummaries() {
    return List.of("tensorflow.xml");
  }

  /**
   * {@inheritDoc}
   *
   * <p>Keras's {@code Layer} and {@code Model} summaries, and its layers' {@code __call__} and
   * {@code call} methods, are declared in its package (wala/ML#994, wala/ML#1249, wala/ML#1259).
   */
  @Override
  protected Set<String> getLayerLibraries() {
    return Set.of(TensorFlowTypes.KERAS_TYPE.getName().toString());
  }

  /**
   * Whether a parameter is the data a Keras step is handed where its call passes no targets: the
   * batch of the inputs, which Keras hands the step alone, unwrapped (wala/ML#1360). Its points-to
   * set is a pack, which {@link FitDataGenerator} reads whole as that batch. The batches a pack's
   * slot holds are not: a step override's subscript of its data reads them as the pointer analysis
   * stores them, although the value is a row of the batch (wala/ML#1364, wala/ML#1367).
   *
   * @param parameter The parameter.
   * @param builder The builder.
   * @return {@code true} iff every value of the parameter is a pack read whole as a tensor.
   */
  private static boolean isUntargetedStepData(
      PointsToSetVariable parameter, PropagationCallGraphBuilder builder) {
    LocalPointerKey local = (LocalPointerKey) parameter.getPointerKey();
    IR ir = local.getNode().getIR();
    if (ir == null || !ir.getSymbolTable().isParameter(local.getValueNumber())) return false;
    boolean pack = false;
    for (InstanceKey ik :
        excludeClientOnlyKeys(builder.getPointerAnalysis().getPointsToSet(local))) {
      AllocationSiteInNode asin = findAllocationSiteInNode(ik);
      if (asin == null || !TensorFlowTypes.FIT_DATA_TYPE.equals(asin.concreteType().getReference()))
        return false;
      pack = true;
    }
    if (!pack) return false;
    try {
      TensorGenerator generator = getGenerator(parameter, builder);
      return generator instanceof FitDataGenerator && !generator.getDTypes(builder).isEmpty();
    } catch (IllegalArgumentException e) {
      return false;
    }
  }

  /**
   * Whether a generator reads a component of the data a Keras step is handed (wala/ML#997): a
   * selection of the pack, or a join of a selection of the pack with selections of the element of
   * the dataset it holds, as a step's data that joins the two reads (wala/ML#1213). An element of a
   * step's data that is the batch of its inputs alone, no tuple, is one too, as a row of that
   * batch, since the pack's slot holds the user's whole {@code x} (wala/ML#1364). An element of
   * data that may be a tuple is not: its elements are the pack's slots.
   *
   * @param generator The generator.
   * @param builder The {@link PropagationCallGraphBuilder} for the current analysis.
   * @return {@code true} iff it selects a component of a pack, alone or beside the element's.
   */
  private static boolean isFitComponentRead(
      TensorGenerator generator, PropagationCallGraphBuilder builder) {
    if (generator instanceof DatasetTupleElementGenerator selected)
      return selected.getUnderlying() instanceof FitDataGenerator;
    if (generator instanceof TensorElementGenerator element)
      return element.getContainerGenerator() instanceof FitDataGenerator data
          && !data.yieldsTuple(builder);
    if (!(generator instanceof CreatorJoin join)) return false;
    boolean pack = false;
    for (TensorGenerator part : join.getParts()) {
      if (!(part instanceof DatasetTupleElementGenerator selected)) return false;
      if (selected.getUnderlying() instanceof FitDataGenerator) pack = true;
      else if (!(selected.getUnderlying() instanceof DatasetIteratorElementGenerator)) return false;
    }
    return pack;
  }
}
