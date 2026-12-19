package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType.UNKNOWN;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;

import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.Truth;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType.Dimension;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.shrike.shrikeBT.IConditionalBranchInstruction;
import com.ibm.wala.shrike.shrikeBT.IUnaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.graph.dominators.Dominators;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Logger;

/**
 * The dtypes a dtype test rules out of a φ's arm (<a
 * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>). A helper that converts a value
 * only when the value has some dtype, as in
 *
 * <pre>{@code
 * if isinstance(x, np.ndarray) and x.dtype == np.float64:
 *     x = x.astype(np.float32)
 * return x
 * }</pre>
 *
 * returns {@code x} unconverted only on the edge where the test is false, so the returned φ's arm
 * that brings it holds no array of that dtype. The analysis has no refinement on a branch, so
 * without this the arm carries every member of {@code x}, the converted dtype among them, into the
 * helper's result.
 *
 * <p>An arm's exclusions are read off the branches on its path: the edge into the φ and every
 * branch that dominates the arm, wherever the path takes the edge on which the branch's condition
 * is false. A condition is a conjunction ({@code and}) of tests on the same value the arm brings:
 * one dtype equality, {@code v.dtype == D} with {@code D} a NumPy or TensorFlow dtype constant, and
 * any number of {@code isinstance} and tensor tests, each possibly negated. On the false edge, an
 * object that passes every other test has no dtype {@code D}. The dtype is excluded from the arm
 * when every object the value may be either passes them, decided object by object by the guard
 * validator's oracles, or cannot carry {@code D}. Any other condition, or an object the tests
 * cannot decide that may carry {@code D}, excludes nothing: the arm keeps today's reading.
 */
final class DTypeGuards {

  private static final Logger LOGGER = Logger.getLogger(DTypeGuards.class.getName());

  /** An arm's exclusions, per builder, by node, φ definition and arm. */
  private static final Map<PropagationCallGraphBuilder, Map<List<Object>, Set<DType>>> EXCLUDED =
      Collections.synchronizedMap(new WeakHashMap<>());

  /** Whether a node's IR compares a {@code dtype} attribute at all, per builder, by node. */
  private static final Map<PropagationCallGraphBuilder, Map<CGNode, Boolean>> COMPARES_DTYPE =
      Collections.synchronizedMap(new WeakHashMap<>());

  private DTypeGuards() {}

  /**
   * Drops the given builder's memoized exclusions, whose keys hold its call-graph nodes.
   *
   * @param builder The builder.
   */
  static void clearCache(PropagationCallGraphBuilder builder) {
    EXCLUDED.remove(builder);
    COMPARES_DTYPE.remove(builder);
  }

  /**
   * The dtypes a dtype test rules out of a φ's arm.
   *
   * @param builder The builder, whose analysis is solved.
   * @param node The node whose IR holds the φ.
   * @param phi The φ.
   * @param armIndex The arm's use index.
   * @return The dtypes the arm cannot bring; empty when no test rules one out.
   */
  static Set<DType> excludedOnArm(
      PropagationCallGraphBuilder builder, CGNode node, SSAPhiInstruction phi, int armIndex) {
    if (!(builder instanceof PythonSSAPropagationCallGraphBuilder python)
        || node.getIR() == null
        || !comparesDType(builder, node)) return Collections.emptySet();
    Map<List<Object>, Set<DType>> cache =
        EXCLUDED.computeIfAbsent(builder, b -> new ConcurrentHashMap<>());
    List<Object> key = List.of(node, phi.getDef(), armIndex);
    Set<DType> cached = cache.get(key);
    if (cached != null) return cached;
    Set<DType> ret = Collections.unmodifiableSet(compute(python, node, phi, armIndex));
    cache.put(key, ret);
    if (!ret.isEmpty())
      LOGGER.fine(
          () ->
              "wala/ML#1443: arm "
                  + armIndex
                  + " (v"
                  + phi.getUse(armIndex)
                  + ") of v"
                  + phi.getDef()
                  + " in "
                  + node.getMethod().getSignature()
                  + " excludes "
                  + ret
                  + ".");
    return ret;
  }

  /**
   * Whether a dtype test rules one of the given dtypes out of some path by which a value is defined
   * (<a href="https://github.com/wala/ML/issues/1446">wala/ML#1446</a>): an arm of a φ the value is
   * or flows from, in its own node or, through a call that defines it, in the values its callees
   * return. A reader of the value's points-to set, which does not see the tests, asks this of the
   * dtypes the set gives. The walk stops at the first such arm.
   *
   * @param builder The builder, whose analysis is solved.
   * @param node The node whose IR defines the value.
   * @param valueNumber The value.
   * @param dtypes The dtypes asked about.
   * @return {@code true} iff some path's test rules out one of {@code dtypes}.
   */
  static boolean excludesAnyOf(
      PropagationCallGraphBuilder builder, CGNode node, int valueNumber, Set<DType> dtypes) {
    return excludesAnyOf(builder, node, valueNumber, dtypes, new HashSet<>());
  }

  private static boolean excludesAnyOf(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int valueNumber,
      Set<DType> dtypes,
      Set<List<Object>> visited) {
    if (!visited.add(List.of(node, valueNumber)) || node.getDU() == null) return false;
    SSAInstruction def = node.getDU().getDef(valueNumber);
    if (def instanceof SSAPhiInstruction phi) {
      for (int i = 0; i < phi.getNumberOfUses(); i++)
        if (!Collections.disjoint(excludedOnArm(builder, node, phi, i), dtypes)
            || excludesAnyOf(builder, node, phi.getUse(i), dtypes, visited)) return true;
    } else if (def instanceof SSAAbstractInvokeInstruction invoke)
      for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite())) {
        if (callee.getIR() == null) continue;
        for (SSAInstruction instruction : callee.getIR().getInstructions())
          if (instruction instanceof SSAReturnInstruction returned
              && returned.getNumberOfUses() > 0
              && excludesAnyOf(builder, callee, returned.getUse(0), dtypes, visited)) return true;
      }
    return false;
  }

  /**
   * Whether a node's IR reads a {@code dtype} attribute that a comparison uses, so that no other
   * node is searched for a test.
   */
  private static boolean comparesDType(PropagationCallGraphBuilder builder, CGNode node) {
    return COMPARES_DTYPE
        .computeIfAbsent(builder, b -> new ConcurrentHashMap<>())
        .computeIfAbsent(
            node,
            n -> {
              IR ir = n.getIR();
              DefUse du = n.getDU();
              for (SSAInstruction instruction : ir.getInstructions())
                if (instruction instanceof SSABinaryOpInstruction binary
                    && binary.getOperator() == CAstBinaryOp.EQ
                    && (isDTypeRead(ir.getSymbolTable(), du, binary.getUse(0)) >= 0
                        || isDTypeRead(ir.getSymbolTable(), du, binary.getUse(1)) >= 0))
                  return true;
              return false;
            });
  }

  /**
   * The value whose {@code dtype} attribute a value reads.
   *
   * @return The value number, or {@code -1} when the value is no such read.
   */
  private static int isDTypeRead(SymbolTable symbolTable, DefUse du, int vn) {
    if (vn <= 0
        || !(du.getDef(vn) instanceof AstPropertyRead read)
        || !symbolTable.isStringConstant(read.getMemberRef())
        || !"dtype".equals(symbolTable.getStringValue(read.getMemberRef()))) return -1;
    return read.getObjectRef();
  }

  /** A test of a conjunction, possibly negated. */
  private record Test(SSAInstruction instruction, boolean negated) {}

  private static Set<DType> compute(
      PythonSSAPropagationCallGraphBuilder builder,
      CGNode node,
      SSAPhiInstruction phi,
      int armIndex) {
    IR ir = node.getIR();
    int subject = phi.getUse(armIndex);
    if (subject <= 0) return Collections.emptySet();
    SSACFG cfg = ir.getControlFlowGraph();
    // Match the merge block by the φ's definition, as computePhiArmFeasibility does (wala/ML#900).
    ISSABasicBlock merge = null;
    for (ISSABasicBlock block : cfg) {
      for (Iterator<SSAPhiInstruction> it = block.iteratePhis(); it.hasNext(); )
        if (it.next().getDef() == phi.getDef()) {
          merge = block;
          break;
        }
      if (merge != null) break;
    }
    if (merge == null) return Collections.emptySet();
    List<ISSABasicBlock> preds = new ArrayList<>();
    for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(merge); it.hasNext(); )
      preds.add(it.next());
    if (armIndex >= preds.size()) return Collections.emptySet();

    SymbolTable symbolTable = ir.getSymbolTable();
    DefUse du = node.getDU();
    // For each dtype, the tests beside its equality in each condition the path takes false.
    Map<DType, List<List<Test>>> guards = new EnumMap<>(DType.class);
    for (int condition : falseConditions(cfg, symbolTable, merge, preds.get(armIndex))) {
      List<Test> tests = conjuncts(cfg, symbolTable, du, condition, 0);
      if (tests == null) {
        LOGGER.finer(() -> "wala/ML#1443: v" + condition + " is no conjunction of tests.");
        continue;
      }
      DType tested = null;
      List<Test> others = new ArrayList<>();
      boolean recognized = true;
      for (Test test : tests) {
        DType dtype = test.negated() ? null : dtypeEquality(builder, node, du, test, subject);
        if (dtype != null && tested == null) tested = dtype;
        else if (test.instruction() instanceof PythonInvokeInstruction call
            && call.getNumberOfUses() >= 2
            && call.getUse(1) == subject) others.add(test);
        else {
          recognized = false;
          break;
        }
      }
      if (recognized && tested != null)
        guards.computeIfAbsent(tested, d -> new ArrayList<>()).add(others);
      else {
        boolean recognizedTests = recognized;
        LOGGER.finer(
            () ->
                "wala/ML#1443: v"
                    + condition
                    + "'s tests "
                    + tests
                    + (recognizedTests ? " compare no dtype of v" : " test more than v")
                    + subject
                    + ".");
      }
    }
    if (guards.isEmpty()) return Collections.emptySet();

    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<InstanceKey> objects = new HashSet<>();
    for (InstanceKey object :
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, subject)))
      objects.add(object);
    if (objects.isEmpty()) return Collections.emptySet();

    Set<DType> excluded = EnumSet.noneOf(DType.class);
    for (Map.Entry<DType, List<List<Test>>> guard : guards.entrySet()) {
      DType dtype = guard.getKey();
      boolean all = true;
      for (InstanceKey object : objects)
        if (!passesOne(builder, node, guard.getValue(), object)
            && mayHold(builder, object, dtype)) {
          LOGGER.finer(
              () ->
                  "wala/ML#1443: "
                      + object
                      + " may be "
                      + dtype
                      + " and pass none of the tests beside its equality.");
          all = false;
          break;
        }
      if (all) excluded.add(dtype);
    }
    return excluded;
  }

  /**
   * The conditions whose false edges the path into a φ's arm takes: the edge from the arm's
   * predecessor into the merge, and the edge each dominating branch takes toward the arm.
   */
  private static List<Integer> falseConditions(
      SSACFG cfg, SymbolTable symbolTable, ISSABasicBlock merge, ISSABasicBlock armPred) {
    List<Integer> ret = new ArrayList<>();
    Integer own = falseCondition(cfg, symbolTable, armPred, merge);
    if (own != null) ret.add(own);
    Dominators<ISSABasicBlock> dominators = Dominators.make(cfg, cfg.entry());
    ISSABasicBlock current = armPred;
    Set<ISSABasicBlock> visited = new HashSet<>();
    while (visited.add(current)) {
      ISSABasicBlock idom = dominators.getIdom(current);
      if (idom == null) break;
      // A branch dominating the arm governs it when exactly one of its edges leads there and that
      // edge is the only way into its target: a target the other edge reaches too, as the block
      // after an `if` without an `else` is, is reached where the condition holds as well.
      ISSABasicBlock taken = null;
      int leading = 0;
      for (ISSABasicBlock successor : cfg.getNormalSuccessors(idom))
        if (dominators.isDominatedBy(current, successor)) {
          taken = successor;
          leading++;
        }
      if (leading == 1 && cfg.getPredNodeCount(taken) == 1) {
        Integer condition = falseCondition(cfg, symbolTable, idom, taken);
        if (condition != null) ret.add(condition);
      }
      current = idom;
    }
    return ret;
  }

  /**
   * The condition a block's branch tests, when the edge to the given successor is the one taken
   * where the condition is false.
   *
   * @return The condition's value number, or {@code null}.
   */
  private static Integer falseCondition(
      SSACFG cfg, SymbolTable symbolTable, ISSABasicBlock block, ISSABasicBlock successor) {
    if (block.getLastInstructionIndex() < 0
        || block.getLastInstructionIndex() < block.getFirstInstructionIndex()
        || !(block.getLastInstruction() instanceof SSAConditionalBranchInstruction branch)
        || cfg.getNormalSuccessors(block).size() != 2
        || !cfg.getNormalSuccessors(block).contains(successor)) return null;
    int condition;
    if (isZero(symbolTable, branch.getUse(1))) condition = branch.getUse(0);
    else if (isZero(symbolTable, branch.getUse(0))) condition = branch.getUse(1);
    else return null;
    ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
    if (target == null) return null;
    // `== 0` jumps where the condition is false; `!= 0` falls through there.
    if (branch.getOperator() == IConditionalBranchInstruction.Operator.EQ)
      return target.equals(successor) ? condition : null;
    if (branch.getOperator() == IConditionalBranchInstruction.Operator.NE)
      return target.equals(successor) ? null : condition;
    return null;
  }

  /** Whether a value is the constant {@code 0} or {@code False} a branch tests a condition with. */
  private static boolean isZero(SymbolTable symbolTable, int vn) {
    if (vn <= 0 || !symbolTable.isConstant(vn)) return false;
    Object value = symbolTable.getConstantValue(vn);
    return Boolean.FALSE.equals(value)
        || (value instanceof Number number && number.doubleValue() == 0);
  }

  /**
   * The tests a condition conjoins: an {@code and} lowers to a φ of its first test, brought by the
   * edge its own branch takes where it is false, and of the rest.
   *
   * @return The tests, or {@code null} when the condition is no conjunction of tests.
   */
  private static List<Test> conjuncts(
      SSACFG cfg, SymbolTable symbolTable, DefUse du, int condition, int depth) {
    if (condition <= 0 || depth > 8) return null;
    SSAInstruction def = du.getDef(condition);
    if (def instanceof SSAPhiInstruction phi) {
      if (phi.getNumberOfUses() != 2) return null;
      ISSABasicBlock block = null;
      for (ISSABasicBlock candidate : cfg)
        for (Iterator<SSAPhiInstruction> it = candidate.iteratePhis(); it.hasNext(); )
          if (it.next().getDef() == phi.getDef()) block = candidate;
      if (block == null) return null;
      List<ISSABasicBlock> preds = new ArrayList<>();
      for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(block); it.hasNext(); )
        preds.add(it.next());
      if (preds.size() != 2) return null;
      for (int first = 0; first < 2; first++) {
        // The first test's false edge reaches the merge either directly or through one block of its
        // own.
        Integer shortCircuited = falseCondition(cfg, symbolTable, preds.get(first), block);
        if (shortCircuited == null) {
          Iterator<ISSABasicBlock> into = cfg.getPredNodes(preds.get(first));
          if (!into.hasNext()) continue;
          ISSABasicBlock branchBlock = into.next();
          if (into.hasNext()) continue;
          shortCircuited = falseCondition(cfg, symbolTable, branchBlock, preds.get(first));
        }
        if (shortCircuited == null || shortCircuited != phi.getUse(first)) continue;
        List<Test> head = conjuncts(cfg, symbolTable, du, phi.getUse(first), depth + 1);
        List<Test> rest = conjuncts(cfg, symbolTable, du, phi.getUse(1 - first), depth + 1);
        if (head == null || rest == null) return null;
        List<Test> ret = new ArrayList<>(head);
        ret.addAll(rest);
        return ret;
      }
      return null;
    }
    if (def instanceof SSAUnaryOpInstruction not) {
      if (not.getOpcode() != IUnaryOpInstruction.Operator.NEG) return null;
      SSAInstruction negated = du.getDef(not.getUse(0));
      if (!(negated instanceof PythonInvokeInstruction)) return null;
      return List.of(new Test(negated, true));
    }
    if (def instanceof SSABinaryOpInstruction || def instanceof PythonInvokeInstruction)
      return List.of(new Test(def, false));
    return null;
  }

  /**
   * The dtype a test compares the subject's {@code dtype} attribute with.
   *
   * @return The dtype, or {@code null} when the test is no such comparison.
   */
  private static DType dtypeEquality(
      PropagationCallGraphBuilder builder, CGNode node, DefUse du, Test test, int subject) {
    if (!(test.instruction() instanceof SSABinaryOpInstruction binary)
        || binary.getOperator() != CAstBinaryOp.EQ) return null;
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    int constant;
    if (isDTypeRead(symbolTable, du, binary.getUse(0)) == subject) constant = binary.getUse(1);
    else if (isDTypeRead(symbolTable, du, binary.getUse(1)) == subject) constant = binary.getUse(0);
    else return null;
    return dtypeConstant(builder, node, du, constant);
  }

  /** The modules whose attributes name dtypes. */
  private static final Set<TypeReference> DTYPE_MODULES =
      Set.of(TensorFlowTypes.NUMPY_TYPE, TensorFlowTypes.TENSORFLOW_TYPE);

  /**
   * The dtype a value names, when it reads an attribute such as {@code float64} of the NumPy or
   * TensorFlow module.
   *
   * @return The dtype, or {@code null}.
   */
  private static DType dtypeConstant(
      PropagationCallGraphBuilder builder, CGNode node, DefUse du, int vn) {
    if (!(du.getDef(vn) instanceof AstPropertyRead read)) return null;
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    if (!symbolTable.isStringConstant(read.getMemberRef())) return null;
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    boolean any = false;
    for (InstanceKey module :
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, read.getObjectRef()))) {
      if (!DTYPE_MODULES.contains(module.concreteType().getReference())) return null;
      any = true;
    }
    if (!any) return null;
    DType dtype;
    try {
      dtype =
          DType.valueOf(symbolTable.getStringValue(read.getMemberRef()).toUpperCase(Locale.ROOT));
    } catch (IllegalArgumentException e) {
      return null;
    }
    return dtype == UNKNOWN ? null : dtype;
  }

  /** Whether an object passes every other test of one of the guards. */
  private static boolean passesOne(
      PythonSSAPropagationCallGraphBuilder builder,
      CGNode node,
      List<List<Test>> guards,
      InstanceKey object) {
    for (List<Test> tests : guards) {
      boolean passes = true;
      for (Test test : tests) {
        PythonInvokeInstruction call = (PythonInvokeInstruction) test.instruction();
        Truth truth = builder.isInstanceFor(node, call, object, (o, c) -> isArray(builder, o, c));
        if (truth == null) truth = builder.isTensorFor(node, call, object);
        if (truth == null) {
          passes = false;
          break;
        }
        if (test.negated()) truth = truth.not();
        if (truth != Truth.TRUE) {
          passes = false;
          break;
        }
      }
      if (passes) return true;
    }
    return false;
  }

  /** The Python containers and scalars, which carry no dtype of their own. */
  private static final Set<TypeReference> DTYPELESS =
      Set.of(
          PythonTypes.list,
          PythonTypes.tuple,
          PythonTypes.dict,
          PythonTypes.set,
          PythonTypes.string);

  /**
   * Whether an allocation is the object the analysis makes for a call of a tensor (<a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). A call of a value the analysis
   * may read as a function, such as a property's {@code self._x()} under an {@code
   * isinstance(self._x, types.FunctionType)} test it leaves undecided, reaches the tensor type's
   * own {@code do}, which allocates a generic {@code object} as for a class's instance. A tensor is
   * not callable, so at run time the call raises and the object stands for no value. Any other
   * generic {@code object}, such as a program class's instance, may stand for a value, so it is not
   * one of these.
   *
   * @param allocation The allocation.
   * @return {@code true} iff it is a generic {@code object} the tensor type's {@code do} allocates.
   */
  private static boolean isCallOfTensor(AllocationSiteInNode allocation) {
    return allocation.concreteType().getReference().equals(PythonTypes.object)
        && allocation
            .getNode()
            .getMethod()
            .getDeclaringClass()
            .getReference()
            .equals(TensorFlowTypes.TENSOR_TYPE);
  }

  /**
   * The dtype of the result of each summary that allocates its result untyped, by the summary (<a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). The analysis types no {@code
   * tf_sparse} sparse matrix, but {@code tf_sparse.eye} takes no dtype, and in {@code tf_sparse}
   * 0.0.17 builds its values as {@code tf.ones([num_rows], dtype=tf.float32)}, so its matrix is
   * float32.
   */
  private static final Map<String, DType> UNTYPED_RESULT_DTYPES =
      Map.of("Ltf_sparse/eye", DType.FLOAT32);

  /** Whether an object may carry a dtype. */
  private static boolean mayHold(
      PropagationCallGraphBuilder builder, InstanceKey object, DType dtype) {
    if (object instanceof ConstantKey<?> constant) {
      Object value = constant.getValue();
      if (value == null || value instanceof String) return false;
      // A number or bool converts as the dtype reads of a constant take it (wala/ML#1453,
      // wala/ML#1459).
      DType converted = PythonScalarDTypes.literalDType(value);
      return converted == null || dtype == converted;
    }
    if (object instanceof AllocationSiteInNode allocation) {
      if (DTYPELESS.contains(allocation.concreteType().getReference())) return false;
      if (isCallOfTensor(allocation)) return false;
      DType known =
          UNTYPED_RESULT_DTYPES.get(
              allocation.getNode().getMethod().getDeclaringClass().getName().toString());
      if (known != null) return dtype == known;
      TensorGenerator generator = generatorOf(builder, allocation);
      if (generator == null) return true;
      Set<DType> dtypes = TensorGenerator.memoizedDTypes(builder, generator);
      return dtypes == null || dtypes.contains(dtype) || dtypes.contains(UNKNOWN);
    }
    return true;
  }

  /**
   * Whether an array is an instance of {@code np.ndarray}, read from its shape once the analysis is
   * solved (<a href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). The NumPy summaries
   * allocate a scalar as an array too, of rank 0, so the guard validator decides an array only by
   * the op that makes it; an array whose every shape is of a known rank of one or more is no
   * scalar, whatever op made it, as {@code np.random.randn(5, 20)} or arithmetic over a matrix.
   *
   * @param builder The builder.
   * @param object The object.
   * @param classObject The class object it is tested against.
   * @return {@link Truth#TRUE} for such an array tested against {@code np.ndarray}, {@link
   *     Truth#BOTH} otherwise.
   */
  private static Truth isArray(
      PropagationCallGraphBuilder builder, InstanceKey object, InstanceKey classObject) {
    if (!IsInstanceOracle.isArrayClass(classObject)
        || !(object instanceof AllocationSiteInNode allocation)
        || !allocation.concreteType().getReference().equals(NumpyTypes.NDARRAY_TYPE)
        // What a summary returns as its argument is a tensor too (wala/ML#1526).
        || ReturnedArguments.of(builder).contains(object)) return Truth.BOTH;
    if (!Boolean.TRUE.equals(isMadeOfArrays(builder, allocation, false, new HashSet<>())))
      return Truth.BOTH;
    TensorGenerator generator = generatorOf(builder, allocation);
    if (generator == null) return Truth.BOTH;
    ShapeResult shapes = TensorGenerator.memoizedShapeResult(builder, generator);
    if (shapes.hasUnknown() || shapes.members().isEmpty()) return Truth.BOTH;
    for (List<Dimension<?>> shape : shapes.members())
      if (shape == null || shape.isEmpty()) return Truth.BOTH;
    return Truth.TRUE;
  }

  /** The types of the arrays arithmetic over which makes an array. */
  private static final Set<TypeReference> ARRAY_TYPES = arrayTypes();

  private static Set<TypeReference> arrayTypes() {
    Set<TypeReference> types = new HashSet<>(TensorFlowTypes.KERAS_DATASET_ARRAYS);
    types.add(NumpyTypes.NDARRAY_TYPE);
    return Set.copyOf(types);
  }

  /**
   * Whether an array is one at run time, as far as the objects it is made from tell (<a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>). An array a summary allocates,
   * outside the program's own code, is one. The analysis also allocates an array at a program's
   * arithmetic, element read or slice for each array operand or receiver, whatever the others are
   * (wala/ML#1009, wala/ML#916), but arithmetic beside a tensor makes a tensor, and so does a read
   * of what it makes. Such an array is one only when each operand is a constant, a Python number or
   * an array made of arrays, and the receiver an array made of arrays; an operand or receiver that
   * holds nothing may be a tensor the analysis does not see.
   *
   * @param builder The builder.
   * @param object The object.
   * @param operand Whether the object is an arithmetic operand, which may be a number.
   * @param walk The arrays already on the walk.
   * @return {@code true} or {@code false}, or {@code null} for an array already on the walk, which
   *     adds nothing to what the others say, as a loop's operand made from its own result.
   */
  private static Boolean isMadeOfArrays(
      PropagationCallGraphBuilder builder,
      InstanceKey object,
      boolean operand,
      Set<InstanceKey> walk) {
    if (operand && (object instanceof ConstantKey || isPythonScalarKey(object))) return true;
    if (!(object instanceof AllocationSiteInNode allocation)
        || !ARRAY_TYPES.contains(allocation.concreteType().getReference())) return false;
    CGNode node = allocation.getNode();
    if (!(node.getMethod() instanceof AstMethod)) return true;
    if (!walk.add(object)) return null;
    IR ir = node.getIR();
    if (ir == null) return false;
    int pc = allocation.getSite().getProgramCounter();
    SSAInstruction at = null;
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction != null && instruction.iIndex() == pc) at = instruction;
    List<Integer> sources;
    boolean arithmetic = at instanceof SSABinaryOpInstruction;
    if (arithmetic) sources = List.of(at.getUse(0), at.getUse(1));
    else if (at instanceof AstPropertyRead read) sources = List.of(read.getObjectRef());
    else if (at instanceof PythonInvokeInstruction call && call.getNumberOfUses() > 1)
      sources = List.of(call.getUse(1));
    else return false;
    SymbolTable symbolTable = ir.getSymbolTable();
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Boolean ret = null;
    for (int source : sources) {
      if (symbolTable.isConstant(source)) {
        if (arithmetic) continue;
        return false;
      }
      boolean holds = false;
      for (InstanceKey made :
          pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, source))) {
        holds = true;
        Boolean answer = isMadeOfArrays(builder, made, arithmetic, walk);
        if (Boolean.FALSE.equals(answer)) return false;
        if (answer != null) ret = true;
      }
      if (!holds) return false;
    }
    return ret;
  }

  /**
   * The generator of an allocation: the op's that allocates it, or, for the result of a binary
   * operator or a slice allocated at the instruction that makes it (wala/ML#1009, wala/ML#916), the
   * generator of that instruction's result, as delegation reads it (wala/ML#1053).
   *
   * @param builder The builder.
   * @param allocation The allocation.
   * @return The generator, or {@code null} for none.
   */
  private static TensorGenerator generatorOf(
      PropagationCallGraphBuilder builder, AllocationSiteInNode allocation) {
    TensorGenerator generator =
        TensorGenerator.createManualGenerator(allocation.getNode(), allocation, builder);
    if (generator != null) return generator;
    PointsToSetVariable source = TensorGenerator.sliceCallSource(builder, allocation);
    if (source == null) return null;
    try {
      return TensorGeneratorFactory.getGenerator(source, builder);
    } catch (IllegalArgumentException e) {
      return null;
    }
  }
}
