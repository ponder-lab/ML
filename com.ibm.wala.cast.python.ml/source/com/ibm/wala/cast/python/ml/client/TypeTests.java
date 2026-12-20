package com.ibm.wala.cast.python.ml.client;

import static com.ibm.wala.cast.python.util.Util.isClientOnlyKey;
import static com.ibm.wala.cast.python.util.Util.isPythonScalarKey;

import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder.Truth;
import com.ibm.wala.cast.python.ml.types.NumpyTypes;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.shrike.shrikeBT.IConditionalBranchInstruction;
import com.ibm.wala.shrike.shrikeBT.IUnaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.graph.dominators.Dominators;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.logging.Logger;

/**
 * Decides a type test, {@code isinstance(x, C)} or {@code tf.is_tensor(x)}, once the analysis is
 * solved, from the objects {@code x} may be (<a
 * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), so that a branch on it folds:
 * the test holds when every object passes it, and fails when none does.
 *
 * <p>Only the objects that reach the test count. A test of the same value on a branch every path to
 * this one takes, as an earlier {@code if} of a chain of {@code elif}s, rules out each object it
 * decides the other way, so the fall-through of a chain that catches each object in some arm is
 * never taken. An object the earlier test leaves undecided reaches this one.
 *
 * <p>Each object is decided by the guard validator, as the pointer analysis's guard reading decides
 * it, and where that leaves it undecided, by what the solved analysis tells: the type of a list,
 * tuple, dict or array, an array of a known rank of one or more made of arrays ({@link
 * DTypeGuards#isArray}), and, for a tensor test, an array made of arrays or a tensor made of
 * tensors by the program's own arithmetic or subscripts. An object a summary returns as its
 * argument ({@link ReturnedArguments}) is decided as a dense tensor too.
 *
 * <p>The reads the guard validator and the solved analysis add are made only of a value that takes
 * no value its points-to set does not hold. Of any other value, an {@code isinstance} test of a
 * list, tuple, dict or array class is decided by the objects' types alone, as before.
 */
final class TypeTests {

  private static final Logger LOGGER = Logger.getLogger(TypeTests.class.getName());

  /** The type the {@code isinstance} builtin's summary is declared on. */
  private static final String ISINSTANCE_BUILTIN_TYPE_NAME = "Lwala/builtin/isinstance";

  /**
   * The classes an {@code isinstance} test is decided against by the objects' types, by the type of
   * the class object: the {@code list}, {@code tuple} and {@code dict} builtins and NumPy's {@code
   * ndarray}, each to the type of its instances.
   */
  private static final Map<String, TypeReference> INSTANCE_TYPE_OF_CLASS =
      Map.of(
          "Lwala/builtin/list", PythonTypes.list,
          "Lwala/builtin/tuple", PythonTypes.tuple,
          "Lwala/builtin/dict", PythonTypes.dict,
          "Lnumpy/ndarray_constructor", NumpyTypes.NDARRAY_TYPE);

  /** How many allocations deep a read of what an array or a tensor is made of goes. */
  private static final int MAX_DEPTH = 8;

  /**
   * The operators whose result is a dense tensor when one operand is one and the other a dense
   * tensor, an array or a number: arithmetic and the order comparisons.
   */
  private static final Set<IBinaryOpInstruction.IOperator> TENSOR_OPERATORS =
      Set.of(
          IBinaryOpInstruction.Operator.ADD,
          IBinaryOpInstruction.Operator.SUB,
          IBinaryOpInstruction.Operator.MUL,
          IBinaryOpInstruction.Operator.DIV,
          CAstBinaryOp.LT,
          CAstBinaryOp.LE,
          CAstBinaryOp.GT,
          CAstBinaryOp.GE);

  /** The types of a dense tensor an op on the tensor oracle's list allocates. */
  private static final Set<TypeReference> DENSE_TENSOR_TYPES =
      Set.of(TensorFlowTypes.TENSOR_TYPE, TensorFlowTypes.VARIABLES_VARIABLE);

  /**
   * Per builder, the dominators of each node's IR the reads asked about. The values hold the
   * builder's nodes, which keep the weak key reachable, so {@link TensorGenerator#clearCaches}
   * removes the entry.
   */
  private static final Map<PropagationCallGraphBuilder, Map<CGNode, Dominators<ISSABasicBlock>>>
      DOMINATORS = Collections.synchronizedMap(new WeakHashMap<>());

  private TypeTests() {}

  /**
   * Drops a builder's memoized dominators.
   *
   * @param builder The builder.
   */
  static void clearCache(PropagationCallGraphBuilder builder) {
    DOMINATORS.remove(builder);
  }

  /** The kind of a type test. */
  private enum Kind {
    /** {@code isinstance(x, C)}. */
    INSTANCE,
    /** {@code tf.is_tensor(x)}. */
    TENSOR
  }

  /**
   * Resolves a type test to {@code 1} or {@code 0} when the objects that reach it decide it.
   *
   * @param builder The builder, whose analysis is solved.
   * @param node The node whose IR holds the call.
   * @param invoke The call.
   * @return {@code 1} or {@code 0}, or {@code null} when the call is no type test or the objects do
   *     not decide it.
   */
  static Integer resolve(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke) {
    Kind kind = kind(builder, node, invoke);
    if (kind == null) return null;
    int tested = invoke.getUse(1);
    // The isinstance fold reads the objects a value may be through its feasible φ arms
    // (wala/ML#746).
    Set<InstanceKey> objects = HashSetFactory.make();
    if (!TensorGenerator.feasibleObjects(builder, node, tested, objects) || objects.isEmpty())
      return null;
    boolean seen =
        !TensorGenerator.mayTakeUnseenValue(builder, node, tested, HashSetFactory.make());
    if (kind == Kind.TENSOR && !seen) return null;
    List<Pair<PythonInvokeInstruction, Truth>> earlier =
        seen ? earlierTests(builder, node, invoke, tested) : Collections.emptyList();
    Truth truth = Truth.NEITHER;
    int reaching = 0;
    for (InstanceKey object : objects) {
      // The object a call of a tensor makes stands for no value, since the call raises, so it takes
      // no arm of the test (wala/ML#1418).
      if (object instanceof AllocationSiteInNode allocation
          && DTypeGuards.isCallOfTensor(allocation)) continue;

      if (!reaches(builder, node, earlier, object)) continue;
      reaching++;
      Truth member =
          seen ? truth(builder, node, invoke, kind, object) : byType(builder, node, invoke, object);
      if (member == null || member == Truth.NEITHER) member = Truth.BOTH;
      truth = truth.or(member);
      if (truth == Truth.BOTH) break;
    }
    Integer outcome = truth == Truth.TRUE ? Integer.valueOf(1) : truth == Truth.FALSE ? 0 : null;
    int reached = reaching;
    LOGGER.fine(
        () ->
            "wala/ML#1053: the "
                + kind
                + " test at "
                + invoke.iIndex()
                + " in "
                + node.getMethod().getSignature()
                + " reads "
                + reached
                + " of "
                + objects.size()
                + " objects"
                + (earlier.isEmpty() ? "" : " past " + earlier.size() + " earlier tests")
                + ": "
                + outcome
                + ".");
    return outcome;
  }

  /**
   * The kind of type test a call is: a call of the {@code isinstance} builtin with two arguments,
   * or of a tensor test with one.
   *
   * @return The kind, or {@code null} for a call that is no type test.
   */
  private static Kind kind(
      PropagationCallGraphBuilder builder, CGNode node, PythonInvokeInstruction invoke) {
    int uses = invoke.getNumberOfUses();
    if (uses != 2 && uses != 3) return null;
    Set<CGNode> targets = builder.getCallGraph().getPossibleTargets(node, invoke.getCallSite());
    if (targets.isEmpty()) return null;
    String name = null;
    for (CGNode target : targets) {
      String targetName =
          target.getMethod().getDeclaringClass().getReference().getName().toString();
      if (name != null && !name.equals(targetName)) return null;
      name = targetName;
    }
    if (uses == 3 && ISINSTANCE_BUILTIN_TYPE_NAME.equals(name)) return Kind.INSTANCE;
    if (uses == 2
        && IsTensorOracle.IS_TENSOR_FUNCTION.equals(name)
        && invoke.getNumberOfKeywordParameters() == 0
        && invoke.firstStarredPosition() == -1) return Kind.TENSOR;
    return null;
  }

  /**
   * The type tests of a value on the branches every path to a call takes, each with the truth the
   * path takes it at: a test, possibly negated, that a branch's condition is, where exactly one of
   * the branch's edges leads to the call and that edge is the only way into its target.
   *
   * @param tested The value.
   * @return The tests and their truths, nearest first.
   */
  private static List<Pair<PythonInvokeInstruction, Truth>> earlierTests(
      PropagationCallGraphBuilder builder, CGNode node, SSAInstruction call, int tested) {
    IR ir = node.getIR();
    SSACFG cfg = ir.getControlFlowGraph();
    SymbolTable symbolTable = ir.getSymbolTable();
    DefUse du = node.getDU();
    Dominators<ISSABasicBlock> dominators = dominators(builder, node);
    List<Pair<PythonInvokeInstruction, Truth>> ret = new ArrayList<>();
    ISSABasicBlock current = cfg.getBlockForInstruction(call.iIndex());
    Set<ISSABasicBlock> visited = HashSetFactory.make();
    while (current != null && visited.add(current)) {
      ISSABasicBlock idom = dominators.getIdom(current);
      if (idom == null) break;
      ISSABasicBlock taken = null;
      int leading = 0;
      for (ISSABasicBlock successor : cfg.getNormalSuccessors(idom))
        if (dominators.isDominatedBy(current, successor)) {
          taken = successor;
          leading++;
        }
      if (leading == 1 && cfg.getPredNodeCount(taken) == 1) {
        Pair<PythonInvokeInstruction, Truth> test =
            testOnEdge(builder, node, cfg, symbolTable, du, idom, taken, tested);
        if (test != null) ret.add(test);
      }
      current = idom;
    }
    return ret;
  }

  /**
   * The type test of a value a block's branch takes the edge to a successor at, and the truth it
   * takes it at.
   *
   * @return The test and its truth, or {@code null} when the branch's condition is no such test.
   */
  private static Pair<PythonInvokeInstruction, Truth> testOnEdge(
      PropagationCallGraphBuilder builder,
      CGNode node,
      SSACFG cfg,
      SymbolTable symbolTable,
      DefUse du,
      ISSABasicBlock block,
      ISSABasicBlock successor,
      int tested) {
    if (block.getLastInstructionIndex() < 0
        || block.getLastInstructionIndex() < block.getFirstInstructionIndex()
        || !(block.getLastInstruction() instanceof SSAConditionalBranchInstruction branch)
        || cfg.getNormalSuccessors(block).size() != 2
        || !(branch.getOperator() instanceof IConditionalBranchInstruction.Operator operator))
      return null;
    int condition;
    if (isZero(symbolTable, branch.getUse(1))) condition = branch.getUse(0);
    else if (isZero(symbolTable, branch.getUse(0))) condition = branch.getUse(1);
    else return null;
    ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
    if (target == null) return null;
    // The branch jumps to its target where its comparison with zero holds: where the condition is
    // false for `==`, and true for `!=`.
    boolean holds;
    if (operator == IConditionalBranchInstruction.Operator.EQ) holds = false;
    else if (operator == IConditionalBranchInstruction.Operator.NE) holds = true;
    else return null;
    boolean truth = target.equals(successor) == holds;
    SSAInstruction def = du.getDef(condition);
    if (def instanceof SSAUnaryOpInstruction not
        && not.getOpcode() == IUnaryOpInstruction.Operator.NEG) {
      def = du.getDef(not.getUse(0));
      truth = !truth;
    }
    if (!(def instanceof PythonInvokeInstruction test)
        || test.getNumberOfUses() < 2
        || test.getUse(1) != tested
        || kind(builder, node, test) == null) return null;
    return Pair.make(test, Truth.of(truth));
  }

  /** Whether a value is the constant {@code 0} or {@code False} a branch tests a condition with. */
  private static boolean isZero(SymbolTable symbolTable, int vn) {
    if (vn <= 0 || !symbolTable.isConstant(vn)) return false;
    Object value = symbolTable.getConstantValue(vn);
    return Boolean.FALSE.equals(value)
        || (value instanceof Number number && number.doubleValue() == 0);
  }

  /** The dominators of a node's IR, memoized per builder. */
  private static Dominators<ISSABasicBlock> dominators(
      PropagationCallGraphBuilder builder, CGNode node) {
    Map<CGNode, Dominators<ISSABasicBlock>> byNode =
        DOMINATORS.computeIfAbsent(
            builder, b -> Collections.synchronizedMap(HashMapFactory.make()));
    return byNode.computeIfAbsent(
        node,
        n -> {
          SSACFG cfg = n.getIR().getControlFlowGraph();
          return Dominators.make(cfg, cfg.entry());
        });
  }

  /** Whether an object may take each earlier test at the truth the path takes it at. */
  private static boolean reaches(
      PropagationCallGraphBuilder builder,
      CGNode node,
      List<Pair<PythonInvokeInstruction, Truth>> earlier,
      InstanceKey object) {
    for (Pair<PythonInvokeInstruction, Truth> test : earlier) {
      Kind kind = kind(builder, node, test.fst);
      Truth truth = kind == null ? null : truth(builder, node, test.fst, kind, object);
      if (truth == Truth.TRUE || truth == Truth.FALSE) if (truth != test.snd) return false;
    }
    return true;
  }

  /**
   * Whether one object passes a type test.
   *
   * @return The truth, {@link Truth#BOTH} when it is not decided.
   */
  private static Truth truth(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonInvokeInstruction test,
      Kind kind,
      InstanceKey object) {
    boolean returned = ReturnedArguments.of(builder).contains(object);
    PythonSSAPropagationCallGraphBuilder python =
        builder instanceof PythonSSAPropagationCallGraphBuilder p ? p : null;
    Truth ret;
    if (kind == Kind.TENSOR) {
      // The tensor oracle reads an array as no tensor, but the analysis allocates an array at
      // arithmetic beside a tensor for its array operand, though the result is a tensor, so what
      // it is made of decides such an array.
      if (isMadeByProgram(object, NumpyTypes.NDARRAY_TYPE))
        ret = returned ? Truth.BOTH : isTensorByMaking(builder, object);
      else {
        ret = python == null ? null : python.isTensorFor(node, test, object);
        if (ret == null) ret = IsTensorOracle.isTensor(object);
        if (ret == Truth.BOTH && !returned) ret = isTensorByMaking(builder, object);
      }
      // A summary that returns its argument stands for an op that makes a tensor of it
      // (wala/ML#1526).
      return returned ? ret.or(Truth.TRUE) : ret;
    }
    ret =
        python == null
            ? null
            : python.isInstanceFor(
                node,
                test,
                object,
                (o, c) -> returned ? Truth.BOTH : isInstanceUndecided(builder, o, c));
    if (ret == null) ret = byType(builder, node, test, object);
    if (ret == null) ret = Truth.BOTH;
    // No class this decides is a dense tensor's (wala/ML#1526).
    return returned ? ret.or(Truth.FALSE) : ret;
  }

  /**
   * Whether an object is an instance of a class the guard validator leaves undecided for it: by its
   * type, as a dense tensor the program's own code makes, or for an array, by its rank and what it
   * is made of.
   */
  private static Truth isInstanceUndecided(
      PropagationCallGraphBuilder builder, InstanceKey object, InstanceKey classObject) {
    Truth ret = isInstanceByType(object, classObject);
    if (ret != Truth.BOTH) return ret;
    TypeReference instanceType =
        INSTANCE_TYPE_OF_CLASS.get(classObject.concreteType().getReference().getName().toString());
    // A dense tensor is no list, tuple, dict or array, and arithmetic over arrays, tensors and
    // numbers makes none of the first three.
    if (instanceType != null
        && (isTensorByMaking(builder, object) == Truth.TRUE
            || (!instanceType.equals(NumpyTypes.NDARRAY_TYPE)
                && isArithmeticOverArraysAndTensors(builder, object)))) return Truth.FALSE;
    return DTypeGuards.isArray(builder, object, classObject);
  }

  /**
   * Whether an object the program's own code allocates is made by arithmetic or an order comparison
   * of which each operand is a dense tensor, an array or a number, which makes an array, a tensor
   * or a number.
   */
  private static boolean isArithmeticOverArraysAndTensors(
      PropagationCallGraphBuilder builder, InstanceKey object) {
    if (!(object instanceof AllocationSiteInNode allocation)
        || !(allocation.getNode().getMethod() instanceof AstMethod)) return false;
    CGNode node = allocation.getNode();
    SSAInstruction at = instructionAt(allocation);
    return at instanceof SSABinaryOpInstruction binary
        && TENSOR_OPERATORS.contains(binary.getOperator())
        && holdsOnly(builder, node, binary.getUse(0), HashSetFactory.make(), 0, true)
        && holdsOnly(builder, node, binary.getUse(1), HashSetFactory.make(), 0, true);
  }

  /**
   * Whether an object is an allocation of a type in the program's own code.
   *
   * @param object The object.
   * @param type The type.
   * @return {@code true} iff it is.
   */
  private static boolean isMadeByProgram(InstanceKey object, TypeReference type) {
    return object instanceof AllocationSiteInNode allocation
        && allocation.getNode().getMethod() instanceof AstMethod
        && allocation.concreteType().getReference().equals(type);
  }

  /**
   * The instruction an allocation in the program's own code is made at.
   *
   * @return The instruction, or {@code null} when there is none.
   */
  private static SSAInstruction instructionAt(AllocationSiteInNode allocation) {
    IR ir = allocation.getNode().getIR();
    if (ir == null) return null;
    int pc = allocation.getSite().getProgramCounter();
    for (SSAInstruction instruction : ir.getInstructions())
      if (instruction != null && instruction.iIndex() == pc) return instruction;
    return null;
  }

  /**
   * Whether an object passes an {@code isinstance} test of one class of {@link
   * #INSTANCE_TYPE_OF_CLASS}, by its type alone, as the fold read it before the guard validator's
   * answers did (wala/ML#1053), with an object a summary returns as its argument decided as a dense
   * tensor too (wala/ML#1526).
   *
   * @return The truth, or {@code null} when the test's class is not one such class.
   */
  private static Truth byType(
      PropagationCallGraphBuilder builder,
      CGNode node,
      PythonInvokeInstruction test,
      InstanceKey object) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    InstanceKey classObject = null;
    for (InstanceKey key :
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, test.getUse(2)))) {
      if (isClientOnlyKey(key)) continue;
      if (classObject != null) return null;
      classObject = key;
    }
    if (classObject == null
        || !INSTANCE_TYPE_OF_CLASS.containsKey(
            classObject.concreteType().getReference().getName().toString())) return null;
    Truth ret = isInstanceByType(object, classObject);
    return ReturnedArguments.of(builder).contains(object) ? ret.or(Truth.FALSE) : ret;
  }

  /**
   * Whether an object is an instance of a class of {@link #INSTANCE_TYPE_OF_CLASS} by its type: a
   * constant or a Python scalar is not, a list, tuple, dict or array is of its own type's class,
   * and an array is an {@code ndarray} only when an op that always returns one made it, since the
   * NumPy summaries allocate a scalar as an array too (wala/ML#1445).
   *
   * @return The truth, {@link Truth#BOTH} for another class or object.
   */
  private static Truth isInstanceByType(InstanceKey object, InstanceKey classObject) {
    TypeReference instanceType =
        INSTANCE_TYPE_OF_CLASS.get(classObject.concreteType().getReference().getName().toString());
    if (instanceType == null) return Truth.BOTH;
    if (object instanceof ConstantKey || isPythonScalarKey(object)) return Truth.FALSE;
    TypeReference type = object.concreteType().getReference();
    if (!INSTANCE_TYPE_OF_CLASS.containsValue(type)) return Truth.BOTH;
    if (instanceType.equals(NumpyTypes.NDARRAY_TYPE)
        && NumpyTypes.NDARRAY_TYPE.equals(type)
        && !(object instanceof AllocationSiteInNode site
            && IsInstanceOracle.isAlwaysArrayOp(
                site.getNode().getMethod().getDeclaringClass().getName().toString())))
      return Truth.BOTH;
    return Truth.of(instanceType.equals(type));
  }

  /**
   * Whether an object the program's own arithmetic or subscripts make is a tensor, by what it is
   * made of: an array made of arrays and numbers is none ({@link DTypeGuards#isMadeOfArrays}), and
   * an array or a tensor made as a dense tensor is one ({@link #isMadeAsDenseTensor}), as the
   * analysis allocates an array at arithmetic beside a tensor for its array operand, though the
   * result is a tensor.
   *
   * @return The truth, {@link Truth#BOTH} for any other object.
   */
  private static Truth isTensorByMaking(PropagationCallGraphBuilder builder, InstanceKey object) {
    if (!(object instanceof AllocationSiteInNode allocation)
        || !(allocation.getNode().getMethod() instanceof AstMethod)) return Truth.BOTH;
    TypeReference type = allocation.concreteType().getReference();
    if (type.equals(NumpyTypes.NDARRAY_TYPE)
        && Boolean.TRUE.equals(
            DTypeGuards.isMadeOfArrays(builder, allocation, false, HashSetFactory.make())))
      return Truth.FALSE;
    if ((type.equals(NumpyTypes.NDARRAY_TYPE) || type.equals(TensorFlowTypes.TENSOR_TYPE))
        && isMadeAsDenseTensor(builder, allocation, HashSetFactory.make(), 0)) return Truth.TRUE;
    return Truth.BOTH;
  }

  /**
   * Whether an object the program's own code allocates is a dense tensor at run time, by the
   * instruction that makes it: arithmetic or an order comparison of which one operand is a dense
   * tensor and the other a dense tensor, an array or a number, since a tensor's operator converts
   * an array or a number and NumPy defers to it; or an element read or a slice of a dense tensor.
   * An operand of another kind, such as an object whose class defines the operator, may make
   * anything, and {@code ==} and {@code !=} are also how the front end lowers {@code is} and {@code
   * is not}, which make a bool.
   *
   * @param walk The allocations already on the walk.
   * @param depth How deep the walk is.
   */
  private static boolean isMadeAsDenseTensor(
      PropagationCallGraphBuilder builder,
      AllocationSiteInNode allocation,
      Set<InstanceKey> walk,
      int depth) {
    if (depth > MAX_DEPTH || !walk.add(allocation)) return false;
    CGNode node = allocation.getNode();
    SSAInstruction at = instructionAt(allocation);
    if (at instanceof SSABinaryOpInstruction binary
        && TENSOR_OPERATORS.contains(binary.getOperator())) {
      int left = binary.getUse(0);
      int right = binary.getUse(1);
      return (holdsOnly(builder, node, left, walk, depth, false)
              && holdsOnly(builder, node, right, walk, depth, true))
          || (holdsOnly(builder, node, right, walk, depth, false)
              && holdsOnly(builder, node, left, walk, depth, true));
    }
    // A slice, `t[i:j]`, which the front end lowers to a call of the slice builtin on the receiver.
    if (at instanceof PythonInvokeInstruction call && call.getNumberOfUses() > 1) {
      for (CGNode callee : builder.getCallGraph().getPossibleTargets(node, call.getCallSite()))
        if (!callee
            .getMethod()
            .getDeclaringClass()
            .getReference()
            .equals(PythonTypes.SLICE_BUILTIN)) return false;
      return !builder.getCallGraph().getPossibleTargets(node, call.getCallSite()).isEmpty()
          && holdsOnly(builder, node, call.getUse(1), walk, depth, false);
    }
    // An element read, `t[i]`, and not an attribute, `t.shape`.
    if (at instanceof AstPropertyRead read) {
      SymbolTable symbolTable = node.getIR().getSymbolTable();
      int member = read.getMemberRef();
      return !(symbolTable.isConstant(member)
              && symbolTable.getConstantValue(member) instanceof String)
          && holdsOnly(builder, node, read.getObjectRef(), walk, depth, false);
    }
    return false;
  }

  /**
   * Whether a value holds only dense tensors, or, where an operand beside one may be an array or a
   * number too, only dense tensors, arrays and numbers.
   *
   * @param operand Whether the value may hold arrays and numbers too.
   * @return Whether it holds at least one object and only such objects.
   */
  private static boolean holdsOnly(
      PropagationCallGraphBuilder builder,
      CGNode node,
      int vn,
      Set<InstanceKey> walk,
      int depth,
      boolean operand) {
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    boolean any = false;
    for (InstanceKey object :
        pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))) {
      any = true;
      TypeReference type = object.concreteType().getReference();
      boolean dense =
          (DENSE_TENSOR_TYPES.contains(type) && IsTensorOracle.isTensor(object) == Truth.TRUE)
              || (object instanceof AllocationSiteInNode site
                  && site.getNode().getMethod() instanceof AstMethod
                  && (type.equals(TensorFlowTypes.TENSOR_TYPE)
                      || type.equals(NumpyTypes.NDARRAY_TYPE))
                  && isMadeAsDenseTensor(builder, site, walk, depth + 1));
      if (dense) continue;
      if (operand
          && (type.equals(NumpyTypes.NDARRAY_TYPE)
              || isPythonScalarKey(object)
              || (object instanceof ConstantKey<?> constant
                  && (constant.getValue() instanceof Number
                      || constant.getValue() instanceof Boolean)))) continue;
      return false;
    }
    return any;
  }
}
