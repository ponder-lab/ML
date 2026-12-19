package com.ibm.wala.cast.python.ml.client;

import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.logging.Logger;

/**
 * The objects a TensorFlow summary that returns one of its arguments may return (<a
 * href="https://github.com/wala/ML/issues/1526">wala/ML#1526</a>). Such a summary, as the shared
 * {@code pass_through} body of {@code tf.math.lgamma} and many other ops, stands for an op that
 * makes a tensor of its argument by returning the argument itself. A type test of the op's result
 * then reads the argument's object, such as a NumPy array or a Python number, where the program
 * holds a tensor, so such an object is tested as itself and as a dense tensor both.
 *
 * <p>Every object such a summary returns counts, whatever op it stands for, as a summary does not
 * say whether its op makes a tensor of the argument (<a
 * href="https://github.com/wala/ML/issues/1530">wala/ML#1530</a>). The summary of {@code tf.map_fn}
 * returns its {@code elems} where the op returns what its function makes of them, which may be a
 * tensor whatever {@code elems} is, and a summary of a method may return its receiver, as a Keras
 * constructor's returns the instance it builds. So an object no op makes a tensor of, such as a
 * dict {@code parse_single_example} returns or a decorated function, is tested as a dense tensor
 * too. That is sound, but a test the analysis decides for the object, such as a dict's {@code
 * isinstance(d, dict)}, takes both arms.
 *
 * <p>The objects are read off the call graph and the points-to sets as a solve leaves them, so the
 * guard validator reads them again at the start of each round of its checks.
 */
final class ReturnedArguments {

  private static final Logger LOGGER = Logger.getLogger(ReturnedArguments.class.getName());

  /** The prefix of the names of the TensorFlow summaries' classes. */
  private static final String TENSORFLOW_PREFIX = "Ltensorflow/";

  /** The builder. */
  private final PropagationCallGraphBuilder builder;

  /** The parameters each summary returns, by its method. */
  private final Map<IMethod, List<Integer>> returnedParameters = HashMapFactory.make();

  /** The objects, as the last update read them. */
  private Set<InstanceKey> objects = Collections.emptySet();

  /**
   * The objects of each builder's analysis. The guard validator updates them at the start of each
   * round of its checks, so a read once the analysis is solved finds those of its last solve. The
   * values hold the builder's objects, which keep the weak key reachable, so {@link
   * TensorGenerator#clearCaches} removes the entry.
   */
  private static final Map<PropagationCallGraphBuilder, ReturnedArguments> OF_BUILDER =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * The objects of a builder's analysis, read off it as it stands when there are none yet.
   *
   * @param builder The builder.
   * @return The objects.
   */
  static ReturnedArguments of(PropagationCallGraphBuilder builder) {
    synchronized (OF_BUILDER) {
      ReturnedArguments ret = OF_BUILDER.get(builder);
      if (ret == null) {
        ret = new ReturnedArguments(builder);
        ret.update();
        OF_BUILDER.put(builder, ret);
      }
      return ret;
    }
  }

  /**
   * Whether the objects of a builder's analysis hold an object, as their last update read them,
   * without reading them when there are none yet, as the guard validator asks during a solve.
   *
   * @param builder The builder.
   * @param object The object.
   * @return {@code true} iff they hold it.
   */
  static boolean holds(PropagationCallGraphBuilder builder, InstanceKey object) {
    ReturnedArguments ret = OF_BUILDER.get(builder);
    return ret != null && ret.contains(object);
  }

  /**
   * Drops a builder's objects.
   *
   * @param builder The builder.
   */
  static void clearCache(PropagationCallGraphBuilder builder) {
    OF_BUILDER.remove(builder);
  }

  /**
   * Makes the objects of a builder's analysis, none until the first update.
   *
   * @param builder The builder.
   */
  private ReturnedArguments(PropagationCallGraphBuilder builder) {
    this.builder = builder;
  }

  /** Reads the objects again, off the call graph and the points-to sets as they stand. */
  void update() {
    Set<InstanceKey> ret = HashSetFactory.make();
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    for (CGNode node : builder.getCallGraph())
      for (int vn : returnedParameters(node))
        for (InstanceKey object :
            pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, vn))) ret.add(object);
    if (ret.size() != objects.size())
      LOGGER.fine(() -> "wala/ML#1526: summaries return " + ret.size() + " argument objects.");
    objects = ret;
  }

  /**
   * Whether a summary that returns one of its arguments may return an object.
   *
   * @param object The object.
   * @return {@code true} iff it may, as the last update read it.
   */
  boolean contains(InstanceKey object) {
    return objects.contains(object);
  }

  /**
   * The parameters a node's summary returns: those of a TensorFlow summary's returns that are its
   * parameters other than the first. The first is the function object, or the receiver of a method
   * whose summary names no function object. The receiver of a method whose summary does, as a Keras
   * method's does, is among them.
   *
   * @param node The node.
   * @return The parameters' value numbers, empty for a node of the program's own code.
   */
  private List<Integer> returnedParameters(CGNode node) {
    IMethod method = node.getMethod();
    if (method instanceof AstMethod
        || !method.getDeclaringClass().getName().toString().startsWith(TENSORFLOW_PREFIX))
      return Collections.emptyList();
    return returnedParameters.computeIfAbsent(
        method,
        m -> {
          IR ir = node.getIR();
          if (ir == null || ir.getNumberOfParameters() < 2) return Collections.emptyList();
          Set<Integer> parameters = HashSetFactory.make();
          for (int i = 1; i < ir.getNumberOfParameters(); i++) parameters.add(ir.getParameter(i));
          List<Integer> ret = new ArrayList<>();
          for (SSAInstruction instruction : ir.getInstructions())
            if (instruction instanceof SSAReturnInstruction returned
                && !returned.returnsVoid()
                && parameters.contains(returned.getResult())
                && !ret.contains(returned.getResult())) ret.add(returned.getResult());
          return ret;
        });
  }
}
