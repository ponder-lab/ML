package com.ibm.wala.cast.python.util;

import static com.google.common.collect.Iterables.concat;
import static com.google.common.io.Files.getNameWithoutExtension;
import static com.ibm.wala.cast.python.types.PythonTypes.ARTIFICIAL_SUFFIX_FOR_TRAMPOLINED_SYNTHETIC_CLASSES;
import static com.ibm.wala.cast.python.types.PythonTypes.CAST_DYNAMIC_ANNOTATION;
import static com.ibm.wala.cast.python.types.PythonTypes.CLASS_METHOD;
import static com.ibm.wala.types.annotations.Annotation.make;
import static java.util.Collections.emptyList;
import static java.util.stream.Collectors.toList;

import com.ibm.wala.cast.ipa.callgraph.ScopeMappingInstanceKeys.ScopeMappingInstanceKey;
import com.ibm.wala.cast.python.ipa.callgraph.PytestEntrypointBuilder;
import com.ibm.wala.cast.python.ipa.summaries.PythonConstructorFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonInstanceMethodTrampoline;
import com.ibm.wala.cast.python.ssa.PythonBinaryOpInstruction;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.tree.CAstAnnotation;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.Entrypoint;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.ReturnValueKey;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.intset.OrdinalSet;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Predicate;
import java.util.function.Supplier;
import java.util.logging.Logger;
import java.util.stream.Collectors;

public class Util {

  /**
   * Returns the PYTHONPATH entry a file is named against: the most specific entry that contains it.
   * Entries may nest (a project root and its {@code src} folder, say), and the inner entry is the
   * one that makes the file importable by the name its package's own imports use, so a file under
   * both is named relative to the inner one. Naming it against whichever entry came first named a
   * {@code src} layout's package {@code src/pkg/...} under a root-first path, which its {@code
   * import pkg} statements never reach (wala/ML#984). Containment is by path component, so an entry
   * {@code a/src} does not contain {@code a/srcx/m.py}. A package imported through the outer entry
   * instead ({@code import src.pkg}) is a different module in Python too, and is deliberately left
   * unbound when the inner entry is also on the path.
   *
   * @param pythonPath The PYTHONPATH entries, as absolute paths.
   * @param file The file's absolute path.
   * @return The deepest entry containing the file, or empty when none does.
   */
  public static Optional<Path> getNamingPathEntry(List<Path> pythonPath, Path file) {
    Path ret = null;
    for (Path entry : pythonPath)
      if (file.startsWith(entry) && (ret == null || entry.getNameCount() > ret.getNameCount()))
        ret = entry;
    return Optional.ofNullable(ret);
  }

  private static final Logger LOGGER = Logger.getLogger(Util.class.getName());

  /** Key used to map annotations (decorators) to names. */
  public static final String DYNAMIC_ANNOTATION_KEY = "dynamicAnnotation";

  /**
   * Retrieves the value number of the receiver object for a method call.
   *
   * @param node The call graph node containing the instruction.
   * @param call The invocation instruction.
   * @return The value number of the receiver, or -1 if not found.
   */
  public static int getReceiverValueNumber(CGNode node, PythonInvokeInstruction call) {
    int funcVn = call.getUse(0);
    SSAInstruction funcDef = node.getDU().getDef(funcVn);
    if (funcDef instanceof SSAGetInstruction) {
      return ((SSAGetInstruction) funcDef).getRef();
    } else if (funcDef instanceof PythonPropertyRead) {
      return ((PythonPropertyRead) funcDef).getObjectRef();
    }
    return -1;
  }

  /**
   * Finds the value number of the definition corresponding to the given allocation site in the
   * given call graph node.
   *
   * @param node The call graph node to search.
   * @param asin The allocation site in question.
   * @return The value number of the definition, or -1 if not found.
   */
  public static int findDefinition(CGNode node, AllocationSiteInNode asin) {
    if (node.getIR() == null) return -1;
    int sitePC = asin.getSite().getProgramCounter();
    for (SSAInstruction inst : node.getIR().getInstructions()) {
      if (inst == null) continue;
      if (inst instanceof SSANewInstruction) {
        SSANewInstruction newInst = (SSANewInstruction) inst;
        if (newInst.getNewSite().equals(asin.getSite())) {
          return newInst.getDef();
        }
      } else if (inst instanceof PythonBinaryOpInstruction && inst.iIndex() == sitePC) {
        // wala/ML#398: PythonBinaryOpInstruction synthesises a per-instruction allocation site
        // keyed by iIndex so the PA can track binop results. Recognise that site here so shape
        // inference can delegate to ElementWiseOperation via the defining SSA instruction.
        return inst.getDef();
      }
    }
    return -1;
  }

  /** Name of the annotation (decorator) that marks methods as static. */
  public static final String STATIC_METHOD_ANNOTATION_NAME = "staticmethod";

  /** The name of the decorator that makes a method a property getter (wala/ML#993). */
  public static final String PROPERTY_ANNOTATION_NAME = "property";

  /** Name of the annotation (decorator) that marks methods as a class method. */
  public static final String CLASS_METHOD_ANNOTATION_NAME = "classmethod";

  /** All Python files must have this extension. */
  public static final String PYTHON_FILE_EXTENSION = "py";

  /**
   * The Python standard module initialization file. These <a href="https://bit.ly/4as7ELJ">files
   * are required to make Python treat directories containing the file as packages (unless using a
   * namespace package, a relatively advanced feature)</a>.
   */
  public static final String MODULE_INITIALIZATION_FILENAME = "__init__." + PYTHON_FILE_EXTENSION;

  /** Name of the Python initialization file without the extension. */
  public static final String MODULE_INITIALIZATION_ENTITY_NAME =
      getNameWithoutExtension(MODULE_INITIALIZATION_FILENAME);

  public static final String IMPORT_WILDCARD_CHARACTER = "*";

  /**
   * System property that, when {@code true}, echoes the plain-import binding-decision trace (<a
   * href="https://github.com/wala/ML/issues/687">wala/ML#687</a>) to {@link System#err} in addition
   * to the FINE log. Embedding runtimes such as a Tycho-surefire OSGi harness preempt {@code
   * java.util.logging} configuration, making the FINE channel unobservable exactly where the
   * binding divergence manifests; stderr survives those harnesses.
   */
  public static final String IMPORT_BINDING_TRACE_PROPERTY = "wala.ml.import.binding.trace";

  /**
   * Emits the given import-binding trace message to {@link System#err} when {@link
   * #IMPORT_BINDING_TRACE_PROPERTY} is set to {@code true}, and to the FINE log unconditionally.
   * The message text is shared between the two channels so the wala/ML#687 grep recipe applies to
   * either.
   *
   * @param logger The logger of the emitting class, so the FINE line carries its source.
   * @param message Supplier of the trace message; evaluated only if a channel consumes it.
   */
  public static void traceImportBinding(Logger logger, Supplier<String> message) {
    if (Boolean.getBoolean(IMPORT_BINDING_TRACE_PROPERTY)) {
      String text = message.get();
      System.err.println(text);
      logger.fine(text);
    } else logger.fine(message);
  }

  /**
   * Add Pytest entrypoints to the given {@link PropagationCallGraphBuilder}.
   *
   * @param callGraphBuilder The {@link PropagationCallGraphBuilder} for which to add Pytest
   *     entrypoints.
   */
  public static void addPytestEntrypoints(PropagationCallGraphBuilder callGraphBuilder) {
    Iterable<? extends Entrypoint> defaultEntrypoints =
        callGraphBuilder.getOptions().getEntrypoints();

    Iterable<Entrypoint> pytestEntrypoints =
        new PytestEntrypointBuilder().createEntrypoints(callGraphBuilder.getClassHierarchy());

    Iterable<Entrypoint> entrypoints = concat(defaultEntrypoints, pytestEntrypoints);

    callGraphBuilder.getOptions().setEntrypoints(entrypoints);

    for (Entrypoint ep : callGraphBuilder.getOptions().getEntrypoints())
      LOGGER.info(() -> "Using entrypoint: " + ep.getMethod().getDeclaringClass().getName() + ".");
  }

  /**
   * Get a {@link List} of {@link File}s corresponding to the sequence of paths represented by the
   * given {@link String}. The paths are separated by a colon.
   *
   * @param pathSequence A colon-seperated list of paths.
   * @return A {@link List} of {@link File}s constructed from the given path sequence.
   */
  public static List<File> getPathFiles(String pathSequence) {
    if (pathSequence == null || pathSequence.isEmpty() || pathSequence.isBlank())
      return emptyList();
    return Arrays.asList(pathSequence.split(":")).stream().map(File::new).collect(toList());
  }

  public static String removeFileProtocolFromPath(String path) {
    return path.replaceFirst("file:.*!/", "");
  }

  /**
   * Returns a {@link Collection} of annotation (decorator) names as {@link String}s from the given
   * {@link Collection} of {@link CAstAnnotation}s. The decorator names may be dot (.)-separated.
   *
   * @param annotations A {@link Collection} of {@link CAstAnnotation} for which to stream
   *     annotation (decorator) names.
   * @return A {@link Collection} of names as {@link String}s corresponding to the given annotations
   *     (decorators).
   * @implNote The decorator names may not be fully-qualified. They are returned here as they are
   *     presented in the CAst.
   */
  public static Collection<String> getNames(Collection<CAstAnnotation> annotations) {
    if (annotations == null) return emptyList();
    return annotations.stream().map(Util::getName).flatMap(Optional::stream).toList();
  }

  public static Optional<String> getName(CAstAnnotation annotation) {
    if (annotation.getType().equals(CAST_DYNAMIC_ANNOTATION)) {
      CAstNode node = (CAstNode) annotation.getArguments().get(DYNAMIC_ANNOTATION_KEY);
      List<String> decoratorSegments = getDecoratorSegments(node.getChild(0));
      String decoratorName = decoratorSegments.stream().collect(Collectors.joining("."));
      return Optional.of(decoratorName);
    }

    return Optional.empty();
  }

  private static List<String> getDecoratorSegments(CAstNode node) {
    List<String> ret = new ArrayList<>();

    if (node != null) {
      List<CAstNode> children = node.getChildren();

      for (CAstNode child : children) {
        List<String> childDecoratorSegments = getDecoratorSegments(child);
        ret.addAll(childDecoratorSegments);
      }

      Object value = node.getValue();

      if (value != null && value instanceof String) ret.add((String) value);
    }

    return ret;
  }

  /**
   * A decorator application with its mined argument names: the (possibly dotted) decorator name
   * and, per positional argument in call order, the argument's dotted name, {@code "None"} for the
   * {@code None} constant, or {@link #UNMINEABLE_DECORATOR_ARGUMENT} for anything else. A bare
   * decorator yields an entry with an empty argument list: the front end normalizes bare
   * application to a zero-argument call node in the CAst, so {@code @dec} and {@code @dec()} are
   * indistinguishable here (observed on the Python 3 front end; nothing downstream depends on the
   * difference, since decoration is not applied in IR at all).
   *
   * @param name The decorator's (possibly dotted) name, as {@link #getName(CAstAnnotation)} mines
   *     it.
   * @param argumentNames The mined argument names, in call order, one entry per positional
   *     argument; empty for a bare or zero-argument application.
   */
  public record DecoratorCall(String name, List<String> argumentNames) {}

  /**
   * The per-argument marker for a decorator argument that has no minable name: a call expression, a
   * non-{@code None} literal, a keyword argument, or a starred unpack. Deliberately not a legal
   * Python identifier, so it cannot collide with a real name, and deliberately present rather than
   * skipped, so a consumer sees the argument COUNT the program has: an argument that silently
   * vanished would let a consumer bind the remaining names to the wrong positions (the wala/ML#868
   * concern one step over).
   */
  public static final String UNMINEABLE_DECORATOR_ARGUMENT = "<unmineable>";

  /**
   * Mines the decorators from the given annotations with their argument names (wala/ML#868): each
   * decorator yields a {@link DecoratorCall} with the decorator's name and its per-argument mined
   * names. The CAst already carries every decorator's full expression under {@link
   * #DYNAMIC_ANNOTATION_KEY}; {@link #getName(CAstAnnotation)} mines only the callee's name
   * segments, and this is its argument-side sibling. Only name-shaped arguments (identifiers,
   * dotted attributes) and the {@code None} constant mine to names; every other argument form
   * yields {@link #UNMINEABLE_DECORATOR_ARGUMENT} in its position.
   *
   * @param annotations The {@link CAstAnnotation}s of a function entity, as the parser recorded
   *     them.
   * @return The decorator applications in declaration order; empty when there are none.
   */
  public static List<DecoratorCall> getDecoratorCalls(Collection<CAstAnnotation> annotations) {
    if (annotations == null) return emptyList();

    List<DecoratorCall> ret = new ArrayList<>();

    for (CAstAnnotation annotation : annotations) {
      if (!annotation.getType().equals(CAST_DYNAMIC_ANNOTATION)) continue;

      CAstNode node = (CAstNode) annotation.getArguments().get(DYNAMIC_ANNOTATION_KEY);
      if (node == null || node.getKind() != CAstNode.CALL) continue;

      Optional<String> name = getName(annotation);
      if (name.isEmpty()) continue;

      // The CALL node's children are the callee expression, the empty receiver slot, and then the
      // arguments; keyword and starred arguments arrive as ARRAY_LITERAL wrappers and mine to the
      // unmineable marker.
      List<String> argumentNames = new ArrayList<>();
      for (int i = 2; i < node.getChildCount(); i++)
        argumentNames.add(mineDecoratorArgumentName(node.getChild(i)));

      ret.add(new DecoratorCall(name.get(), List.copyOf(argumentNames)));
    }

    return ret;
  }

  /**
   * Mines one decorator argument's name: an identifier's name, a dotted attribute chain joined with
   * {@code "."}, {@code "None"} for the {@code None} constant, and {@link
   * #UNMINEABLE_DECORATOR_ARGUMENT} for every other form.
   *
   * @param argument The argument's CAst expression.
   * @return The mined name or the unmineable marker.
   */
  private static String mineDecoratorArgumentName(CAstNode argument) {
    switch (argument.getKind()) {
      case CAstNode.CONSTANT:
        return argument.getValue() == null ? "None" : UNMINEABLE_DECORATOR_ARGUMENT;
      case CAstNode.VAR:
        Object name = argument.getChild(0).getValue();
        return name instanceof String ? (String) name : UNMINEABLE_DECORATOR_ARGUMENT;
      case CAstNode.OBJECT_REF:
        String qualifier = mineDecoratorArgumentName(argument.getChild(0));
        Object member = argument.getChild(1).getValue();
        return !UNMINEABLE_DECORATOR_ARGUMENT.equals(qualifier) && member instanceof String
            ? qualifier + "." + member
            : UNMINEABLE_DECORATOR_ARGUMENT;
      default:
        return UNMINEABLE_DECORATOR_ARGUMENT;
    }
  }

  /**
   * Returns true iff the given {@link IClass} represents a Python <a
   * href="https://docs.python.org/3/library/functions.html#classmethod">class method</a>.
   *
   * @param method The {@link IClass} in question.
   * @return True iff the given {@link IClass} represents a Python <a
   *     href="https://docs.python.org/3/library/functions.html#classmethod">class method</a>.
   * @apiNote Python methods and functions are represented using {@link IClass}.
   * @implNote This method will log whether the given {@link IClass} is a class method or not.
   */
  public static boolean isClassMethod(IClass method) {
    // If it's a trampoline.
    if (method instanceof PythonInstanceMethodTrampoline)
      // Use the "real class."
      method = ((PythonInstanceMethodTrampoline) method).getRealClass();

    boolean ret = method.getAnnotations().contains(make(CLASS_METHOD));

    LOGGER.fine(
        ret ? "Found class method: " + method : "Method: " + method + " is not a class method.");

    return ret;
  }

  private Util() {}

  /**
   * Declines to extract an {@link AllocationSiteInNode} from the given {@link ConstantKey}. A
   * constant, a Python literal such as {@code 0} or {@code None} or an attribute name, is an
   * ordinary points-to member with no allocation site, so {@code null} is the expected answer and
   * is logged at fine level only: callers ask once per member on every re-evaluation of a generator
   * transfer, so a warning here repeated millions of times on a whole-program analysis
   * (wala/ML#1058).
   *
   * @param constantKey The {@link ConstantKey} from which to extract the corresponding {@link
   *     AllocationSiteInNode}.
   * @return <code>null</code>.
   */
  private static AllocationSiteInNode getAllocationSiteInNode(ConstantKey<?> constantKey) {
    LOGGER.fine(() -> "No AllocationSiteInNode behind constant: " + constantKey + ".");
    return null;
  }

  /**
   * The types of the keys the builder adds for points-to clients only, which carry no value a
   * reader of tensor values can use; see {@link #excludeClientOnlyKeys(OrdinalSet)}.
   */
  private static final Set<TypeReference> CLIENT_ONLY_TYPES = ConcurrentHashMap.newKeySet();

  /**
   * Registers a type whose keys are for points-to clients only, such as the shape object a tensor's
   * {@code shape} attribute reads (<a
   * href="https://github.com/wala/ML/issues/1104">wala/ML#1104</a>).
   *
   * @param type The type.
   */
  public static void registerClientOnlyType(TypeReference type) {
    CLIENT_ONLY_TYPES.add(type);
  }

  /**
   * Whether an instance key is for points-to clients only: a Python scalar's type-level key ({@link
   * #isPythonScalarKey(InstanceKey)}), a key of a type {@link #registerClientOnlyType} names, or a
   * key the summary of such a type's method allocates.
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return {@code true} iff the key is for points-to clients only.
   */
  public static boolean isClientOnlyKey(InstanceKey instanceKey) {
    if (isPythonScalarKey(instanceKey)
        || CLIENT_ONLY_TYPES.contains(instanceKey.concreteType().getReference())) return true;
    // A key a client-only method's summary allocates, such as the list a static shape's
    // `as_list()` returns, is one too (wala/ML#1104). Only the method's own node counts, not its
    // callees: a client-only summary that calls another model must register that model's types
    // too, or what the callee allocates reaches the generators.
    AllocationSiteInNode site = findAllocationSiteInNode(instanceKey);
    return site != null
        && CLIENT_ONLY_TYPES.contains(
            site.getNode().getMethod().getDeclaringClass().getReference());
  }

  /**
   * Excludes from a points-to set its keys for points-to clients only ({@link
   * #isClientOnlyKey(InstanceKey)}). Such a key says what kind of value a value is, a Python scalar
   * or a tensor's static shape, but carries no value, so a reader that wants a value, such as a
   * size or a constant argument, reads the set as it was before the keys existed and takes the same
   * fallback for a value that has none (<a
   * href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>).
   *
   * <p>A set that holds such a key may be a value that has none, so its scalar constants are not
   * its values either: a loop counter from {@code 0} holds {@code 0} and the key of an {@code int},
   * and {@code 3 if flag else t.shape} holds {@code 3} and the key of a static shape. They are left
   * out with the key, and the reader takes the same fallback, where it read the constants alone as
   * the value (<a href="https://github.com/wala/ML/issues/1252">wala/ML#1252</a>). A constant
   * {@code None} is no scalar and is kept.
   *
   * @param pointsToSet The points-to set, possibly {@code null}.
   * @return The set without those keys, or {@code pointsToSet} itself when it has none.
   */
  public static OrdinalSet<InstanceKey> excludeClientOnlyKeys(OrdinalSet<InstanceKey> pointsToSet) {
    return excludeWithClientOnlyKeys(
        pointsToSet, ik -> isClientOnlyKey(ik) || isScalarConstant(ik));
  }

  /**
   * Excludes from an object catalog its keys for points-to clients only ({@link
   * #isClientOnlyKey(InstanceKey)}), keeping every constant. A catalog's members name fields rather
   * than being values, so unlike {@link #excludeClientOnlyKeys(OrdinalSet)} this keeps the scalar
   * constants beside such a key: a store at an index the analysis cannot read, such as {@code
   * seqs[i] = x} with {@code i} an {@code int} of unknown value, adds an {@code int}'s key to the
   * catalog, and the indices already in it still name the container's elements (<a
   * href="https://github.com/wala/ML/issues/1391">wala/ML#1391</a>).
   *
   * @param catalog The object catalog's points-to set, possibly {@code null}.
   * @return The catalog without those keys, or {@code catalog} itself when it has none.
   */
  public static OrdinalSet<InstanceKey> excludeClientOnlyCatalogKeys(
      OrdinalSet<InstanceKey> catalog) {
    return excludeWithClientOnlyKeys(catalog, Util::isClientOnlyKey);
  }

  /**
   * Excludes from a set the keys a predicate drops, when the set holds a key for points-to clients
   * only ({@link #isClientOnlyKey(InstanceKey)}); a set without one is returned as it is. The
   * shared body of {@link #excludeClientOnlyKeys(OrdinalSet)} and {@link
   * #excludeClientOnlyCatalogKeys(OrdinalSet)}, which differ only in what they drop.
   *
   * @param set The set, possibly {@code null}.
   * @param drop Whether a key is left out.
   * @return The set without the dropped keys, or {@code set} itself when it has no key for
   *     points-to clients only.
   */
  private static OrdinalSet<InstanceKey> excludeWithClientOnlyKeys(
      OrdinalSet<InstanceKey> set, Predicate<InstanceKey> drop) {
    if (set == null || set.isEmpty()) return set;
    boolean any = false;
    for (InstanceKey ik : set)
      if (isClientOnlyKey(ik)) {
        any = true;
        break;
      }
    if (!any) return set;
    List<InstanceKey> kept = new ArrayList<>();
    for (InstanceKey ik : set) if (!drop.test(ik)) kept.add(ik);
    return kept.isEmpty() ? OrdinalSet.empty() : OrdinalSet.toOrdinalSet(kept, set.getMapping());
  }

  /**
   * The one key of a points-to set that is not for points-to clients only ({@link
   * #isClientOnlyKey(InstanceKey)}), the key {@link #excludeClientOnlyKeys(OrdinalSet)} keeps when
   * it keeps exactly one. A reader that wants a value only when the set has a single one asks this
   * rather than filtering the whole set and counting what is left: the scan stops at the second
   * such key, where filtering visits every key of a set that may hold thousands, and a branch fold
   * asks once per guard of every caller of every function it reads a parameter of.
   *
   * @param pointsToSet The points-to set, possibly {@code null}.
   * @return The set's only key not for points-to clients only, or {@code null} when it has none or
   *     several.
   */
  public static InstanceKey onlyKeyWithoutClientOnlyKeys(OrdinalSet<InstanceKey> pointsToSet) {
    if (pointsToSet == null) return null;
    InstanceKey only = null;
    boolean clientOnly = false;
    for (InstanceKey ik : pointsToSet) {
      if (isClientOnlyKey(ik)) {
        clientOnly = true;
        continue;
      }
      if (only != null) return null;
      only = ik;
    }
    // A scalar constant beside such a key is not the set's only value (wala/ML#1252).
    return clientOnly && only != null && isScalarConstant(only) ? null : only;
  }

  /**
   * Parses a string as a decimal {@code int} as {@link Integer#parseInt(String)} does, answering
   * {@code null} where that method throws. A reader that asks whether a member name or a constant
   * is an index asks this rather than catching the exception: most names are not, and an exception
   * fills in its stack trace, whose cost grows with a stack a generator read makes hundreds of
   * frames deep.
   *
   * @param s The string, possibly {@code null}.
   * @return Its value, or {@code null} when it is not a decimal {@code int}.
   */
  public static Integer parseIntOrNull(String s) {
    if (s == null || s.isEmpty()) return null;
    int start = s.charAt(0) == '-' || s.charAt(0) == '+' ? 1 : 0;
    if (start == s.length()) return null;
    for (int i = start; i < s.length(); i++) if (Character.digit(s.charAt(i), 10) < 0) return null;
    try {
      // The characters are digits, so only a value outside the range of an int throws.
      return Integer.parseInt(s);
    } catch (NumberFormatException e) {
      return null;
    }
  }

  /**
   * Whether a key is a constant of a Python scalar: a number, a {@code bool} or a string. {@code
   * None} is not one.
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return {@code true} iff the key is such a constant.
   */
  private static boolean isScalarConstant(InstanceKey instanceKey) {
    return instanceKey instanceof ConstantKey<?> constant
        && (constant.getValue() instanceof Number
            || constant.getValue() instanceof Boolean
            || constant.getValue() instanceof String);
  }

  /**
   * Whether an instance key is the type-level key of a Python scalar of unknown value, such as the
   * result of {@code len(xs)} (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>)
   * or of {@code str(x)} (<a href="https://github.com/wala/ML/issues/1232">wala/ML#1232</a>). A
   * literal is a {@link ConstantKey} instead.
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return {@code true} iff {@code instanceKey} is a {@link ConcreteTypeKey} of a Python scalar
   *     type.
   */
  public static boolean isPythonScalarKey(InstanceKey instanceKey) {
    return instanceKey instanceof ConcreteTypeKey
        && PythonTypes.isScalar(instanceKey.concreteType().getReference());
  }

  /**
   * Finds the {@link AllocationSiteInNode} behind the given {@link InstanceKey}, or returns {@code
   * null} when there is none (wala/ML#925). The scheme is {@link
   * #getAllocationSiteInNode(InstanceKey)}'s: the key itself when it is an allocation site, the
   * base of a {@link ScopeMappingInstanceKey} when that is one, and {@code null} for a {@link
   * ConstantKey}, without logging, since a constant is an ordinary points-to member (wala/ML#1058).
   * That method also returns {@code null} for a constant; it throws for any other key with no
   * allocation behind it, a {@link ConcreteTypeKey} for a builtin among them, and this one declines
   * there too, so the two agree on constants and differ on everything else unextractable
   * (wala/ML#933). The scheme is repeated here rather than shared for that reason: writing the
   * throwing method as "find, then throw on {@code null}" would turn its constant case into a
   * throw. A caller that tests the result for {@code null} wants this variant: a throw inside a
   * generator is caught by the worklist resolver and floors the whole query to unknown, so the
   * value reads like one the analysis could not compute, and nothing above fine level says why; a
   * decline lets the caller floor the one member and go on with the rest.
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return The {@link AllocationSiteInNode} behind the key, or {@code null} when it has none.
   */
  public static AllocationSiteInNode findAllocationSiteInNode(InstanceKey instanceKey) {
    if (instanceKey instanceof AllocationSiteInNode) return (AllocationSiteInNode) instanceKey;
    if (instanceKey instanceof ScopeMappingInstanceKey) {
      InstanceKey base = ((ScopeMappingInstanceKey) instanceKey).getBase();
      if (base instanceof AllocationSiteInNode) return (AllocationSiteInNode) base;
    }
    return null;
  }

  /**
   * The class whose constructor allocated the object an {@link InstanceKey} stands for (<a
   * href="https://github.com/wala/ML/issues/1165">wala/ML#1165</a>), so that a client can check it
   * against a library class with the class hierarchy, as {@code Encoder} for an {@code Encoder()}
   * instance against {@code tf.keras.layers.Layer}.
   *
   * <p>The key's concrete type does not answer this for an object of a program-defined class: the
   * class's synthesized constructor ({@link PythonConstructorFunction}) allocates it as {@link
   * PythonTypes#object}, and the class shows only as that constructor's declaring class, which this
   * method reads. An object a library summary allocates, such as a {@code Dense} layer, already has
   * its modeled class as its concrete type, which this method returns.
   *
   * <p>Returns empty for every other key, which means the class is not known, not that there is
   * none: a constant, a Python scalar of unknown value ({@link #isPythonScalarKey}), a key with no
   * allocation site, a summary's callable (including a method a summary binds to an object, such as
   * a dataset's {@code shuffle}), and a summary's generic {@code object}. So is every key allocated
   * in program code rather than by a constructor: a value the program builds by syntax (a list
   * display, a function, a class object), and a key the builder allocates at a program instruction,
   * whose class may well be known, such as the fresh array or tensor of an operator over an array
   * (wala/ML#1009), a list operation's result (wala/ML#960), a tensor's static shape
   * (wala/ML#1104), or a slice's result (wala/ML#916).
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return The class whose constructor allocated it, or empty when that is not known.
   */
  public static Optional<IClass> allocatedClass(InstanceKey instanceKey) {
    AllocationSiteInNode site = findAllocationSiteInNode(instanceKey);
    if (site == null) return Optional.empty();
    IMethod allocator = site.getNode().getMethod();
    if (allocator instanceof PythonConstructorFunction)
      return Optional.of(allocator.getDeclaringClass());
    // Program code allocates the values it builds by syntax, whose concrete types are their own
    // kinds, such as a class object typed as its class.
    if (!allocator.isWalaSynthetic()) return Optional.empty();
    IClass type = site.concreteType();
    TypeReference reference = type.getReference();
    if (reference.equals(PythonTypes.object) || reference.equals(PythonTypes.Root))
      return Optional.empty();
    IClass codeBody = type.getClassHierarchy().lookupClass(PythonTypes.CodeBody);
    // A summary's callable, such as the function class `tf.keras.layers.Dense` names, is a
    // function object, not an instance of the class its name suggests.
    if (codeBody != null && type.getClassHierarchy().isSubclassOf(type, codeBody))
      return Optional.empty();
    return Optional.of(type);
  }

  /**
   * Extracts the {@link AllocationSiteInNode} from the given {@link InstanceKey}. If the given
   * {@link InstanceKey} is an instance of {@link AllocationSiteInNode}, then it itself is returned.
   * If the given {@link InstanceKey} is a {@link ScopeMappingInstanceKey}, then it's base {@link
   * InstanceKey} is returned if it is an instance {@link AllocationSiteInNode}.
   *
   * @param instanceKey The {@link InstanceKey} in question.
   * @return The {@link AllocationSiteInNode} corresponding to the given {@link InstanceKey}
   *     according to the above scheme.
   */
  public static AllocationSiteInNode getAllocationSiteInNode(InstanceKey instanceKey) {
    if (instanceKey instanceof AllocationSiteInNode) return (AllocationSiteInNode) instanceKey;
    else if (instanceKey instanceof ScopeMappingInstanceKey) {
      ScopeMappingInstanceKey smik = (ScopeMappingInstanceKey) instanceKey;
      InstanceKey baseInstanceKey = smik.getBase();

      if (baseInstanceKey instanceof AllocationSiteInNode)
        return (AllocationSiteInNode) baseInstanceKey;
      else if (baseInstanceKey instanceof ConstantKey) {
        return getAllocationSiteInNode((ConstantKey<?>) baseInstanceKey);
      } else
        throw new IllegalArgumentException(
            "Can't extract AllocationSiteInNode from: "
                + baseInstanceKey
                + ". Not expecting: "
                + baseInstanceKey.getClass()
                + ".");
    } else if (instanceKey instanceof ConstantKey) {
      return getAllocationSiteInNode((ConstantKey<?>) instanceKey);
    } else if (isPythonScalarKey(instanceKey)) {
      // Like a constant, a Python scalar of unknown value is an ordinary points-to member with no
      // allocation behind it (wala/ML#1148).
      return null;
    } else
      throw new IllegalArgumentException(
          "Can't extract AllocationSiteInNode from: "
              + instanceKey
              + " of type "
              + instanceKey.concreteType().getReference()
              + ". Not expecting: "
              + instanceKey.getClass()
              + ".");
  }

  /**
   * Returns the {@link TypeReference} of the function represented by the {@link CGNode} associated
   * with the given {@link PointsToSetVariable}.
   *
   * @param source The {@link PointsToSetVariable} whose associated {@link CGNode}'s function {@link
   *     TypeReference} is to be retrieved.
   * @return The {@link TypeReference} of the function represented by the {@link CGNode} associated
   *     with the given {@link PointsToSetVariable}.
   */
  public static TypeReference getFunction(PointsToSetVariable source) {
    PointerKey k = source.getPointerKey();

    if (k instanceof LocalPointerKey)
      return sanitize(
          ((LocalPointerKey) k).getNode().getMethod().getDeclaringClass().getReference());
    else if (k instanceof ReturnValueKey)
      return sanitize(
          ((ReturnValueKey) k).getNode().getMethod().getDeclaringClass().getReference());

    throw new IllegalArgumentException("Unsupported PointerKey type: " + k.getClass() + ".");
  }

  /**
   * Removes the artificial "/class" suffix from the given {@link TypeReference} if it is present.
   *
   * <p>This suffix is used to generate trampolines for synthetic (summarized) instance methods, but
   * it is not part of the actual type reference for the method's class.
   *
   * @param reference The {@link TypeReference} to sanitize.
   * @return The sanitized {@link TypeReference} with the "/class" suffix removed if it was present,
   *     or the original {@link TypeReference} if the suffix was not present.
   */
  public static TypeReference sanitize(TypeReference reference) {
    return TypeReference.findOrCreate(
        reference.getClassLoader(),
        reference
            .getName()
            .toString()
            .replace("/" + ARTIFICIAL_SUFFIX_FOR_TRAMPOLINED_SYNTHETIC_CLASSES, ""));
  }
}
