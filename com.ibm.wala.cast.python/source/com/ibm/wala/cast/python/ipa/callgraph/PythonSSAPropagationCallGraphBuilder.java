/*
 * Copyright (c) 2018 IBM Corporation.
 * All rights reserved. This program and the accompanying materials
 * are made available under the terms of the Eclipse Public License v1.0
 * which accompanies this distribution, and is available at
 * http://www.eclipse.org/legal/epl-v10.html
 *
 * Contributors:
 *     IBM Corporation - initial API and implementation
 */
package com.ibm.wala.cast.python.ipa.callgraph;

import static com.ibm.wala.cast.python.types.PythonTypes.CALLABLE_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS;
import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.KERAS_CALL_INPUT_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.PYTHON_BOOL;
import static com.ibm.wala.cast.python.types.PythonTypes.PYTHON_FLOAT;
import static com.ibm.wala.cast.python.types.PythonTypes.PYTHON_INT;
import static com.ibm.wala.cast.python.util.Util.IMPORT_WILDCARD_CHARACTER;
import static com.ibm.wala.cast.python.util.Util.MODULE_INITIALIZATION_FILENAME;
import static com.ibm.wala.cast.python.util.Util.PYTHON_FILE_EXTENSION;

import com.google.common.collect.Maps;
import com.ibm.wala.cast.ipa.callgraph.AstPointerKeyFactory;
import com.ibm.wala.cast.ipa.callgraph.AstSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.ipa.callgraph.GlobalObjectKey;
import com.ibm.wala.cast.ipa.callgraph.ScopeMappingInstanceKeys.ScopeMappingInstanceKey;
import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstIRFactory.AstIR;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalWrite;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyWrite;
import com.ibm.wala.cast.ir.ssa.CAstBinaryOp;
import com.ibm.wala.cast.ir.ssa.CAstUnaryOp;
import com.ibm.wala.cast.ir.ssa.EachElementGetInstruction;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.loader.DynamicCallSiteReference;
import com.ibm.wala.cast.python.ipa.summaries.BuiltinFunctions;
import com.ibm.wala.cast.python.ipa.summaries.PythonConstructorFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonInstanceMethodTrampoline;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummarizedFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummary;
import com.ibm.wala.cast.python.ipa.summaries.SummaryExactPositions;
import com.ibm.wala.cast.python.ir.PythonCAstToIRTranslator;
import com.ibm.wala.cast.python.ir.PythonLanguage;
import com.ibm.wala.cast.python.loader.StarFormalDeclaration;
import com.ibm.wala.cast.python.ssa.ForElementGetInstruction;
import com.ibm.wala.cast.python.ssa.PythonBinaryOpInstruction;
import com.ibm.wala.cast.python.ssa.PythonInstructionVisitor;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.ContainerMutations;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.cfg.ControlFlowGraph;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.core.util.CancelRuntimeException;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.fixpoint.AbstractOperator;
import com.ibm.wala.fixpoint.UnaryOperator;
import com.ibm.wala.ipa.callgraph.AnalysisOptions;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.ContextItem;
import com.ibm.wala.ipa.callgraph.ContextKey;
import com.ibm.wala.ipa.callgraph.IAnalysisCacheView;
import com.ibm.wala.ipa.callgraph.propagation.AbstractFieldPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.AllocationSiteInNode;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.FilteredPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.FilteredPointerKey.TypeFilter;
import com.ibm.wala.ipa.callgraph.propagation.IPointsToSolver;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKeyFactory;
import com.ibm.wala.ipa.callgraph.propagation.NormalAllocationInNode;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKeyFactory;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.PropagationSystem;
import com.ibm.wala.ipa.callgraph.propagation.StaticFieldKey;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ipa.summaries.SummarizedMethod;
import com.ibm.wala.ipa.summaries.SummarizedMethodWithNames;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.shrike.shrikeBT.IConditionalBranchInstruction;
import com.ibm.wala.shrike.shrikeBT.IShiftInstruction;
import com.ibm.wala.shrike.shrikeBT.IUnaryOpInstruction;
import com.ibm.wala.ssa.DefUse;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.IRView;
import com.ibm.wala.ssa.ISSABasicBlock;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAArrayLoadInstruction;
import com.ibm.wala.ssa.SSAArrayStoreInstruction;
import com.ibm.wala.ssa.SSABinaryOpInstruction;
import com.ibm.wala.ssa.SSACFG;
import com.ibm.wala.ssa.SSAConditionalBranchInstruction;
import com.ibm.wala.ssa.SSAGetInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAInvokeInstruction;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAPhiInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SSAUnaryOpInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.Descriptor;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.MonitorUtil;
import com.ibm.wala.util.MonitorUtil.IProgressMonitor;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Iterator2Iterable;
import com.ibm.wala.util.collections.Pair;
import com.ibm.wala.util.intset.IntIterator;
import com.ibm.wala.util.intset.IntSet;
import com.ibm.wala.util.intset.IntSetUtil;
import com.ibm.wala.util.intset.MutableIntSet;
import com.ibm.wala.util.intset.OrdinalSet;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiFunction;
import java.util.function.Predicate;
import java.util.logging.Logger;

public class PythonSSAPropagationCallGraphBuilder extends AstSSAPropagationCallGraphBuilder {

  /**
   * The synthetic property key under which {@code xs.append(v)} stores {@code v} on {@code xs}; see
   * {@code PythonConstraintVisitor.processListAppend}. Value-iteration surfaces the property's
   * values regardless of its name, so the name only needs to avoid colliding with real program
   * properties.
   */
  public static final String LIST_APPEND_CONTENTS_FIELD = "__list_append_contents__";

  /**
   * The synthetic field holding the elements of a list or tuple produced by repetition ({@code xs *
   * n}) or concatenation ({@code xs + ys}) (wala/ML#960). Like {@value #LIST_APPEND_CONTENTS_FIELD}
   * it is read by every non-constant subscript, iteration and {@code zip}; unlike it, no shape
   * reader interprets it, so a synthesized list, whose length is unknowable, never yields an
   * extent.
   */
  public static final String LIST_OPERATION_CONTENTS_FIELD = "__list_operation_contents__";

  /**
   * The synthetic field of a view, an object an element read or a slice of a {@linkplain
   * #setViewTypes view type} allocates, holding the object it is read off, its base, whose storage
   * it shares (wala/ML#1491). A store into the view is a store into its base, which a mod-ref query
   * reads off this field.
   */
  public static final String VIEW_BASE_FIELD = "__view_base__";

  /**
   * The synthetic field of a list holding the values stored into it at an index the analysis cannot
   * read, such as {@code xs[i] = v} with {@code i} an {@code int} of unknown value (<a
   * href="https://github.com/wala/ML/issues/1394">wala/ML#1394</a>). Such a store replaces one of
   * the list's elements and cannot add one, so {@code UnreadIndexStoresOperator} flows this field
   * into every integer-named field the list's catalog names, including those it names later, and
   * into its {@value #LIST_APPEND_CONTENTS_FIELD} and {@value #LIST_OPERATION_CONTENTS_FIELD} once
   * the catalog names them, since the elements kept there have no known position. The type-mapped
   * field the store also writes cannot serve a read at a constant index, since every store at a
   * constant index writes it too.
   */
  public static final String LIST_UNREAD_INDEX_STORES_FIELD = "__list_unread_index_stores__";

  /**
   * The synthetic field of a dictionary holding the values stored into it under a key the analysis
   * cannot read, such as {@code d[k] = v} with {@code k} a {@code str} of unknown value (<a
   * href="https://github.com/wala/ML/issues/1397">wala/ML#1397</a>). Such a store may replace the
   * value of any key the dictionary has, or add a key, so every read of the dictionary at a
   * constant key reads this field beside the field the key names: the constraint visitor's
   * reflected-read lookup returns both. The type-mapped field the store also writes cannot serve
   * such a read, since it names no key.
   */
  public static final String DICT_UNREAD_KEY_STORES_FIELD = "__dict_unread_key_stores__";

  /**
   * The attributes of a dictionary, which a read at the same constant name reads rather than an
   * element (wala/ML#1397): the IR reads {@code d.get} and {@code d["get"]} alike, and a method
   * read must not see the values stored under an unread key, or a call of it would call them.
   */
  private static final Set<String> DICT_ATTRIBUTES =
      Set.of(
          "clear",
          "copy",
          "fromkeys",
          "get",
          "items",
          "keys",
          "pop",
          "popitem",
          "setdefault",
          "update",
          "values");

  /**
   * The synthetic field of a {@code d.items()} tuple holding the dictionaries whose items it stands
   * for (<a href="https://github.com/wala/ML/issues/1107">wala/ML#1107</a>). The one tuple holds
   * every key in its first field and every value in its second, so a copy {@code copy[k] = v} over
   * it writes each value under each key; this field lets the copy go field by field from the
   * dictionary instead. {@code PythonConstraintVisitor#processPairedWrite} reads it, and so does a
   * call of {@code dict} that is passed the pairs ({@code DictSourceOperator}, wala/ML#1307).
   */
  public static final String ITEMS_RECEIVER_FIELD = "__items_receiver__";

  private static final Logger logger =
      Logger.getLogger(PythonSSAPropagationCallGraphBuilder.class.getName());

  public PythonSSAPropagationCallGraphBuilder(
      IClassHierarchy cha,
      AnalysisOptions options,
      IAnalysisCacheView cache,
      PointerKeyFactory pointerKeyFactory) {
    super(PythonLanguage.Python.getFakeRootMethod(cha, cache), options, cache, pointerKeyFactory);
  }

  /**
   * Makes the propagation system, one whose points-to map a client's query can stop changing once
   * the analysis is over ({@link PythonPropagationSystem#freeze}, <a
   * href="https://github.com/wala/ML/issues/1173">wala/ML#1173</a>).
   */
  @Override
  protected PropagationSystem makeSystem(AnalysisOptions options) {
    return new PythonPropagationSystem(callGraph, pointerKeyFactory, instanceKeyFactory);
  }

  /**
   * Stops any later {@link PropagationSystem#findOrCreatePointsToSet} from adding to this builder's
   * points-to map (<a href="https://github.com/wala/ML/issues/1173">wala/ML#1173</a>). Called once
   * the analysis that used the builder is over, so the queries a client makes afterwards, possibly
   * on several threads, only read the map. The freeze is irreversible, so the builder must not
   * solve again afterwards: a solve would write into sets the map doesn't hold, and lose them.
   */
  public void freezePointsTo() {
    if (this.system instanceof PythonPropagationSystem python) python.freeze();
  }

  /**
   * A propagation system whose points-to map stops growing once frozen (<a
   * href="https://github.com/wala/ML/issues/1173">wala/ML#1173</a>). Until then it behaves exactly
   * as {@link AstSSAPropagationCallGraphBuilder}'s. Once frozen, asking for the points-to set of a
   * key the solver created returns that set, unchanged, and asking for one it didn't returns a set
   * the map doesn't hold, empty, the same one each time for the same key, so a client's walk that
   * keys sets by identity still meets each key once. Nothing is added to the map, which a client
   * may then read from several threads, as a mod-ref index does while other threads query.
   *
   * <p>Reading the map still compresses paths in its union-find, which a concurrent read may redo
   * but cannot get wrong, since every path it compresses leads to the same representative. Unlike
   * {@link PropagationSystem}, reading through a {@link FilteredPointerKey} whose set the solver
   * held under an unfiltered key leaves that set's key as it is, since the solver, the only reader
   * of the filter, has finished. A builder whose analysis never ends, such as one queried without
   * the tensor analysis running, is never frozen, and its queries grow the map as before.
   */
  static class PythonPropagationSystem extends PropagationSystem {

    /** Whether the points-to map no longer grows. */
    private volatile boolean frozen;

    /** The sets handed out, once frozen, for keys the map doesn't hold. */
    private final Map<PointerKey, PointsToSetVariable> detached = new ConcurrentHashMap<>();

    /** The factory for the pointer keys of the pointer analysis this system makes. */
    private final PointerKeyFactory pointerKeys;

    /** The factory for the instance keys of the pointer analysis this system makes. */
    private final InstanceKeyFactory instanceKeyFactory;

    PythonPropagationSystem(
        CallGraph cg, PointerKeyFactory pointerKeyFactory, InstanceKeyFactory instanceKeyFactory) {
      super(cg, pointerKeyFactory, instanceKeyFactory);
      this.pointerKeys = pointerKeyFactory;
      this.instanceKeyFactory = instanceKeyFactory;
    }

    @Override
    public PointerAnalysis<InstanceKey> makePointerAnalysis(PropagationCallGraphBuilder builder) {
      return new AstSSAPropagationCallGraphBuilder.AstPointerAnalysisImpl(
          builder,
          this.cg,
          this.pointsToMap,
          this.instanceKeys,
          this.pointerKeys,
          this.instanceKeyFactory);
    }

    /** Stops the points-to map from growing. */
    void freeze() {
      this.frozen = true;
    }

    @Override
    public PointsToSetVariable findOrCreatePointsToSet(PointerKey key) {
      if (!this.frozen || key == null || this.pointsToMap.isImplicit(key))
        return super.findOrCreatePointsToSet(key);
      // By index, since a read by key upgrades the set's key to a filtered one, a write to the map.
      int index = this.pointsToMap.getIndex(key);
      PointsToSetVariable existing = index == -1 ? null : this.pointsToMap.getPointsToSet(index);
      return existing != null
          ? existing
          : this.detached.computeIfAbsent(key, PointsToSetVariable::new);
    }
  }

  protected boolean isConstantRef(SymbolTable symbolTable, int valueNumber) {
    return valueNumber != -1 && symbolTable.isConstant(valueNumber);
  }

  @Override
  protected boolean useObjectCatalog() {
    return true;
  }

  @Override
  public GlobalObjectKey getGlobalObject(Atom language) {
    assert language.equals(PythonLanguage.Python.getName());
    return new GlobalObjectKey(cha.lookupClass(PythonTypes.Root));
  }

  @Override
  protected AbstractFieldPointerKey fieldKeyForUnknownWrites(AbstractFieldPointerKey fieldKey) {
    return null;
  }

  @Override
  protected boolean sameMethod(CGNode opNode, String definingMethod) {
    return definingMethod.equals(
        opNode.getMethod().getReference().getDeclaringClass().getName().toString());
  }

  private static final Collection<TypeReference> types =
      Arrays.asList(PythonTypes.string, TypeReference.Int);

  /**
   * A mapping of script names to wildcard imports. We use a {@link Deque} here because we want to
   * always examine the last (front of the queue) encountered wildcard import library for known
   * names assuming that import instructions are traversed from first to last.
   */
  private Map<String, Deque<MethodReference>> scriptToWildcardImports = Maps.newHashMap();

  /**
   * The element types whose slice results get an allocation of their own (wala/ML#916). A subscript
   * with slice syntax lowers to a call of the {@code slice} builtin, whose result used to be its
   * receiver's points-to set, so every reader of the result through the points-to set saw the
   * receiver's pre-slice window. For a receiver key whose concrete type is in this set, the result
   * instead gets a fresh allocation of the type it maps to at the call site; every other key passes
   * through as before. A key maps to a type other than its own where the receiver's class names
   * where it came from rather than what it is: a dataset element's component is a tensor whose
   * class records its index, and its slice is a tensor (wala/ML#1010). Empty by default, so a
   * client that has no element types to name sees no change; the tensor analysis names its tensor
   * and array types. Staged on purpose: only where the element type is known does a slice yield a
   * value of a known kind, so dispatch through the result survives; a general container's subscript
   * yields an element of unknown type and keeps the pass-through.
   */
  private Map<TypeReference, TypeReference> freshSliceResultTypes = Collections.emptyMap();

  /**
   * The type names of the modules of the libraries whose functions resize no Python list passed to
   * them when no summary models them, such as {@code Ltensorflow}, whose objects' type names begin
   * with it; see {@link ContainerMutations}. A summary takes precedence: a call that resolves to
   * one does what its body does (wala/ML#1182). Empty by default, when a call that resolves to no
   * target may resize any list passed to it.
   */
  private Set<String> nonResizingLibraries = Collections.emptySet();

  /**
   * Names the libraries whose functions resize no list passed to them (wala/ML#1182); see {@link
   * #nonResizingLibraries}.
   *
   * @param modules The type names of the libraries' modules.
   */
  public void setNonResizingLibraries(Set<String> modules) {
    if (modules != null) nonResizingLibraries = Set.copyOf(modules);
  }

  /**
   * The libraries whose functions resize no list passed to them; see {@link #nonResizingLibraries}.
   *
   * @return The type names of the libraries' modules.
   */
  public Set<String> getNonResizingLibraries() {
    return nonResizingLibraries;
  }

  /**
   * The lists and tuples summaries allocate with exact run-time positions, as the summaries mark
   * them (wala/ML#1265); see {@link SummaryExactPositions}. Empty by default, when every container
   * a summary allocates has placeholder positions.
   */
  private Set<SummaryExactPositions.Allocation> exactPositionAllocations = Collections.emptySet();

  /**
   * Names the summary allocations whose positions are the run-time ones; see {@link
   * #exactPositionAllocations}.
   *
   * @param allocations The marked allocations.
   */
  public void setExactPositionAllocations(Set<SummaryExactPositions.Allocation> allocations) {
    if (allocations != null) exactPositionAllocations = Set.copyOf(allocations);
  }

  /**
   * The summary allocations whose positions are the run-time ones; see {@link
   * #exactPositionAllocations}.
   *
   * @return The marked allocations.
   */
  public Set<SummaryExactPositions.Allocation> getExactPositionAllocations() {
    return exactPositionAllocations;
  }

  /**
   * The summary class of a loop whose result is a new list holding each loop variable's last value
   * (wala/ML#1379), or {@code null} when no client names one; see {@link #setLoopResult}.
   */
  private TypeReference loopResultType;

  /** The position of the loop variables among the parameters of {@link #loopResultType}. */
  private int loopVariablesParameter;

  /**
   * Names the summary class of a loop whose result is a new list of its loop variables' last values
   * (wala/ML#1379). The summary allocates the list and writes each variable it reads into the
   * position it read it from, up to the number of positions it reads; this gives the list the
   * positions the call's loop variables have instead, so an operation over the whole result counts
   * the call's variables, not the summary's writes. Each position also holds the loop variables'
   * list's value there, which past the positions the summary reads is the variable's initial value
   * alone, and a list the program appended to passes its appended contents on. Where the loop
   * variables may be lists of different lengths, the result is also each of those lists, as a
   * summary returning them does, so no length is reported that a run does not have. A namedtuple's
   * names read the result's positions, and loop variables that are neither a list, a tuple nor a
   * namedtuple, which TensorFlow rejects, are the result as they are.
   *
   * @param type The loop's summary class.
   * @param loopVariablesParameter The position of the loop variables among its parameters, the
   *     summary's receiver counted.
   */
  public void setLoopResult(TypeReference type, int loopVariablesParameter) {
    this.loopResultType = type;
    this.loopVariablesParameter = loopVariablesParameter;
  }

  /**
   * The summary classes of functions that return one value for a single result type and a list of
   * one value per type for a list or tuple of result types (wala/ML#1436), each mapped to the
   * position of the result types among its parameters, the receiver counted; see {@link
   * #setFunctionResults}.
   */
  private Map<TypeReference, Integer> functionResultTypes = Collections.emptyMap();

  /**
   * Names the summary classes of functions whose result depends on the form of their result types
   * (wala/ML#1436), as {@code tf.py_function} and {@code tf.numpy_function} return one tensor for a
   * single {@code Tout} and a list of one tensor per entry for a list or tuple {@code Tout}. Such a
   * summary allocates and returns the one value, which its result always holds, so a call whose
   * result types never resolve still returns a value; for each list or tuple the result types may
   * be, the result also holds a list of its own, keyed by that list or tuple, whose positions are
   * its positions, each holding a value of its own ({@link FunctionResultKey}). A client reads the
   * one value as no tensor where the result types are only lists or tuples.
   *
   * @param types Each summary class, mapped to the position of the result types among its
   *     parameters, the receiver counted.
   */
  public void setFunctionResults(Map<TypeReference, Integer> types) {
    this.functionResultTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * The type names of the modules of the libraries whose objects multiply elementwise, such as an
   * array library's, whose objects' type names begin with it: a list times one of them is that
   * object's multiplication rather than the list's repetition ({@link ListOperationOperator}).
   * Empty by default, when a list times any object that is not a list or tuple is a repetition.
   */
  private Set<String> tensorLikeLibraries = Collections.emptySet();

  /**
   * Names the libraries whose objects multiply elementwise; see {@link #tensorLikeLibraries}.
   *
   * @param modules The type names of the libraries' modules.
   */
  public void setTensorLikeLibraries(Set<String> modules) {
    if (modules != null) tensorLikeLibraries = Set.copyOf(modules);
  }

  /**
   * The libraries whose objects multiply elementwise; see {@link #tensorLikeLibraries}.
   *
   * @return The type names of the libraries' modules.
   */
  public Set<String> getTensorLikeLibraries() {
    return tensorLikeLibraries;
  }

  /**
   * The type names of the packages of the layer libraries, whose summaries declare the layer bases
   * and the layers' {@code __call__} and {@code call} methods, such as a deep-learning framework's
   * layer package, whose classes' type names begin with it. A call of such a summary is a library
   * layer call ({@link #layerCall}). Empty by default, when no call is one.
   */
  private Set<String> layerLibraries = Collections.emptySet();

  /**
   * Names the layer libraries; see {@link #layerLibraries}.
   *
   * @param packages The type names of the libraries' packages.
   */
  public void setLayerLibraries(Set<String> packages) {
    if (packages != null) layerLibraries = Set.copyOf(packages);
  }

  /**
   * The layer libraries; see {@link #layerLibraries}.
   *
   * @return The type names of the libraries' packages.
   */
  public Set<String> getLayerLibraries() {
    return layerLibraries;
  }

  /**
   * Whether a type name is in one of the given modules or packages, which is to say it begins with
   * one of their type names followed by a {@code /}.
   *
   * @param name The type name.
   * @param modules The type names of the modules or packages.
   * @return {@code true} iff the type name is in one of them.
   */
  private static boolean isIn(String name, Set<String> modules) {
    for (String module : modules) if (name.startsWith(module + "/")) return true;
    return false;
  }

  /**
   * The slices of list and tuple literals trimmed to the literal's elements in range (wala/ML#993),
   * each widened to all of them once the program may change the list in a way the analysis does not
   * record (wala/ML#1250); see {@link #makeSolver}.
   */
  private final List<LiteralSlice> literalSlices = new ArrayList<>();

  /**
   * A {@code d.pop(key, default)} or {@code d.get(key, default)} read, kept until a solve shows
   * whether {@code d} may be a dictionary the analysis doesn't allocate (wala/ML#1339).
   *
   * @param node The node holding the read.
   * @param pc The read's instruction index.
   * @param receiver The dictionary's value number.
   * @param key The read's key's value number.
   * @param result The read's result.
   * @param defaultKeys The default's keys when it is invariant, or {@code null}.
   * @param defaultKey The default's pointer key otherwise, or {@code null}.
   */
  private record UnseenDefaultRead(
      CGNode node,
      int pc,
      int receiver,
      int key,
      PointerKey result,
      InstanceKey[] defaultKeys,
      PointerKey defaultKey) {}

  /** The reads with a default not yet revised; see {@link #reviseUnseenDefaults}. */
  private final List<UnseenDefaultRead> unseenDefaultReads = new ArrayList<>();

  /**
   * Names the element types whose slice results get an allocation of their own (wala/ML#916); see
   * {@link #freshSliceResultTypes}.
   *
   * @param types Each concrete receiver type whose slices allocate, mapped to the type of the
   *     slice.
   */
  public void setFreshSliceResultTypes(Map<TypeReference, TypeReference> types) {
    this.freshSliceResultTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * The receiver types whose subscripts adding an axis without a slice, {@code x[..., None]},
   * allocate their result (wala/ML#400), each mapped to the type of the result. Empty by default,
   * when such a subscript allocates as a slice of the same receiver does, by the {@link
   * #freshSliceResultTypes}.
   */
  private Map<TypeReference, TypeReference> freshAxisResultTypes = Collections.emptyMap();

  /**
   * Names the receiver types whose subscripts adding an axis allocate (wala/ML#400); see {@link
   * #freshAxisResultTypes}.
   *
   * @param types Each receiver type mapped to the type of the result.
   */
  public void setFreshAxisResultTypes(Map<TypeReference, TypeReference> types) {
    this.freshAxisResultTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * The result types of a subscript adding an axis: the {@link #freshAxisResultTypes} when any are
   * named, the {@link #freshSliceResultTypes} otherwise.
   *
   * @return The types.
   */
  private Map<TypeReference, TypeReference> axisResultTypes() {
    return freshAxisResultTypes.isEmpty() ? freshSliceResultTypes : freshAxisResultTypes;
  }

  /**
   * The receiver instance of the dispatch being resolved, while a target for it is chosen
   * (wala/ML#1012). WALA resolves a dispatching call once per receiver instance but hands the
   * method target selector only the instance's concrete type, and a program instance's concrete
   * type is a plain object: the class it belongs to is recorded only by the constructor that
   * allocated it, which the instance key carries. A selector that dispatches a call on an instance
   * reads the instance here, so the target is decided by that instance alone, never by the callee's
   * points-to set as it stands mid-solve. {@code null} outside a dispatch.
   */
  private InstanceKey dispatchReceiver;

  /**
   * The receiver instance of the dispatch whose target is being chosen; see {@link
   * #dispatchReceiver}.
   *
   * @return The receiver instance, or {@code null} outside a dispatch.
   */
  public InstanceKey getDispatchReceiver() {
    return this.dispatchReceiver;
  }

  @Override
  protected CGNode getTargetForCall(
      CGNode caller, CallSiteReference site, IClass recv, InstanceKey[] iKey) {
    InstanceKey enclosing = this.dispatchReceiver;
    this.dispatchReceiver = site.isDispatch() && iKey != null && iKey.length > 0 ? iKey[0] : null;
    try {
      CGNode target = super.getTargetForCall(caller, site, recv, iKey);
      return target != null && isInfeasibleExactArityCall(caller, site, target) ? null : target;
    } finally {
      this.dispatchReceiver = enclosing;
    }
  }

  /**
   * The array types whose arithmetic yields a fresh array (wala/ML#1009), each mapped to the type
   * of the result: a binary operator with an operand of a key type gets, beside whatever else it
   * produces, a fresh allocation of the mapped type at the operator's instruction index. Without
   * one, {@code x / 255.0} on an array has an empty points-to set, so a tuple, list or field that
   * stores it holds nothing, and every read through that container finds no value although the
   * operator's own result is typed. Empty by default, so a client that names no array types sees no
   * change; the tensor analysis names its tensor and array types.
   */
  private Map<TypeReference, TypeReference> freshBinaryOpResultTypes = Collections.emptyMap();

  /**
   * The length of each {@code *args} pack whose call fixes it: the positional arguments from the
   * {@code *args} formal's index on, when no starred argument can add to them. A pack is allocated
   * at its call rather than by a {@code new} of the caller's IR, so its length is not read off a
   * literal; recorded when the pack is allocated, before its key can reach a reader. A pack a
   * library summary's call allocates is recorded as unknown, {@code -1}, since such a call pads its
   * arguments. Two targets of one call with different {@code *args} indices share one pack, and a
   * length they disagree on is recorded as unknown, {@code -1}; a reader that already read the
   * first target's length keeps it, so the two targets' slices may then miss an element (rare: a
   * polymorphic call whose targets declare {@code *args} at different positions).
   */
  private final Map<InstanceKey, Integer> packLengths = HashMapFactory.make();

  /**
   * The tuples {@code d.items()} allocates (wala/ML#1107), recorded when allocated, before the key
   * can reach a reader, so a copy that sees one in its pair's points-to set already knows it is
   * one. Each holds the dictionaries it stands for under {@value #ITEMS_RECEIVER_FIELD}.
   */
  private final Set<InstanceKey> itemsTuples = HashSetFactory.make();

  /**
   * The exact leading elements of each tuple concatenation whose left operand is a tuple literal,
   * by the concatenation's node and instruction index: the literal's length. A tuple cannot grow,
   * so in {@code (first,) + rest} element {@code i} below that length is the literal's element
   * {@code i} whatever {@code rest} holds. Recorded when the operator is visited, before its result
   * can be allocated, so a constant subscript never reads a result before its prefix is known.
   *
   * <p>It also holds a starred tuple literal's exact prefix, by the literal's node and allocation
   * site, the shortest of the layouts its starred elements may give it (wala/ML#989). That is
   * recorded while the literal's own node is visited, before the literal can reach a read
   * elsewhere. It holds, as well, the containers the summaries of {@code zip}, {@code list} and
   * {@code tuple} return, whose positions below {@link BuiltinFunctions#POSITIONS} are exact
   * (wala/ML#1486).
   */
  private final Map<Pair<CGNode, Integer>, Integer> exactListOperationPrefixes =
      HashMapFactory.make();

  /**
   * The starred tuple displays whose exact prefixes {@link #exactListOperationPrefixes} holds, by
   * node and allocation site. Their prefix fields are cataloged, so a copy of one, such as a
   * dataset's element, has them too (wala/ML#989); a concatenation's are not.
   */
  private final Set<Pair<CGNode, Integer>> starredDisplays = HashSetFactory.make();

  /**
   * A layout a starred tuple literal may have: the value numbers, in the literal's node, of its
   * elements in order, and the arm each φ on the way to it took.
   *
   * @param elements The elements' value numbers, in order.
   * @param arms The arm taken, by the value number each φ defines.
   */
  private record StarredLayout(List<Integer> elements, Map<Integer, Integer> arms) {

    /**
     * This layout, reached through an arm of a φ.
     *
     * @param phi The value number the φ defines.
     * @param arm The arm.
     * @return The layout, or {@code null} when it already took another arm of that φ.
     */
    StarredLayout taking(int phi, int arm) {
      Integer taken = arms.get(phi);
      if (taken != null) return taken == arm ? this : null;
      Map<Integer, Integer> joined = new HashMap<>(arms);
      joined.put(phi, arm);
      return new StarredLayout(elements, Map.copyOf(joined));
    }

    /**
     * This layout followed by another's elements.
     *
     * @param next The other layout.
     * @return The layout, or {@code null} when the two took different arms of one φ.
     */
    StarredLayout followedBy(StarredLayout next) {
      Map<Integer, Integer> joined = new HashMap<>(arms);
      for (Map.Entry<Integer, Integer> arm : next.arms().entrySet()) {
        Integer taken = joined.putIfAbsent(arm.getKey(), arm.getValue());
        if (taken != null && !taken.equals(arm.getValue())) return null;
      }
      List<Integer> all = new ArrayList<>(elements);
      all.addAll(next.elements());
      return new StarredLayout(List.copyOf(all), Map.copyOf(joined));
    }
  }

  /**
   * Names the array types whose arithmetic allocates a result (wala/ML#1009); see {@link
   * #freshBinaryOpResultTypes}.
   *
   * @param types Each operand type mapped to the type of the result it yields.
   */
  public void setFreshBinaryOpResultTypes(Map<TypeReference, TypeReference> types) {
    this.freshBinaryOpResultTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * The element types whose element reads get an allocation of their own (wala/ML#1009): an element
   * bound by iterating an array, as the {@code next} a loop is lowered to reads it, or by
   * subscripting an array with an index, is an array of the receiver's kind one rank down. Each
   * concrete receiver type maps to the type of its element. Empty by default; see {@link
   * #setFreshElementTypes}.
   */
  private Map<TypeReference, TypeReference> freshElementTypes = Collections.emptyMap();

  /**
   * Names the element types whose element reads allocate (wala/ML#1009); see {@link
   * #freshElementTypes}.
   *
   * @param types Each concrete receiver type whose element reads allocate, mapped to the type of
   *     the element.
   */
  public void setFreshElementTypes(Map<TypeReference, TypeReference> types) {
    this.freshElementTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * The receiver types whose element reads and slices share the receiver's storage, so that a store
   * into one stores into the receiver (wala/ML#1491); see {@link #VIEW_BASE_FIELD}. Empty by
   * default, when an element or a slice is a value of its own.
   */
  private Set<TypeReference> viewTypes = Collections.emptySet();

  /**
   * Names the receiver types whose element reads and slices are views of them (wala/ML#1491); see
   * {@link #viewTypes}.
   *
   * @param types The receiver types.
   */
  public void setViewTypes(Set<TypeReference> types) {
    this.viewTypes = types == null ? Collections.emptySet() : Set.copyOf(types);
  }

  /**
   * Whether a value is a list literal its body allocates, as a list of indices is.
   *
   * @param du The body's def-use.
   * @param vn The value.
   * @return {@code true} iff an allocation of a list defines {@code vn}.
   */
  private static boolean isListLiteral(DefUse du, int vn) {
    return vn > 0
        && du.getDef(vn) instanceof SSANewInstruction allocation
        && allocation.getConcreteType().equals(PythonTypes.list);
  }

  /**
   * The views read by an index held in a value, each with the node and value number of that index,
   * which may prove to be an array of indices or a mask, whose read copies (wala/ML#1493); see
   * {@link #retractViewBases}.
   */
  private final Map<InstanceKey, Set<Pair<CGNode, Integer>>> viewIndices = HashMapFactory.make();

  /**
   * The views read by an index held in a value, each with the node and value number of the index. A
   * client that proves every such index of a view to be an array of indices of rank one or more, or
   * a mask, whose read copies, may retract the view's bases (wala/ML#1493).
   *
   * @return The views and their indices, unmodifiable.
   */
  public Map<InstanceKey, Set<Pair<CGNode, Integer>>> getViewIndices() {
    return Collections.unmodifiableMap(viewIndices);
  }

  /**
   * Retracts a view's bases, once its client has proven that it is no view but a copy, as a read by
   * an array of indices or a mask is (wala/ML#1493). The bases are read only by a mod-ref query, so
   * the retraction changes nothing else the analysis computed. It must precede the freezing of the
   * points-to sets.
   *
   * @param view The view.
   */
  public void retractViewBases(InstanceKey view) {
    IField field = resolveRootField(getClassHierarchy(), VIEW_BASE_FIELD);
    if (field == null) return;
    PointerKey key =
        ((AstPointerKeyFactory) getPointerKeyFactory()).getPointerKeyForInstanceField(view, field);
    if (getSystem().isImplicit(key)) return;
    getSystem().findOrCreatePointsToSet(key).removeAll();
  }

  /**
   * Records a view's base, when the base is of a {@linkplain #setViewTypes view type}.
   *
   * @param view The view, an element read or a slice of {@code base}.
   * @param base The object it is read off.
   */
  private void recordViewBase(InstanceKey view, InstanceKey base) {
    if (!viewTypes.contains(base.concreteType().getReference())) return;
    IField field = resolveRootField(getClassHierarchy(), VIEW_BASE_FIELD);
    if (field == null) return;
    getSystem()
        .newConstraint(
            ((AstPointerKeyFactory) getPointerKeyFactory())
                .getPointerKeyForInstanceField(view, field),
            base);
  }

  /**
   * The types of the objects an application of a layer converts in its input (wala/ML#1428), each
   * mapped to the type of its conversion; see {@link CallInputOperator}. Empty by default, when the
   * input passes to {@code call} as it is.
   */
  private Map<TypeReference, TypeReference> callInputConversions = Collections.emptyMap();

  /**
   * The type of the conversion of a number or a boolean in an input; see {@link CallInputOperator}.
   */
  private TypeReference callInputScalarType;

  /** The classes whose instances in an input are copied with their contents converted. */
  private Set<TypeReference> callInputStructureTypes = Collections.emptySet();

  /** The copies of structures in inputs whose fields are already bound. */
  private final Set<InstanceKey> callInputCopies = HashSetFactory.make();

  /** The arguments each converted {@code inputs} formal is bound to (wala/ML#1428). */
  private final Map<PointerKey, Set<PointerKey>> callInputArguments = HashMapFactory.make();

  /**
   * The arguments a layer's {@code inputs} formal takes converted (wala/ML#1428). The binding is no
   * assignment, so the propagation system's assignment graph has no edge for it, and a walk back
   * from the formal to what created its value steps to these instead.
   *
   * @param formal A formal's pointer key.
   * @return The arguments bound to it through a conversion, empty for any other key.
   */
  public Set<PointerKey> getCallInputArguments(PointerKey formal) {
    synchronized (callInputArguments) {
      Set<PointerKey> arguments = callInputArguments.get(formal);
      return arguments == null ? Collections.emptySet() : Set.copyOf(arguments);
    }
  }

  /**
   * Names the conversion an application of a layer makes of its input before it runs {@code call}
   * (wala/ML#1428): an object of a type {@code types} names is converted to one of the type it maps
   * to, a number or a boolean to one of {@code scalar}, and an instance of one of {@code
   * structures} is copied with its contents converted, at any depth. Anything else passes as it is.
   *
   * @param types Each type converted, mapped to the type of its conversion.
   * @param scalar The type of the conversion of a number or a boolean.
   * @param structures The classes copied with their contents converted.
   */
  public void setCallInputConversions(
      Map<TypeReference, TypeReference> types,
      TypeReference scalar,
      Set<TypeReference> structures) {
    this.callInputConversions = types == null ? Collections.emptyMap() : Map.copyOf(types);
    this.callInputScalarType = scalar;
    this.callInputStructureTypes =
        structures == null ? Collections.emptySet() : Set.copyOf(structures);
  }

  /**
   * The attributes the model attaches to each instance of an array type, per attribute name the
   * summary class of the attached method (wala/ML#1009). A fresh array the builder allocates (a
   * slice's or an arithmetic result's) receives them, so it dispatches as an array a summary
   * allocates does. Empty by default.
   */
  private Map<TypeReference, Map<String, TypeReference>> freshArrayAttributes =
      Collections.emptyMap();

  /**
   * Names the per-instance attributes of array types; see {@link #freshArrayAttributes}.
   *
   * @param attributes Each array type mapped to its attributes' summary classes by name.
   */
  public void setFreshArrayAttributes(Map<TypeReference, Map<String, TypeReference>> attributes) {
    this.freshArrayAttributes =
        attributes == null ? Collections.emptyMap() : Map.copyOf(attributes);
  }

  /**
   * The attribute reads that get an allocation of their own (<a
   * href="https://github.com/wala/ML/issues/1104">wala/ML#1104</a>): per attribute name, each
   * concrete receiver type mapped to the type of the value the attribute reads, as a tensor's
   * {@code shape} is a shape object. The value receives the attributes {@link
   * #freshArrayAttributes} names for its type. Empty by default; see {@link
   * #setFreshAttributeTypes}.
   */
  private Map<String, Map<TypeReference, TypeReference>> freshAttributeTypes =
      Collections.emptyMap();

  /**
   * Names the attribute reads that allocate; see {@link #freshAttributeTypes}.
   *
   * @param types Each attribute name mapped to its receiver types' value types.
   */
  public void setFreshAttributeTypes(Map<String, Map<TypeReference, TypeReference>> types) {
    this.freshAttributeTypes = types == null ? Collections.emptyMap() : Map.copyOf(types);
  }

  /**
   * Where the receiver of a describing attribute holds the structure the attribute describes
   * (wala/ML#1280); see {@link DescriptorAttribute}.
   *
   * @param gate The receiver's field that must hold a value before the source is read, or {@code
   *     null} for a source that is always read. A points-to set only grows, so a source cannot be
   *     read only while a field is empty, and a gate names a field that holds a value exactly when
   *     the source is the receiver's.
   * @param path The fields that lead from the receiver to the structure, never empty.
   * @param located Whether each description records its receiver and its path in the structure
   *     ({@link DescriptorKey#getReceiver}, {@link DescriptorKey#getPath}). A located source holds
   *     values the receiver's own are computed from, as the return of a function a dataset maps
   *     stands for the element of every dataset made from the mapped one, so a client reads what a
   *     description describes from the receiver, at the path, and not from the value copied.
   */
  public record DescriptorSource(String gate, List<String> path, boolean located) {
    public DescriptorSource {
      path = List.copyOf(path);
      if (path.isEmpty()) throw new IllegalArgumentException("A descriptor source has no path.");
    }
  }

  /**
   * An attribute whose read describes a structure its receiver holds (wala/ML#1280): the read
   * returns a copy of the structure each of the receiver's sources holds, with a fresh object of
   * the descriptor class in place of each value that is no structure, as a dataset's element
   * specification has the nesting of its element and a specification where the element has a
   * tensor.
   *
   * @param receivers The classes whose instances have the attribute.
   * @param sources Where a receiver holds the described structure.
   * @param structures The classes copied as structure; a value of any other class is described.
   * @param descriptor The class of the object that describes a value.
   */
  public record DescriptorAttribute(
      Set<TypeReference> receivers,
      List<DescriptorSource> sources,
      Set<TypeReference> structures,
      TypeReference descriptor) {
    public DescriptorAttribute {
      receivers = Set.copyOf(receivers);
      sources = List.copyOf(sources);
      structures = Set.copyOf(structures);
    }
  }

  /**
   * The attributes whose read describes a structure, by name (wala/ML#1280); see {@link
   * DescriptorAttribute}. Empty by default, so a client that names none sees no change.
   */
  private Map<String, DescriptorAttribute> descriptorAttributes = Collections.emptyMap();

  /**
   * Names the attributes whose read describes a structure (wala/ML#1280); see {@link
   * DescriptorAttribute}.
   *
   * @param attributes Each attribute name mapped to what its read describes.
   */
  public void setDescriptorAttributes(Map<String, DescriptorAttribute> attributes) {
    this.descriptorAttributes =
        attributes == null ? Collections.emptyMap() : Map.copyOf(attributes);
  }

  /**
   * An allocation that happens only when a value the allocating method reads from a field may be of
   * the allocation's own type (wala/ML#1088): a summary cannot branch on a value's type, so the
   * builder decides it from the points-to set of the read. With {@code anyInstance}, the read need
   * only hold some instance, of any type, as a read of a field whose store leaves out the values
   * the allocation is not for does (wala/ML#1367).
   *
   * @param conditionField The field whose read the allocation depends on.
   * @param type The allocated type, which the read must be able to hold unless {@code anyInstance}.
   * @param anyInstance Whether any instance the read may hold meets the condition.
   */
  public record ConditionalAllocation(
      String conditionField, TypeReference type, boolean anyInstance) {
    /**
     * An allocation conditional on the read's holding an instance of the allocated type.
     *
     * @param conditionField The field whose read the allocation depends on.
     * @param type The allocated type, which the read must be able to hold.
     */
    public ConditionalAllocation(String conditionField, TypeReference type) {
      this(conditionField, type, false);
    }
  }

  /**
   * The conditional allocations, by the summary class whose method allocates (wala/ML#1088,
   * wala/ML#464); see {@link ConditionalAllocation}. A class may name several, each of a distinct
   * type. Empty by default, so a client that names none sees no change.
   */
  private Map<TypeReference, List<ConditionalAllocation>> conditionalAllocations =
      Collections.emptyMap();

  /**
   * Names the conditional allocations (wala/ML#1088, wala/ML#464); see {@link
   * ConditionalAllocation}.
   *
   * @param allocations Each summary class mapped to the allocations its method makes conditionally,
   *     each of a distinct type.
   */
  public void setConditionalAllocations(
      Map<TypeReference, List<ConditionalAllocation>> allocations) {
    this.conditionalAllocations =
        allocations == null ? Collections.emptyMap() : Map.copyOf(allocations);
  }

  /**
   * The summary class whose call mirrors a structure into a dataset's element (wala/ML#1190), or
   * {@code null} when no client names one; see {@link ElementMirrorOperator}.
   */
  private TypeReference elementMirrorType;

  /**
   * The summary class whose call makes an enumerated dataset's element (wala/ML#1190), or {@code
   * null} when no client names one; see {@link EnumeratedElementOperator}.
   */
  private TypeReference elementEnumerateType;

  /** The class of a mirrored structure's leaves; see {@link ElementMirrorOperator}. */
  private TypeReference elementLeafType;

  /** The classes a mirror copies as structure; any other key it meets is a leaf. */
  private Set<TypeReference> elementStructureTypes = Collections.emptySet();

  /**
   * The summary class whose call spreads a dataset's element into the arguments of {@code map}'s
   * function, one call per arity, and mirrors each call's return into the mapped dataset's element
   * once that arity occurs (wala/ML#164), or {@code null} when no client names one; see {@link
   * MapSpreadOperator}.
   */
  private TypeReference elementMapSpreadType;

  /**
   * The library summary classes whose calls pass a function exactly the program's positional
   * arguments, not padded to a fixed count, so a {@code *args} pack such a call allocates has their
   * length (wala/ML#164); see {@link #setExactArityCallers}.
   */
  private Set<TypeReference> exactArityCallers = Collections.emptySet();

  /**
   * Names the library summary classes whose calls pass exactly the program's positional arguments,
   * as {@code map}'s one call per arity does (wala/ML#164), so a {@code *args} pack they allocate
   * has a known length.
   *
   * @param callers The summary classes.
   */
  public void setExactArityCallers(Set<TypeReference> callers) {
    this.exactArityCallers = callers == null ? Collections.emptySet() : Set.copyOf(callers);
  }

  /** The most positional arguments {@link #elementMapSpreadType} spreads a tuple element into. */
  private int elementMapMaxArity;

  /**
   * The field of a mapped dataset holding its function's returns; see {@link MapSpreadOperator}.
   */
  private String elementMapReturnField;

  /** The field of a mapped dataset holding its marker that its element is not mirrored. */
  private static final String ELEMENT_MAP_LEGACY_FIELD = "legacy_element";

  /**
   * The mapped datasets whose receiver's element is a tuple longer than {@code map}'s calls spread
   * into, so their element is unknown (wala/ML#164).
   */
  private final Set<InstanceKey> mapOverflowDatasets = HashSetFactory.make();

  /**
   * Whether a mapped dataset's element is unknown because its receiver's element is a tuple longer
   * than {@code map}'s calls spread into (wala/ML#164).
   *
   * @param dataset The mapped dataset's key.
   * @return {@code true} iff its element is unknown for that reason.
   */
  public boolean isMapOverflow(InstanceKey dataset) {
    return mapOverflowDatasets.contains(dataset);
  }

  /**
   * The field of the holder {@link #elementMapSpreadType}'s call fills that holds positional
   * argument {@code i} of the call of arity {@code n}.
   *
   * @param n The arity.
   * @param i The position.
   * @return The field's name.
   */
  public static String mapArgumentField(int n, int i) {
    return "argument_" + n + "_" + i;
  }

  /**
   * The field of the holder {@link #elementMapSpreadType}'s call fills that holds the function's
   * copy of the element's containers.
   */
  public static final String MAP_RECEIVED_FIELD = "received";

  /**
   * The summary class whose call mirrors a structure of datasets into a zip's element
   * (wala/ML#164), or {@code null} when no client names one: as {@link #elementMirrorType} does,
   * except that a dataset in the structure is replaced by its own element.
   */
  private TypeReference elementZipType;

  /**
   * The summary class whose call joins the elements of a sequence of datasets into one dataset's
   * element (wala/ML#1215), or {@code null} when no client names one: as {@link #elementZipType}
   * does, except that the sequence itself is not copied, so the element is any one dataset's.
   */
  private TypeReference elementJoinType;

  /** The classes of a dataset a zip's structure holds; see {@link #elementZipType}. */
  private Set<TypeReference> elementZipDatasetTypes = Collections.emptySet();

  /** The field of a dataset holding its mirrored element; see {@link #elementZipType}. */
  private String elementZipElementField;

  /**
   * The field of a dataset holding its marker that its element is not mirrored; see {@link
   * #elementZipType}.
   */
  private String elementZipLegacyField;

  /**
   * The paths from its element's root at which each mirrored key was reached, keyed by the mirror
   * key; a key reached along several paths has each. A path is a list of the catalog's own values:
   * an {@link Integer} for a tuple's position, a {@link String} for a dict's key.
   */
  private final Map<InstanceKey, Set<List<Object>>> elementMirrorPaths = HashMapFactory.make();

  /**
   * The mirror keys reached along a path longer than the mirror records: each stands for whatever
   * the structure holds below the cutoff, so it reads as the unknown-marked element, not as ⊥.
   */
  private final Set<InstanceKey> elementMirrorCutoffs = HashSetFactory.make();

  /**
   * The field names of each namedtuple instance by position (wala/ML#1210), as its type's names
   * arrive: an instance's catalog names its positions alone, so a copy of the instance learns its
   * names here. A position may have several names, where one site constructs either of two
   * namedtuple types.
   */
  private final Map<InstanceKey, Map<Integer, Set<String>>> namedTupleFieldNames =
      HashMapFactory.make();

  /** The copies of each namedtuple instance in a dataset's element, keyed by the instance. */
  private final Map<InstanceKey, Set<InstanceKey>> namedTupleCopies = HashMapFactory.make();

  /**
   * Names the classes of dataset element mirroring (wala/ML#1190): a call whose callee is an
   * instance of {@code mirror} returns a copy of its first argument's structure, with the second
   * argument as the dataset whose element it is.
   *
   * @param mirror The summary class whose call mirrors a structure.
   * @param leaf The class of a mirrored leaf.
   * @param structures The classes copied as structure.
   */
  public void setElementMirror(
      TypeReference mirror, TypeReference leaf, Set<TypeReference> structures) {
    this.elementMirrorType = mirror;
    this.elementLeafType = leaf;
    this.elementStructureTypes =
        structures == null ? Collections.emptySet() : Set.copyOf(structures);
  }

  /**
   * The summary class whose call makes a list of its argument (wala/ML#1265), or {@code null} when
   * no client names one; see {@link #setListWrap}.
   */
  private TypeReference listWrapType;

  /**
   * Names the class of list wrapping (wala/ML#1265): a call {@code wrap(x)} whose callee is an
   * instance of {@code wrap} returns {@code x} itself where {@code x} is a list or tuple, and
   * otherwise a fresh one-element list holding {@code x} ({@link ListWrapKey}); {@code None} adds
   * nothing. Keras's {@code RNN} makes the state list it hands its cell from an initial state this
   * way.
   *
   * @param wrap The summary class whose call wraps.
   */
  public void setListWrap(TypeReference wrap) {
    this.listWrapType = wrap;
  }

  /**
   * The summary class whose call returns the leaves of its argument (wala/ML#1067), or {@code null}
   * when no client names one; see {@link #setStructureLeaves}.
   */
  private TypeReference structureLeavesType;

  /**
   * Names the class of structure flattening (wala/ML#1067): a call {@code leaves(x)} whose callee
   * is an instance of {@code leaves} returns every value {@code x} holds that is not itself a
   * structure, read through however many structures nest, and {@code x} itself where it is no
   * structure. A structure is a list, a tuple, a dict or a namedtuple instance. A library function
   * that applies a function to each leaf of a nested structure calls the function on this result.
   *
   * @param leaves The summary class whose call returns its argument's leaves.
   */
  public void setStructureLeaves(TypeReference leaves) {
    this.structureLeavesType = leaves;
  }

  /**
   * The summary class whose call returns its first argument once its second holds anything
   * (wala/ML#1067), or {@code null} when no client names one; see {@link #setPresenceGate}.
   */
  private TypeReference presenceGateType;

  /**
   * Names the class of a presence gate (wala/ML#1067): a call {@code gate(value, condition)} whose
   * callee is an instance of {@code gate} returns what {@code value} holds once {@code condition}
   * holds anything, and nothing until then. A library summary that calls a function only where an
   * optional argument was passed calls the function through this result, so the call has no target
   * where the argument is absent, and no defaulted parameter of the function is bound to an
   * argument that holds nothing.
   *
   * @param gate The summary class whose call gates.
   */
  public void setPresenceGate(TypeReference gate) {
    this.presenceGateType = gate;
  }

  /**
   * The summary class whose call rebuilds its first argument around its later ones (wala/ML#1280),
   * or {@code null} when no client names one; see {@link #setStructureRebuild}.
   */
  private TypeReference structureRebuildType;

  /**
   * Names the class of structure rebuilding (wala/ML#1280): a call {@code rebuild(structure, value,
   * ...)} whose callee is an instance of {@code rebuild} returns the nesting of {@code structure},
   * a fresh copy of each list, tuple, dict and namedtuple instance it holds, with what the later
   * arguments hold in the place of every value that is not itself one of those; where {@code
   * structure} is none of those, the call returns what the later arguments hold. A library function
   * that returns a structure of the results of a function it applied to each leaf of a nested
   * structure returns this call's result; see {@link #setStructureLeaves}.
   *
   * @param rebuild The summary class whose call rebuilds a structure.
   */
  public void setStructureRebuild(TypeReference rebuild) {
    this.structureRebuildType = rebuild;
  }

  /**
   * The summary class whose call projects the leaves of its argument (wala/ML#1280), or {@code
   * null} when no client names one; see {@link #setStructureProjection}.
   */
  private TypeReference structureProjectionType;

  /**
   * The fields a structure projection reads off a leaf, each off what the one before it holds; see
   * {@link #setStructureProjection}.
   */
  private List<String> structureProjectionPath = List.of();

  /**
   * Names the class of structure projection (wala/ML#1280): a call {@code project(structure)} whose
   * callee is an instance of {@code projection} returns the nesting of {@code structure}, a fresh
   * copy of each list, tuple, dict and namedtuple instance it holds, as a structure rebuild copies
   * them ({@link #setStructureRebuild}), with, in the place of every value that is not itself one
   * of those, what that value holds at the path of fields; where {@code structure} is none of
   * those, the call returns what it holds at the path. A summary of a library function that makes
   * one object out of a structure of objects calls it where the new object needs, in that nesting,
   * something each of them carries. A value that holds nothing at the path leaves its place empty.
   * A value reaches a place without an edge of the pointer analysis's flow graph, so a dataflow
   * over that graph does not carry what it holds into the place.
   *
   * @param projection The summary class whose call projects a structure.
   * @param path The fields that lead from a leaf to what takes its place, never empty.
   */
  public void setStructureProjection(TypeReference projection, List<String> path) {
    if (path.isEmpty()) throw new IllegalArgumentException("A structure projection has no path.");
    this.structureProjectionType = projection;
    this.structureProjectionPath = List.copyOf(path);
  }

  /**
   * Names the class of {@code map}'s spreading (wala/ML#164): a call {@code spread(element, holder,
   * legacy, argument, r_1, ..., r_max, dataset)} whose callee is an instance of {@code spread}
   * spreads each key of {@code element} as {@code tf.data} does. An exact tuple of {@code n}
   * members fills the holder's {@link #mapArgumentField fields} for arity {@code n}, one per
   * member, and any other key fills the single argument of arity 1 whole. Once arity {@code n}
   * occurs, the return {@code r_n} becomes the call's result and is stored on {@code dataset}'s
   * {@code returnField}. A receiver whose element is not mirrored, which {@code legacy} marks,
   * passes {@code argument} to arity 1 and stores {@code r_1} unmirrored.
   *
   * @param spread The summary class whose call spreads.
   * @param maxArity The most positional arguments a tuple is spread into.
   * @param returnField The field of the mapped dataset holding the function's returns.
   */
  public void setElementMap(TypeReference spread, int maxArity, String returnField) {
    this.elementMapSpreadType = spread;
    this.elementMapMaxArity = maxArity;
    this.elementMapReturnField = returnField;
  }

  /**
   * Names the summary class whose call makes the element of an enumerated dataset (wala/ML#1190): a
   * call whose callee is an instance of {@code enumerate} returns a tuple whose position 0 is a
   * leaf, the index, and whose position 1 mirrors its first argument, the receiver's mirrored
   * element, with the second argument as the dataset whose element it is. It is a mirror call in
   * every other respect; see {@link #setElementMirror}.
   *
   * @param enumerate The summary class whose call makes the element.
   */
  public void setElementEnumerate(TypeReference enumerate) {
    this.elementEnumerateType = enumerate;
  }

  /**
   * Names the classes of zip element mirroring (wala/ML#164): a call whose callee is an instance of
   * {@code zip} mirrors its first argument's structure as {@link #setElementMirror}'s class does,
   * except that an instance of a {@code datasets} class in it is replaced by the copy of that
   * dataset's element, held in its {@code elementField}. A dataset whose element is not mirrored
   * passes its {@code legacyField} marker to the zip's dataset, so iterating the zip still
   * allocates the element its generator types.
   *
   * @param zip The summary class whose call mirrors a structure of datasets.
   * @param datasets The classes of a dataset whose allocations write both fields.
   * @param elementField The field of a dataset holding its mirrored element.
   * @param legacyField The field of a dataset holding its marker that its element is not mirrored.
   */
  public void setElementZip(
      TypeReference zip, Set<TypeReference> datasets, String elementField, String legacyField) {
    this.elementZipType = zip;
    this.elementZipDatasetTypes = Set.copyOf(datasets);
    this.elementZipElementField = elementField;
    this.elementZipLegacyField = legacyField;
  }

  /**
   * Names the class of element joining (wala/ML#1215): a call whose callee is an instance of {@code
   * join} copies into its result the element of each dataset its first argument, a list or a tuple,
   * holds, each at the root, so the result is any one dataset's element. The datasets' classes and
   * fields are those {@link #setElementZip} names, and a dataset whose element is not mirrored
   * passes its marker as a zipped one does.
   *
   * @param join The summary class whose call joins the elements.
   */
  public void setElementJoin(TypeReference join) {
    this.elementJoinType = join;
  }

  /**
   * The summary class whose call mirrors a dataset's declared structure into its element
   * (wala/ML#164), or {@code null} when no client names one; see {@link #setElementDeclared}.
   */
  private TypeReference elementDeclaredType;

  /**
   * The field of a dataset holding its marker that its element is not mirrored; see {@link
   * #setElementDeclared}.
   */
  private String elementDeclaredLegacyField;

  /**
   * The positions of the parameters a method passes as declared structures to a call of {@link
   * #elementDeclaredType}, by method; empty for a method that makes no such call.
   */
  private final Map<IMethod, Set<Integer>> declaredStructureParameters = HashMapFactory.make();

  /**
   * The nodes some call reaches without passing any of the structures they declare their element
   * by, so the element is not declared there; see {@link #setElementDeclared}.
   */
  private final Set<CGNode> undeclaredElementNodes = HashSetFactory.make();

  /** The declared element calls started in each node, which a later undeclared call completes. */
  private final Map<CGNode, Set<DeclaredElementCallOperator>> declaredElementCalls =
      HashMapFactory.make();

  /**
   * Names the summary class of declared element mirroring (wala/ML#164): a call {@code
   * declared(signature, dataset, types, marker)} whose callee is an instance of {@code declared}
   * returns a copy of the structures its {@code signature} and {@code types} arguments declare, as
   * {@link #setElementMirror}'s class copies its one structure, and {@code None} declares nothing.
   * Where a call of the summary method passes neither argument, the dataset's element is not
   * declared, so the {@code marker} argument's keys reach the dataset's {@code legacyField}, and an
   * iterator over it allocates the element its generator types. Whether a call passes an argument
   * is read from the call itself, positionally or by keyword, so the decision only grows as calls
   * arrive.
   *
   * @param declared The summary class whose call mirrors a declared structure.
   * @param legacyField The field of a dataset holding its marker that its element is not mirrored.
   */
  public void setElementDeclared(TypeReference declared, String legacyField) {
    this.elementDeclaredType = declared;
    this.elementDeclaredLegacyField = legacyField;
  }

  /**
   * The summary class whose call makes a dataset's element a pair where its flag is the literal
   * {@code True} (wala/ML#164), or {@code null} when no client names one; see {@link
   * #setElementSupervised}.
   */
  private TypeReference elementSupervisedType;

  /**
   * The field of a dataset holding its marker that its element is not mirrored; see {@link
   * #setElementSupervised}.
   */
  private String elementSupervisedLegacyField;

  /**
   * The positions of the parameters a method passes as the flag of a call of {@link
   * #elementSupervisedType}, by method; empty for a method that makes no such call.
   */
  private final Map<IMethod, Set<Integer>> supervisedFlagParameters = HashMapFactory.make();

  /** The nodes some call reaches passing the literal {@code True} as each flag they read. */
  private final Set<CGNode> supervisedElementNodes = HashSetFactory.make();

  /** The nodes some call reaches passing a flag other than the literal {@code True}, or none. */
  private final Set<CGNode> unsupervisedElementNodes = HashSetFactory.make();

  /** The supervised element calls started in each node, which a later call of the node decides. */
  private final Map<CGNode, Set<SupervisedElementCallOperator>> supervisedElementCalls =
      HashMapFactory.make();

  /**
   * Names the summary class of supervised element mirroring (wala/ML#164): a call {@code
   * supervised(flag, dataset, marker)} whose callee is an instance of {@code supervised} returns a
   * pair of two leaves, typed by the dataset's generator at positions 0 and 1, once a call of the
   * summary method passes the literal {@code True} as the parameter it passes as {@code flag}. Once
   * a call passes anything else there, a value that is no literal or no argument at all, the {@code
   * marker} argument's keys reach the dataset's {@code legacyField}, so a dataset some call reaches
   * both ways is not mirrored, and an iterator over it allocates the element its generator types.
   * Both are read from the call itself, positionally or by keyword, not from the flag's points-to
   * set, so the decision only grows as calls arrive.
   *
   * @param supervised The summary class whose call makes the pair.
   * @param legacyField The field of a dataset holding its marker that its element is not mirrored.
   */
  public void setElementSupervised(TypeReference supervised, String legacyField) {
    this.elementSupervisedType = supervised;
    this.elementSupervisedLegacyField = legacyField;
  }

  /**
   * The paths at which a mirrored key was reached from its element's root (wala/ML#1190).
   *
   * @param key A key a mirror allocated.
   * @return The paths, each a list of the catalog's values, an {@link Integer} for a tuple's
   *     position and a {@link String} for a dict's key; empty for a key no mirror allocated.
   */
  public Set<List<Object>> getElementMirrorPaths(InstanceKey key) {
    Set<List<Object>> paths = elementMirrorPaths.get(key);
    return paths == null ? Collections.emptySet() : Collections.unmodifiableSet(paths);
  }

  /**
   * Whether a mirror reached a key only past the path length it records (wala/ML#1190), so the key
   * stands for an unknown remainder of the structure.
   *
   * @param key A key.
   * @return {@code true} iff the key is such a cutoff.
   */
  public boolean isElementMirrorCutoff(InstanceKey key) {
    return elementMirrorCutoffs.contains(key);
  }

  /**
   * Whether a key is a leaf a mirror allocated (wala/ML#1190).
   *
   * @param key A key.
   * @return {@code true} iff the key is a mirrored leaf.
   */
  public boolean isElementMirrorLeaf(InstanceKey key) {
    return key instanceof ElementMirrorKey mirrored && mirrored.isLeaf();
  }

  /**
   * The field stores that leave out instances of some classes, by the class of the allocation
   * stored into and the field's name (wala/ML#997); see {@link ExcludingAssignOperator}. Empty by
   * default, so a client that names none sees no change.
   */
  private Map<TypeReference, Map<String, Set<TypeReference>>> excludingStores =
      Collections.emptyMap();

  /**
   * Names the field stores that leave out instances of some classes (wala/ML#997): a summary that
   * stores a value into a field of an object it allocates cannot branch on the value's type, so the
   * builder drops the instances the field must not hold. A Keras {@code fit} packs its {@code x}
   * for the step only when {@code x} is not a dataset, whose element the step receives instead.
   *
   * @param stores Each allocated class mapped to its fields' names, each mapped to the classes
   *     whose instances, and their subclasses', the store leaves out.
   */
  public void setExcludingStores(Map<TypeReference, Map<String, Set<TypeReference>>> stores) {
    this.excludingStores = stores == null ? Collections.emptyMap() : Map.copyOf(stores);
  }

  /** The classes already decided by {@link #declaresIterationProtocol}. */
  private final Map<IClass, Boolean> iterationProtocolClasses = HashMapFactory.make();

  /**
   * Whether a class declares Python's iteration protocol, an {@code __iter__} or {@code __next__}
   * method (wala/ML#1010). Iterating an instance of such a class yields what {@code __next__}
   * returns, not the instance's properties.
   *
   * @param type The class.
   * @return {@code true} iff the class or a superclass declares either method.
   */
  public boolean declaresIterationProtocol(IClass type) {
    return iterationProtocolClasses.computeIfAbsent(
        type,
        t -> {
          IClassHierarchy cha = getClassHierarchy();
          for (IClass c = t; c != null; c = c.getSuperclass()) {
            // A summarized or program class renders each method as a function class nested under
            // the class's own name, held by an instance field of the method's name.
            for (String name :
                List.of(BuiltinFunctions.ITER_METHOD_NAME, BuiltinFunctions.NEXT_METHOD_NAME))
              if (cha.lookupClass(
                      TypeReference.findOrCreate(
                          c.getClassLoader().getReference(),
                          TypeName.string2TypeName(c.getName() + "/" + name)))
                  != null) return true;
            java.util.Collection<? extends IMethod> methods = c.getDeclaredMethods();
            if (methods == null) continue;
            for (IMethod m : methods) {
              String name = m.getName().toString();
              if (name.equals(BuiltinFunctions.ITER_METHOD_NAME)
                  || name.equals(BuiltinFunctions.NEXT_METHOD_NAME)) return true;
            }
          }
          return false;
        });
  }

  /** The definer methods and names already scanned for a nested function that writes them. */
  private final Map<Pair<IMethod, String>, Boolean> closureWriters = HashMapFactory.make();

  /**
   * The values of the lexical writes of a variable that reach a closure's allocation in the
   * variable's defining node, when no write can run after the allocation (wala/ML#1026); see {@code
   * PythonConstraintVisitor#visitLexicalReadResolvingCaptures}.
   *
   * <p>The writes are the node's own {@link AstLexicalWrite}s of the name; a write from another
   * nested function (a {@code nonlocal} assignment) is found in that function's own instructions,
   * and its presence declines the whole name. A write is reachable after the allocation when it
   * sits later in the allocation's block or in any block reachable from that block, the
   * allocation's own block included through a back edge, so a rebinding later in a loop body
   * declines. The reaching writes are the standard forward solution over the control-flow graph,
   * with the last write of a block killing the earlier ones; a path from the entry carrying no
   * write at all declines, since the variable may then be unassigned.
   *
   * @param definer The node defining the variable, which created the closure.
   * @param name The variable's name.
   * @param definerName The defining method's name, as the lexical access spells it.
   * @param allocation The instruction index of the closure's allocation in {@code definer}.
   * @return The value numbers written by the reaching writes, or {@code null} to keep the slot.
   */
  Set<Integer> reachingLexicalWrites(
      CGNode definer, String name, String definerName, int allocation) {
    // The solution depends only on the definer's IR, while a closure's every access asks for it
    // once per creation and again on each growth of the closure's function value.
    return reachingLexicalWritesCache
        .computeIfAbsent(
            Pair.make(Pair.make(definer, allocation), Pair.make(name, definerName)),
            key ->
                Optional.ofNullable(
                    computeReachingLexicalWrites(definer, name, definerName, allocation)))
        .orElse(null);
  }

  /** The solutions {@link #reachingLexicalWrites} has computed, a declined one as empty. */
  private final Map<Pair<Pair<CGNode, Integer>, Pair<String, String>>, Optional<Set<Integer>>>
      reachingLexicalWritesCache = HashMapFactory.make();

  private Set<Integer> computeReachingLexicalWrites(
      CGNode definer, String name, String definerName, int allocation) {
    IR ir = definer.getIR();
    if (ir == null) return null;
    if (hasClosureWriter(definer.getMethod(), name, definerName)) return null;
    SSAInstruction[] instructions = ir.getInstructions();
    Map<Integer, Integer> writes = new HashMap<>(); // instruction index -> written value number.
    for (int pc = 0; pc < instructions.length; pc++)
      if (instructions[pc] instanceof AstLexicalWrite write)
        for (Access access : write.getAccesses())
          if (name.equals(access.variableName()) && definerName.equals(access.variableDefiner()))
            writes.put(pc, access.valueNumber());
    if (writes.isEmpty()) return null;
    SSACFG cfg = ir.getControlFlowGraph();
    ISSABasicBlock home = cfg.getBlockForInstruction(allocation);
    if (home == null) return null;
    // No write may run after the allocation: none later in its block, none in a block reachable
    // from it (its own block included, through a back edge).
    for (int pc : writes.keySet())
      if (pc > allocation && cfg.getBlockForInstruction(pc).equals(home)) return null;
    Set<ISSABasicBlock> reachable = new HashSet<>();
    List<ISSABasicBlock> work = new ArrayList<>();
    for (Iterator<ISSABasicBlock> it = cfg.getSuccNodes(home); it.hasNext(); ) work.add(it.next());
    while (!work.isEmpty()) {
      ISSABasicBlock b = work.remove(work.size() - 1);
      if (!reachable.add(b)) continue;
      for (Iterator<ISSABasicBlock> it = cfg.getSuccNodes(b); it.hasNext(); ) work.add(it.next());
    }
    for (int pc : writes.keySet())
      if (reachable.contains(cfg.getBlockForInstruction(pc))) return null;
    // The reaching writes: a block's last write kills the rest; the entry carries the "no write"
    // marker, which declines when it reaches the allocation.
    Map<ISSABasicBlock, Integer> lastWrite = new HashMap<>();
    for (int pc : writes.keySet()) {
      ISSABasicBlock b = cfg.getBlockForInstruction(pc);
      if (b.equals(home) && pc > allocation) continue;
      lastWrite.merge(b, pc, Math::max);
    }
    final int unassigned = -1;
    Map<ISSABasicBlock, Set<Integer>> out = new HashMap<>();
    boolean changed = true;
    while (changed) {
      changed = false;
      for (ISSABasicBlock b : cfg) {
        Set<Integer> in = new HashSet<>();
        if (b.isEntryBlock()) in.add(unassigned);
        for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(b); it.hasNext(); ) {
          Set<Integer> o = out.get(it.next());
          if (o != null) in.addAll(o);
        }
        Set<Integer> o =
            lastWrite.containsKey(b) && !b.equals(home) ? Set.of(lastWrite.get(b)) : in;
        if (!o.equals(out.get(b))) {
          out.put(b, o);
          changed = true;
        }
      }
    }
    Set<Integer> reaching;
    if (lastWrite.containsKey(home)) reaching = Set.of(lastWrite.get(home));
    else {
      reaching = new HashSet<>();
      if (home.isEntryBlock()) reaching.add(unassigned);
      for (Iterator<ISSABasicBlock> it = cfg.getPredNodes(home); it.hasNext(); ) {
        Set<Integer> o = out.get(it.next());
        if (o != null) reaching.addAll(o);
      }
    }
    if (reaching.isEmpty() || reaching.contains(unassigned)) return null;
    Set<Integer> values = new HashSet<>();
    for (int pc : reaching) values.add(writes.get(pc));
    return values;
  }

  /**
   * Whether a function nested in the given method writes the variable: a nested code body with a
   * lexical write of the name under this definer. Decided once per method and name.
   *
   * @param definer The defining method.
   * @param name The variable's name.
   * @param definerName The defining method's name, as a lexical access spells it.
   * @return {@code true} iff a nested function may write the variable.
   */
  private boolean hasClosureWriter(IMethod definer, String name, String definerName) {
    return closureWriters.computeIfAbsent(
        Pair.make(definer, name),
        key -> {
          String prefix = definer.getDeclaringClass().getName().toString() + "/";
          for (IClass c : getClassHierarchy()) {
            if (!c.getName().toString().startsWith(prefix)) continue;
            for (IMethod m : c.getDeclaredMethods()) {
              if (!(m instanceof AstMethod)) continue;
              // The lexical information's read-only set covers only the names an entity itself
              // defines, so a nested function's writes are read off its own instructions.
              IR nested = getAnalysisCache().getIR(m);
              if (nested == null) continue;
              for (SSAInstruction instruction : nested.getInstructions())
                if (instruction instanceof AstLexicalWrite write)
                  for (Access access : write.getAccesses())
                    if (name.equals(access.variableName())
                        && definerName.equals(access.variableDefiner())) return true;
            }
          }
          return false;
        });
  }

  public static class PythonConstraintVisitor extends AstConstraintVisitor
      implements PythonInstructionVisitor {

    /**
     * The None constant has no object catalog for the pointer analysis (wala/ML#964): no field name
     * is recorded on it, so a wildcard read over a set that includes {@code None} enumerates
     * nothing from it. The reflected write null-guards this key; the heap model's catalog key,
     * which consumers read, stays the factory's.
     *
     * @param I The instance key.
     * @return The catalog key, or {@code null} for the None constant.
     */
    @Override
    public PointerKey getPointerKeyForObjectCatalog(InstanceKey I) {
      if (isNoneConstant(I)) return null;
      return super.getPointerKeyForObjectCatalog(I);
    }

    /**
     * Adds the constraints of a block's instructions, as the builder's block visit does, for a
     * block whose arm opens (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
     *
     * @param block The block.
     * @return {@code false} iff the node changed while its block was visited, so that the builder
     *     visits it again from the start.
     */
    boolean addBlockInstructions(ISSABasicBlock block) {
      setBasicBlock(block);
      for (SSAInstruction instruction : block)
        if (instruction != null) {
          instruction.visit(this);
          if (getBuilder().wasChanged(node)) return false;
        }
      return true;
    }

    /**
     * Adds the constraints of the φs of a block for the one edge into it from another block, as the
     * builder's private φ visit does for every edge out of a block (wala/ML#1256): the φ takes its
     * operand for that edge.
     *
     * @param from The edge's source.
     * @param to The edge's target.
     */
    void addPhiOperands(ISSABasicBlock from, ISSABasicBlock to) {
      if (!(to instanceof SSACFG.BasicBlock target) || !target.hasPhi()) return;
      ControlFlowGraph<SSAInstruction, ISSABasicBlock> cfg = ir.getControlFlowGraph();
      int n = 0;
      for (ISSABasicBlock back : Iterator2Iterable.make(cfg.getPredNodes(to))) {
        if (back.equals(from)) break;
        ++n;
      }
      for (SSAPhiInstruction phi : Iterator2Iterable.make(target.iteratePhis())) {
        if (phi == null) continue;
        PointerKey def = getPointerKeyForLocal(phi.getDef());
        if (getBuilder().hasNoInterestingUses(node, phi.getDef(), du)) {
          system.recordImplicitPointsToSet(def);
          continue;
        }
        int use = phi.getUse(n);
        if (use <= 0 || this.isUnboundAtExit(phi, use)) continue;
        if (contentsAreInvariant(symbolTable, du, use)) {
          system.recordImplicitPointsToSet(getPointerKeyForLocal(use));
          for (InstanceKey element : getInvariantContents(symbolTable, du, node, use))
            system.newConstraint(def, element);
        } else system.newConstraint(def, assignOperator, getPointerKeyForLocal(use));
      }
    }

    /**
     * A reflected field read on the None constant reads nothing (wala/ML#964).
     *
     * @param I The receiver.
     * @param F The field name key.
     * @return The pointer keys, none for the None constant.
     */
    @Override
    public Iterator<PointerKey> getPointerKeysForReflectedFieldRead(InstanceKey I, InstanceKey F) {
      if (isNoneConstant(I)) return Collections.emptyIterator();
      Iterator<PointerKey> keys = super.getPointerKeysForReflectedFieldRead(I, F);
      PointerKey unread = getBuilder().getUnreadKeyStoresKeyForRead(I, F);
      if (unread == null) return keys;
      List<PointerKey> all = new ArrayList<>();
      keys.forEachRemaining(all::add);
      all.add(unread);
      return all.iterator();
    }

    /**
     * A reflected field write on the None constant writes nothing (wala/ML#964).
     *
     * @param I The receiver.
     * @param F The field name key.
     * @return The pointer keys, none for the None constant.
     */
    @Override
    public Iterator<PointerKey> getPointerKeysForReflectedFieldWrite(InstanceKey I, InstanceKey F) {
      if (isNoneConstant(I)) return Collections.emptyIterator();
      Iterator<PointerKey> keys = super.getPointerKeysForReflectedFieldWrite(I, F);
      PointerKey unread = this.getUnreadIndexStoresKey(I, F);
      if (unread == null) unread = this.getUnreadKeyStoresKey(I, F);
      if (unread == null) return keys;
      List<PointerKey> all = new ArrayList<>();
      keys.forEachRemaining(all::add);
      all.add(unread);
      return all.iterator();
    }

    /**
     * The field a store into a list at an index the analysis cannot read also writes
     * (wala/ML#1394), {@value PythonSSAPropagationCallGraphBuilder#LIST_UNREAD_INDEX_STORES_FIELD},
     * with the operator that flows it into the list's integer-named fields registered on the list's
     * catalog. The index is unread when it is an {@code int} or a {@code bool} whose value is
     * unknown, a scalar's type-level key; any other key, such as a slice, is not an element's
     * index.
     *
     * <p>Registering the operator here is the constraint visitor's own work: this is the visitor's
     * reflected-write lookup, which runs while the visitor adds a write's constraints, not the heap
     * model's key factory, which a client such as ModRef reads without building anything.
     *
     * @param I The receiver.
     * @param F The field name key.
     * @return The field, or {@code null} when the receiver is no list or the index is no unread
     *     integer.
     */
    private PointerKey getUnreadIndexStoresKey(InstanceKey I, InstanceKey F) {
      if (!(F instanceof ConcreteTypeKey) || F instanceof ConstantKey) return null;
      TypeReference index = F.concreteType().getReference();
      if (!PYTHON_INT.equals(index) && !PythonTypes.PYTHON_BOOL.equals(index)) return null;
      if (I.concreteType() == null || !I.concreteType().getReference().equals(PythonTypes.list))
        return null;
      IField field = resolveRootField(getClassHierarchy(), LIST_UNREAD_INDEX_STORES_FIELD);
      if (field == null) return null;
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      PointerKey stores = builder.getPointerKeyForInstanceField(I, field);
      builder
          .getSystem()
          .newSideEffect(
              builder.new UnreadIndexStoresOperator(I, stores),
              ((AstPointerKeyFactory) builder.getPointerKeyFactory())
                  .getPointerKeyForObjectCatalog(I));
      return stores;
    }

    /**
     * The field a store into a dictionary under a key the analysis cannot read also writes
     * (wala/ML#1397), {@value PythonSSAPropagationCallGraphBuilder#DICT_UNREAD_KEY_STORES_FIELD}.
     * The key is unread when it is a scalar whose value is unknown, a scalar type's type-level key,
     * since such a key may equal any constant key; any other key, such as a tuple, equals no
     * constant a read names.
     *
     * @param I The receiver.
     * @param F The key.
     * @return The field, or {@code null} when the receiver is no dictionary or the key is no unread
     *     scalar.
     */
    private PointerKey getUnreadKeyStoresKey(InstanceKey I, InstanceKey F) {
      if (!(F instanceof ConcreteTypeKey) || F instanceof ConstantKey || scalarTypeOf(F) == null)
        return null;
      return getBuilder().getUnreadKeyStoresKey(I);
    }

    /**
     * The conditional allocation an allocation is, if any (wala/ML#1088): an allocation of the
     * named type in a method of a class with a {@link ConditionalAllocation}.
     *
     * @param instruction The allocation.
     * @return The conditional allocation, or {@code null} for an ordinary one.
     */
    private ConditionalAllocation conditionalAllocation(SSANewInstruction instruction) {
      List<ConditionalAllocation> conditionals =
          getBuilder()
              .conditionalAllocations
              .get(node.getMethod().getDeclaringClass().getReference());
      if (conditionals == null) return null;
      for (ConditionalAllocation conditional : conditionals)
        if (conditional.type().equals(instruction.getConcreteType())) return conditional;
      return null;
    }

    /**
     * Allocates conditionally where a {@link ConditionalAllocation} names the allocation
     * (wala/ML#1088): the instance reaches the allocation's result only once the value the method
     * reads from the condition field may be of the allocated type. A method that reads no such
     * field never allocates it.
     *
     * @param instruction The allocation.
     */
    @Override
    public void visitNew(SSANewInstruction instruction) {
      // The container `zip`, `list` or `tuple` returns holds its leading positions one by one
      // (wala/ML#1486), recorded before the container can reach a read.
      if (BuiltinFunctions.holdsExactPositions(
          node.getMethod().getDeclaringClass().getReference(), instruction.getNewSite()))
        getBuilder()
            .exactListOperationPrefixes
            .put(
                Pair.make(node, instruction.getNewSite().getProgramCounter()),
                BuiltinFunctions.POSITIONS);
      Integer resultTypes =
          getBuilder().functionResultTypes.get(node.getMethod().getDeclaringClass().getReference());
      if (resultTypes != null) {
        super.visitNew(instruction);
        InstanceKey value = getInstanceKeyForAllocation(instruction.getNewSite());
        IR summary = node.getIR();
        if (value == null || summary == null || summary.getNumberOfParameters() <= resultTypes)
          return;
        int types = summary.getParameter(resultTypes);
        system.newSideEffect(
            getBuilder().new FunctionResultOperator(node, instruction.getNewSite(), value),
            getPointerKeyForLocal(types));
        return;
      }
      if (isLoopResult(instruction)) {
        super.visitNew(instruction);
        InstanceKey result = getInstanceKeyForAllocation(instruction.getNewSite());
        IR summary = node.getIR();
        if (result == null
            || summary == null
            || summary.getNumberOfParameters() <= getBuilder().loopVariablesParameter) return;
        int loopVariables = summary.getParameter(getBuilder().loopVariablesParameter);
        system.newSideEffect(
            getBuilder().new LoopResultOperator(node, result, getPointerKeyForLocal(loopVariables)),
            getPointerKeyForLocal(loopVariables));
        return;
      }
      if (isCountAllocation(instruction)) {
        getBuilder()
            .addCountConstraints(
                getPointerKeyForLocal(instruction.getDef()),
                getInstanceKeyForAllocation(instruction.getNewSite()),
                getPointerKeyForLocal(COUNTED_ARGUMENT),
                isBuiltin(ENUMERATE_BUILTIN),
                node);
        return;
      }
      ConditionalAllocation conditional = conditionalAllocation(instruction);
      if (conditional == null) {
        super.visitNew(instruction);
        return;
      }
      InstanceKey instance = getInstanceKeyForAllocation(instruction.getNewSite());
      if (instance == null) return;
      for (SSAInstruction read : ir.getInstructions())
        if (read instanceof SSAGetInstruction get
            && get.getDeclaredField().getName().toString().equals(conditional.conditionField())) {
          logger.fine(
              () -> "Allocating " + instance + " in " + node + " only if its condition holds.");
          system.newSideEffect(
              new ConditionalAllocationOperator(
                  system,
                  getPointerKeyForLocal(instruction.getDef()),
                  instance,
                  conditional.anyInstance() ? null : conditional.type()),
              getPointerKeyForLocal(get.getDef()));
        }
    }

    /**
     * A conditional allocation's result has no invariant contents (wala/ML#1088): it is empty until
     * its condition holds, so its uses read its points-to set.
     */
    @Override
    protected boolean contentsAreInvariant(SymbolTable symbolTable, DefUse du, int valueNumber) {
      if (du.getDef(valueNumber) instanceof SSANewInstruction allocation
          && (conditionalAllocation(allocation) != null || isCountAllocation(allocation)))
        return false;
      return super.contentsAreInvariant(symbolTable, du, valueNumber);
    }

    /**
     * Whether an allocation is the {@code int} the {@code enumerate} builtin's summary makes for an
     * index, or the {@code len} builtin's for its result, whose values the builder supplies instead
     * (wala/ML#1246); see {@link #addCountConstraints}.
     *
     * @param instruction The allocation.
     * @return {@code true} iff it is such an allocation.
     */
    private boolean isCountAllocation(SSANewInstruction instruction) {
      return instruction.getNewSite().getDeclaredType().equals(PythonTypes.PYTHON_INT)
          && (isBuiltin(ENUMERATE_BUILTIN) || isBuiltin(LEN_BUILTIN));
    }

    /**
     * Supplies the values of the element the summary of a {@code min} or {@code max} call with one
     * positional argument reads and returns (wala/ML#1521), in place of the ordinary read of the
     * elements the summary copied; see {@link #addExtremeConstraints}. The read stays the summary's
     * result, so the result is still derived from the argument.
     *
     * @param instruction A property read.
     * @return {@code true} iff the read is that element read, whose values are now supplied.
     */
    private boolean processExtremeRead(AstPropertyRead instruction) {
      if (instruction.getDef() != BuiltinFunctions.ELEMENTS_RESULT
          || !(isBuiltin(MIN_BUILTIN) || isBuiltin(MAX_BUILTIN))
          || !node.getMethod().getSelector().equals(AstMethodReference.fnSelector)
          || !(du.getDef(instruction.getObjectRef()) instanceof SSANewInstruction elements))
        return false;
      InstanceKey container = getInstanceKeyForAllocation(elements.getNewSite());
      IField contents =
          resolveRootField(getBuilder().getClassHierarchy(), LIST_APPEND_CONTENTS_FIELD);
      if (container == null || contents == null) return false;
      getBuilder()
          .addExtremeConstraints(
              getPointerKeyForLocal(instruction.getDef()),
              getBuilder()
                  .getPointerKeyFactory()
                  .getPointerKeyForInstanceField(container, contents),
              getPointerKeyForLocal(COUNTED_ARGUMENT),
              isBuiltin(MAX_BUILTIN),
              node);
      return true;
    }

    /**
     * Whether this node is the summary of a builtin.
     *
     * @param builtin The builtin's type.
     * @return {@code true} iff this node's method is the builtin's.
     */
    private boolean isBuiltin(TypeReference builtin) {
      return node.getMethod().getDeclaringClass().getReference().equals(builtin);
    }

    /**
     * Leaves out the method a library summary installs on the instance it allocates under an
     * attribute the program assigns over before any other use of the instance (wala/ML#1044); see
     * {@link TrampolineReceiverContextSelector#SHADOWED_ATTRIBUTES}. Every read of the attribute
     * sees the program's value, which the program's write supplies.
     *
     * @param instruction The field write.
     */
    @Override
    public void visitPut(SSAPutInstruction instruction) {
      if (installsShadowedMethod(instruction)) {
        logger.fine(
            () -> "Leaving out shadowed method installed by " + instruction + " in " + node + ".");
        return;
      }
      if (putExcluding(instruction)) return;
      if (putLoopResult(instruction)) return;
      if (putAttribute(instruction)) return;
      super.visitPut(instruction);
    }

    /**
     * Whether an allocation is the list a loop's summary returns as the loop's result
     * (wala/ML#1379); see {@link PythonSSAPropagationCallGraphBuilder#setLoopResult}.
     *
     * @param instruction The allocation.
     * @return {@code true} iff it is such a list.
     */
    private boolean isLoopResult(SSANewInstruction instruction) {
      TypeReference loop = getBuilder().loopResultType;
      return loop != null
          && node.getMethod().getDeclaringClass().getReference().equals(loop)
          && instruction.getNewSite().getDeclaredType().equals(PythonTypes.list);
    }

    /**
     * Constrains a loop summary's write of a loop variable into its result (wala/ML#1379) as any
     * field write is, but names no position in the result's catalog: the result's positions are
     * those of the call's loop variables, which {@link LoopResultOperator} names, not every
     * position the summary writes.
     *
     * @param instruction The field write.
     * @return {@code true} iff the write was constrained here; otherwise the caller constrains it
     *     as any other.
     */
    private boolean putLoopResult(SSAPutInstruction instruction) {
      if (instruction.isStatic()
          || !(du.getDef(instruction.getRef()) instanceof SSANewInstruction allocation)
          || !isLoopResult(allocation)) return false;
      return this.putWithoutCatalog(instruction, allocation);
    }

    /**
     * Constrains a builtin summary's write of an attribute of a container it allocates, one of the
     * {@link BuiltinFunctions#ATTRIBUTE_FIELDS} of the builtin whose summary this node is, as any
     * field write is, but names no element in the container's catalog (wala/ML#1566): the attribute
     * is no element, so iterating or copying the container yields none of it. A write with the same
     * field reference in any other node, such as a namespace package's binding of a submodule, is
     * left to the caller.
     *
     * @param instruction The field write.
     * @return {@code true} iff the write was constrained here; otherwise the caller constrains it
     *     as any other.
     */
    private boolean putAttribute(SSAPutInstruction instruction) {
      Set<FieldReference> attributes =
          BuiltinFunctions.ATTRIBUTE_FIELDS.get(
              node.getMethod().getDeclaringClass().getReference());
      if (instruction.isStatic()
          || attributes == null
          || !attributes.contains(instruction.getDeclaredField())
          || !(du.getDef(instruction.getRef()) instanceof SSANewInstruction allocation))
        return false;
      return this.putWithoutCatalog(instruction, allocation);
    }

    /**
     * Constrains a field write to an allocation of this node as any field write is, but names no
     * field in the allocation's catalog.
     *
     * @param instruction The field write.
     * @param allocation The allocation of the written object.
     * @return {@code true} iff the write was constrained; {@code false} when its field or
     *     allocation does not resolve.
     */
    private boolean putWithoutCatalog(SSAPutInstruction instruction, SSANewInstruction allocation) {
      IField f = getClassHierarchy().resolveField(instruction.getDeclaredField());
      InstanceKey result = getInstanceKeyForAllocation(allocation.getNewSite());
      if (f == null || result == null) return false;
      system.findOrCreateIndexForInstanceKey(result);
      PointerKey field = getPointerKeyForInstanceField(result, f);
      int value = instruction.getVal();
      if (contentsAreInvariant(symbolTable, du, value)) {
        system.recordImplicitPointsToSet(getPointerKeyForLocal(value));
        for (InstanceKey key : getInvariantContents(value)) system.newConstraint(field, key);
      } else system.newConstraint(field, assignOperator, getPointerKeyForLocal(value));
      return true;
    }

    /**
     * Constrains a field store that leaves out instances of a class (wala/ML#997), when the store's
     * object is an allocation of this node whose class and field the builder names; see {@link
     * PythonSSAPropagationCallGraphBuilder#setExcludingStores}.
     *
     * @param instruction The field write.
     * @return {@code true} iff the store was constrained here; otherwise the caller constrains it
     *     as any other.
     */
    private boolean putExcluding(SSAPutInstruction instruction) {
      if (instruction.isStatic()
          || !(du.getDef(instruction.getRef()) instanceof SSANewInstruction allocation))
        return false;
      Map<String, Set<TypeReference>> fields =
          getBuilder().excludingStores.get(allocation.getConcreteType());
      if (fields == null) return false;
      Set<TypeReference> excluded = fields.get(instruction.getDeclaredField().getName().toString());
      if (excluded == null) return false;
      IClassHierarchy cha = getClassHierarchy();
      Set<IClass> excludedClasses = HashSetFactory.make();
      for (TypeReference type : excluded) {
        IClass c = cha.lookupClass(type);
        if (c != null) excludedClasses.add(c);
      }
      IField f = cha.resolveField(instruction.getDeclaredField());
      InstanceKey object = getInstanceKeyForAllocation(allocation.getNewSite());
      if (excludedClasses.isEmpty() || f == null || object == null) return false;
      system.findOrCreateIndexForInstanceKey(object);
      PointerKey field = getPointerKeyForInstanceField(object, f);
      int value = instruction.getVal();
      if (contentsAreInvariant(symbolTable, du, value)) {
        system.recordImplicitPointsToSet(getPointerKeyForLocal(value));
        for (InstanceKey key : getInvariantContents(value))
          if (!getBuilder().isInstanceOf(key, excludedClasses)) system.newConstraint(field, key);
      } else
        system.newConstraint(
            field,
            getBuilder().new ExcludingAssignOperator(Set.copyOf(excludedClasses)),
            getPointerKeyForLocal(value));
      return true;
    }

    /**
     * Whether a field write installs a method trampoline under an attribute that this node's
     * context names as assigned over by the program.
     *
     * @param instruction The field write.
     * @return {@code true} iff the write installs a shadowed method.
     */
    private boolean installsShadowedMethod(SSAPutInstruction instruction) {
      if (instruction.isStatic()) return false;
      ContextItem item =
          node.getContext().get(TrampolineReceiverContextSelector.SHADOWED_ATTRIBUTES);
      if (!(item instanceof ContextItem.Value<?> value)
          || !(value.getValue() instanceof Set<?> attributes)
          || !attributes.contains(instruction.getDeclaredField().getName().toString()))
        return false;
      return du.getDef(instruction.getVal()) instanceof SSANewInstruction allocation
          && getClassHierarchy().lookupClass(allocation.getConcreteType())
              instanceof PythonInstanceMethodTrampoline;
    }

    private static final String GLOBAL_IDENTIFIER = "global";

    private static final Atom IMPORT_FUNCTION_NAME = Atom.findOrCreateAsciiAtom("import");

    @Override
    protected PythonSSAPropagationCallGraphBuilder getBuilder() {
      return (PythonSSAPropagationCallGraphBuilder) builder;
    }

    public PythonConstraintVisitor(AstSSAPropagationCallGraphBuilder builder, CGNode node) {
      super(builder, node);
    }

    /**
     * @param objType the type of the container of which iteration is being done
     * @return whether iteration is over values rather than keys
     *     <p>For some collection types in Python, mainly sets and lists, iteration over a
     *     collection returns the values contained in that collection. For other types, such as
     *     dictionaries, iteration is over the keys that that collection contains.
     *     <p>We also use this mechanism for generators, which put every yielded value in the
     *     synthetic field named {@value PythonTypes#GENERATOR_CONTENT_FIELD_NAME}, which is read by
     *     this mechanism. Generator expressions use the iterator type and generator functions use
     *     CodeBody (wala/ML#696).
     */
    private boolean isValueForKeyType(IClass objType) {
      IClassHierarchy cha = getClassHierarchy();
      return cha.isSubclassOf(objType, cha.lookupClass(PythonTypes.list))
          || cha.isSubclassOf(objType, cha.lookupClass(PythonTypes.set))
          || cha.isSubclassOf(objType, cha.lookupClass(PythonTypes.iterator))
          || cha.isSubclassOf(objType, cha.lookupClass(PythonTypes.CodeBody));
    }

    /**
     * Re-runs the given lexical-access visit whenever a new closure function object reaches this
     * node's function value (value number 1). {@code AstConstraintVisitor.visitLexical} resolves
     * the defining frames of a lexical access from a one-time snapshot of that value's points-to
     * set; when distinct closures of the same function share this node (e.g. under call-string
     * context truncation), a closure arriving after the snapshot never gets its frame wired,
     * silently starving the access and every dispatch downstream of it (<a
     * href="https://github.com/wala/ML/issues/690">wala/ML#690</a>). The side effect re-resolves on
     * every growth of the function value's points-to set; the underlying constraint additions are
     * idempotent, so re-running is safe.
     *
     * @param instruction The lexical access to re-resolve on closure growth.
     * @param revisit Re-invokes the superclass visit for {@code instruction}.
     */
    private void refreshLexicalOnClosureGrowth(SSAInstruction instruction, Runnable revisit) {
      // When the function value's contents are invariant, the visit's snapshot is already
      // complete (the single closure object is known statically) and its points-to set is
      // implicitly represented, so registering a side effect is both unnecessary and disallowed:
      // `newSideEffect` would crash `findOrCreatePointsToSet` (the wala/ML#668 trap; observed as
      // `UnimplementedError` on script-toplevel nodes in WALA's JS test suite for the upstream
      // form of this fix, wala/WALA#1991).
      if (contentsAreInvariant(ir.getSymbolTable(), du, 1)) return;

      PointerKey function = getPointerKeyForLocal(1);
      system.newSideEffect(
          new LexicalRefreshOperator(node, instruction.iIndex(), revisit), function);
    }

    /**
     * The side-effect operator registered by {@link #refreshLexicalOnClosureGrowth}; identity is
     * the (node, instruction index) pair so the fixpoint system de-duplicates re-registrations of
     * the same lexical access.
     */
    private static final class LexicalRefreshOperator extends UnaryOperator<PointsToSetVariable> {
      private final CGNode node;
      private final int instructionIndex;
      private final Runnable revisit;

      private LexicalRefreshOperator(CGNode node, int instructionIndex, Runnable revisit) {
        this.node = node;
        this.instructionIndex = instructionIndex;
        this.revisit = revisit;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        revisit.run();
        return NOT_CHANGED;
      }

      @Override
      public int hashCode() {
        return node.hashCode() * 31 + instructionIndex;
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof LexicalRefreshOperator other
            && instructionIndex == other.instructionIndex
            && node.equals(other.node);
      }

      @Override
      public String toString() {
        return "lexical refresh of " + instructionIndex + " in " + node;
      }
    }

    @Override
    public void visitAstLexicalRead(AstLexicalRead instruction) {
      visitLexicalReadResolvingCaptures(instruction);
      refreshLexicalOnClosureGrowth(
          instruction, () -> visitLexicalReadResolvingCaptures(instruction));
    }

    /**
     * Visits a lexical read, resolving each access that a closure makes of a variable its creator
     * had finished writing before the closure was made, and leaving the rest to the superclass's
     * scope slot (wala/ML#1026). The slot per (name, definer node) receives every write the definer
     * makes, so a closure created after a variable's last assignment read the earlier bindings too:
     * a parameter rebound by a cast before a lambda captured it reached the lambda's callee as both
     * the parameter and the cast. Python binds the variable, not its value, so the closure reads
     * whatever the variable holds when the closure runs; when no write of the name can run after
     * the closure's allocation, that is exactly the set of writes reaching the allocation, and the
     * access is constrained from those writes' values in the creating node.
     *
     * @param instruction The lexical read.
     */
    private void visitLexicalReadResolvingCaptures(AstLexicalRead instruction) {
      List<Access> slot = new ArrayList<>();
      for (Access access : instruction.getAccesses())
        if (!resolveCapturedRead(access)) slot.add(access);
      if (slot.size() == instruction.getAccesses().length) super.visitAstLexicalRead(instruction);
      else if (!slot.isEmpty())
        super.visitAstLexicalRead(
            new AstLexicalRead(instruction.iIndex(), slot.toArray(new Access[0])));
    }

    /**
     * Resolves one lexical access from the writes reaching the closure's allocation in its creating
     * node, when that is sound; see {@link #visitLexicalReadResolvingCaptures}.
     *
     * @param access The access.
     * @return {@code true} iff the access was handled here (constrained, or awaiting the function
     *     value's growth), so the scope slot is not read for it.
     */
    private boolean resolveCapturedRead(Access access) {
      String name = access.variableName();
      String definer = access.variableDefiner();
      if (definer == null || getBuilder().sameMethod(node, definer)) return false;
      List<Pair<CGNode, Integer>> creations = closureCreations(definer);
      if (creations == null) return false; // A function value this rule cannot place: the slot.
      if (creations.isEmpty()) return true; // Nothing has reached the function value yet.
      PointerKey lval = getPointerKeyForLocal(access.valueNumber());
      List<Pair<CGNode, Set<Integer>>> resolved = new ArrayList<>();
      for (Pair<CGNode, Integer> creation : creations) {
        Set<Integer> reaching =
            getBuilder().reachingLexicalWrites(creation.fst, name, definer, creation.snd);
        if (reaching == null) {
          logger.fine(
              () ->
                  "Closure read of "
                      + name
                      + " keeps the slot: a write may follow its creation at "
                      + creation
                      + ".");
          return false;
        }
        resolved.add(Pair.make(creation.fst, reaching));
      }
      for (Pair<CGNode, Set<Integer>> entry : resolved) {
        CGNode creator = entry.fst;
        SymbolTable creatorSymtab =
            getBuilder().getCFAContextInterpreter().getIRView(creator).getSymbolTable();
        DefUse creatorDu = getBuilder().getCFAContextInterpreter().getDU(creator);
        for (int vn : entry.snd) {
          PointerKey rval = getBuilder().getPointerKeyForLocal(creator, vn);
          // An invariant value is represented implicitly, so its contents are added directly, as
          // the superclass's lexical read adds them (the wala/ML#668 trap otherwise).
          if (contentsAreInvariant(creatorSymtab, creatorDu, vn)) {
            system.recordImplicitPointsToSet(rval);
            for (InstanceKey ik : getInvariantContents(creatorSymtab, creatorDu, creator, vn)) {
              system.findOrCreateIndexForInstanceKey(ik);
              system.newConstraint(lval, ik);
            }
          } else system.newConstraint(lval, assignOperator, rval);
        }
      }
      return true;
    }

    /**
     * Whether a method is a module's body: a script's code body, whose class is the script itself
     * rather than a function nested under it. The script's class is named after the script's path,
     * so a module under a directory carries a slash in its name as a nested function does; the path
     * alone ends in the script's {@code .py} suffix, since a function, class or method body nested
     * in the script appends {@code /name} to it.
     *
     * @param method The method.
     * @return {@code true} iff the method is a script body.
     */
    private static boolean isModuleBody(IMethod method) {
      String name = method.getDeclaringClass().getName().toString();
      return name.startsWith("Lscript ") && name.endsWith(".py");
    }

    /**
     * The closures this node runs as, each as its creating node and the allocation's instruction
     * index, when every function value is a closure the given definer created directly.
     *
     * @param definer The name of the method defining the variable read.
     * @return The creations; empty when the function value holds nothing yet; {@code null} when a
     *     function value is not a closure the definer itself created.
     */
    private List<Pair<CGNode, Integer>> closureCreations(String definer) {
      List<Pair<CGNode, Integer>> ret = new ArrayList<>();
      SymbolTable symtab = ir.getSymbolTable();
      List<InstanceKey> functions = new ArrayList<>();
      if (contentsAreInvariant(symtab, du, 1)) {
        for (InstanceKey ik : getInvariantContents(symtab, du, node, 1)) functions.add(ik);
      } else {
        PointsToSetVariable value = system.findOrCreatePointsToSet(getPointerKeyForLocal(1));
        if (value.getValue() != null)
          value.getValue().foreach(i -> functions.add(system.getInstanceKey(i)));
      }
      for (InstanceKey function : functions) {
        if (!(function instanceof ScopeMappingInstanceKey closure)) return null;
        AllocationSiteInNode site;
        try {
          site = com.ibm.wala.cast.python.util.Util.getAllocationSiteInNode(closure.getBase());
        } catch (IllegalArgumentException e) {
          return null;
        }
        if (site == null || !getBuilder().sameMethod(site.getNode(), definer)) return null;
        // A module's variables have feeders beyond the module's own writes: the builtins and the
        // imports bound into its scope, and `global` statements elsewhere. The module keeps the
        // slot; the rule serves a function's locals.
        if (isModuleBody(site.getNode().getMethod())) return null;
        ret.add(Pair.make(site.getNode(), site.getSite().getProgramCounter()));
      }
      return ret;
    }

    @Override
    public void visitAstLexicalWrite(AstLexicalWrite instruction) {
      super.visitAstLexicalWrite(instruction);
      refreshLexicalOnClosureGrowth(instruction, () -> super.visitAstLexicalWrite(instruction));
    }

    /**
     * Whether a φ operand is the {@code None} that SSA conversion gives a variable on a path that
     * never binds it, where the φ only carries the variable's value at the method's exit to the
     * closures reading it (wala/ML#1565). A function reading a module global otherwise reads {@code
     * None} beside the values the module binds, along every path on which an earlier statement may
     * raise. Python never reads an unbound variable as {@code None}: the read raises {@code
     * NameError}. A binding of {@code None} that the program makes is a lexical write of the
     * variable, which reaches its readers without this φ.
     *
     * @param phi The φ.
     * @param use The operand.
     * @return {@code true} iff the operand is the {@code None} constant of an exit-only φ.
     */
    private boolean isUnboundAtExit(SSAPhiInstruction phi, int use) {
      return symbolTable.isNullConstant(use) && this.onlyExposedAtExit(phi.getDef());
    }

    /**
     * Whether a value is used only as a variable's value at the method's exit, which the closures
     * reading the variable see, and by no instruction.
     *
     * @param vn The value number.
     * @return {@code true} iff {@code vn} is an exit-exposed use and has no use in the IR.
     */
    private boolean onlyExposedAtExit(int vn) {
      if (!(ir instanceof AstIR astIr) || du.getNumberOfUses(vn) > 0) return false;
      int[] exitUses = astIr.lexicalInfo().getExitExposedUses();
      if (exitUses == null) return false;
      for (int use : exitUses) if (use == vn) return true;
      return false;
    }

    @Override
    public void visitForElementGet(ForElementGetInstruction forElementGet) {
      SymbolTable symtab = ir.getSymbolTable();
      int objVn = forElementGet.getUse(0);
      final PointerKey objKey = getPointerKeyForLocal(objVn);
      int eltVn = forElementGet.getUse(1);
      final PointerKey eltKey = getPointerKeyForLocal(eltVn);
      int resultVn = forElementGet.getDef();
      final PointerKey resultKey = getPointerKeyForLocal(resultVn);

      if (contentsAreInvariant(symtab, du, objVn)) {
        for (InstanceKey ik : getInvariantContents(objVn)) {
          if (!isValueForKeyType(ik.concreteType())) {
            system.newConstraint(resultKey, assignOperator, eltKey);
          } else {
            newFieldRead(node, objVn, eltVn, resultVn);
          }
        }
      } else {
        system.newConstraint(
            resultKey,
            new AbstractOperator<PointsToSetVariable>() {
              @Override
              public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable[] rhs) {
                boolean changed = false;
                for (PointsToSetVariable rv : rhs) {
                  if (rv.getValue() != null) {
                    IntIterator is = rv.getValue().intIterator();
                    while (is.hasNext()) {
                      InstanceKey ik = system.getInstanceKey(is.next());
                      if (!isValueForKeyType(ik.concreteType())) {
                        changed |= system.newConstraint(resultKey, assignOperator, eltKey);
                      } else {
                        newFieldRead(node, objVn, eltVn, resultVn);
                      }
                    }
                  }
                }
                if (changed) {
                  return CHANGED;
                } else {
                  return NOT_CHANGED;
                }
              }

              @Override
              public int hashCode() {
                return objKey.hashCode() * eltKey.hashCode();
              }

              @Override
              public boolean equals(Object o) {
                return this == o;
              }

              @Override
              public String toString() {
                return "next element of " + objKey;
              }
            },
            objKey,
            eltKey);
      }
    }

    @Override
    public void visitGet(SSAGetInstruction instruction) {
      SymbolTable symtab = ir.getSymbolTable();
      String name = instruction.getDeclaredField().getName().toString();

      int objVn = instruction.getRef();
      final PointerKey objKey = getPointerKeyForLocal(objVn);

      int lvalVn = instruction.getDef();
      final PointerKey lvalKey = getPointerKeyForLocal(lvalVn);

      if (contentsAreInvariant(symtab, du, objVn)) {
        system.recordImplicitPointsToSet(objKey);
        for (InstanceKey ik : getInvariantContents(objVn)) {
          if (types.contains(ik.concreteType().getReference())) {
            @SuppressWarnings("unused")
            Pair<String, TypeReference> key = Pair.make(name, ik.concreteType().getReference());
            // system.newConstraint(lvalKey, new ConcreteTypeKey(getBuilder().ensure(key)));
          }
        }
      } else {
        system.newSideEffect(
            new AbstractOperator<PointsToSetVariable>() {
              @Override
              public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable[] rhs) {
                if (rhs[0].getValue() != null)
                  rhs[0]
                      .getValue()
                      .foreach(
                          (i) -> {
                            InstanceKey ik = system.getInstanceKey(i);
                            if (types.contains(ik.concreteType().getReference())) {
                              @SuppressWarnings("unused")
                              Pair<String, TypeReference> key =
                                  Pair.make(name, ik.concreteType().getReference());
                              // system.newConstraint(lvalKey, new
                              // ConcreteTypeKey(getBuilder().ensure(key)));
                            }
                          });
                return NOT_CHANGED;
              }

              @Override
              public int hashCode() {
                return node.hashCode() * instruction.hashCode();
              }

              @Override
              public boolean equals(Object o) {
                return getClass().equals(o.getClass()) && hashCode() == o.hashCode();
              }

              @Override
              public String toString() {
                return "get function " + name + " at " + instruction;
              }
            },
            new PointerKey[] {lvalKey});
      }

      // TODO Auto-generated method stub
      super.visitGet(instruction);
    }

    @Override
    public void visitPythonInvoke(PythonInvokeInstruction inst) {
      visitInvokeInternal(inst, new DefaultInvariantComputer());
      processListAppend(inst);
      processTextRead(inst);
      processDictMethod(inst);
      processNamedTupleConstruction(inst);
      processElementMirror(inst);
      processMapSpread(inst);
      processElementDeclared(inst);
      processElementSupervised(inst);
      processListWrap(inst);
      processStructureLeaves(inst);
      processPresenceGate(inst);
      processStructureRebuild(inst);
      processStructureProjection(inst);
    }

    /**
     * Spreads a dataset's element into {@code map}'s function where a call's callee may be the
     * spread class (wala/ML#164); see {@link MapSpreadOperator}.
     *
     * @param inst The call.
     */
    private void processMapSpread(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      int max = builder.elementMapMaxArity;
      if (builder.elementMapSpreadType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 6 + max) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      PointerKey calleeKey = getPointerKeyForLocal(calleeVn);
      List<PointerKey> returns = new ArrayList<>();
      for (int n = 1; n <= max; n++) returns.add(getPointerKeyForLocal(inst.getUse(4 + n)));
      MapSpreadOperator operator =
          builder
          .new MapSpreadOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              getPointerKeyForLocal(inst.getUse(1)),
              invariantKeys(symtab, inst.getUse(2)),
              getPointerKeyForLocal(inst.getUse(3)),
              getPointerKeyForLocal(inst.getUse(4)),
              returns,
              getPointerKeyForLocal(inst.getUse(5 + max)),
              invariantKeys(symtab, inst.getUse(5 + max)),
              inst.getNumberOfPositionalParameters() > 6 + max
                  ? getPointerKeyForLocal(inst.getUse(6 + max))
                  : null);
      if (contentsAreInvariant(symtab, du, calleeVn) || system.isImplicit(calleeKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
          operator.start(key);
        return;
      }
      system.newSideEffect(operator, calleeKey);
    }

    /**
     * The keys of a value a summary allocates, which is represented implicitly.
     *
     * @param symtab The symbol table.
     * @param vn The value.
     * @return Its keys, or {@code null} when the value is not implicit.
     */
    private Set<InstanceKey> invariantKeys(SymbolTable symtab, int vn) {
      PointerKey key = getPointerKeyForLocal(vn);
      return contentsAreInvariant(symtab, du, vn) || system.isImplicit(key)
          ? Set.of(getInvariantContents(symtab, du, node, vn))
          : null;
    }

    /**
     * Mirrors a structure into a dataset's element where a call's callee may be the mirror class
     * (wala/ML#1190); see {@link ElementMirrorOperator}.
     *
     * @param inst The call.
     */
    private void processElementMirror(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if ((builder.elementMirrorType == null
              && builder.elementEnumerateType == null
              && builder.elementZipType == null
              && builder.elementJoinType == null)
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 3) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      PointerKey calleeKey = getPointerKeyForLocal(calleeVn);
      int datasetVn = inst.getUse(2);
      PointerKey datasetKey = getPointerKeyForLocal(datasetVn);
      // A dataset a summary allocates is represented implicitly, so its keys are read here.
      Set<InstanceKey> datasets =
          contentsAreInvariant(symtab, du, datasetVn) || system.isImplicit(datasetKey)
              ? Set.of(getInvariantContents(symtab, du, node, datasetVn))
              : null;
      int structureVn = inst.getUse(1);
      PointerKey structureKey = getPointerKeyForLocal(structureVn);
      // A structure the summary allocates itself, as a dataset's one fresh scalar, is represented
      // implicitly too.
      Set<InstanceKey> structures =
          contentsAreInvariant(symtab, du, structureVn) || system.isImplicit(structureKey)
              ? Set.of(getInvariantContents(symtab, du, node, structureVn))
              : null;
      ElementMirrorCallOperator operator =
          builder
          .new ElementMirrorCallOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              structureKey,
              structures,
              datasetKey,
              datasets);
      if (contentsAreInvariant(symtab, du, calleeVn) || system.isImplicit(calleeKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
          operator.start(key);
        return;
      }
      system.newSideEffect(operator, calleeKey);
    }

    /**
     * Mirrors a dataset's declared structure into its element where a call's callee is the declared
     * element class (wala/ML#164); see {@link #setElementDeclared}. The summary allocates the
     * callee, the dataset and the marker itself, so their keys are read directly.
     *
     * @param inst The call.
     */
    private void processElementDeclared(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.elementDeclaredType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 5) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean declared = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.elementDeclaredType)) declared = true;
      if (!declared) return;
      int datasetVn = inst.getUse(2);
      int markerVn = inst.getUse(4);
      Set<InstanceKey> datasets =
          contentsAreInvariant(symtab, du, datasetVn)
                  || system.isImplicit(getPointerKeyForLocal(datasetVn))
              ? Set.of(getInvariantContents(symtab, du, node, datasetVn))
              : Set.of();
      Set<InstanceKey> markers =
          contentsAreInvariant(symtab, du, markerVn)
                  || system.isImplicit(getPointerKeyForLocal(markerVn))
              ? Set.of(getInvariantContents(symtab, du, node, markerVn))
              : Set.of();
      builder
          .new DeclaredElementCallOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              List.of(getPointerKeyForLocal(inst.getUse(1)), getPointerKeyForLocal(inst.getUse(3))),
              getPointerKeyForLocal(datasetVn),
              datasets,
              markers)
          .start();
    }

    /**
     * Makes a dataset's element a pair where a call's callee is the supervised element class
     * (wala/ML#164); see {@link #setElementSupervised}. The summary allocates the callee and the
     * marker itself, so their keys are read directly.
     *
     * @param inst The call.
     */
    private void processElementSupervised(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.elementSupervisedType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 4) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      InstanceKey callee = null;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.elementSupervisedType)) callee = key;
      if (callee == null) return;
      int markerVn = inst.getUse(3);
      Set<InstanceKey> markers =
          contentsAreInvariant(symtab, du, markerVn)
                  || system.isImplicit(getPointerKeyForLocal(markerVn))
              ? Set.of(getInvariantContents(symtab, du, node, markerVn))
              : Set.of();
      builder
          .new SupervisedElementCallOperator(
              node,
              inst.iIndex(),
              callee,
              getPointerKeyForLocal(inst.getDef()),
              getPointerKeyForLocal(inst.getUse(2)),
              markers)
          .start();
    }

    /**
     * Wraps a call's argument in a list where its callee is the list wrap class (wala/ML#1265); see
     * {@link #setListWrap}. The summary allocates the callee itself, so its keys are read directly.
     *
     * @param inst The call.
     */
    private void processListWrap(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.listWrapType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 2) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean wrap = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.listWrapType)) wrap = true;
      if (!wrap) return;
      int argumentVn = inst.getUse(1);
      PointerKey argumentKey = getPointerKeyForLocal(argumentVn);
      PointerKey resultKey = getPointerKeyForLocal(inst.getDef());
      if (contentsAreInvariant(symtab, du, argumentVn) || system.isImplicit(argumentKey)) {
        ListWrapOperator operator =
            builder.new ListWrapOperator(node, inst.iIndex(), resultKey, null);
        for (InstanceKey key : getInvariantContents(symtab, du, node, argumentVn))
          operator.add(key);
        return;
      }
      system.newSideEffect(
          builder.new ListWrapOperator(node, inst.iIndex(), resultKey, argumentKey), argumentKey);
    }

    /**
     * Reads the leaves of a call's argument where its callee is the structure leaves class
     * (wala/ML#1067); see {@link #setStructureLeaves}. The summary allocates the callee itself, so
     * its keys are read directly.
     *
     * @param inst The call.
     */
    private void processStructureLeaves(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.structureLeavesType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 2) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean leaves = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.structureLeavesType)) leaves = true;
      if (!leaves) return;
      int argumentVn = inst.getUse(1);
      PointerKey argumentKey = getPointerKeyForLocal(argumentVn);
      StructureLeavesOperator operator =
          builder
          .new StructureLeavesOperator(node, inst.iIndex(), getPointerKeyForLocal(inst.getDef()));
      if (contentsAreInvariant(symtab, du, argumentVn) || system.isImplicit(argumentKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, argumentVn))
          operator.add(key);
        return;
      }
      operator.read(argumentKey);
    }

    /**
     * Gates a call's first argument on its second where its callee is the presence gate class
     * (wala/ML#1067); see {@link #setPresenceGate}. The summary allocates the callee itself, so its
     * keys are read directly.
     *
     * @param inst The call.
     */
    private void processPresenceGate(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.presenceGateType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 3) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean gate = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.presenceGateType)) gate = true;
      if (!gate) return;
      int valueVn = inst.getUse(1);
      PointerKey valueKey = getPointerKeyForLocal(valueVn);
      Set<InstanceKey> valueKeys = null;
      if (contentsAreInvariant(symtab, du, valueVn) || system.isImplicit(valueKey)) {
        valueKeys = HashSetFactory.make();
        for (InstanceKey key : getInvariantContents(symtab, du, node, valueVn)) valueKeys.add(key);
      }
      PresenceGateOperator operator =
          builder
          .new PresenceGateOperator(
              node, inst.iIndex(), getPointerKeyForLocal(inst.getDef()), valueKey, valueKeys);
      int conditionVn = inst.getUse(2);
      PointerKey conditionKey = getPointerKeyForLocal(conditionVn);
      if (contentsAreInvariant(symtab, du, conditionVn) || system.isImplicit(conditionKey)) {
        if (getInvariantContents(symtab, du, node, conditionVn).length > 0) operator.open();
        return;
      }
      system.newSideEffect(operator, conditionKey);
    }

    /**
     * Rebuilds a call's first argument around its later ones where its callee is the structure
     * rebuild class (wala/ML#1280); see {@link #setStructureRebuild}. The summary allocates the
     * callee itself, so its keys are read directly.
     *
     * @param inst The call.
     */
    private void processStructureRebuild(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.structureRebuildType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 3) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean rebuild = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.structureRebuildType)) rebuild = true;
      if (!rebuild) return;
      List<PointerKey> values = new ArrayList<>();
      Set<InstanceKey> valueKeys = HashSetFactory.make();
      for (int i = 2; i < inst.getNumberOfPositionalParameters(); i++) {
        int valueVn = inst.getUse(i);
        PointerKey valueKey = getPointerKeyForLocal(valueVn);
        if (contentsAreInvariant(symtab, du, valueVn) || system.isImplicit(valueKey))
          for (InstanceKey key : getInvariantContents(symtab, du, node, valueVn))
            valueKeys.add(key);
        else values.add(valueKey);
      }
      StructureRebuildOperator operator =
          builder
          .new StructureRebuildOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              List.copyOf(values),
              Set.copyOf(valueKeys),
              null);
      rebuildStructureArgument(inst, operator);
    }

    /**
     * Rebuilds a call's first argument with an operator, reading directly an argument whose keys
     * are invariant or implicitly represented.
     *
     * @param inst The call.
     * @param operator The operator that rebuilds into the call's result.
     */
    private void rebuildStructureArgument(
        PythonInvokeInstruction inst, StructureRebuildOperator operator) {
      SymbolTable symtab = ir.getSymbolTable();
      int structureVn = inst.getUse(1);
      PointerKey structureKey = getPointerKeyForLocal(structureVn);
      if (contentsAreInvariant(symtab, du, structureVn) || system.isImplicit(structureKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, structureVn))
          operator.rebuild(key);
        return;
      }
      system.newSideEffect(operator, structureKey);
    }

    /**
     * Projects the leaves of a call's first argument where its callee is the structure projection
     * class (wala/ML#1280); see {@link #setStructureProjection}. The summary allocates the callee
     * itself, so its keys are read directly.
     *
     * @param inst The call.
     */
    private void processStructureProjection(PythonInvokeInstruction inst) {
      PythonSSAPropagationCallGraphBuilder builder = getBuilder();
      if (builder.structureProjectionType == null
          || !inst.hasDef()
          || inst.getNumberOfPositionalParameters() < 2) return;
      SymbolTable symtab = ir.getSymbolTable();
      int calleeVn = inst.getUse(0);
      if (!contentsAreInvariant(symtab, du, calleeVn)
          && !system.isImplicit(getPointerKeyForLocal(calleeVn))) return;
      boolean projection = false;
      for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
        if (key.concreteType().getReference().equals(builder.structureProjectionType))
          projection = true;
      if (!projection) return;
      rebuildStructureArgument(
          inst,
          builder
          .new StructureRebuildOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              List.of(),
              Set.of(),
              builder.structureProjectionPath));
    }

    /**
     * Constructs a {@code collections.namedtuple} instance where a call's callee may be a
     * namedtuple type, by a side effect on the callee's points-to set; see {@link
     * NamedTupleOperator}. A callee whose keys are invariant or implicitly represented is read
     * directly, since a side effect must not materialize its key (the wala/ML#668 trap).
     *
     * @param inst The call.
     */
    private void processNamedTupleConstruction(PythonInvokeInstruction inst) {
      if (!inst.hasDef()) return;
      SymbolTable symtab = ir.getSymbolTable();
      // A starred argument spreads elements whose positions this binding does not read, so the
      // positions from it on are left unbound rather than bound to the iterable itself.
      int starred = inst.firstStarredPosition();
      int positional =
          starred >= 1
              ? Math.min(starred, inst.getNumberOfPositionalParameters())
              : inst.getNumberOfPositionalParameters();
      Object[] positionalArguments = new Object[Math.max(0, positional - 1)];
      for (int i = 1; i < positional; i++)
        positionalArguments[i - 1] = argumentValue(symtab, inst.getUse(i));
      Map<String, Object> keywordArguments = new LinkedHashMap<>();
      if (inst.getKeywords() != null)
        for (String keyword : inst.getKeywords())
          keywordArguments.put(keyword, argumentValue(symtab, inst.getUse(keyword)));
      NamedTupleOperator operator =
          getBuilder()
          .new NamedTupleOperator(
              node,
              inst.iIndex(),
              getPointerKeyForLocal(inst.getDef()),
              positionalArguments,
              keywordArguments);
      int calleeVn = inst.getUse(0);
      PointerKey calleeKey = getPointerKeyForLocal(calleeVn);
      if (contentsAreInvariant(symtab, du, calleeVn) || system.isImplicit(calleeKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, calleeVn))
          operator.construct(key);
        return;
      }
      system.newSideEffect(operator, calleeKey);
    }

    /**
     * An argument's value as a namedtuple construction binds it: its keys when they are invariant,
     * its pointer key otherwise.
     *
     * @param symtab The symbol table.
     * @param vn The argument's value number.
     * @return An {@code InstanceKey[]} or a {@link PointerKey}.
     */
    private Object argumentValue(SymbolTable symtab, int vn) {
      PointerKey key = getPointerKeyForLocal(vn);
      return contentsAreInvariant(symtab, du, vn) || system.isImplicit(key)
          ? getInvariantContents(symtab, du, node, vn)
          : key;
    }

    /**
     * Reads a negative constant subscript of a list or tuple as the elements it may denote, by a
     * side effect on the subscripted object's points-to set (wala/ML#988, wala/ML#1398). A literal
     * or otherwise implicitly represented object is read directly, since a side effect must not
     * materialize its key (the wala/ML#668 trap).
     *
     * @param instruction The property read.
     */
    private void processNegativeSubscript(AstPropertyRead instruction) {
      SymbolTable symtab = ir.getSymbolTable();
      int memberRef = instruction.getMemberRef();
      // A Python integer literal is a `Long` constant; a string key is an attribute name.
      if (!symtab.isConstant(memberRef)
          || !(symtab.getConstantValue(memberRef) instanceof Long member)
          || member >= 0
          || member < Integer.MIN_VALUE) return;
      int index = member.intValue();
      NegativeSubscriptOperator operator =
          getBuilder()
          .new NegativeSubscriptOperator(
              getPointerKeyForLocal(instruction.getDef()), index, instruction.iIndex());
      int objectVn = instruction.getObjectRef();
      PointerKey objectKey = getPointerKeyForLocal(objectVn);
      if (contentsAreInvariant(symtab, du, objectVn) || system.isImplicit(objectKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, objectVn)) operator.read(key);
        return;
      }
      system.newSideEffect(operator, objectKey);
    }

    /**
     * Reads a subscript of a list or tuple by a loop variable, {@code xs[i]} inside {@code for i in
     * ...}, as any of the collection's elements (wala/ML#993). The ordinary read names the field by
     * the index's points-to set, and the loop variable of {@code for i in range(n)} has none (the
     * elements of {@code range} are not modeled as integers), so the read was empty, and a call
     * through it, such as {@code self.subnets[i](x)}, reached nothing. Iteration already reads a
     * collection this way, through its catalog of element keys; this does the same for an indexed
     * read. Only a loop variable triggers it: an index bound to a constant some other way (a local
     * or a parameter fed a literal) keeps the exact ordinary read, and a receiver that is neither a
     * list nor a tuple contributes nothing.
     *
     * @param instruction The property read.
     */
    private void processUnknownIndexRead(AstPropertyRead instruction) {
      SymbolTable symtab = ir.getSymbolTable();
      if (symtab.isConstant(instruction.getMemberRef())
          || !isLoopVariable(instruction.getMemberRef())) return;
      UnknownIndexReadOperator operator =
          getBuilder()
          .new UnknownIndexReadOperator(
              getPointerKeyForLocal(instruction.getDef()), instruction.iIndex());
      int objectVn = instruction.getObjectRef();
      PointerKey objectKey = getPointerKeyForLocal(objectVn);
      if (contentsAreInvariant(symtab, du, objectVn) || system.isImplicit(objectKey)) {
        for (InstanceKey key : getInvariantContents(symtab, du, node, objectVn)) operator.read(key);
        return;
      }
      system.newSideEffect(operator, objectKey);
    }

    /**
     * Whether the property read being visited is an element read; see {@link #visitPropertyRead}.
     */
    private boolean elementRead = false;

    @Override
    protected ReflectedFieldAction fieldReadAction(PointerKey lhs) {
      ReflectedFieldAction read = super.fieldReadAction(lhs);
      if (!elementRead) return read;
      return new ReflectedFieldAction() {
        @Override
        public void dump(AbstractFieldPointerKey fieldKey, boolean constObj, boolean constProp) {
          read.dump(fieldKey, constObj, constProp);
        }

        @Override
        public void action(AbstractFieldPointerKey fieldKey) {
          // An array's properties are the methods its model attaches per instance, not its
          // elements: its element is the allocation the read makes (wala/ML#1009), and reading the
          // methods as elements made the loop variable the array's methods.
          IClass type = fieldKey.getInstanceKey().concreteType();
          if (!getBuilder().declaresIterationProtocol(type)
              && !getBuilder().freshElementTypes.containsKey(type.getReference()))
            read.action(fieldKey);
        }
      };
    }

    /**
     * Whether a value is an element read: a read of a collection keyed by one of its property
     * names, {@code e = coll[name]} with {@code name} drawn by an {@link
     * EachElementGetInstruction}, as {@code next} reads a sequence's elements and a comprehension's
     * machinery reads its iterables (wala/ML#1010).
     *
     * @param vn The value number.
     * @return {@code true} iff the value is defined by such a read.
     */
    private boolean isLoopVariable(int vn) {
      SSAInstruction def = du.getDef(vn);
      if (def instanceof AstPropertyRead read
          && du.getDef(read.getMemberRef()) instanceof EachElementGetInstruction) return true;
      // A `for` loop binds its variable to `next` of the iterator `iter` made (wala/ML#1010).
      if (!(def instanceof PythonInvokeInstruction call) || call.getNumberOfUses() < 2)
        return false;
      SSAInstruction callee = du.getDef(call.getUse(0));
      if (callee instanceof AstLexicalRead lexical)
        for (AstLexicalAccess.Access access : lexical.getAccesses())
          if (NEXT_BUILTIN_NAME.equals(access.variableName())) return true;
      return callee instanceof AstGlobalRead global
          && global.getGlobalName().equals("global " + NEXT_BUILTIN_NAME);
    }

    /** The name a program calls the {@code next} builtin by. */
    private static final String NEXT_BUILTIN_NAME = "next";

    /**
     * Surfaces append-accumulated list contents at subscript reads (<a
     * href="https://github.com/wala/ML/issues/661">wala/ML#661</a>): a property read whose member
     * is not a constant string also reads the synthetic {@value #LIST_APPEND_CONTENTS_FIELD}
     * property, the read-side dual of {@link #processListAppend}'s write. Without this, values
     * accumulated through {@code append} surface only under value iteration, and an indexed
     * dispatch such as {@code self.sub_layers[i](x)} over an append-built list has an empty callee
     * set. Named-attribute reads (constant string members) are excluded so method and attribute
     * lookups do not observe element values; the synthetic property is only ever written on append
     * receivers, so on all other objects the extra read contributes nothing.
     *
     * @param instruction The property read to examine.
     */
    private void processListContentsRead(AstPropertyRead instruction) {
      SymbolTable symtab = ir.getSymbolTable();
      int memberRef = instruction.getMemberRef();
      if (symtab.isConstant(memberRef) && symtab.getConstantValue(memberRef) instanceof String)
        return;

      // A constant index below a concatenation's exact prefix names the prefix element alone,
      // which the ordinary read takes from its numbered field; the order-free contents are read
      // only by an index the prefix does not cover.
      if (symtab.isConstant(memberRef)
          && (symtab.getConstantValue(memberRef) instanceof Long
              || symtab.getConstantValue(memberRef) instanceof Integer)) {
        long index = ((Number) symtab.getConstantValue(memberRef)).longValue();
        if (index >= 0 && index <= Integer.MAX_VALUE) {
          ConstantIndexContentsReadOperator operator =
              getBuilder()
              .new ConstantIndexContentsReadOperator(
                  getPointerKeyForLocal(instruction.getDef()), (int) index);
          int objectVn = instruction.getObjectRef();
          PointerKey objectKey = getPointerKeyForLocal(objectVn);
          // A summary that reads its argument by position reads every element of a container
          // whose numbered fields are not its positions (wala/ML#1486).
          PositionalReadOperator positional =
              POSITIONAL_BUILTINS.contains(node.getMethod().getDeclaringClass().getReference())
                  ? getBuilder()
                  .new PositionalReadOperator(
                      getPointerKeyForLocal(instruction.getDef()), instruction.iIndex())
                  : null;
          if (contentsAreInvariant(symtab, du, objectVn) || system.isImplicit(objectKey)) {
            for (InstanceKey key : getInvariantContents(symtab, du, node, objectVn)) {
              operator.read(key);
              if (positional != null) positional.read(key);
            }
            return;
          }
          system.newSideEffect(operator, objectKey);
          if (positional != null) system.newSideEffect(positional, objectKey);
          return;
        }
      }

      InstanceKey contentsKey =
          getBuilder().getInstanceKeyForConstant(PythonTypes.string, LIST_APPEND_CONTENTS_FIELD);
      InstanceKey operationKey =
          getBuilder().getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD);

      newFieldOperationFieldConstant(
          node,
          true,
          fieldReadAction(getPointerKeyForLocal(instruction.getDef())),
          instruction.getObjectRef(),
          new InstanceKey[] {contentsKey, operationKey});
    }

    /**
     * Models {@code xs.append(v)} as a property write of {@code v} onto {@code xs} under the
     * synthetic {@value #LIST_APPEND_CONTENTS_FIELD} key, so values accumulated through {@code
     * append} surface when the collection is iterated ({@code visitForElementGet} reads the
     * cataloged properties of value-iterated collections). Nothing else models {@code list.append},
     * so without this the appended values are unreachable from the collection and every value
     * flowing through an append-accumulate-iterate chain unravels (wala/ML#570, wala/ML#618).
     *
     * <p>Detection is syntactic on the du-chain: an invoke whose callee value is a property read of
     * the constant name {@code append}. The property write coexists with the invoke's normal
     * dispatch, so a user-defined {@code append} method still dispatches; such a receiver merely
     * gains a stray property under the synthetic key, which is only observable if that same object
     * is also value-iterated.
     *
     * @param inst the invoke instruction to examine
     */
    private void processListAppend(PythonInvokeInstruction inst) {
      if (inst.getNumberOfPositionalParameters() != 2) return;

      SSAInstruction calleeDef = du.getDef(inst.getUse(0));
      if (!(calleeDef instanceof AstPropertyRead)) return;

      AstPropertyRead read = (AstPropertyRead) calleeDef;
      SymbolTable symtab = ir.getSymbolTable();
      if (!symtab.isConstant(read.getMemberRef())
          || !"append".equals(symtab.getConstantValue(read.getMemberRef()))) return;

      InstanceKey contentsKey =
          getBuilder().getInstanceKeyForConstant(PythonTypes.string, LIST_APPEND_CONTENTS_FIELD);
      int valueVn = inst.getUse(1);

      if (contentsAreInvariant(symtab, du, valueVn)) {
        // The invoke's own argument processing records an invariant value's pointer key as
        // implicitly represented, so a raw constraint on that key crashes
        // `findOrCreatePointsToSet` (wala/ML#668). Write the invariant instance keys directly.
        system.recordImplicitPointsToSet(getPointerKeyForLocal(valueVn));
        newFieldWrite(
            node,
            read.getObjectRef(),
            new InstanceKey[] {contentsKey},
            getInvariantContents(symtab, du, node, valueVn));
      } else
        newFieldWrite(
            node,
            read.getObjectRef(),
            new InstanceKey[] {contentsKey},
            getPointerKeyForLocal(valueVn));
    }

    /**
     * A text read yields strings: {@code f.read()} and {@code f.readline()} on the object {@code
     * open} returns yield a string, and {@code f.readlines()} on it, or {@code s.splitlines()} and
     * {@code s.split(...)} and {@code s.rsplit(...)} on a string, yield a list of strings; and a
     * string's methods that return a string, such as {@code s.strip()} and {@code s.replace(...)},
     * yield a string (wala/ML#1242). The receiver is checked when its points-to set arrives, so a
     * method of the same name on another object is untouched. Without this a text dataset built
     * from a file's lines carried no element type at all.
     *
     * @param inst The call.
     */
    private void processTextRead(PythonInvokeInstruction inst) {
      SSAInstruction calleeDef = du.getDef(inst.getUse(0));
      if (!(calleeDef instanceof AstPropertyRead)) return;
      AstPropertyRead read = (AstPropertyRead) calleeDef;
      SymbolTable symtab = ir.getSymbolTable();
      if (!symtab.isConstant(read.getMemberRef())) return;
      Object member = symtab.getConstantValue(read.getMemberRef());
      TextReadOperator.Kind kind;
      if ("read".equals(member) || "readline".equals(member))
        kind = TextReadOperator.Kind.FILE_TEXT;
      else if ("readlines".equals(member)) kind = TextReadOperator.Kind.FILE_LINES;
      else if ("splitlines".equals(member) || "split".equals(member) || "rsplit".equals(member))
        kind = TextReadOperator.Kind.STRING_PIECES;
      else if (STRING_METHODS.contains(member)) kind = TextReadOperator.Kind.STRING;
      else return;
      TextReadOperator operator =
          getBuilder()
          .new TextReadOperator(node, inst.iIndex(), getPointerKeyForLocal(inst.getDef()), kind);
      int receiverVn = read.getObjectRef();
      PointerKey receiverKey = getPointerKeyForLocal(receiverVn);
      // A literal receiver (`"a,b".split(",")`) has an implicitly represented key, which a side
      // effect must not touch (wala/ML#668): read its contents here and apply the operator once.
      if (contentsAreInvariant(symtab, du, receiverVn) || system.isImplicit(receiverKey)) {
        operator.apply(getInvariantContents(symtab, du, node, receiverVn));
        return;
      }
      system.newSideEffect(operator, receiverKey);
    }

    /**
     * The dictionary methods a configuration round trip goes through, read and written as the
     * fields a dictionary's constant keys name (<a
     * href="https://github.com/wala/ML/issues/997">wala/ML#997</a>): {@code d.pop(key, default)}
     * and {@code d.get(key, default)} yield the field a constant {@code key} names, or every field
     * when {@code key} is not a constant string, since it may name any (wala/ML#1517), and the
     * default when one is given; {@code d.items()} yields a list of one {@code (key, value)} tuple
     * whose fields are the dictionary's catalogued keys and their fields' values, so {@code for k,
     * v in d.items()} binds {@code v} to the values; and {@code d.update(other)} writes each of
     * {@code other}'s catalogued fields to the field of the same name of {@code d}, and {@code
     * other}'s keys into {@code d}'s catalog, so a later {@code **d} or {@code d.items()} sees
     * them; and {@code d.copy()} yields a new dictionary holding {@code d}'s fields (wala/ML#1082).
     * The receiver is checked when its points-to set arrives, so a method of the same name on an
     * object that is not a dictionary is untouched, and a receiver that is implicitly represented
     * (a literal) is read directly, since a side effect must not materialize its key (wala/ML#668).
     *
     * <p>Without this, a model's {@code from_config} that deep-copies its configuration, pops the
     * layer configurations off it, rebuilds each layer in a loop over their items and binds the
     * rebuilt layers through {@code update} and {@code **} received no layer at all, and the
     * rebuilt model's forward pass was empty.
     *
     * @param inst The call.
     */
    private void processDictMethod(PythonInvokeInstruction inst) {
      SSAInstruction calleeDef = du.getDef(inst.getUse(0));
      if (!(calleeDef instanceof AstPropertyRead read)) return;
      SymbolTable symtab = ir.getSymbolTable();
      if (!symtab.isConstant(read.getMemberRef())) return;
      Object member = symtab.getConstantValue(read.getMemberRef());
      DictMethodOperator.Kind kind;
      int positional = inst.getNumberOfPositionalParameters();
      String key = null;
      int argument = -1;
      if (("pop".equals(member) || "get".equals(member)) && positional >= 2 && positional <= 3) {
        int keyVn = inst.getUse(1);
        if (symtab.isConstant(keyVn) && symtab.getConstantValue(keyVn) instanceof String name) {
          key = name;
          kind = DictMethodOperator.Kind.FIELD;
        }
        // A key that is not a constant string may name any entry (wala/ML#1517).
        else kind = DictMethodOperator.Kind.ANY_FIELD;
        if (positional == 3) argument = inst.getUse(2);
      } else if ("items".equals(member) && positional == 1) kind = DictMethodOperator.Kind.ITEMS;
      else if ("copy".equals(member) && positional == 1) kind = DictMethodOperator.Kind.COPY;
      else if ("values".equals(member) && positional == 1) kind = DictMethodOperator.Kind.VALUES;
      else if ("update".equals(member) && positional == 2) {
        kind = DictMethodOperator.Kind.UPDATE;
        argument = inst.getUse(1);
      } else return;
      if (kind != DictMethodOperator.Kind.UPDATE && !inst.hasDef()) return;
      PointerKey resultKey = inst.hasDef() ? getPointerKeyForLocal(inst.getDef()) : null;
      // The default of a read, or the argument of an update: its keys when it is invariant, its
      // pointer key otherwise.
      InstanceKey[] argumentKeys = null;
      PointerKey argumentKey = null;
      if (argument >= 0) {
        if (contentsAreInvariant(symtab, du, argument))
          argumentKeys = getInvariantContents(symtab, du, node, argument);
        else argumentKey = getPointerKeyForLocal(argument);
      }
      DictMethodOperator operator =
          getBuilder()
          .new DictMethodOperator(
              node, inst.iIndex(), kind, key, resultKey, argumentKeys, argumentKey);
      int receiverVn = read.getObjectRef();
      // Whether the dictionary is one the analysis doesn't allocate is known only once the analysis
      // is solved, so the read is revised then (wala/ML#1339).
      if ((kind == DictMethodOperator.Kind.FIELD || kind == DictMethodOperator.Kind.ANY_FIELD)
          && argument >= 0)
        getBuilder()
            .unseenDefaultReads
            .add(
                new UnseenDefaultRead(
                    node,
                    inst.iIndex(),
                    receiverVn,
                    inst.getUse(1),
                    resultKey,
                    argumentKeys,
                    argumentKey));
      PointerKey receiverKey = getPointerKeyForLocal(receiverVn);
      if (contentsAreInvariant(symtab, du, receiverVn) || system.isImplicit(receiverKey)) {
        operator.apply(getInvariantContents(symtab, du, node, receiverVn));
        return;
      }
      system.newSideEffect(operator, receiverKey);
    }

    /**
     * Binop allocation synthesis is intentionally a no-op. An earlier version of this method
     * registered a per-instruction {@link NewSiteReference} (keyed by the SSA instruction index) so
     * the pointer analysis could track binop results (wala/ML#398). That fixed {@code
     * testBinopThroughDataset} but caused a regression elsewhere: seeding the binop def's PTS with
     * a non-tensor-producing {@code Lobject} instance key suppressed tensor identification for
     * downstream values, dropping counts on {@code testNeuralNetwork}, {@code testAutoencoder*},
     * and similar. Preserving tensor identification is a merge-safety invariant against {@code
     * master}, so the allocation is disabled pending a narrower approach. The {@link
     * PythonBinaryOpInstruction} scaffolding and factory override remain in place so a future
     * gated-allocation strategy can hook here. See wala/ML#398.
     */
    @Override
    public void visitPythonBinaryOp(PythonBinaryOpInstruction binop) {
      processArrayOperation(binop);
      processScalarOperation(binop);
      // List repetition and concatenation (wala/ML#960): `xs * n` and `xs + ys` produce a fresh
      // list (or tuple) whose elements are the operands' elements. Only a list or tuple key
      // flowing into an operand produces anything, so a tensor binop keeps its empty result set
      // and tensor identification is untouched (the wala/ML#398 regression class). The fresh key
      // is allocated at this instruction's index, so `xs + ys` over two lists yields ONE fresh
      // list, and the elements go to the synthetic {@value #LIST_OPERATION_CONTENTS_FIELD} field
      // that every non-constant subscript, iteration and `zip` read beside the append contents:
      // indices are unknowable here, a numeric field would let a length-counting reader derive a
      // wrong extent, and the append field would let the shape readers that interpret appended
      // contents derive one.
      IBinaryOpInstruction.IOperator operator = binop.getOperator();
      if (operator != IBinaryOpInstruction.Operator.ADD
          && operator != IBinaryOpInstruction.Operator.MUL) return;
      PointerKey resultKey = getPointerKeyForLocal(binop.getDef());
      SymbolTable symtab = ir.getSymbolTable();
      int[] operands = {binop.getUse(0), binop.getUse(1)};
      if (operator == IBinaryOpInstruction.Operator.ADD) {
        int prefix = literalTupleLength(symtab, du, operands[0]);
        if (prefix > 0)
          getBuilder().exactListOperationPrefixes.put(Pair.make(node, binop.iIndex()), prefix);
      }
      PointerKey[] keys = new PointerKey[2];
      InstanceKey[][] invariant = new InstanceKey[2][];
      for (int i = 0; i < 2; i++) {
        int use = operands[i];
        if (use <= 0 || symtab.isConstant(use)) continue; // the multiplier, or a literal
        keys[i] = getPointerKeyForLocal(use);
        // An operand whose contents are invariant (a literal list) or whose key is otherwise
        // represented implicitly (a summary return) is read directly, as the append model does:
        // a constraint over such a key would crash `findOrCreatePointsToSet` (the wala/ML#668
        // trap), and even a side effect would MATERIALIZE the key, turning an implicit parameter
        // or return explicit and changing how the tensor analysis reads it (a parameter with no
        // list evidence at all gained a tensor state that way).
        if (contentsAreInvariant(symtab, du, use) || system.isImplicit(keys[i]))
          invariant[i] = getInvariantContents(symtab, du, node, use);
      }
      for (int i = 0; i < 2; i++) {
        if (keys[i] == null) continue;
        int other = 1 - i;
        // A sequence repeats only by an integer or a bool; a literal multiplier of any other kind,
        // such as the float of `xs * 2.0`, raises a `TypeError`, so no list results (wala/ML#1423).
        if (operator == IBinaryOpInstruction.Operator.MUL
            && operands[other] > 0
            && symtab.isConstant(operands[other])) {
          TypeReference multiplier = scalarTypeOfValue(symtab.getConstantValue(operands[other]));
          if (!PYTHON_INT.equals(multiplier) && !PYTHON_BOOL.equals(multiplier)) continue;
        }
        ListOperationOperator listOperation =
            getBuilder()
            .new ListOperationOperator(
                node, binop.iIndex(), resultKey, operator, i, keys[other], invariant[other]);
        if (invariant[i] != null) {
          for (InstanceKey key : invariant[i]) listOperation.contribute(key);
        } else {
          // A side effect, not an assignment constraint: the flow graph the tensor dataflow walks
          // includes every unary constraint's edge, and an operand-to-result edge here would carry
          // a tensor operand's state into the result of `x * y` (the wala/ML#405 substrate-leak
          // class). The side effect adds only the fresh key.
          system.newSideEffect(listOperation, keys[i]);
        }
        // A key declined because the other operand has not grown into the rule yet is retried
        // when that operand's set changes, so the operator also watches it (a represented one;
        // an invariant or implicit other operand has static contents and nothing arrives late).
        if (keys[other] != null && invariant[other] == null)
          system.newSideEffect(listOperation, keys[other]);
      }
    }

    /**
     * Gives the result of a binary operator over Python scalars the type-level key of its type (<a
     * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>), as {@link
     * PythonInstanceKeys} gives one to a scalar of unknown value (wala/ML#1148). Each pair of a
     * scalar member of one operand and a scalar member of the other contributes the key of the type
     * {@link #scalarResultTypes} gives the pair. An operand with no scalar member forms no pair, so
     * an operator over a value of unknown kind keeps its empty result.
     *
     * @param binop The binary operator.
     */
    private void processScalarOperation(PythonBinaryOpInstruction binop) {
      if (!binop.hasDef()) return;
      SymbolTable symtab = ir.getSymbolTable();
      PointerKey[] keys = new PointerKey[2];
      Set<TypeReference>[] fixed = newScalarTypeSets();
      boolean[] fixedMember = new boolean[2];
      for (int i = 0; i < 2; i++) {
        int use = binop.getUse(i);
        if (use <= 0) continue;
        if (symtab.isConstant(use)) {
          fixedMember[i] = true;
          TypeReference type = scalarTypeOfValue(symtab.getConstantValue(use));
          if (type != null) fixed[i].add(type);
          continue;
        }
        PointerKey key = getPointerKeyForLocal(use);
        // As for array and list operations: an invariant or implicit operand is read directly,
        // since a constraint over its key would materialize it (the wala/ML#668 trap).
        if (contentsAreInvariant(symtab, du, use) || system.isImplicit(key)) {
          for (InstanceKey ik : getInvariantContents(symtab, du, node, use)) {
            fixedMember[i] = true;
            TypeReference type = scalarTypeOf(ik);
            if (type != null) fixed[i].add(type);
          }
        } else keys[i] = key;
      }
      ScalarOperationOperator operator =
          getBuilder()
          .new ScalarOperationOperator(
              node,
              binop.iIndex(),
              getPointerKeyForLocal(binop.getDef()),
              binop.getOperator(),
              keys,
              fixed,
              fixedMember);
      if (keys[0] == null && keys[1] == null) operator.apply();
      for (PointerKey key : keys) if (key != null) system.newSideEffect(operator, key);
    }

    /**
     * Gives the result of a unary operator its scalar type-level key (<a
     * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>): {@code not} gives a {@code
     * bool} whatever its operand, and a sign or {@code ~} over a scalar operand gives the type
     * {@link #scalarResultTypes} gives it. An operand with no scalar member gives nothing, as for a
     * binary operator.
     *
     * <p>A sign or {@code ~} over an array also gives a fresh key, as a binary operator does
     * ({@link #processArrayOperation}), so a result that may be a tensor does not point to a
     * scalar's key alone (<a href="https://github.com/wala/ML/issues/780">wala/ML#780</a>). An
     * operand whose key is implicit but whose contents are not invariant, such as a phi nothing
     * else uses, has no members to read here, so it gives nothing (<a
     * href="https://github.com/wala/ML/issues/1406">wala/ML#1406</a>).
     *
     * @param instruction The unary operator.
     */
    @Override
    public void visitUnaryOp(SSAUnaryOpInstruction instruction) {
      super.visitUnaryOp(instruction);
      if (!instruction.hasDef()) return;
      PointerKey resultKey = getPointerKeyForLocal(instruction.getDef());
      IUnaryOpInstruction.IOperator operator = instruction.getOpcode();
      if (operator == IUnaryOpInstruction.Operator.NEG) {
        // Python's `not`, which the translator lowers to `NEG` (a minus is `CAstUnaryOp.MINUS`).
        InstanceKey bool = getBuilder().getScalarTypeKey(node, instruction.iIndex(), PYTHON_BOOL);
        if (bool != null) system.newConstraint(resultKey, bool);
        return;
      }
      SymbolTable symtab = ir.getSymbolTable();
      int use = instruction.getUse(0);
      PointerKey[] keys = new PointerKey[2];
      Set<TypeReference>[] fixed = newScalarTypeSets();
      if (use <= 0) return;
      Map<TypeReference, TypeReference> arrayTypes = getBuilder().freshBinaryOpResultTypes;
      ArrayOperationOperator array =
          arrayTypes.isEmpty()
              ? null
              : getBuilder()
              .new ArrayOperationOperator(node, instruction.iIndex(), resultKey, arrayTypes);
      if (symtab.isConstant(use)) {
        TypeReference type = scalarTypeOfValue(symtab.getConstantValue(use));
        if (type != null) fixed[0].add(type);
      } else {
        PointerKey key = getPointerKeyForLocal(use);
        if (contentsAreInvariant(symtab, du, use)) {
          for (InstanceKey ik : getInvariantContents(symtab, du, node, use)) {
            TypeReference type = scalarTypeOf(ik);
            if (type != null) fixed[0].add(type);
            if (array != null) array.contribute(ik);
          }
        } else if (system.isImplicit(key)) return;
        else {
          keys[0] = key;
          if (array != null) system.newSideEffect(array, key);
        }
      }
      ScalarOperationOperator scalarOperation =
          getBuilder()
          .new ScalarOperationOperator(
              node, instruction.iIndex(), resultKey, operator, keys, fixed);
      if (keys[0] == null) scalarOperation.apply();
      else system.newSideEffect(scalarOperation, keys[0]);
    }

    /**
     * Allocates the result of a binary operator over an array (wala/ML#1009): for each operand key
     * of a type {@link #freshBinaryOpResultTypes} names, a fresh key of the mapped type at the
     * operator's instruction index joins the result. The fresh key is added by an instance
     * constraint, not an assignment edge, so no operand's tensor state flows into the result
     * through the flow graph (the wala/ML#405 substrate-leak class); the result's type comes from
     * the operator's own generator.
     *
     * @param binop The binary operator.
     */
    private void processArrayOperation(PythonBinaryOpInstruction binop) {
      Map<TypeReference, TypeReference> types = getBuilder().freshBinaryOpResultTypes;
      if (types.isEmpty() || !binop.hasDef()) return;
      PointerKey resultKey = getPointerKeyForLocal(binop.getDef());
      SymbolTable symtab = ir.getSymbolTable();
      ArrayOperationOperator operator =
          getBuilder().new ArrayOperationOperator(node, binop.iIndex(), resultKey, types);
      for (int i = 0; i < 2; i++) {
        int use = binop.getUse(i);
        if (use <= 0 || symtab.isConstant(use)) continue;
        PointerKey key = getPointerKeyForLocal(use);
        // As for list operations: an invariant or implicit operand is read directly, since a
        // constraint over its key would materialize it (the wala/ML#668 trap).
        if (contentsAreInvariant(symtab, du, use) || system.isImplicit(key))
          for (InstanceKey ik : getInvariantContents(symtab, du, node, use))
            operator.contribute(ik);
        else system.newSideEffect(operator, key);
      }
    }

    /**
     * Gives an attribute read whose receiver's type {@link #freshAttributeTypes} names an
     * allocation of the type it maps to, as {@code t.shape} reads a shape object off a tensor (<a
     * href="https://github.com/wala/ML/issues/1104">wala/ML#1104</a>).
     *
     * @param read The property read.
     */
    private void processAttributeRead(AstPropertyRead read) {
      Map<String, Map<TypeReference, TypeReference>> attributes = getBuilder().freshAttributeTypes;
      if (attributes.isEmpty() || !read.hasDef()) return;
      SymbolTable symtab = ir.getSymbolTable();
      int member = read.getMemberRef();
      if (!symtab.isStringConstant(member)) return;
      Map<TypeReference, TypeReference> types = attributes.get(symtab.getStringValue(member));
      if (types == null) return;
      int object = read.getObjectRef();
      if (object <= 0 || symtab.isConstant(object)) return;
      PointerKey resultKey = getPointerKeyForLocal(read.getDef());
      ArrayOperationOperator operator =
          getBuilder().new ArrayOperationOperator(node, read.iIndex(), resultKey, types);
      PointerKey key = getPointerKeyForLocal(object);
      if (contentsAreInvariant(symtab, du, object) || system.isImplicit(key))
        for (InstanceKey ik : getInvariantContents(symtab, du, node, object))
          operator.contribute(ik);
      else system.newSideEffect(operator, key);
    }

    /**
     * Calls the {@code __getitem__} of each receiver of a subscript whose class gives its instances
     * one (wala/ML#1306); see {@link SubscriptCallOperator}. The read itself stays, so a receiver
     * with no such method is read as before.
     *
     * @param read The property read.
     */
    private void processSubscriptCall(AstPropertyRead read) {
      // Every property read of Python IR is a PythonPropertyRead, and each defines a value.
      if (!((PythonPropertyRead) read).isSubscript()) return;
      SymbolTable symtab = ir.getSymbolTable();
      int object = read.getObjectRef();
      PointerKey key = getPointerKeyForLocal(object);
      // A constant, or an object this method allocates, is no instance that a constructor made.
      if (contentsAreInvariant(symtab, du, object)) return;
      int member = read.getMemberRef();
      InstanceKey[] constantMember =
          contentsAreInvariant(symtab, du, member)
              ? getInvariantContents(symtab, du, node, member)
              : null;
      system.newSideEffect(
          getBuilder()
          .new SubscriptCallOperator(node, read.iIndex(), read.getDef(), member, constantMember),
          key);
    }

    /**
     * Gives a read of an attribute {@link #descriptorAttributes} names the description of the
     * structure each receiver holds (wala/ML#1280); see {@link DescriptorAttribute}.
     *
     * @param read The property read.
     */
    private void processDescriptorRead(AstPropertyRead read) {
      Map<String, DescriptorAttribute> attributes = getBuilder().descriptorAttributes;
      if (attributes.isEmpty() || !read.hasDef()) return;
      SymbolTable symtab = ir.getSymbolTable();
      int member = read.getMemberRef();
      if (!symtab.isStringConstant(member)) return;
      DescriptorAttribute attribute = attributes.get(symtab.getStringValue(member));
      if (attribute == null) return;
      int object = read.getObjectRef();
      if (object <= 0 || symtab.isConstant(object)) return;
      DescriptorReadOperator operator =
          getBuilder()
          .new DescriptorReadOperator(
              node, read.iIndex(), getPointerKeyForLocal(read.getDef()), attribute);
      PointerKey key = getPointerKeyForLocal(object);
      if (contentsAreInvariant(symtab, du, object) || system.isImplicit(key))
        for (InstanceKey ik : getInvariantContents(symtab, du, node, object)) operator.describe(ik);
      else system.newSideEffect(operator, key);
    }

    /**
     * Allocates the element read off an array (wala/ML#1009): for each receiver key of a type
     * {@link #freshElementTypes} names, a fresh key of the mapped type at the read's instruction
     * index joins the result, with the receiver's per-instance methods, so a slice of the element
     * and arithmetic over it allocate as they do over the receiver. Without a key, every read
     * downstream of the element was empty, and the operators over it read nothing. The element's
     * shape and dtype are the read's own generator's, which peels the receiver's leading axis. The
     * read is an element read when its member is drawn by iteration (a loop variable, or the
     * element a summary reads for one) or is an index: a constant integer, or a value that is not a
     * literal tuple. A string member is an attribute, which is no element.
     *
     * <p>A member that is a tuple or list literal of this frame without a slice, such as {@code
     * x[..., tf.newaxis]}, {@code x[None, ...]} or {@code x[[0, 2]]}, or a literal {@code None},
     * indexes several axes at once, selects several rows, or adds an axis, so its result is an
     * array of the receiver's own kind rather than an element: the read allocates as a slice does,
     * by the {@link #axisResultTypes} (wala/ML#400). A tuple of integers alone, {@code x[0, 1]},
     * yields a scalar of the array's dtype, which this models as a 0-d array of the receiver's
     * kind. The result's shape and dtype are again the read's own generator's. A subscript with a
     * slice lowers to the {@code slice} builtin and allocates there instead. A member that is not
     * such a literal, {@code tf.newaxis} alone or an index tuple held in a variable, is read as an
     * element.
     *
     * @param read The property read.
     */
    private void processElementRead(AstPropertyRead read) {
      Map<TypeReference, TypeReference> types = getBuilder().freshElementTypes;
      if (!read.hasDef()) return;
      SymbolTable symtab = ir.getSymbolTable();
      int member = read.getMemberRef();
      if (!isLoopVariable(read.getDef())) {
        if (symtab.isConstant(member)) {
          // An integer literal is a `Long` constant in this front end; a string is an attribute.
          Object index = symtab.getConstantValue(member);
          if (index == null) types = getBuilder().axisResultTypes();
          else if (!(index instanceof Long) && !(index instanceof Integer)) return;
        } else if (du.getDef(member) instanceof SSANewInstruction)
          types = getBuilder().axisResultTypes();
      }
      if (types.isEmpty()) return;
      int object = read.getObjectRef();
      if (object <= 0 || symtab.isConstant(object)) return;
      PointerKey resultKey = getPointerKeyForLocal(read.getDef());
      // An element and a slice by basic indexing share the array's storage; a read by a list of
      // indices copies (wala/ML#1491).
      boolean view = !isListLiteral(du, member);
      // An index held in a value may be an array of indices or a mask, which copies; the engine
      // retracts such a view once it proves the index has a rank of at least one (wala/ML#1493).
      int index =
          view
                  && !isLoopVariable(read.getDef())
                  && !symtab.isConstant(member)
                  && !(du.getDef(member) instanceof SSANewInstruction)
              ? member
              : -1;
      ArrayOperationOperator operator =
          getBuilder()
          .new ArrayOperationOperator(node, read.iIndex(), resultKey, types, view, index);
      PointerKey key = getPointerKeyForLocal(object);
      if (contentsAreInvariant(symtab, du, object) || system.isImplicit(key))
        for (InstanceKey ik : getInvariantContents(symtab, du, node, object))
          operator.contribute(ik);
      else system.newSideEffect(operator, key);
    }

    @Override
    public void visitArrayLoad(SSAArrayLoadInstruction inst) {
      newFieldRead(node, inst.getArrayRef(), inst.getIndex(), inst.getDef());
    }

    @Override
    public void visitArrayStore(SSAArrayStoreInstruction inst) {
      newFieldWrite(node, inst.getArrayRef(), inst.getIndex(), inst.getValue());
    }

    @Override
    public void visitPropertyWrite(AstPropertyWrite instruction) {
      if (!processStarredElement(instruction)
          && !processPairedWrite(instruction)
          && !processSliceStore(instruction)) super.visitPropertyWrite(instruction);
    }

    /**
     * Keeps each key of a dictionary copied over its {@code items()} paired with its own value,
     * {@code for k, v in d.items(): copy[k] = v} (<a
     * href="https://github.com/wala/ML/issues/1107">wala/ML#1107</a>). The loop's key and value are
     * the first and second fields of one pair, and {@code d.items()} yields one tuple holding every
     * key in its first field and every value in its second, so the ordinary write stores every
     * value under every key: a later {@code **copy} passes every value to every keyword, and {@code
     * copy["k"]} reads every value. A write whose member and value are the first and second fields
     * of the same pair is instead a {@link PairedWriteOperator}, which copies field by field from
     * the dictionaries an {@code items()} tuple stands for, and falls back to the ordinary write
     * for any other pair.
     *
     * @param instruction The property write.
     * @return {@code true} iff the write is a copy over a loop's pairs and has been handled.
     */
    private boolean processPairedWrite(AstPropertyWrite instruction) {
      int pair = pairField(instruction.getMemberRef(), 0);
      if (pair < 0 || pair != pairField(instruction.getValue(), 1)) return false;
      SymbolTable symtab = ir.getSymbolTable();
      PointerKey pairKey = getPointerKeyForLocal(pair);
      // A pair that is a literal is not a loop's: the ordinary write is exact for it.
      if (contentsAreInvariant(symtab, du, pair) || system.isImplicit(pairKey)) return false;
      int objectVn = instruction.getObjectRef();
      int memberVn = instruction.getMemberRef();
      int valueVn = instruction.getValue();
      InstanceKey[] objectKeys = null;
      PointerKey objectKey = getPointerKeyForLocal(objectVn);
      if (contentsAreInvariant(symtab, du, objectVn) || system.isImplicit(objectKey))
        objectKeys = getInvariantContents(symtab, du, node, objectVn);
      CGNode opNode = node;
      system.newSideEffect(
          getBuilder()
          .new PairedWriteOperator(
              node,
              instruction.iIndex(),
              objectKeys,
              objectKeys == null ? objectKey : null,
              () -> newFieldWrite(opNode, objectVn, memberVn, valueVn)),
          pairKey);
      return true;
    }

    /**
     * The value number of the object whose field of the given index defines a value, if it does.
     *
     * @param vn The value.
     * @param index The field index.
     * @return The object's value number, or {@code -1} if the value is not a read of that field.
     */
    private int pairField(int vn, int index) {
      if (!(du.getDef(vn) instanceof AstPropertyRead read)) return -1;
      SymbolTable symtab = ir.getSymbolTable();
      int member = read.getMemberRef();
      if (!symtab.isConstant(member)
          || !(symtab.getConstantValue(member) instanceof Number number)
          || number.doubleValue() != index) return -1;
      return read.getObjectRef();
    }

    /**
     * Stores a value into a slice, {@code x[i:j] = v} or {@code x[i, j:k] = v} (wala/ML#1130),
     * whose key is a slice object, or a tuple holding one, that the parser allocates in the same
     * body. A list the object may be takes the value's elements, as Python's slice assignment does,
     * through a {@link SliceStoreOperator}; a list takes no tuple, so a tuple key adds nothing to
     * one. Any other object takes nothing: the ordinary write would store the value under the key's
     * type, which no reader of an array's elements consults, which a later subscript by a key of
     * that type would read as its element, and which a list's iteration would read as one element.
     * A dict takes nothing either: before Python 3.12 a slice cannot be hashed, so no dict takes
     * such a key, and from 3.12 on a dict keyed by a slice is deliberately not modeled.
     *
     * @param instruction The property write.
     * @return {@code true} iff the write is a store into a slice and has been handled.
     */
    private boolean processSliceStore(AstPropertyWrite instruction) {
      int member = instruction.getMemberRef();
      if (isAllocated(member, PythonTypes.tuple)) return holdsSlice(member);
      if (!isAllocated(member, PythonTypes.slice)) return false;
      SymbolTable symtab = ir.getSymbolTable();
      int valueVn = instruction.getValue();
      PointerKey valueKey = getPointerKeyForLocal(valueVn);
      InstanceKey[] values =
          contentsAreInvariant(symtab, du, valueVn) || system.isImplicit(valueKey)
              ? getInvariantContents(symtab, du, node, valueVn)
              : null;
      SliceStoreOperator operator =
          getBuilder().new SliceStoreOperator(valueKey, values, instruction.iIndex());
      int objectVn = instruction.getObjectRef();
      PointerKey objectKey = getPointerKeyForLocal(objectVn);
      if (contentsAreInvariant(symtab, du, objectVn) || system.isImplicit(objectKey))
        for (InstanceKey object : getInvariantContents(symtab, du, node, objectVn))
          operator.store(object);
      else system.newSideEffect(operator, objectKey);
      return true;
    }

    /**
     * Whether an allocation of a type in this body defines a value.
     *
     * @param vn The value.
     * @param type The type.
     * @return {@code true} iff an allocation of {@code type} defines {@code vn}.
     */
    private boolean isAllocated(int vn, TypeReference type) {
      return du.getDef(vn) instanceof SSANewInstruction allocation
          && allocation.getConcreteType().equals(type);
    }

    /**
     * Whether this body writes a slice object it allocates into a tuple it allocates, as the key of
     * a store into a subscript of several dimensions is.
     *
     * @param tuple The tuple.
     * @return {@code true} iff a slice object is written into the tuple.
     */
    private boolean holdsSlice(int tuple) {
      for (SSAInstruction instruction : ir.getInstructions())
        if (instruction instanceof AstPropertyWrite write
            && write.getObjectRef() == tuple
            && isAllocated(write.getValue(), PythonTypes.slice)) return true;
      return false;
    }

    /**
     * Unpacks a starred element of a tuple or list literal, {@code (a, *rest)} (wala/ML#989). The
     * parser writes such a literal's elements to its order-free operation-contents property, and a
     * starred one under {@link PythonCAstToIRTranslator#STARRED_ARGUMENT_MARKER}; that write stands
     * for every element of the iterable, not the iterable itself, so the iterable's elements flow
     * into the literal's operation contents instead of the iterable being stored as one element.
     *
     * @param instruction The property write.
     * @return {@code true} iff the write was a starred element and has been handled.
     */
    private boolean processStarredElement(AstPropertyWrite instruction) {
      SymbolTable symtab = ir.getSymbolTable();
      int memberRef = instruction.getMemberRef();
      if (!symtab.isConstant(memberRef)
          || !PythonCAstToIRTranslator.STARRED_ARGUMENT_MARKER.equals(
              symtab.getConstantValue(memberRef))) return false;
      int objectVn = instruction.getObjectRef();
      // A guard, not a path: the parser writes the marker only into the literal it allocates in
      // the same body, whose contents are invariant. Were it otherwise, the ordinary write would
      // store the iterable under the marker name, which no reader consults.
      if (!contentsAreInvariant(symtab, du, objectVn)) return false;
      IField contents = resolveRootField(getClassHierarchy(), LIST_OPERATION_CONTENTS_FIELD);
      if (contents == null) return false;
      processStarredLayouts(objectVn);
      int valueVn = instruction.getValue();
      PointerKey valueKey = getPointerKeyForLocal(valueVn);
      for (InstanceKey literal : getInvariantContents(symtab, du, node, objectVn)) {
        PointerKey target =
            ((AstPointerKeyFactory) getBuilder().getPointerKeyFactory())
                .getPointerKeyForInstanceField(literal, contents);
        StarredElementOperator operator =
            getBuilder().new StarredElementOperator(target, valueKey, instruction.iIndex());
        if (contentsAreInvariant(symtab, du, valueVn) || system.isImplicit(valueKey))
          for (InstanceKey iterable : getInvariantContents(symtab, du, node, valueVn))
            operator.read(iterable);
        else system.newSideEffect(operator, valueKey);
      }
      return true;
    }

    /** The starred literals of this node whose layouts have been processed. */
    private final Set<Integer> starredLayoutsProcessed = HashSetFactory.make();

    /**
     * Gives a starred tuple literal the positions its layouts fix (wala/ML#989). When each starred
     * element unpacks a tuple literal, or a choice among tuple literals, of this node, every layout
     * the literal may have is known. Each layout's element at an index flows into the literal's
     * numbered field there, cataloged so a copy of the literal, such as a dataset's element, copies
     * it too. An index below the shortest layout names the same element of each and is registered
     * as an exact prefix, so a constant subscript below it reads the field alone, not the
     * order-free contents. The contents stay, so the literal's length is still unknown to an arity
     * reader. A list is left alone: its positions move after construction.
     *
     * @param literalVn The starred literal's value number.
     */
    private void processStarredLayouts(int literalVn) {
      if (!starredLayoutsProcessed.add(literalVn)) return;
      SymbolTable symtab = ir.getSymbolTable();
      if (!(du.getDef(literalVn) instanceof SSANewInstruction allocation)) return;
      List<StarredLayout> layouts = layouts(symtab, du, literalVn, 0);
      if (layouts == null || layouts.isEmpty()) return;
      int prefix = Integer.MAX_VALUE;
      int length = 0;
      for (StarredLayout layout : layouts) {
        prefix = Math.min(prefix, layout.elements().size());
        length = Math.max(length, layout.elements().size());
      }
      if (prefix > 0) {
        Pair<CGNode, Integer> site = Pair.make(node, allocation.getNewSite().getProgramCounter());
        getBuilder().exactListOperationPrefixes.put(site, prefix);
        getBuilder().starredDisplays.add(site);
      }
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getBuilder().getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (InstanceKey literal : getInvariantContents(symtab, du, node, literalVn))
        for (int i = 0; i < length; i++) {
          IField field = resolveRootField(cha, Integer.toString(i));
          if (field == null) continue;
          PointerKey target = factory.getPointerKeyForInstanceField(literal, field);
          system.newConstraint(
              factory.getPointerKeyForObjectCatalog(literal),
              getBuilder().getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(i), i));
          Set<Integer> elements = HashSetFactory.make();
          for (StarredLayout layout : layouts)
            if (i < layout.elements().size()) elements.add(layout.elements().get(i));
          for (int element : elements) {
            PointerKey elementKey = getPointerKeyForLocal(element);
            if (contentsAreInvariant(symtab, du, element) || system.isImplicit(elementKey))
              for (InstanceKey value : getInvariantContents(symtab, du, node, element))
                system.newConstraint(target, value);
            else system.newConstraint(target, assignOperator, elementKey);
          }
        }
    }

    /** The deepest nesting of literals and choices {@link #layouts} follows. */
    private static final int MAX_LAYOUT_DEPTH = 4;

    /** The most layouts {@link #layouts} keeps for one value. */
    private static final int MAX_LAYOUTS = 16;

    /**
     * The layouts a value may have: one for a tuple literal of this node, one per combination of
     * its starred elements' layouts for a starred tuple literal, and the union of its arms' for a
     * φ, each with the arm it took. A tuple's elements are fixed once it is built, and its
     * construction writes, in the order the translator emits them, are its elements' order.
     *
     * @param symtab The symbol table.
     * @param du The def-use information.
     * @param vn The value number.
     * @param depth The nesting reached.
     * @return The layouts, or {@code null} when the value is anything else, or the layouts exceed
     *     {@link #MAX_LAYOUT_DEPTH} or {@link #MAX_LAYOUTS}.
     */
    private static List<StarredLayout> layouts(SymbolTable symtab, DefUse du, int vn, int depth) {
      if (vn <= 0 || depth > MAX_LAYOUT_DEPTH || symtab.isConstant(vn)) return null;
      SSAInstruction def = du.getDef(vn);
      if (def instanceof SSAPhiInstruction phi) {
        List<StarredLayout> ret = new ArrayList<>();
        for (int i = 0; i < phi.getNumberOfUses(); i++) {
          List<StarredLayout> arm = layouts(symtab, du, phi.getUse(i), depth + 1);
          if (arm == null) return null;
          for (StarredLayout layout : arm) {
            StarredLayout taken = layout.taking(phi.getDef(), i);
            if (taken != null) ret.add(taken);
          }
          if (ret.size() > MAX_LAYOUTS) return null;
        }
        return ret;
      }
      if (!(def instanceof SSANewInstruction allocation)
          || !allocation.getNewSite().getDeclaredType().equals(PythonTypes.tuple)) return null;
      List<AstPropertyWrite> writes = new ArrayList<>();
      for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); )
        if (uses.next() instanceof AstPropertyWrite write && write.getObjectRef() == vn)
          writes.add(write);
      writes.sort(Comparator.comparingInt(SSAInstruction::iIndex));
      // A literal with no star names its elements by their indices.
      int count = tupleElementCount(symtab, du, vn);
      if (count >= 0) {
        Integer[] elements = new Integer[count];
        for (AstPropertyWrite write : writes)
          elements[((Number) symtab.getConstantValue(write.getMemberRef())).intValue()] =
              write.getValue();
        // The writes name indices 0 to count - 1, but one of them may be written twice and another
        // not at all.
        for (Integer element : elements) if (element == null) return null;
        return List.of(new StarredLayout(List.of(elements), Map.of()));
      }
      // A starred literal writes its elements in order, a starred one under the starred marker.
      List<StarredLayout> ret = List.of(new StarredLayout(List.of(), Map.of()));
      for (AstPropertyWrite write : writes) {
        if (!symtab.isConstant(write.getMemberRef())) return null;
        Object member = symtab.getConstantValue(write.getMemberRef());
        List<StarredLayout> parts;
        if (LIST_OPERATION_CONTENTS_FIELD.equals(member))
          parts = List.of(new StarredLayout(List.of(write.getValue()), Map.of()));
        else if (PythonCAstToIRTranslator.STARRED_ARGUMENT_MARKER.equals(member)) {
          parts = layouts(symtab, du, write.getValue(), depth + 1);
          if (parts == null) return null;
        } else return null;
        List<StarredLayout> next = new ArrayList<>();
        for (StarredLayout head : ret)
          for (StarredLayout part : parts) {
            StarredLayout joined = head.followedBy(part);
            if (joined != null) next.add(joined);
          }
        if (next.size() > MAX_LAYOUTS) return null;
        ret = next;
      }
      return ret;
    }

    @Override
    public void visitPropertyRead(AstPropertyRead instruction) {
      if (processExtremeRead(instruction)) return;
      // An element read over an object whose class declares the iteration protocol reads nothing:
      // such an object's elements come from `__next__`, and its properties are its attributes,
      // not its elements (wala/ML#1010). Its list contents are no elements either: `tfds.load`'s
      // result holds itself there for a subscript by a split name, and a loop over it read the
      // dataset as its own element (wala/ML#164).
      elementRead = isLoopVariable(instruction.getDef());
      try {
        super.visitPropertyRead(instruction);
        processListContentsRead(instruction);
      } finally {
        elementRead = false;
      }
      processNegativeSubscript(instruction);
      processUnknownIndexRead(instruction);
      processElementRead(instruction);
      processAttributeRead(instruction);
      processDescriptorRead(instruction);
      processSubscriptCall(instruction);

      if (this.ir.getSymbolTable().isConstant(instruction.getMemberRef())) {
        Object constantValue =
            this.ir.getSymbolTable().getConstantValue(instruction.getMemberRef());

        if (Objects.equals(constantValue, IMPORT_WILDCARD_CHARACTER)) {
          // We have a wildcard.
          logger.fine(
              "Detected wildcard for " + instruction.getMemberRef() + " in " + instruction + ".");

          processWildcardImports(instruction);
        }

        // check if we are reading from an module initialization script.
        SSAInstruction objRefDef = du.getDef(instruction.getObjectRef());
        logger.finest(
            () ->
                "Found def: "
                    + objRefDef
                    + " for object reference: "
                    + instruction.getObjectRef()
                    + " in instruction: "
                    + instruction
                    + ".");

        if (objRefDef instanceof AstGlobalRead) {
          AstGlobalRead agr = (AstGlobalRead) objRefDef;
          String fieldName = getStrippedDeclaredFieldName(agr);
          logger.finer("Found field name: " + fieldName);

          // if the "receiver" is a module initialization script.
          if (fieldName.endsWith("/" + MODULE_INITIALIZATION_FILENAME))
            try {
              processWildcardImports(instruction, fieldName, constantValue.toString());
            } catch (CancelException e) {
              throw new CancelRuntimeException(e);
            }
        }
      }
    }

    /**
     * Processes the given {@link AstPropertyRead} for any potential wildcard imports being utilized
     * by the instruction.
     *
     * @param instruction The {@link AstPropertyRead} whose definition may depend on a wildcard
     *     import.
     */
    private void processWildcardImports(AstPropertyRead instruction) {
      int objRef = instruction.getObjectRef();
      logger.fine("Seeing if " + objRef + " refers to an import.");

      SSAInstruction def = this.du.getDef(objRef);
      logger.finer("Found definition: " + def + ".");

      TypeName scriptTypeName = this.ir.getMethod().getReference().getDeclaringClass().getName();
      logger.finer("Found script: " + scriptTypeName + ".");

      String scriptName = getScriptName(scriptTypeName);
      logger.fine("Script name is: " + scriptName);
      assert scriptName.endsWith("." + PYTHON_FILE_EXTENSION);

      if (def instanceof SSAInvokeInstruction) {
        // Library case.
        SSAInvokeInstruction invokeInstruction = (SSAInvokeInstruction) def;
        MethodReference declaredTarget = invokeInstruction.getDeclaredTarget();
        Atom declaredTargetName = declaredTarget.getName();

        if (declaredTargetName.equals(IMPORT_FUNCTION_NAME)) {
          // It's an import "statement" importing a library.
          logger.fine("Found library import statement in: " + scriptTypeName + ".");

          logger.info(
              "Adding: "
                  + declaredTarget.getDeclaringClass().getName().toString().substring(1)
                  + " to wildcard imports for: "
                  + scriptName
                  + ".");

          // Add the library to the script's queue of wildcard imports.
          getBuilder()
              .getScriptToWildcardImports()
              .compute(
                  scriptName,
                  (_, v) -> {
                    if (v == null) {
                      Deque<MethodReference> deque = new ArrayDeque<>();
                      deque.push(declaredTarget);
                      return deque;
                    } else {
                      v.push(declaredTarget);
                      return v;
                    }
                  });
        }
      } else if (def instanceof SSAGetInstruction) {
        // We are importing from a script.
        SSAGetInstruction getInstruction = (SSAGetInstruction) def;
        String strippedFieldName = getStrippedDeclaredFieldName(getInstruction);

        MethodReference methodReference = getMethodReferenceRepresentingScript(strippedFieldName);

        logger.info(
            "Adding: "
                + methodReference.getDeclaringClass().getName().toString().substring(1)
                + " to wildcard imports for: "
                + scriptName
                + ".");

        // Add the script to the queue of this script's wildcard imports.
        getBuilder()
            .getScriptToWildcardImports()
            .compute(
                scriptName,
                (_, v) -> {
                  if (v == null) {
                    Deque<MethodReference> deque = new ArrayDeque<>();
                    deque.push(methodReference);
                    return deque;
                  } else {
                    v.push(methodReference);
                    return v;
                  }
                });
      } else if (def instanceof AstPropertyRead) processWildcardImports((AstPropertyRead) def);
      else
        throw new IllegalArgumentException(
            "Not expecting the definition: "
                + def
                + " of the object reference of: "
                + instruction
                + " to be: "
                + def.getClass());
    }

    /**
     * Given a script's name, returns the {@link MethodReference} representing the script.
     *
     * @param scriptName The name of the script.
     * @return The corresponding {@link MethodReference} representing the script.
     */
    private static MethodReference getMethodReferenceRepresentingScript(String scriptName) {
      TypeReference typeReference =
          TypeReference.findOrCreate(PythonTypes.pythonLoader, "L" + scriptName);

      return MethodReference.findOrCreate(
          typeReference,
          Atom.findOrCreateAsciiAtom(DO_METHOD_NAME),
          Descriptor.findOrCreate(null, PythonTypes.rootTypeName));
    }

    @Override
    public void visitAstGlobalRead(AstGlobalRead globalRead) {
      super.visitAstGlobalRead(globalRead);

      TypeName enclosingMethodTypeName =
          this.ir.getMethod().getReference().getDeclaringClass().getName();

      String scriptName = getScriptName(enclosingMethodTypeName);

      if (scriptName.endsWith("." + PYTHON_FILE_EXTENSION)) {
        // We have a valid script name.
        logger.fine("Script name is: " + scriptName);
        String fieldName = getStrippedDeclaredFieldName(globalRead);
        try {
          processWildcardImports(globalRead, scriptName, fieldName);
        } catch (CancelException e) {
          throw new CancelRuntimeException(e);
        }
      }
    }

    /**
     * Returns the name of the script for the given {@link TypeName} representing a the name of a
     * method.
     *
     * @param methodName The name of the method.
     * @return The name of the corresponding script.
     * @implNote In Ariadne, scripts are also "methods" with the name "do."
     */
    private static String getScriptName(TypeName methodName) {
      String composed =
          methodName.getPackage() == null
              ? methodName.getClassName().toString()
              : methodName.getPackage().toString() + "/" + methodName.getClassName().toString();

      // A method nested in a class (e.g. `script layers/feed_forward.py/Conv1d/call`) composes to
      // a name whose script segment is interior, not terminal. Truncate at the script's file
      // extension so reads inside class methods key the same script as module-level reads;
      // without this, the wildcard lookup is skipped for them (wala/ML#665).
      String marker = "." + PYTHON_FILE_EXTENSION + "/";
      int extension = composed.indexOf(marker);
      if (extension >= 0) {
        return composed.substring(0, extension + marker.length() - 1);
      }

      if (composed.endsWith("." + PYTHON_FILE_EXTENSION)) {
        return composed;
      }

      return (methodName.getPackage() == null ? methodName.getClassName() : methodName.getPackage())
          .toString();
    }

    /**
     * Processes the given {@link SSAInstruction} for any potential wildcard imports being utilized
     * by the instruction.
     *
     * @param instruction The {@link SSAInstruction} whose definition may depend on a wildcard
     *     import.
     * @param scriptName The name of the script to check for wildcard imports.
     * @param fieldName The name of the field that may be imported using a wildcard.
     */
    private void processWildcardImports(
        SSAInstruction instruction, String scriptName, String fieldName) throws CancelException {
      // Get the method reference for the given script.
      MethodReference reference = getMethodReferenceRepresentingScript(scriptName);

      // Get the nodes for the script.
      Set<CGNode> scriptNodes = this.getBuilder().getCallGraph().getNodes(reference);

      // For each node representing the script.
      for (CGNode node : scriptNodes) {
        // if we haven't visited the node yet.
        if (!this.getBuilder().haveAlreadyVisited(node)) {
          // visit the node first. Otherwise, we won't know if there are any wildcard imports in
          // it.
          this.getBuilder().addConstraintsFromNode(node, null);

          assert this.getBuilder().haveAlreadyVisited(node);
        }
      }

      // Are there any wildcard imports for this script?
      if (getBuilder().getScriptToWildcardImports().containsKey(scriptName)) {
        logger.info("Found wildcard imports in " + scriptName + " for " + instruction + ".");

        Deque<MethodReference> deque = getBuilder().getScriptToWildcardImports().get(scriptName);

        for (MethodReference importMethodReference : deque) {
          logger.fine(
              "Library with wildcard import is: "
                  + importMethodReference.getDeclaringClass().getName().toString().substring(1)
                  + ".");

          logger.fine("Examining global: " + fieldName + " for wildcard import.");

          CallGraph callGraph = this.getBuilder().getCallGraph();
          Set<CGNode> nodes = callGraph.getNodes(importMethodReference);

          if (nodes.isEmpty())
            logger.warning(
                "Can't find CG node for import method: "
                    + importMethodReference.getSignature()
                    + ".");

          PointerKey defPK = this.getPointerKeyForLocal(instruction.getDef());
          assert defPK != null;

          for (CGNode n : nodes) {
            for (Iterator<NewSiteReference> nit = n.iterateNewSites(); nit.hasNext(); ) {
              NewSiteReference newSiteReference = nit.next();

              String name = newSiteReference.getDeclaredType().getName().getClassName().toString();
              logger.finest("Examining: " + name + ".");

              if (name.equals(fieldName)) {
                logger.info("Found wildcard import for: " + name + ".");

                InstanceKey instanceKey =
                    this.getBuilder().getInstanceKeyForAllocation(n, newSiteReference);

                if (this.system.newConstraint(defPK, instanceKey)) {
                  logger.fine("Added constraint that: " + defPK + " gets: " + instanceKey + ".");
                  return;
                }
              }
            }

            // Also check the put instructions, as these may be generated by the initialization
            // file.
            n.getIR()
                .visitNormalInstructions(
                    new PythonInstructionVisitor() {

                      @Override
                      public void visitPut(SSAPutInstruction putInstruction) {
                        FieldReference putField = putInstruction.getDeclaredField();

                        if (fieldName.equals(putField.getName().toString())) {
                          // Found it.
                          int putVal = putInstruction.getVal();

                          // Make the def point to the put instruction value.
                          if (assignWildcardBinding(defPK, n, putVal))
                            logger.fine(
                                "Added constraint that: "
                                    + defPK
                                    + " gets: "
                                    + getBuilder().getPointerKeyForLocal(n, putVal)
                                    + ".");
                        }
                      }
                    });

            // Also check the module's named bindings (wala/ML#665). Python's wildcard exports
            // every public module-level name, including modules the source module itself
            // imported (`import tensorflow as tf` makes `tf` an exported binding), and such a
            // binding is neither an allocation named after the field (the `def`/`class` case
            // above) nor a `put` onto a module object: it is a named local of the script body
            // holding the import's result. Match the script's local names and assign the
            // binding's value to the reader.
            if (n.getMethod() instanceof AstMethod) {
              for (Iterator<SSAInstruction> it = n.getIR().iterateAllInstructions();
                  it.hasNext(); ) {
                SSAInstruction inst = it.next();
                if (!inst.hasDef() || inst.iIndex() < 0) continue;

                String[] localNames = n.getIR().getLocalNames(inst.iIndex(), inst.getDef());
                if (localNames == null) continue;

                for (String localName : localNames) {
                  if (fieldName.equals(localName)) {
                    if (assignWildcardBinding(defPK, n, inst.getDef()))
                      logger.fine(
                          "Added wildcard binding constraint that: "
                              + defPK
                              + " gets: "
                              + getBuilder().getPointerKeyForLocal(n, inst.getDef())
                              + " (wala/ML#665).");
                  }
                }
              }
            }
          }
        }
      }
    }

    /**
     * Makes a wildcard-imported name's reader get a value of the exporting module's node
     * (wala/ML#1355). An invariant value, such as a literal's allocation, is represented
     * implicitly, so its contents are added directly; an assignment from it would ask for a
     * points-to set the system can't create.
     *
     * @param defPK The reader's pointer key.
     * @param n The exporting module's node.
     * @param vn The value's number in {@code n}.
     * @return Whether a constraint was added.
     */
    private boolean assignWildcardBinding(PointerKey defPK, CGNode n, int vn) {
      PointerKey valuePK = getBuilder().getPointerKeyForLocal(n, vn);
      SymbolTable symtab = getBuilder().getCFAContextInterpreter().getIRView(n).getSymbolTable();
      DefUse du = getBuilder().getCFAContextInterpreter().getDU(n);
      if (!contentsAreInvariant(symtab, du, vn))
        return system.newConstraint(defPK, assignOperator, valuePK);
      system.recordImplicitPointsToSet(valuePK);
      boolean added = false;
      for (InstanceKey ik : getInvariantContents(symtab, du, n, vn)) {
        system.findOrCreateIndexForInstanceKey(ik);
        added |= system.newConstraint(defPK, ik);
      }
      return added;
    }

    private static String getStrippedDeclaredFieldName(SSAGetInstruction instruction) {
      String declaredFieldName = instruction.getDeclaredField().getName().toString();
      assert declaredFieldName.startsWith(GLOBAL_IDENTIFIER + " ");

      // Remove the global identifier.
      return declaredFieldName.substring(
          (GLOBAL_IDENTIFIER + " ").length(), declaredFieldName.length());
    }
  }

  /**
   * Records a call of a method that makes its dataset's element a pair by a flag it is passed
   * (wala/ML#164): when the call passes the literal {@code True} as each flag, the supervised
   * element calls in the target make their pairs, and otherwise they mark their datasets as not
   * mirrored; see {@link #setElementSupervised}.
   *
   * @param caller The calling node.
   * @param call The call.
   * @param target The node it reaches.
   * @param args The positions of the target's parameters the call binds, positionally or by
   *     keyword; a position a starred argument may bind is not among them.
   */
  private void recordSupervisedElementCall(
      CGNode caller, PythonInvokeInstruction call, CGNode target, IntSet args) {
    if (elementSupervisedType == null) return;
    Set<Integer> flags = supervisedFlagParameters(target);
    if (flags.isEmpty()) return;
    boolean supervised = true;
    for (int parameter : flags)
      if (!args.contains(parameter) || !isLiteralTrue(caller, call, target, parameter))
        supervised = false;
    if (!(supervised ? supervisedElementNodes : unsupervisedElementNodes).add(target)) return;
    boolean literal = supervised;
    logger.fine(
        () ->
            (literal ? "A literal True flag" : "No literal True flag")
                + " reaches "
                + target
                + " from "
                + call
                + ".");
    Set<SupervisedElementCallOperator> started = supervisedElementCalls.get(target);
    if (started != null)
      for (SupervisedElementCallOperator operator : started)
        if (supervised) operator.supervised();
        else operator.unsupervised();
  }

  /**
   * Whether a call passes the literal {@code True} as a parameter of its target, by keyword or
   * positionally.
   *
   * @param caller The calling node.
   * @param call The call.
   * @param target The node it reaches.
   * @param parameter The parameter's position, its value number less one.
   * @return {@code true} iff the argument bound there is the constant {@code True} in the caller.
   */
  private static boolean isLiteralTrue(
      CGNode caller, PythonInvokeInstruction call, CGNode target, int parameter) {
    IR callerIR = caller.getIR();
    IR targetIR = target.getIR();
    if (callerIR == null || targetIR == null) return false;
    int argument = -1;
    String[] names = targetIR.getLocalNames(0, parameter + 1);
    if (names != null)
      for (String keyword : call.getKeywords())
        for (String name : names) if (keyword.equals(name)) argument = call.getUse(keyword);
    if (argument < 0 && parameter < call.getNumberOfPositionalParameters())
      argument = call.getUse(parameter);
    if (argument < 0) return false;
    SymbolTable symtab = callerIR.getSymbolTable();
    return symtab.isConstant(argument) && Boolean.TRUE.equals(symtab.getConstantValue(argument));
  }

  /**
   * The positions of the parameters a method passes as the flag of a supervised element call
   * (wala/ML#164): its calls whose callee it allocates as an instance of {@link
   * #elementSupervisedType}, at their {@code flag} argument.
   *
   * @param node A node of the method; the method's calls are read from its IR.
   * @return The positions, each a parameter's value number less one; empty for a method that is no
   *     library summary or makes no such call.
   */
  private Set<Integer> supervisedFlagParameters(CGNode node) {
    IMethod method = node.getMethod();
    if (!(method instanceof SummarizedMethod)) return Collections.emptySet();
    return supervisedFlagParameters.computeIfAbsent(
        method,
        m -> {
          IR ir = node.getIR();
          if (ir == null) return Collections.emptySet();
          DefUse du = node.getDU();
          Set<Integer> ret = HashSetFactory.make();
          for (SSAInstruction inst : ir.getInstructions())
            if (inst instanceof SSAAbstractInvokeInstruction invoke
                && invoke.getNumberOfUses() >= 4
                && du.getDef(invoke.getUse(0)) instanceof SSANewInstruction allocation
                && allocation.getConcreteType().equals(elementSupervisedType)
                && invoke.getUse(1) <= m.getNumberOfParameters()) ret.add(invoke.getUse(1) - 1);
          return ret.isEmpty() ? Collections.emptySet() : Set.copyOf(ret);
        });
  }

  /**
   * Records a call of a method that declares its dataset's element by structures it is passed
   * (wala/ML#164): when the call passes none of them, the element is not declared in the target,
   * and the declared element calls there mark their datasets as not mirrored; see {@link
   * #setElementDeclared}.
   *
   * @param call The call.
   * @param target The node it reaches.
   * @param args The positions of the target's parameters the call binds, positionally or by
   *     keyword; a position a starred argument may bind is not among them.
   */
  private void recordDeclaredElementCall(PythonInvokeInstruction call, CGNode target, IntSet args) {
    if (elementDeclaredType == null) return;
    Set<Integer> declared = declaredStructureParameters(target);
    if (declared.isEmpty()) return;
    for (int parameter : declared) if (args.contains(parameter)) return;
    if (!undeclaredElementNodes.add(target)) return;
    logger.fine(() -> "No declared element structure reaches " + target + " from " + call + ".");
    Set<DeclaredElementCallOperator> started = declaredElementCalls.get(target);
    if (started != null) for (DeclaredElementCallOperator operator : started) operator.undeclared();
  }

  /**
   * The positions of the parameters a method passes as the structures of a declared element call
   * (wala/ML#164): its calls whose callee it allocates as an instance of {@link
   * #elementDeclaredType}, at their {@code signature} and {@code types} arguments.
   *
   * @param node A node of the method; the method's calls are read from its IR.
   * @return The positions, each a parameter's value number less one; empty for a method that is no
   *     library summary or makes no such call.
   */
  private Set<Integer> declaredStructureParameters(CGNode node) {
    IMethod method = node.getMethod();
    if (!(method instanceof SummarizedMethod)) return Collections.emptySet();
    return declaredStructureParameters.computeIfAbsent(
        method,
        m -> {
          IR ir = node.getIR();
          if (ir == null) return Collections.emptySet();
          DefUse du = node.getDU();
          Set<Integer> ret = HashSetFactory.make();
          for (SSAInstruction inst : ir.getInstructions())
            if (inst instanceof SSAAbstractInvokeInstruction invoke
                && invoke.getNumberOfUses() >= 4
                && du.getDef(invoke.getUse(0)) instanceof SSANewInstruction allocation
                && allocation.getConcreteType().equals(elementDeclaredType))
              for (int use : new int[] {invoke.getUse(1), invoke.getUse(3)})
                if (use <= m.getNumberOfParameters()) ret.add(use - 1);
          return ret.isEmpty() ? Collections.emptySet() : Set.copyOf(ret);
        });
  }

  /**
   * Whether a call of a summary whose calls pass exactly the program's positional arguments passes
   * a program function fewer positional arguments than it requires, or more than it takes, which
   * never happens at run time (wala/ML#1371): {@code map} calls its function with exactly the
   * element's members, one call per arity in its summary, so only the call of the function's arity
   * is made. Such a call gets no target, so the whole element a receiver whose element is not
   * mirrored passes the single argument does not reach a function of two parameters. A function
   * none of the summary's calls fits, one of more parameters than its calls pass, keeps all of
   * them, so its body stays reachable.
   *
   * @param caller The calling node.
   * @param site The call site.
   * @param target The target dispatch chose.
   * @return {@code true} iff every call at the site is one that cannot happen.
   */
  private boolean isInfeasibleExactArityCall(CGNode caller, CallSiteReference site, CGNode target) {
    IMethod callerMethod = caller.getMethod();
    if (!(callerMethod instanceof SummarizedMethodWithNames)
        || callerMethod instanceof PythonSummarizedFunction
        || !exactArityCallers.contains(callerMethod.getDeclaringClass().getReference()))
      return false;
    IMethod method = target.getMethod();
    if (!(method instanceof StarFormalDeclaration declaration)) return false;
    int last =
        method.getNumberOfParameters() - declaration.getNumberOfTrailingNonDefaultableParameters();
    int required = last - method.getNumberOfDefaultParameters();
    boolean varargs = declaration.getVarargsParameter() >= 0;
    // The summary's calls pass the function and one to `elementMapMaxArity` of the element's
    // members.
    boolean fits = false;
    for (int positional = 2; positional <= 1 + elementMapMaxArity; positional++)
      if (positional >= required && (varargs || positional <= last)) fits = true;
    if (!fits) return false;
    SSAAbstractInvokeInstruction[] calls = caller.getIR().getCalls(site);
    if (calls.length == 0) return false;
    for (SSAAbstractInvokeInstruction instruction : calls) {
      if (!(instruction instanceof PythonInvokeInstruction call)
          || call.getStarredPositions().length > 0
          || !call.getKeywords().isEmpty()) return false;
      int positional = call.getNumberOfPositionalParameters();
      if (positional >= required && (varargs || positional <= last)) return false;
    }
    return true;
  }

  @Override
  protected void processCallingConstraints(
      CGNode caller,
      SSAAbstractInvokeInstruction instruction,
      CGNode target,
      InstanceKey[][] constParams,
      PointerKey uniqueCatchKey) {

    // Keras's call context (wala/ML#1249): the program's entry runs in none, a node that is no
    // layer call runs in its caller's, and a layer call resolves its own below.
    if (caller.equals(getCallGraph().getFakeRootNode()))
      getSystem().newConstraint(getTrainingContextKey(caller), noneKey());
    LayerCall layerCall = layerCall(caller, target);
    if (layerCall == null)
      getSystem()
          .newConstraint(
              getTrainingContextKey(target), assignOperator, getTrainingContextKey(caller));

    if (!(instruction instanceof PythonInvokeInstruction)) {
      super.processCallingConstraints(caller, instruction, target, constParams, uniqueCatchKey);
      if (layerCall != null)
        resolveTraining(caller, instruction, target, layerCall, null, null, null);
    } else {
      MutableIntSet args = IntSetUtil.make();

      // positional parameters
      PythonInvokeInstruction call = (PythonInvokeInstruction) instruction;
      StarArguments star = new StarArguments(caller, call, target, constParams);
      // A program layer's `training` is bound by the resolution below rather than as passed, unless
      // a starred argument may bind it, which binds it as passed and resolves it as not passed too.
      boolean starred =
          call.getStarredPositions().length > 0 || call.getKeywords().contains("null");
      int trainingFormal =
          layerCall != null && !layerCall.summary() && !starred ? layerCall.formal() : -1;
      PointerKey trainingKey = null;
      InstanceKey[] trainingConstants = null;
      for (int i = 0; i < call.getNumberOfPositionalParameters(); i++) {
        if (star.bindPositional(i)) continue;
        if (i >= target.getMethod().getNumberOfParameters()) continue;
        PointerKey lval = getPointerKeyForLocal(target, i + 1);
        args.add(i);

        if (layerCall != null && !starred && i + 1 == layerCall.formal()) {
          if (constParams != null && constParams[i] != null) trainingConstants = constParams[i];
          else {
            trainingConstants = implicitArgumentConstants(caller, call.getUse(i));
            if (trainingConstants == null)
              trainingKey = getPointerKeyForLocal(caller, call.getUse(i));
          }
          if (i + 1 == trainingFormal) continue;
        }

        if (constParams != null && constParams[i] != null) {
          InstanceKey[] ik = constParams[i];
          for (InstanceKey element : ik) {
            system.newConstraint(lval, element);
          }
        } else {
          PointerKey rval = getPointerKeyForLocal(caller, call.getUse(i));

          // If we are looking at the implicit parameter of a callable.
          if (call.getCallSite().isDispatch()
              && isCallable(target.getMethod().getReference())
              && i == 0
              && refersToAnObject(rval)) {
            // Ensure that lval's variable refers to the callable method instead of callable object,
            // precisely linking the object to its trampoline using the `__call__` (or similar)
            // field. When the target is a trampoline keyed on a receiver instance (wala/ML#679),
            // link only that receiver's field; the site's other receivers dispatch to their own
            // trampoline nodes. Non-trampoline targets may inherit a receiver-keyed context whose
            // instance is unrelated to this site's receivers, so they are not restricted.
            ContextItem receiverItem =
                target.getMethod().getDeclaringClass() instanceof PythonInstanceMethodTrampoline
                    ? target.getContext().get(ContextKey.RECEIVER)
                    : null;
            InstanceKey contextReceiver =
                receiverItem instanceof InstanceKey ? (InstanceKey) receiverItem : null;

            IClassHierarchy cha = getClassHierarchy();

            Atom[] possibleFields = {
              Atom.findOrCreateUnicodeAtom(CALLABLE_METHOD_NAME),
              Atom.findOrCreateUnicodeAtom(CALLABLE_METHOD_NAME_FOR_KERAS_MODELS),
              Atom.findOrCreateUnicodeAtom(DO_METHOD_NAME)
            };

            getSystem()
                .newSideEffect(
                    new AbstractOperator<PointsToSetVariable>() {
                      @Override
                      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable[] rhs) {
                        if (rhs[0].getValue() != null) {
                          rhs[0]
                              .getValue()
                              .foreach(
                                  i -> {
                                    InstanceKey ik = getSystem().getInstanceKey(i);
                                    if (contextReceiver != null && !contextReceiver.equals(ik))
                                      return;

                                    for (Atom fieldName : possibleFields) {
                                      FieldReference fieldRef =
                                          FieldReference.findOrCreate(
                                              PythonTypes.Root, fieldName, PythonTypes.Root);

                                      IField f = cha.resolveField(fieldRef);

                                      if (f != null) {
                                        PointerKey fieldPK =
                                            getPointerKeyFactory()
                                                .getPointerKeyForInstanceField(ik, f);

                                        getSystem().newConstraint(lval, assignOperator, fieldPK);
                                      }
                                    }
                                  });
                        }
                        return NOT_CHANGED;
                      }

                      @Override
                      public int hashCode() {
                        return lval.hashCode() ^ rval.hashCode();
                      }

                      @Override
                      public boolean equals(Object o) {
                        return this == o;
                      }

                      @Override
                      public String toString() {
                        return "precise trampoline link for " + rval;
                      }
                    },
                    new PointerKey[] {rval});
          } else if (convertsInput(layerCall, starred, i + 1) && !system.isImplicit(rval)) {
            bindConvertedInput(caller, call, lval, rval);
          } else {
            // A receiver-keyed target (wala/ML#679) filters the dispatched parameter to the
            // context's receiver instance; every other target binds the full argument set.
            PointerKey formal = i == 0 ? getReceiverFilteredPointerKey(target, lval) : lval;
            getSystem()
                .newConstraint(
                    formal,
                    formal instanceof FilteredPointerKey ? filterOperator : assignOperator,
                    rval);
          }
        }
      }

      // keyword arguments
      int paramNumber = call.getNumberOfPositionalParameters();
      keywords:
      for (String argName : call.getKeywords()) {
        int src = call.getUse(argName);
        // A layer whose `call` declares no `training` runs its own in the value passed as one.
        if (layerCall != null
            && layerCall.formal() < 0
            && argName.equals(TRAINING_PARAMETER_NAME)) {
          trainingConstants = implicitArgumentConstants(caller, src);
          if (trainingConstants == null) trainingKey = getPointerKeyForLocal(caller, src);
        }
        if (star.bindDoubleStarred(
            argName,
            src,
            constParams != null && paramNumber < constParams.length
                ? constParams[paramNumber]
                : null)) {
          paramNumber++;
          continue;
        }
        for (int i = 0; i < target.getIR().getSymbolTable().getMaxValueNumber(); i++) {
          String[] paramNames = target.getIR().getLocalNames(0, i + 1);
          if (paramNames != null) {
            for (String destName : paramNames) {
              if (argName.equals(destName)) {
                PointerKey lval = getPointerKeyForLocal(target, i + 1);
                args.add(i);
                int p = paramNumber;
                if (layerCall != null && !starred && i + 1 == layerCall.formal()) {
                  if (constParams != null && constParams[p] != null)
                    trainingConstants = constParams[p];
                  else {
                    trainingConstants = implicitArgumentConstants(caller, src);
                    if (trainingConstants == null) trainingKey = getPointerKeyForLocal(caller, src);
                  }
                  if (i + 1 == trainingFormal) {
                    paramNumber++;
                    continue keywords;
                  }
                }
                if (constParams != null && constParams[p] != null) {
                  InstanceKey[] ik = constParams[p];
                  for (InstanceKey element : ik) {
                    system.newConstraint(lval, element);
                  }
                } else {
                  PointerKey rval = getPointerKeyForLocal(caller, src);
                  if (KERAS_CALL_INPUT_NAME.equals(argName)
                      && convertsInput(layerCall, starred, i + 1)
                      && !system.isImplicit(rval)) bindConvertedInput(caller, call, lval, rval);
                  else getSystem().newConstraint(lval, assignOperator, rval);
                }
                paramNumber++;
                continue keywords;
              }
            }
          }
        }
        // no such argument in callee: a `**kwargs` formal collects it (wala/ML#991)
        star.packKeyword(
            argName,
            constParams != null && paramNumber < constParams.length
                ? constParams[paramNumber]
                : null,
            src);
        paramNumber++;
      }

      recordDeclaredElementCall(call, target, args);
      recordSupervisedElementCall(caller, call, target, args);

      // A synthesized constructor's summary declares the wrapped `__init__`'s parameter count,
      // although its own formals stop one short (formal i mirrors `__init__`'s parameter i + 1),
      // so its defaulted range shifts down by one (wala/ML#762).
      boolean ctorTarget = target.getMethod() instanceof PythonConstructorFunction;
      int numParams = target.getMethod().getNumberOfParameters() - (ctorTarget ? 1 : 0);
      // The `*args`, `**kwargs`, and keyword-only formals are parameters but cannot receive a
      // positional default, and the parser appends them after the plain positionals. Counting the
      // defaulted range back from the end of the formal list therefore has to discount them, or
      // every default binds one parameter to the right and the first defaulted parameter binds
      // nothing (wala/ML#843). The writer in `PythonCAstToIRTranslator` discounts them the same
      // way, so the two sides agree on which index carries which default.
      int trailing =
          target.getMethod() instanceof StarFormalDeclaration
              ? ((StarFormalDeclaration) target.getMethod())
                  .getNumberOfTrailingNonDefaultableParameters()
              : 0;
      int last = numParams - trailing;
      int dflts = last - target.getMethod().getNumberOfDefaultParameters();
      // A program layer's `training` takes its default only through the resolution (wala/ML#1249).
      PointerKey trainingDefault =
          layerCall != null && layerCall.formal() - 1 >= dflts && layerCall.formal() - 1 < last
              ? new StaticFieldKey(
                  resolveGlobal(defaultsGlobalName(target, layerCall.formal() - 1, "_defaults_")))
              : null;
      for (int i = dflts; i < last; i++) {
        if (i + 1 == trainingFormal) continue;
        if (!args.contains(i)) {
          // A synthesized constructor's trailing formal i mirrors `__init__`'s parameter i + 1,
          // and the default globals are written under `__init__`'s entity name, so the lookup
          // follows that mapping (wala/ML#762). Every other target reads its own entity's global.
          String name = defaultsGlobalName(target, i, "_defaults_");
          IField f = resolveGlobal(name);
          // Built lazily: a node's context can share structure deeply enough that rendering it
          // overflows a string, and this runs for every unbound default whatever the log level.
          int param = i;
          logger.fine(
              () ->
                  "DEFAULTS-BIND target "
                      + target
                      + " param "
                      + param
                      + " global "
                      + name
                      + " field "
                      + f);
          PointerKey lval = getPointerKeyForLocal(target, i + 1);
          // A component that `fire.Fire` runs takes its parameters from the command line, so its
          // default is, like a `@click.option` default, the value of the one invocation that passes
          // no flag, and binds under the click default's class so that no guard is decided from it
          // (wala/ML#1498).
          getSystem()
              .newConstraint(
                  lval,
                  caller.getMethod().getDeclaringClass().getReference().equals(FIRE_FUNCTION)
                      ? new ClickDefaultOperator()
                      : assignOperator,
                  new StaticFieldKey(f));
          // A `@click.option` default is written under a global of its own and binds under a
          // constant key of its own class (wala/ML#971); the global of a parameter with no click
          // option holds nothing and contributes nothing. Globals are dynamic fields of `Root`, so
          // the name always resolves.
          String clickName = defaultsGlobalName(target, i, "_click_defaults_");
          getSystem()
              .newConstraint(
                  lval, new ClickDefaultOperator(), new StaticFieldKey(resolveGlobal(clickName)));
        }
      }

      if (layerCall != null)
        resolveTraining(
            caller, call, target, layerCall, trainingKey, trainingConstants, trainingDefault);

      // return values
      PointerKey rret = getPointerKeyForReturnValue(target);
      PointerKey lret = getPointerKeyForLocal(caller, call.getReturnValue(0));
      getSystem().newConstraint(lret, assignOperator, rret);

      PointerKey reret = getPointerKeyForExceptionalReturnValue(target);
      PointerKey leret = getPointerKeyForLocal(caller, call.getException());
      getSystem().newConstraint(leret, assignOperator, reret);

      if (target.getMethod().getDeclaringClass().getReference().equals(PythonTypes.SLICE_BUILTIN))
        processSliceResult(caller, call, constParams);
      if (target.getMethod().getDeclaringClass().getReference().equals(ROUND_BUILTIN))
        processRoundResult(caller, call, constParams);
      if (target.getMethod().getDeclaringClass().getReference().equals(SUM_BUILTIN))
        processSumResult(caller, call, constParams);
      TypeReference targetClass = target.getMethod().getDeclaringClass().getReference();
      if (targetClass.equals(DICT_BUILTIN) || targetClass.equals(ORDERED_DICT_FUNCTION))
        processDictResult(caller, call, constParams);
      if (targetClass.equals(VARS_BUILTIN)) processVarsResult(caller, call, constParams);
    }
  }

  /**
   * Supplies the result of a {@code slice} builtin call (wala/ML#916). The builtin's body returns
   * nothing; the result is the first argument's points-to set, as the body used to return, except
   * that a list or tuple the program allocates becomes a fresh one of the same type at this call
   * (wala/ML#993, wala/ML#1487), and a key whose concrete type is one of the {@link
   * #freshSliceResultTypes} becomes a fresh allocation of the type it maps to at this call, so a
   * tensor's slice is a tensor of its own rather than an alias of its receiver; see {@link
   * SliceResultOperator}. The result is a unary constraint from the receiver to the result, an edge
   * of the assignment graph like the one the body used to make through its parameter and return,
   * because the tensor dataflow analysis uses that graph as its flow graph: a side effect would
   * supply the same keys but sever the edge, and every value flowing through a slice of a
   * pass-through receiver (an array's dtype state, a named tuple's element types) would stop at the
   * call. A constant first argument (the {@code slice(None, n, None)} form a subscript's bounds
   * lower to) flows as the constant, as before.
   *
   * @param caller The node containing the call.
   * @param call The {@code slice} call.
   * @param constParams The call's constant arguments, indexed by positional argument, or {@code
   *     null}.
   */
  private void processSliceResult(
      CGNode caller, PythonInvokeInstruction call, InstanceKey[][] constParams) {
    if (call.getNumberOfPositionalParameters() < 2 || !call.hasDef()) return;
    PointerKey def = getPointerKeyForLocal(caller, call.getDef());
    if (constParams != null && constParams.length > 1 && constParams[1] != null) {
      for (InstanceKey element : constParams[1]) {
        system.newConstraint(def, element);
        // A slice's result holds its receiver's positions, not its own (wala/ML#1486).
        demotePositions(element);
      }
      return;
    }
    PointerKey receiver = getPointerKeyForLocal(caller, call.getUse(1));
    // A read by a list of indices, `x[[i, j]]` or `x[i, [j, k]]`, copies rather than shares the
    // receiver's storage (wala/ML#1491).
    boolean view = true;
    DefUse du = caller.getDU();
    for (int i = 2; i < call.getNumberOfPositionalParameters(); i++)
      if (isListLiteral(du, call.getUse(i))) view = false;
    getSystem().newConstraint(def, new SliceResultOperator(caller, call.iIndex(), view), receiver);
    getSystem().newSideEffect(new SliceResultDemotion(), def);
  }

  /** The {@code fire.Fire} summary, which calls the component it is given (wala/ML#1336). */
  private static final TypeReference FIRE_FUNCTION =
      TypeReference.findOrCreate(PythonTypes.pythonLoader, TypeName.findOrCreate("Lfire/Fire"));

  /** The {@code dict} builtin. */
  private static final TypeReference DICT_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/dict"));

  /**
   * {@code collections.OrderedDict}, which builds a dictionary from its arguments as {@code dict}
   * does, so its calls get the same result (wala/ML#1431).
   */
  private static final TypeReference ORDERED_DICT_FUNCTION =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lcollections/functions/OrderedDict"));

  /**
   * Supplies the result of a {@code dict} builtin call (<a
   * href="https://github.com/wala/ML/issues/1307">wala/ML#1307</a>): a dictionary allocated at the
   * call, as a display's is at the display, that holds the call's values as <a
   * href="https://docs.python.org/3/library/stdtypes.html#dict">{@code dict}</a> stores them. Each
   * keyword argument is held under its name. A dictionary passed as the positional argument, or
   * unpacked with {@code **}, gives each of its catalogued fields under the same name, as {@code
   * copy} does (wala/ML#1082). A list or tuple passed as the positional argument gives, for each of
   * its catalogued elements that is a pair, the pair's second member under each constant its first
   * may be; a first member that is no constant gives nothing (<a
   * href="https://github.com/wala/ML/issues/1222">wala/ML#1222</a>). The pair of another
   * dictionary's {@code items()} gives that dictionary's fields, as a copy over it does
   * (wala/ML#1107).
   *
   * <p>The builtin's body returns nothing, so the dictionary is one for each call rather than one
   * for the body. Each value reaches its field through an assignment, an edge of the assignment
   * graph, which a client's dataflow analysis may use as its flow graph.
   *
   * @param caller The node containing the call.
   * @param call The {@code dict} call.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   */
  private void processDictResult(
      CGNode caller, PythonInvokeInstruction call, InstanceKey[][] constParams) {
    if (!call.hasDef()) return;
    int pc = call.iIndex();
    InstanceKey dict =
        getInstanceKeyForAllocation(caller, TypedSiteReference.at(pc, PythonTypes.dict));
    if (dict == null) return;
    getSystem().newConstraint(getPointerKeyForLocal(caller, call.getDef()), dict);
    int positional = call.getNumberOfPositionalParameters();
    if (positional > 1) readDictSource(caller, dict, pc, call.getUse(1), constParams, 1);
    AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
    int index = positional;
    for (String name : call.getKeywords()) {
      // Read by position: two `**` arguments have the one name.
      int argument = index++;
      int use = call.getUse(argument);
      if ("null".equals(name)) {
        readDictSource(caller, dict, pc, use, constParams, argument);
        continue;
      }
      IField field = resolveRootField(getClassHierarchy(), name);
      if (field == null) continue;
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(dict),
              getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(name), name));
      PointerKey slot = factory.getPointerKeyForInstanceField(dict, field);
      InstanceKey[] constants = argumentConstants(caller, use, constParams, argument);
      if (constants != null)
        for (InstanceKey constant : constants) getSystem().newConstraint(slot, constant);
      else getSystem().newConstraint(slot, assignOperator, getPointerKeyForLocal(caller, use));
    }
  }

  /**
   * The keys of an argument that the call passes as instance keys: an invariant one's, or a
   * constant's whose pointer key is implicit.
   *
   * @param caller The node containing the call.
   * @param use The argument's value number.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   * @param index The argument's index among the call's arguments, the callee's being 0.
   * @return The keys, or {@code null} when the argument has a pointer key to read.
   */
  private InstanceKey[] argumentConstants(
      CGNode caller, int use, InstanceKey[][] constParams, int index) {
    if (constParams != null && index < constParams.length && constParams[index] != null)
      return constParams[index];
    return implicitArgumentConstants(caller, use);
  }

  /**
   * Reads an argument of a {@code dict} call that the dictionary takes entries from, a dictionary
   * or a sequence of pairs, into the dictionary the call builds; see {@link #processDictResult}.
   *
   * @param caller The node containing the call.
   * @param dict The dictionary the call builds.
   * @param pc The call's instruction index.
   * @param use The argument's value number.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   * @param index The argument's index among the call's arguments, the callee's being 0.
   */
  private void readDictSource(
      CGNode caller, InstanceKey dict, int pc, int use, InstanceKey[][] constParams, int index) {
    DictSourceOperator operator =
        new DictSourceOperator(DictSourceOperator.Stage.ARGUMENT, null, dict, pc);
    InstanceKey[] constants = argumentConstants(caller, use, constParams, index);
    if (constants != null) for (InstanceKey key : constants) operator.read(key);
    else getSystem().newSideEffect(operator, getPointerKeyForLocal(caller, use));
  }

  /** The {@code vars} builtin. */
  private static final TypeReference VARS_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/vars"));

  /**
   * Supplies the result of a {@code vars(obj)} call (<a
   * href="https://github.com/wala/ML/issues/1497">wala/ML#1497</a>): a dictionary allocated at the
   * call that holds <a href="https://docs.python.org/3/library/functions.html#vars">{@code obj}'s
   * attributes</a>, each under its name, so that {@code **vars(obj)} passes them by name and {@code
   * vars(obj)[name]} reads one. The attributes are the fields each object the argument may be has
   * catalogued under a string, the names its attribute writes give it. A call without an argument,
   * which returns the caller's locals, gets no result, as before.
   *
   * @param caller The node containing the call.
   * @param call The {@code vars} call.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   */
  private void processVarsResult(
      CGNode caller, PythonInvokeInstruction call, InstanceKey[][] constParams) {
    if (!call.hasDef() || call.getNumberOfPositionalParameters() < 2) return;
    int pc = call.iIndex();
    InstanceKey dict =
        getInstanceKeyForAllocation(caller, TypedSiteReference.at(pc, PythonTypes.dict));
    if (dict == null) return;
    getSystem().newConstraint(getPointerKeyForLocal(caller, call.getDef()), dict);
    VarsSourceOperator operator = new VarsSourceOperator(dict);
    int use = call.getUse(1);
    InstanceKey[] constants = argumentConstants(caller, use, constParams, 1);
    if (constants != null) for (InstanceKey key : constants) operator.read(key);
    else getSystem().newSideEffect(operator, getPointerKeyForLocal(caller, use));
  }

  /**
   * Reads the catalog of each object a {@code vars} call's argument may be into the dictionary the
   * call builds; see {@link #processVarsResult}. Equal for the same dictionary.
   */
  private final class VarsSourceOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey dict;
    private final Set<InstanceKey> read = HashSetFactory.make();

    private VarsSourceOperator(InstanceKey dict) {
      this.dict = dict;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      // A side effect: the attributes reach the dictionary through the constraints registered here.
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers the reads of one object's attributes.
     *
     * @param object An object the argument may be.
     */
    private void read(InstanceKey object) {
      if (isNoneConstant(object) || !read.add(object)) return;
      getSystem()
          .newSideEffect(
              new VarsNamesOperator(object, dict),
              ((AstPointerKeyFactory) getPointerKeyFactory())
                  .getPointerKeyForObjectCatalog(object));
    }

    @Override
    public int hashCode() {
      return dict.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof VarsSourceOperator other && dict.equals(other.dict);
    }

    @Override
    public String toString() {
      return "vars into " + dict;
    }
  }

  /**
   * Reads each attribute name an object's catalog gains into a {@code vars} dictionary, through
   * {@link VarsAttributeOperator}. Equal for the same object and dictionary.
   */
  private final class VarsNamesOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey object;
    private final InstanceKey dict;
    private final Set<String> names = HashSetFactory.make();

    private VarsNamesOperator(InstanceKey object, InstanceKey dict) {
      this.object = object;
      this.dict = dict;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      catalog
          .getValue()
          .foreach(
              c -> {
                // An attribute is named by a string; an integer names a container's position.
                if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name)
                    || !(name.getValue() instanceof String value)
                    || !names.add(value)) return;
                IField field = resolveRootField(getClassHierarchy(), value);
                if (field == null) return;
                getSystem()
                    .newSideEffect(
                        new VarsAttributeOperator(object, name, field, dict),
                        getPointerKeyForInstanceField(object, field));
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return object.hashCode() * 31 + dict.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof VarsNamesOperator other
          && object.equals(other.object)
          && dict.equals(other.dict);
    }

    @Override
    public String toString() {
      return "attribute names of " + object + " into " + dict;
    }
  }

  /**
   * Flows the values of one attribute of an object into the field of the same name of a {@code
   * vars} dictionary, and the name into its catalog once a value arrives. A bound method is taken
   * for one a synthesized constructor stamps on the instance, which is not one of its attributes,
   * since Python keeps methods on the class and not in the instance's {@code __dict__}, so it is
   * not copied, and a field that holds nothing else adds no name. A bound method the program itself
   * stores on the instance, as {@code self.callback = self.on_done}, is in the {@code __dict__} but
   * is dropped the same way, since the two cannot be told apart here. Equal for the same object,
   * field and dictionary.
   */
  private final class VarsAttributeOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey object;
    private final InstanceKey name;
    private final IField field;
    private final InstanceKey dict;
    private boolean named;

    private VarsAttributeOperator(
        InstanceKey object, InstanceKey name, IField field, InstanceKey dict) {
      this.object = object;
      this.name = name;
      this.field = field;
      this.dict = dict;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable values) {
      if (values.getValue() == null) return NOT_CHANGED;
      PointerKey slot = getPointerKeyForInstanceField(dict, field);
      values
          .getValue()
          .foreach(
              i -> {
                InstanceKey value = getSystem().getInstanceKey(i);
                if (value.concreteType() instanceof PythonInstanceMethodTrampoline) return;
                if (!named) {
                  named = true;
                  getSystem()
                      .newConstraint(
                          ((AstPointerKeyFactory) getPointerKeyFactory())
                              .getPointerKeyForObjectCatalog(dict),
                          name);
                }
                getSystem().newConstraint(slot, value);
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return (object.hashCode() * 31 + field.hashCode()) * 31 + dict.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof VarsAttributeOperator other
          && object.equals(other.object)
          && field.equals(other.field)
          && dict.equals(other.dict);
    }

    @Override
    public String toString() {
      return "attribute " + field.getName() + " of " + object + " into " + dict;
    }
  }

  /**
   * The field a constant names, as a dictionary's key or a sequence's index does.
   *
   * @param name A key.
   * @return The field, or {@code null} when the key is no string or number constant.
   */
  private IField namedField(InstanceKey name) {
    if (!(name instanceof ConstantKey<?> constant)) return null;
    Object value = constant.getValue();
    if (!(value instanceof String) && !(value instanceof Number)) return null;
    return resolveRootField(getClassHierarchy(), value.toString());
  }

  /**
   * Whether a key is an instance of a class or of one of its subclasses.
   *
   * @param key A key.
   * @param type The class.
   * @return {@code true} iff it is.
   */
  private boolean isInstanceOf(InstanceKey key, TypeReference type) {
    IClass c = getClassHierarchy().lookupClass(type);
    return c != null && isInstanceOf(key, Set.of(c));
  }

  /**
   * Fills the dictionary a {@code dict} call builds from an argument it takes entries from
   * (wala/ML#1307), one stage for each level of the argument; see {@link #processDictResult}. Equal
   * for the same stage, subject and dictionary.
   */
  private final class DictSourceOperator extends UnaryOperator<PointsToSetVariable> {

    /** What the keys an operator reads are. */
    private enum Stage {
      /** The values the argument may be: a dictionary is copied, a sequence's catalog is read. */
      ARGUMENT,
      /** The catalogued indices of a sequence, the subject: each element is read. */
      ELEMENTS,
      /** The values an element may be: a sequence is a pair, whose first member is read. */
      PAIR,
      /** The values the first member of a pair, the subject, may be: a constant names a field. */
      KEY,
      /** The dictionaries an {@code items()} tuple stands for: each is copied. */
      RECEIVER
    }

    private final Stage stage;
    private final InstanceKey subject;
    private final InstanceKey dict;
    private final int pc;
    private final Set<InstanceKey> read = HashSetFactory.make();

    private DictSourceOperator(Stage stage, InstanceKey subject, InstanceKey dict, int pc) {
      this.stage = stage;
      this.subject = subject;
      this.dict = dict;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      // A side effect: the entries reach the dictionary through the constraints registered here.
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers what one key gives the dictionary at this stage.
     *
     * @param key A key this stage reads.
     */
    private void read(InstanceKey key) {
      if (!read.add(key)) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      boolean sequence =
          isInstanceOf(key, PythonTypes.list) || isInstanceOf(key, PythonTypes.tuple);
      switch (stage) {
        case ARGUMENT:
          if (isInstanceOf(key, PythonTypes.dict)) copyDictInto(key, dict, pc);
          else if (sequence)
            getSystem()
                .newSideEffect(
                    new DictSourceOperator(Stage.ELEMENTS, key, dict, pc),
                    factory.getPointerKeyForObjectCatalog(key));
          break;
        case ELEMENTS:
          IField element = namedField(key);
          if (element != null)
            getSystem()
                .newSideEffect(
                    new DictSourceOperator(Stage.PAIR, null, dict, pc),
                    factory.getPointerKeyForInstanceField(subject, element));
          break;
        case PAIR:
          // The one tuple of an `items()` holds every key beside every value, so the dictionary it
          // stands for is copied field by field instead (wala/ML#1107).
          IField receiver = resolveRootField(cha, ITEMS_RECEIVER_FIELD);
          IField first = resolveRootField(cha, "0");
          if (itemsTuples.contains(key) && receiver != null)
            getSystem()
                .newSideEffect(
                    new DictSourceOperator(Stage.RECEIVER, null, dict, pc),
                    factory.getPointerKeyForInstanceField(key, receiver));
          else if (sequence && first != null)
            getSystem()
                .newSideEffect(
                    new DictSourceOperator(Stage.KEY, key, dict, pc),
                    factory.getPointerKeyForInstanceField(key, first));
          break;
        case KEY:
          IField name = namedField(key);
          IField second = resolveRootField(cha, "1");
          // Another constant, such as True or None, names no field (wala/ML#1222); the reflected
          // write would store under the string the constant prints as.
          if (second == null || (name == null && key instanceof ConstantKey)) break;
          getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(dict), key);
          PointerKey value = factory.getPointerKeyForInstanceField(subject, second);
          if (name != null)
            getSystem()
                .newConstraint(
                    factory.getPointerKeyForInstanceField(dict, name), assignOperator, value);
          else
            // A key that is any other object, such as a class, holds its value where a subscript
            // store by that key puts it (wala/ML#1431).
            for (PointerKey slot : reflectedWriteKeys(dict, key))
              getSystem().newConstraint(slot, assignOperator, value);
          break;
        case RECEIVER:
          copyDictInto(key, dict, pc);
          break;
      }
    }

    @Override
    public int hashCode() {
      return Objects.hash(stage, subject, dict);
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DictSourceOperator other
          && other.stage == stage
          && Objects.equals(other.subject, subject)
          && other.dict.equals(dict);
    }

    @Override
    public String toString() {
      return "dict call at " + pc + ": " + stage + " of " + subject + " into " + dict;
    }
  }

  /** The {@code enumerate} builtin. */
  private static final TypeReference ENUMERATE_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/enumerate"));

  /** The {@code len} builtin. */
  private static final TypeReference LEN_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/len"));

  /**
   * The value number of the argument the {@code enumerate} and {@code len} builtins' summaries
   * count, the first after the function itself.
   */
  private static final int COUNTED_ARGUMENT = 2;

  /** The {@code min} builtin. */
  private static final TypeReference MIN_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/min"));

  /** The {@code max} builtin. */
  private static final TypeReference MAX_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/max"));

  /** The {@code round} builtin. */
  private static final TypeReference ROUND_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/round"));

  /** The {@code sum} builtin. */
  private static final TypeReference SUM_BUILTIN =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/sum"));

  /**
   * The builtins whose result type follows their arguments' scalar types, as {@link
   * #scalarResultTypes} reads them (<a
   * href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>).
   */
  enum ScalarBuiltin {
    /** {@code round(x)}, an {@code int} for any scalar {@code x}. */
    ROUND,
    /** {@code round(x, ndigits)}, of {@code x}'s type. */
    ROUND_TO_DIGITS,
    /** {@code sum(xs, start)}, over pairs of an element of {@code xs} and {@code start}. */
    SUM
  }

  /**
   * An argument of a call, as a scalar operation reads it: the key of a represented argument, or
   * the scalar types of a constant one, which the call passes as instance keys.
   *
   * @param caller The node containing the call.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   * @param index The argument's index among the call's arguments, the callee's being 0.
   * @param use The argument's value number.
   * @param keys The represented keys, written at {@code slot}.
   * @param fixed The constant types, added at {@code slot}.
   * @param slot The operand's position in the operation.
   */
  private void scalarArgument(
      CGNode caller,
      InstanceKey[][] constParams,
      int index,
      int use,
      PointerKey[] keys,
      Set<TypeReference>[] fixed,
      int slot) {
    if (constParams != null && index < constParams.length && constParams[index] != null) {
      for (InstanceKey ik : constParams[index]) {
        TypeReference type = scalarTypeOf(ik);
        if (type != null) fixed[slot].add(type);
      }
      return;
    }
    keys[slot] = getPointerKeyForLocal(caller, use);
  }

  /**
   * Supplies the scalar result of a {@code round} call (<a
   * href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>): {@code round(x)} is an {@code
   * int} for any scalar {@code x}, and {@code round(x, ndigits)} has {@code x}'s type, with a
   * {@code bool} as an {@code int}. A non-scalar {@code x}, such as an array, rounds by its own
   * method into a value of its own kind, so it gives no key. The builtin's body still allocates its
   * untyped result, which has no key, so the summary's return edge is unchanged.
   *
   * @param caller The node containing the call.
   * @param call The {@code round} call.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   */
  private void processRoundResult(
      CGNode caller, PythonInvokeInstruction call, InstanceKey[][] constParams) {
    if (!call.hasDef() || call.getNumberOfPositionalParameters() < 2) return;
    PointerKey[] keys = new PointerKey[2];
    Set<TypeReference>[] fixed = newScalarTypeSets();
    scalarArgument(caller, constParams, 1, call.getUse(1), keys, fixed, 0);
    ScalarBuiltin operation = ScalarBuiltin.ROUND;
    if (call.getNumberOfPositionalParameters() > 2) {
      scalarArgument(caller, constParams, 2, call.getUse(2), keys, fixed, 1);
      operation = ScalarBuiltin.ROUND_TO_DIGITS;
    } else {
      int k = call.getKeywords().indexOf("ndigits");
      if (k >= 0) {
        scalarArgument(
            caller,
            constParams,
            call.getNumberOfPositionalParameters() + k,
            call.getUse("ndigits"),
            keys,
            fixed,
            1);
        operation = ScalarBuiltin.ROUND_TO_DIGITS;
      }
    }
    newScalarOperation(caller, call, operation, keys, fixed);
  }

  /**
   * Supplies the scalar result of a {@code sum} call (<a
   * href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>): each pair of a scalar element
   * of the iterable and a scalar {@code start}, {@code 0} when it is absent, gives an {@code int},
   * or a {@code float} when either is one. The elements are those of the list and tuple keys the
   * iterable holds, gathered into a contents field of a key allocated at the call for this purpose
   * alone, as a list operation gathers its operands' elements. A non-scalar element, such as a
   * tensor, forms no pair. Each element or {@code start} of a type {@link
   * #freshBinaryOpResultTypes} names instead gives a fresh key of the mapped type at the call, as
   * for a binary operator over an array, so a sum over a list holding both scalars and tensors
   * gives the scalars' key beside a tensor's (wala/ML#780). The builtin's body still allocates its
   * untyped result, which has no key.
   *
   * @param caller The node containing the call.
   * @param call The {@code sum} call.
   * @param constParams The call's constant arguments, indexed by argument, or {@code null}.
   */
  private void processSumResult(
      CGNode caller, PythonInvokeInstruction call, InstanceKey[][] constParams) {
    if (!call.hasDef() || call.getNumberOfPositionalParameters() < 2) return;
    IField contents = resolveRootField(getClassHierarchy(), LIST_OPERATION_CONTENTS_FIELD);
    if (contents == null) return;
    InstanceKey gathered =
        getInstanceKeyForAllocation(caller, NewSiteReference.make(call.iIndex(), PythonTypes.list));
    if (gathered == null) return;
    PointerKey elements =
        ((AstPointerKeyFactory) getPointerKeyFactory())
            .getPointerKeyForInstanceField(gathered, contents);
    PointerKey[] keys = new PointerKey[2];
    Set<TypeReference>[] fixed = newScalarTypeSets();
    keys[0] = elements;
    SumElementsOperator gather = new SumElementsOperator(elements, call.iIndex());
    if (constParams != null && constParams.length > 1 && constParams[1] != null)
      for (InstanceKey ik : constParams[1]) gather.gather(ik);
    else getSystem().newSideEffect(gather, getPointerKeyForLocal(caller, call.getUse(1)));
    if (call.getNumberOfPositionalParameters() > 2)
      scalarArgument(caller, constParams, 2, call.getUse(2), keys, fixed, 1);
    else {
      int k = call.getKeywords().indexOf("start");
      if (k >= 0)
        scalarArgument(
            caller,
            constParams,
            call.getNumberOfPositionalParameters() + k,
            call.getUse("start"),
            keys,
            fixed,
            1);
      else fixed[1].add(PYTHON_INT);
    }
    newScalarOperation(caller, call, ScalarBuiltin.SUM, keys, fixed);
    // A tensor among the elements or the start makes the sum a tensor, which forms no scalar pair:
    // a fresh key joins the result, as for a binary operator over an array (wala/ML#780).
    if (!freshBinaryOpResultTypes.isEmpty()) {
      ArrayOperationOperator array =
          new ArrayOperationOperator(
              caller,
              call.iIndex(),
              getPointerKeyForLocal(caller, call.getDef()),
              freshBinaryOpResultTypes);
      for (PointerKey key : keys) if (key != null) getSystem().newSideEffect(array, key);
    }
  }

  /**
   * Registers a scalar operation computing a call's result.
   *
   * @param caller The node containing the call.
   * @param call The call.
   * @param operation The operation.
   * @param keys The represented operands' keys.
   * @param fixed The constant operands' types.
   */
  private void newScalarOperation(
      CGNode caller,
      PythonInvokeInstruction call,
      ScalarBuiltin operation,
      PointerKey[] keys,
      Set<TypeReference>[] fixed) {
    ScalarOperationOperator operator =
        new ScalarOperationOperator(
            caller,
            call.iIndex(),
            getPointerKeyForLocal(caller, call.getDef()),
            operation,
            keys,
            fixed);
    operator.apply();
    for (PointerKey key : keys) if (key != null) getSystem().newSideEffect(operator, key);
  }

  /**
   * Gathers the elements of the list and tuple keys a {@code sum}'s iterable holds into a contents
   * field (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>): each such key's
   * appended and operation contents, and every field its object catalog names, as a list operation
   * copies them. Keys of other types contribute nothing. Equal for the same contents field.
   */
  private final class SumElementsOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey elements;
    private final int pc;

    private SumElementsOperator(PointerKey elements, int pc) {
      this.elements = elements;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue().foreach(i -> gather(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Flows one iterable key's elements into the contents field, if it is a list or a tuple.
     *
     * @param key An instance key the iterable may hold.
     */
    void gather(InstanceKey key) {
      TypeReference type = key.concreteType().getReference();
      if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field != null)
          getSystem()
              .newConstraint(
                  elements, assignOperator, factory.getPointerKeyForInstanceField(key, field));
      }
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(key, elements, pc),
              factory.getPointerKeyForObjectCatalog(key));
    }

    @Override
    public int hashCode() {
      return elements.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof SumElementsOperator other && elements.equals(other.elements);
    }

    @Override
    public String toString() {
      return "sum elements@" + pc;
    }
  }

  /** The most fields of a {@code collections.namedtuple} whose names bind its arguments. */
  private static final int MAX_NAMED_TUPLE_FIELDS = 32;

  /** The type object a {@code collections.namedtuple} call returns. */
  public static final TypeReference NAMED_TUPLE_TYPE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lcollections/namedtuple"));

  /** An instance a {@code collections.namedtuple} type constructs. */
  public static final TypeReference NAMED_TUPLE_INSTANCE =
      TypeReference.findOrCreate(
          PythonTypes.pythonLoader, TypeName.findOrCreate("Lcollections/namedtuple/instance"));

  /**
   * A value a function with {@linkplain #setFunctionResults result types} returns for a list or
   * tuple of them (wala/ML#1436): the list it returns, or the value at one of the list's positions.
   * Keyed by the summary's node, the list or tuple of result types and the position, so each call
   * context and each list of result types keeps its own result, and lists of different lengths
   * never share one.
   */
  public static final class FunctionResultKey extends AllocationSiteInNode {
    private final InstanceKey types;
    private final int position;

    private FunctionResultKey(
        CGNode node, NewSiteReference site, IClass type, InstanceKey types, int position) {
      super(node, site, type);
      this.types = types;
      this.position = position;
    }

    /**
     * The list or tuple of result types this result answers.
     *
     * @return The result types.
     */
    public InstanceKey getResultTypes() {
      return types;
    }

    /**
     * The position this value holds in the returned list.
     *
     * @return The position; {@code -1} for the list itself, and {@code -2} for the one tensor the
     *     list holds in its contents for result types whose entries have no positions.
     */
    public int getPosition() {
      return position;
    }

    /**
     * Whether this is the returned list itself rather than a tensor it holds.
     *
     * @return {@code true} iff the list.
     */
    public boolean isList() {
      return position == -1;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof FunctionResultKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite())
          && types.equals(other.types)
          && position == other.position;
    }

    @Override
    public int hashCode() {
      return ((getNode().hashCode() * 31 + getSite().hashCode()) * 31 + types.hashCode()) * 31
          + position;
    }

    @Override
    public String toString() {
      return "FunctionResult["
          + (position < 0 ? "list" : "position " + position)
          + " for "
          + types
          + " in "
          + getNode()
          + "]";
    }
  }

  /**
   * The conversion of an object in an application's input (wala/ML#1428): at one conversion, the
   * conversion of one object of a converted type, or the copy of one structure, reached along one
   * path into the input. Keyed by the conversion, the object and the path, so each object the input
   * may hold keeps its own reading, and re-propagation makes no new key.
   */
  public static final class CallInputKey extends AllocationSiteInNode {
    private final InstanceKey source;
    private final List<Object> path;
    private final boolean leaf;

    private CallInputKey(
        CGNode node,
        NewSiteReference site,
        IClass type,
        InstanceKey source,
        List<Object> path,
        boolean leaf) {
      super(node, site, type);
      this.source = source;
      this.path = path;
      this.leaf = leaf;
    }

    /**
     * The object this key converts or copies.
     *
     * @return The object.
     */
    public InstanceKey getSource() {
      return source;
    }

    /**
     * The path into the input at which this key converts or copies, empty for the input itself.
     *
     * @return The path.
     */
    public List<Object> getPath() {
      return path;
    }

    /**
     * Whether this key converts an object rather than copying a structure.
     *
     * @return {@code true} iff a converted object.
     */
    public boolean isLeaf() {
      return leaf;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof CallInputKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite())
          && source.equals(other.source)
          && path.equals(other.path)
          && leaf == other.leaf;
    }

    @Override
    public int hashCode() {
      return (((getNode().hashCode() * 31 + getSite().hashCode()) * 31 + source.hashCode()) * 31
                  + path.hashCode())
              * 31
          + Boolean.hashCode(leaf);
    }

    @Override
    public String toString() {
      return "CallInput[" + (leaf ? "conversion" : "copy") + " of " + source + " at " + path + "]";
    }
  }

  /**
   * Converts the objects an application's input may be (wala/ML#1428), as {@code Layer.__call__}
   * does with {@code tf.nest}: an object of a type {@link #callInputConversions} names becomes one
   * of the type it maps to, a number or a boolean one of {@link #callInputScalarType}, and a
   * structure a copy whose contents are converted the same way, at any depth. A {@code None}, a
   * string, a tensor or a variable passes as it is, a variable keeping its identity.
   *
   * <p>Past {@link #MAX_PATH}, or where a path returns to a structure it already copies, a
   * structure passes as it is, so a cyclic or deep input converts finitely.
   */
  private final class CallInputOperator extends UnaryOperator<PointsToSetVariable> {
    private static final int MAX_PATH = 8;

    private final CGNode node;
    private final int pc;
    private final List<Object> path;

    /** The structures copied along {@link #path}. */
    private final Set<InstanceKey> ancestors;

    private CallInputOperator(CGNode node, int pc, List<Object> path, Set<InstanceKey> ancestors) {
      this.node = node;
      this.pc = pc;
      this.path = path;
      this.ancestors = ancestors;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      boolean[] changed = {false};
      rhs.getValue()
          .foreach(
              i -> {
                for (InstanceKey converted : convert(getSystem().getInstanceKey(i)))
                  changed[0] |= lhs.add(getSystem().findOrCreateIndexForInstanceKey(converted));
              });
      return changed[0] ? CHANGED : NOT_CHANGED;
    }

    /**
     * What the input holds at this path for one object it may hold there.
     *
     * @param source The object.
     * @return Its conversion, its copy, or the object itself.
     */
    private List<InstanceKey> convert(InstanceKey source) {
      // A conversion or a copy that flows back out of `call` and into another application is
      // already what `Layer.__call__` makes of it, so it passes as it is: copying a copy again
      // would nest it one path deeper on every round of a loop.
      if (source instanceof CallInputKey) return List.of(source);
      if (source instanceof ConstantKey<?> constant) {
        Object value = constant.getValue();
        if ((value instanceof Number || value instanceof Boolean) && callInputScalarType != null)
          return List.of(leaf(source, callInputScalarType));
        return List.of(source);
      }
      IClass type = source.concreteType();
      if (type == null) return List.of(source);
      if (path.size() <= MAX_PATH && !ancestors.contains(source) && isStructure(type))
        return List.of(structure(source, type));
      TypeReference mapped = callInputConversions.get(type.getReference());
      return List.of(mapped == null ? source : leaf(source, mapped));
    }

    private boolean isStructure(IClass type) {
      IClassHierarchy cha = getClassHierarchy();
      for (TypeReference structure : callInputStructureTypes) {
        IClass c = cha.lookupClass(structure);
        if (c != null && cha.isSubclassOf(type, c)) return true;
      }
      return false;
    }

    private InstanceKey leaf(InstanceKey source, TypeReference type) {
      IClass c = getClassHierarchy().lookupClass(type);
      if (c == null) return source;
      logger.fine(() -> "wala/ML#1428 converts " + source + " at " + path + " in " + node);
      return new CallInputKey(node, NewSiteReference.make(pc, type), c, source, path, true);
    }

    /**
     * The copy of a structure at this path, whose fields hold the conversions of the structure's.
     *
     * @param source The structure.
     * @param type Its class.
     * @return The copy.
     */
    private InstanceKey structure(InstanceKey source, IClass type) {
      CallInputKey copy =
          new CallInputKey(
              node, NewSiteReference.make(pc, type.getReference()), type, source, path, false);
      synchronized (callInputCopies) {
        if (!callInputCopies.add(copy)) return copy;
      }
      logger.fine(() -> "wala/ML#1428 copies " + source + " at " + path + " in " + node);
      IClassHierarchy cha = getClassHierarchy();
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      Set<InstanceKey> above = HashSetFactory.make(ancestors);
      above.add(source);
      // What a list's `append` calls added, and the elements of a list a concatenation or a
      // repetition made, are held apart from its positions, and no catalog names them, so the copy
      // takes the conversions of those elements too.
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField contents = resolveRootField(cha, name);
        if (contents == null) continue;
        List<Object> next = new ArrayList<>(path);
        next.add(name);
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(copy, contents),
                new CallInputOperator(node, pc, List.copyOf(next), Set.copyOf(above)),
                factory.getPointerKeyForInstanceField(source, contents));
      }
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Object> names = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name))
                              return;
                            Object value = name.getValue();
                            // A list's or a tuple's fields are named by integers, a dict's by its
                            // keys.
                            if (!(value instanceof String) && !(value instanceof Number)) return;
                            if (!names.add(value)) return;
                            IField f = resolveRootField(cha, value.toString());
                            if (f == null) return;
                            getSystem()
                                .newConstraint(factory.getPointerKeyForObjectCatalog(copy), name);
                            List<Object> next = new ArrayList<>(path);
                            next.add(value);
                            getSystem()
                                .newConstraint(
                                    factory.getPointerKeyForInstanceField(copy, f),
                                    new CallInputOperator(
                                        node, pc, List.copyOf(next), Set.copyOf(above)),
                                    factory.getPointerKeyForInstanceField(source, f));
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return source.hashCode() * 31 + copy.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "call input fields of " + source;
                }
              },
              factory.getPointerKeyForObjectCatalog(source));
      return copy;
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + path.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof CallInputOperator other
          && node.equals(other.node)
          && pc == other.pc
          && path.equals(other.path);
    }

    @Override
    public String toString() {
      return "call input conversion at " + path;
    }
  }

  /**
   * A key a mirror allocated for a dataset's element (wala/ML#1190): the copy, at one mirror call,
   * of one key of the mirrored structure. A copy of a structure has the structure's class, and a
   * copy of anything else is a leaf of the leaf class. Keyed by the call and the copied key, so a
   * structure reached along several paths, or a cyclic one, is copied once. A leaf may be keyed by
   * its path too, so one key a structure holds at two paths, as {@code (tf.float32, tf.float32)}
   * holds one dtype, is two members of the element, each typed at its own path (wala/ML#164).
   */
  public static final class ElementMirrorKey extends AllocationSiteInNode {
    private final InstanceKey source;
    private final PointerKey dataset;
    private final boolean leaf;

    /** The path a leaf is keyed by, or {@code null} for a key keyed by its source alone. */
    private final List<Object> path;

    private ElementMirrorKey(
        CGNode node,
        NewSiteReference site,
        IClass type,
        InstanceKey source,
        PointerKey dataset,
        boolean leaf) {
      this(node, site, type, source, dataset, leaf, null);
    }

    private ElementMirrorKey(
        CGNode node,
        NewSiteReference site,
        IClass type,
        InstanceKey source,
        PointerKey dataset,
        boolean leaf,
        List<Object> path) {
      super(node, site, type);
      this.source = source;
      this.dataset = dataset;
      this.leaf = leaf;
      this.path = path;
    }

    /**
     * The key this one copies.
     *
     * @return The copied key.
     */
    public InstanceKey getSource() {
      return source;
    }

    /**
     * The value naming the dataset whose element this key is part of, in the mirror call's node.
     *
     * @return The dataset's pointer key.
     */
    public PointerKey getDataset() {
      return dataset;
    }

    /**
     * Whether this key is a leaf rather than a structure.
     *
     * @return {@code true} iff a leaf.
     */
    public boolean isLeaf() {
      return leaf;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ElementMirrorKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite())
          && source.equals(other.source)
          && Objects.equals(path, other.path);
    }

    @Override
    public int hashCode() {
      return ((getNode().hashCode() * 31 + getSite().hashCode()) * 31 + source.hashCode()) * 31
          + Objects.hashCode(path);
    }

    @Override
    public String toString() {
      return "ElementMirror[" + (leaf ? "leaf" : "structure") + " of " + source + "]";
    }
  }

  /**
   * A key the read of a describing attribute allocated (wala/ML#1280): the copy, at one read, of
   * one key of the described structure; see {@link DescriptorAttribute}. A copy of a structure has
   * the structure's class and is a structure itself; a copy of anything else is of the descriptor
   * class and describes the key it copies. Keyed by the read and the copied key, so a structure
   * reached along several paths, or a cyclic one, is copied once.
   *
   * <p>A copy from a located source ({@link DescriptorSource#located}) is keyed by the read, its
   * receiver, its path and its class, and not by the key it copies (wala/ML#1300): each receiver
   * has a description of its own, a value the structure holds at several paths is described at
   * each, and the keys of one class the receiver's structure holds at one path have one copy there.
   * A client reads what such a copy describes from the receiver, at the path, so copies of two keys
   * at one path would read the same. One past the length a path records has no path and is keyed by
   * the key it copies.
   */
  public static final class DescriptorKey extends AllocationSiteInNode {
    private final InstanceKey described;
    private final boolean leaf;
    private final InstanceKey receiver;
    private final List<Object> path;

    private DescriptorKey(
        CGNode node,
        NewSiteReference site,
        IClass type,
        InstanceKey described,
        boolean leaf,
        InstanceKey receiver,
        List<Object> path) {
      super(node, site, type);
      this.described = described;
      this.leaf = leaf;
      this.receiver = receiver;
      this.path = path == null ? null : List.copyOf(path);
    }

    /**
     * The receiver whose attribute read made this key, for a copy from a located source ({@link
     * DescriptorSource#located}).
     *
     * @return The receiver, or {@code null} for a copy from a source that is not located, where
     *     {@link #getDescribed} is the described value itself.
     */
    public InstanceKey getReceiver() {
      return receiver;
    }

    /**
     * Where the copied key is in the receiver's structure, for a copy from a located source: the
     * catalog values from the structure's root, an {@link Integer} for a tuple's position and a
     * {@link String} for a dict's key, and empty for the structure's root.
     *
     * @return The path, or {@code null} for a copy from a source that is not located and for a copy
     *     reached only past the length a path records.
     */
    public List<Object> getPath() {
      return path;
    }

    /**
     * The key this one copies: the value a descriptor describes, or the structure a structure
     * copies.
     *
     * @return The copied key, or {@code null} for a copy from a located source that has a path
     *     ({@link #getPath}), which stands for every key the receiver's structure holds there.
     */
    public InstanceKey getDescribed() {
      return described;
    }

    /**
     * Whether this key is a descriptor rather than a structure of them.
     *
     * @return {@code true} iff a descriptor.
     */
    public boolean isLeaf() {
      return leaf;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DescriptorKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite())
          // A site is equal for the same instruction whatever its class, and the copies at one
          // path are told apart by class alone.
          && concreteType().equals(other.concreteType())
          && Objects.equals(described, other.described)
          && Objects.equals(receiver, other.receiver)
          && Objects.equals(path, other.path);
    }

    @Override
    public int hashCode() {
      return (((getNode().hashCode() * 31 + getSite().hashCode()) * 31
                          + Objects.hashCode(described))
                      * 31
                  + Objects.hashCode(receiver))
              * 31
          + Objects.hashCode(path);
    }

    @Override
    public String toString() {
      return "Descriptor["
          + (leaf ? "of " : "structure of ")
          + (described == null ? "what is" : described)
          + (receiver == null ? "" : " in " + receiver + (path == null ? "" : " at " + path))
          + "]";
    }
  }

  /**
   * A structure a structure rebuild call allocated (wala/ML#1280): the copy, at one call, of one
   * list, tuple, dict or namedtuple instance its first argument holds; see {@link
   * #setStructureRebuild}. Keyed by the call and the copied structure, so a structure reached along
   * several paths, or one that holds itself, is copied once. The copied structure is never a
   * rebuilt one: a copy of a copy is keyed by the structure the copy was made of (wala/ML#1297), so
   * a call whose result reaches its own first argument, as in a loop that reassigns a variable to
   * the call's result, allocates one copy per structure and not one per turn.
   */
  public static final class RebuiltStructureKey extends AllocationSiteInNode {
    private final InstanceKey source;

    private RebuiltStructureKey(
        CGNode node, NewSiteReference site, IClass type, InstanceKey source) {
      super(node, site, type);
      this.source = source;
    }

    /**
     * The structure this one copies, itself no rebuilt structure.
     *
     * @return The copied structure.
     */
    public InstanceKey getSource() {
      return source;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof RebuiltStructureKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite())
          && source.equals(other.source);
    }

    @Override
    public int hashCode() {
      return (getNode().hashCode() * 31 + getSite().hashCode()) * 31 + source.hashCode();
    }

    @Override
    public String toString() {
      return "RebuiltStructure[of " + source + "]";
    }
  }

  /**
   * Starts a mirror where a call's callee may be the mirror class (wala/ML#1190). Equal for the
   * same call, so the propagation system keeps one per call site.
   */
  public final class ElementMirrorCallOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final PointerKey structureKey;
    private final PointerKey datasetKey;

    /** The keys of the dataset when its value is represented implicitly, else {@code null}. */
    private final Set<InstanceKey> datasets;

    /** The keys of the structure when its value is represented implicitly, else {@code null}. */
    private final Set<InstanceKey> structures;

    private boolean started;

    private ElementMirrorCallOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        PointerKey structureKey,
        Set<InstanceKey> structures,
        PointerKey datasetKey,
        Set<InstanceKey> datasets) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.structureKey = structureKey;
      this.structures = structures;
      this.datasetKey = datasetKey;
      this.datasets = datasets;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> start(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Mirrors the structure argument into the result when a key the callee may be is the mirror
     * class.
     *
     * @param callee A key the callee may be.
     */
    void start(InstanceKey callee) {
      if (started) return;
      TypeReference type = callee.concreteType().getReference();
      if (type.equals(elementEnumerateType)) {
        started = true;
        getSystem()
            .newSideEffect(
                new EnumeratedElementOperator(
                    node, pc, datasetKey, resultKey, structureKey, callee),
                structureKey);
        return;
      }
      boolean join = type.equals(elementJoinType);
      boolean zip = join || type.equals(elementZipType);
      if (!zip && !type.equals(elementMirrorType)) return;
      started = true;
      ElementMirrorOperator mirror =
          new ElementMirrorOperator(
              node,
              pc,
              datasetKey,
              zip ? datasets : null,
              resultKey,
              List.of(),
              Set.of(),
              zip,
              false,
              join);
      if (structures != null) {
        for (InstanceKey structure : structures) mirror.copy(structure);
        return;
      }
      getSystem().newSideEffect(mirror, structureKey);
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ElementMirrorCallOperator other
          && node.equals(other.node)
          && pc == other.pc;
    }

    @Override
    public String toString() {
      return "element mirror call at " + pc + " in " + node;
    }
  }

  /**
   * The one-element list a list wrap call makes of an argument that is no list or tuple
   * (wala/ML#1265); see {@link #setListWrap}. Its one position is its run-time one, so a container
   * query reports its length. Keyed by the call, so a call node makes one.
   */
  public static final class ListWrapKey extends AllocationSiteInNode {
    private ListWrapKey(CGNode node, NewSiteReference site, IClass type) {
      super(node, site, type);
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ListWrapKey other
          && getNode().equals(other.getNode())
          && getSite().equals(other.getSite());
    }

    @Override
    public int hashCode() {
      return getNode().hashCode() * 31 + getSite().hashCode();
    }

    @Override
    public String toString() {
      return "ListWrap[" + getSite() + " in " + getNode() + "]";
    }
  }

  /**
   * Whether a list wrap call wraps a key its argument may be in a fresh list (wala/ML#1265): any
   * key but a list, a tuple and {@code None}; see {@link #setListWrap}.
   *
   * @param key A key the argument may be.
   * @return {@code true} iff the key is the element of the call's one-element list.
   */
  private static boolean isWrapped(InstanceKey key) {
    if (isNoneConstant(key) || key.concreteType() == null) return false;
    TypeReference type = key.concreteType().getReference();
    return !type.equals(PythonTypes.list)
        && !type.equals(PythonTypes.tuple)
        && !type.equals(NAMED_TUPLE_INSTANCE);
  }

  /**
   * Wraps a list wrap call's argument as its keys arrive (wala/ML#1265); see {@link #setListWrap}.
   * A list or tuple is a result itself. The first other key makes the one-element list, and the
   * argument then flows into its position through a {@link WrappedFilter}, an edge of the pointer
   * analysis's flow graph, so a dataflow over that graph reaches the position. Equal for the same
   * call, so the propagation system keeps one per call site.
   */
  private final class ListWrapOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;

    /**
     * The argument, or {@code null} when its keys are represented implicitly, which are then added
     * to the position directly.
     */
    private final PointerKey argumentKey;

    /** The list holding the argument's other keys, once one arrives, else {@code null}. */
    private ListWrapKey wrap;

    /** The field of the list's one position. */
    private IField position;

    private ListWrapOperator(CGNode node, int pc, PointerKey resultKey, PointerKey argumentKey) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.argumentKey = argumentKey;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> add(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds a key the argument may be.
     *
     * @param key A key the argument may be.
     */
    void add(InstanceKey key) {
      if (isNoneConstant(key) || key.concreteType() == null) return;
      if (!isWrapped(key)) {
        getSystem().newConstraint(resultKey, key);
        return;
      }
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      if (wrap == null) {
        IClassHierarchy cha = getClassHierarchy();
        IClass listClass = cha.lookupClass(PythonTypes.list);
        IField field = resolveRootField(cha, "0");
        if (listClass == null || field == null) return;
        wrap = new ListWrapKey(node, NewSiteReference.make(pc, PythonTypes.list), listClass);
        position = field;
        logger.fine(() -> "Wrapping the argument of the call at " + pc + " in " + node + ".");
        getSystem()
            .newConstraint(
                factory.getPointerKeyForObjectCatalog(wrap),
                getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(0), 0));
        getSystem().newConstraint(resultKey, wrap);
        if (argumentKey != null)
          getSystem()
              .newConstraint(
                  factory.getPointerKeyForInstanceField(wrap, position),
                  new WrappedFilter(),
                  argumentKey);
      }
      if (argumentKey == null)
        getSystem().newConstraint(factory.getPointerKeyForInstanceField(wrap, position), key);
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ListWrapOperator other && node.equals(other.node) && pc == other.pc;
    }

    @Override
    public String toString() {
      return "list wrap at " + pc + " in " + node;
    }
  }

  /**
   * Passes the keys a list wrap call wraps (wala/ML#1265), and no list, tuple or {@code None}; see
   * {@link #isWrapped}.
   */
  private final class WrappedFilter extends UnaryOperator<PointsToSetVariable> {
    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      MutableIntSet out = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                if (isWrapped(getSystem().getInstanceKey(i))) out.add(i);
              });
      return lhs.addAll(out) ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return System.identityHashCode(this);
    }

    @Override
    public boolean equals(Object o) {
      return o == this;
    }

    @Override
    public String toString() {
      return "list wrap filter";
    }
  }

  /**
   * Whether a structure leaves call reads through a key (wala/ML#1067): a list, a tuple, a dict or
   * a namedtuple instance; see {@link #setStructureLeaves}.
   *
   * @param key A key a value may be.
   * @return {@code true} iff the key is a structure, whose members are read in its place.
   */
  private static boolean isNestedStructure(InstanceKey key) {
    if (key.concreteType() == null) return false;
    TypeReference type = key.concreteType().getReference();
    return type.equals(PythonTypes.list)
        || type.equals(PythonTypes.tuple)
        || type.equals(PythonTypes.dict)
        || type.equals(NAMED_TUPLE_INSTANCE);
  }

  /**
   * Reads the leaves of a structure leaves call's argument into its result as the argument's keys
   * arrive (wala/ML#1067); see {@link #setStructureLeaves}. Each value read, the argument first,
   * flows into the result through a {@link LeafFilter}, an edge of the pointer analysis's flow
   * graph, so a dataflow over that graph reaches the result from a leaf. An argument whose keys are
   * represented implicitly has no variable to filter, so its leaves are added to the result
   * themselves, with no such edge. Each structure a value may be is opened: its list contents and
   * every field its object catalog names are values read the same way. A structure is opened once,
   * so one that holds itself, as a flow-insensitive points-to set makes of a structure built in a
   * loop, is read finitely. The catalog is order-free, so a member written into a structure after
   * the call is read too, an over-approximation. Equal for the same call, so the propagation system
   * keeps one per call site.
   */
  private final class StructureLeavesOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;

    /** The values read so far. */
    private final Set<PointerKey> values = HashSetFactory.make();

    /** The structures opened so far. */
    private final Set<InstanceKey> structures = HashSetFactory.make();

    private StructureLeavesOperator(CGNode node, int pc, PointerKey resultKey) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue()
            .foreach(
                i -> {
                  InstanceKey key = getSystem().getInstanceKey(i);
                  if (isNestedStructure(key)) open(key);
                });
      return NOT_CHANGED;
    }

    /**
     * Reads a value: its leaves flow into the result, and its structures are opened as they arrive.
     *
     * @param value A value the argument holds, or the argument itself.
     */
    void read(PointerKey value) {
      if (!values.add(value)) return;
      getSystem().newConstraint(resultKey, new LeafFilter(), value);
      getSystem().newSideEffect(this, value);
    }

    /**
     * Adds a key of an argument whose keys are represented implicitly: a leaf is a result itself,
     * and a structure is opened.
     *
     * @param key A key the argument may be.
     */
    void add(InstanceKey key) {
      if (isNestedStructure(key)) open(key);
      else if (key.concreteType() != null) getSystem().newConstraint(resultKey, key);
    }

    /**
     * Reads the members of a structure.
     *
     * @param structure A structure a value read may be.
     */
    private void open(InstanceKey structure) {
      if (!structures.add(structure)) return;
      logger.fine(() -> "Reading the leaves of " + structure + " at " + pc + " in " + node + ".");
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field != null) read(factory.getPointerKeyForInstanceField(structure, field));
      }
      getSystem()
          .newSideEffect(
              new MembersOperator(structure), factory.getPointerKeyForObjectCatalog(structure));
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof StructureLeavesOperator other
          && node.equals(other.node)
          && pc == other.pc;
    }

    @Override
    public String toString() {
      return "structure leaves at " + pc + " in " + node;
    }

    /**
     * Reads every catalogued field of one structure as the catalog's names arrive. Equal for the
     * same call and structure.
     */
    private final class MembersOperator extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey structure;

      private MembersOperator(InstanceKey structure) {
        this.structure = structure;
      }

      @Override
      public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
        if (catalog.getValue() == null) return NOT_CHANGED;
        AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
        IClassHierarchy cha = getClassHierarchy();
        catalog
            .getValue()
            .foreach(
                c -> {
                  InstanceKey nameKey = getSystem().getInstanceKey(c);
                  if (!(nameKey instanceof ConstantKey<?> constant)) return;
                  Object value = constant.getValue();
                  // A position is named by an integer constant and a dictionary's key by a string;
                  // both name a field.
                  if (!(value instanceof String) && !(value instanceof Number)) return;
                  IField field = resolveRootField(cha, value.toString());
                  if (field != null) read(factory.getPointerKeyForInstanceField(structure, field));
                });
        return NOT_CHANGED;
      }

      private StructureLeavesOperator leaves() {
        return StructureLeavesOperator.this;
      }

      @Override
      public int hashCode() {
        return StructureLeavesOperator.this.hashCode() * 31 + structure.hashCode();
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof MembersOperator other
            && leaves().equals(other.leaves())
            && structure.equals(other.structure);
      }

      @Override
      public String toString() {
        return "members of " + structure + " for " + StructureLeavesOperator.this;
      }
    }
  }

  /**
   * Passes the keys a structure leaves call returns (wala/ML#1067), and no structure; see {@link
   * #isNestedStructure}.
   */
  private final class LeafFilter extends UnaryOperator<PointsToSetVariable> {
    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      MutableIntSet out = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                InstanceKey key = getSystem().getInstanceKey(i);
                if (key.concreteType() != null && !isNestedStructure(key)) out.add(i);
              });
      return lhs.addAll(out) ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return System.identityHashCode(this);
    }

    @Override
    public boolean equals(Object o) {
      return o == this;
    }

    @Override
    public String toString() {
      return "structure leaf filter";
    }
  }

  /**
   * Rebuilds the keys of a structure rebuild call's first argument, or of a field of a structure it
   * holds, into a target as they arrive (wala/ML#1280); see {@link #setStructureRebuild}. A list, a
   * tuple, a dict or a namedtuple instance is copied as a {@link RebuiltStructureKey} of its class,
   * whose list contents and catalogued fields are rebuilt from the structure's the same way. Once
   * the argument or the field holds any other key, a leaf, the call's later arguments flow into the
   * target, each through an edge of the pointer analysis's flow graph, so a dataflow over that
   * graph reaches the target from them. Every leaf's place holds every later argument's values,
   * where the run time has one value per leaf, an over-approximation. A place that holds no key
   * holds none of the later arguments' values. The catalog is order-free, so a member written into
   * a structure after the call is rebuilt too. Equal for the same call and target.
   *
   * <p>For a structure projection call ({@link #setStructureProjection}) a leaf's place is taken by
   * what the leaf itself holds at the projection's path of fields, and there are no later
   * arguments.
   */
  private final class StructureRebuildOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey target;

    /** The later arguments that have a variable. */
    private final List<PointerKey> values;

    /** The keys of the later arguments whose values are represented implicitly. */
    private final Set<InstanceKey> valueKeys;

    /**
     * The fields a projection reads off a leaf, or {@code null} for a rebuild around the later
     * arguments.
     */
    private final List<String> projection;

    /** The structures copied into the target so far, and the leaves projected into it. */
    private final Set<InstanceKey> copied = HashSetFactory.make();

    /** Whether the target holds the later arguments' values. */
    private boolean filled;

    private StructureRebuildOperator(
        CGNode node,
        int pc,
        PointerKey target,
        List<PointerKey> values,
        Set<InstanceKey> valueKeys,
        List<String> projection) {
      this.node = node;
      this.pc = pc;
      this.target = target;
      this.values = values;
      this.valueKeys = valueKeys;
      this.projection = projection;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue().foreach(i -> rebuild(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Rebuilds a key the place may hold: a structure is copied, and a leaf's place is taken by the
     * later arguments' values, or for a projection by what the leaf holds at the path.
     *
     * @param source A key the argument, or the field, may be.
     */
    void rebuild(InstanceKey source) {
      if (source.concreteType() == null) return;
      if (!isNestedStructure(source)) {
        if (projection == null) fill();
        else if (copied.add(source)) project(source, 0);
        return;
      }
      if (!copied.add(source)) return;
      IClass type = source.concreteType();
      // A copy is identified by the structure it ultimately copies, not by the copy it was made
      // from, as a mirrored element is: a call whose result reaches its own first argument, or two
      // calls that feed each other, would otherwise copy their copies without end. The copy's
      // fields are still rebuilt from the source's own, so it holds what a copy of the source
      // holds.
      InstanceKey original = source;
      while (original instanceof RebuiltStructureKey rebuilt) original = rebuilt.getSource();
      RebuiltStructureKey copy =
          new RebuiltStructureKey(
              node, NewSiteReference.make(pc, type.getReference()), type, original);
      logger.fine(() -> "Rebuilding " + source + " as " + copy + " at " + pc + " in " + node + ".");
      getSystem().newConstraint(target, copy);
      // A namedtuple's names are kept by the instance, which a copy of it copies.
      if (type.getReference().equals(NAMED_TUPLE_INSTANCE))
        copyNamedTupleNames(copiedInstance(source), copy);
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field != null) rebuildField(source, copy, field);
      }
      getSystem()
          .newSideEffect(
              new FieldsOperator(source, copy), factory.getPointerKeyForObjectCatalog(source));
    }

    /** Makes the target hold the later arguments' values. */
    private void fill() {
      if (filled) return;
      filled = true;
      for (PointerKey value : values) getSystem().newConstraint(target, assignOperator, value);
      for (InstanceKey key : valueKeys) getSystem().newConstraint(target, key);
    }

    /**
     * Reads one field of the projection's path off a key that holds it: the keys the last field
     * holds go into the target, and the next field is read off each key any other holds.
     *
     * @param holder The key the field is read off, a leaf for the first field.
     * @param index The field's position in the path.
     */
    private void project(InstanceKey holder, int index) {
      IField field = resolveRootField(getClassHierarchy(), projection.get(index));
      if (field == null) return;
      PointerKey key = getPointerKeyForInstanceField(holder, field);
      if (key != null) getSystem().newSideEffect(new ProjectionStep(index), key);
    }

    /**
     * Rebuilds a field of a structure into the same field of its copy.
     *
     * @param source The structure.
     * @param copy The structure's copy.
     * @param field The field.
     */
    private void rebuildField(InstanceKey source, RebuiltStructureKey copy, IField field) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newSideEffect(
              new StructureRebuildOperator(
                  node,
                  pc,
                  factory.getPointerKeyForInstanceField(copy, field),
                  values,
                  valueKeys,
                  projection),
              factory.getPointerKeyForInstanceField(source, field));
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + target.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof StructureRebuildOperator other
          && node.equals(other.node)
          && pc == other.pc
          && target.equals(other.target);
    }

    @Override
    public String toString() {
      return "structure rebuild at " + pc + " in " + node + " into " + target;
    }

    /**
     * A step along the projection's path, on one field of it: the keys the last field holds go into
     * the target, and the next field is read off each key any other holds. Equal for the same
     * target and position, so the propagation system keeps one per field it is on.
     */
    private final class ProjectionStep extends UnaryOperator<PointsToSetVariable> {
      private final int index;

      private ProjectionStep(int index) {
        this.index = index;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        if (rhs.getValue() == null) return NOT_CHANGED;
        boolean last = index == projection.size() - 1;
        rhs.getValue()
            .foreach(
                i -> {
                  InstanceKey held = getSystem().getInstanceKey(i);
                  if (last) getSystem().newConstraint(target, held);
                  else project(held, index + 1);
                });
        return NOT_CHANGED;
      }

      private StructureRebuildOperator rebuild() {
        return StructureRebuildOperator.this;
      }

      @Override
      public int hashCode() {
        return StructureRebuildOperator.this.hashCode() * 31 + index;
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof ProjectionStep other
            && rebuild().equals(other.rebuild())
            && index == other.index;
      }

      @Override
      public String toString() {
        return "structure projection step " + index + " into " + target;
      }
    }

    /**
     * Names, in a copy's catalog, every field a source structure's catalog names, and rebuilds each
     * as the names arrive. Equal for the same source and copy: one copy has a source per structure
     * that is rebuilt as it, the structure it copies and that structure's copies.
     */
    private final class FieldsOperator extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey source;
      private final RebuiltStructureKey copy;

      /** The names rebuilt so far. */
      private final Set<Object> names = HashSetFactory.make();

      private FieldsOperator(InstanceKey source, RebuiltStructureKey copy) {
        this.source = source;
        this.copy = copy;
      }

      @Override
      public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
        if (catalog.getValue() == null) return NOT_CHANGED;
        AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
        IClassHierarchy cha = getClassHierarchy();
        catalog
            .getValue()
            .foreach(
                c -> {
                  if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name)) return;
                  Object value = name.getValue();
                  // A position is named by an integer constant and a dictionary's key by a string;
                  // both name a field.
                  if (!(value instanceof String) && !(value instanceof Number)) return;
                  if (!names.add(value)) return;
                  IField field = resolveRootField(cha, value.toString());
                  if (field == null) return;
                  getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(copy), name);
                  rebuildField(source, copy, field);
                });
        return NOT_CHANGED;
      }

      @Override
      public int hashCode() {
        return source.hashCode() * 31 + copy.hashCode();
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof FieldsOperator other
            && source.equals(other.source)
            && copy.equals(other.copy);
      }

      @Override
      public String toString() {
        return "rebuilt fields of " + source;
      }
    }
  }

  /**
   * Flows the values stored into a list at an index the analysis cannot read into every
   * integer-named field the list's catalog names, and into its appended and operation contents once
   * it names them, as the names arrive (<a
   * href="https://github.com/wala/ML/issues/1394">wala/ML#1394</a>); see {@link
   * #LIST_UNREAD_INDEX_STORES_FIELD}. Equal for the same list, so the propagation system keeps one
   * per list however many such stores it has.
   */
  private final class UnreadIndexStoresOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey list;
    private final PointerKey stores;

    /** The indices flowed so far. */
    private final Set<String> indices = HashSetFactory.make();

    private UnreadIndexStoresOperator(InstanceKey list, PointerKey stores) {
      this.list = list;
      this.stores = stores;
    }

    @Override
    public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      IClassHierarchy cha = getClassHierarchy();
      catalog
          .getValue()
          .foreach(
              c -> {
                if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name)) return;
                // An index is named by an integer constant, or by its digits as a string. The
                // elements a list keeps without a position, appended or from a list operation, are
                // ones the store may replace too.
                Object value = name.getValue();
                String index =
                    value instanceof Integer
                        ? value.toString()
                        : value instanceof String digits
                                && (digits.matches("-?\\d+")
                                    || LIST_APPEND_CONTENTS_FIELD.equals(digits)
                                    || LIST_OPERATION_CONTENTS_FIELD.equals(digits))
                            ? digits
                            : null;
                if (index == null || !indices.add(index)) return;
                IField field = resolveRootField(cha, index);
                if (field == null) return;
                getSystem()
                    .newConstraint(
                        getPointerKeyForInstanceField(list, field), assignOperator, stores);
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return list.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof UnreadIndexStoresOperator other && list.equals(other.list);
    }

    @Override
    public String toString() {
      return "unread-index stores of " + list;
    }
  }

  /**
   * Passes a presence gate call's first argument to its result once its second argument holds
   * anything (wala/ML#1067); see {@link #setPresenceGate}. Equal for the same call, so the
   * propagation system keeps one per call site.
   */
  private final class PresenceGateOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final PointerKey valueKey;

    /**
     * The keys of a value represented implicitly, or {@code null} when the value has a variable.
     */
    private final Set<InstanceKey> valueKeys;

    private boolean opened;

    private PresenceGateOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        PointerKey valueKey,
        Set<InstanceKey> valueKeys) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.valueKey = valueKey;
      this.valueKeys = valueKeys;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable condition) {
      if (condition.getValue() != null && !condition.getValue().isEmpty()) open();
      return NOT_CHANGED;
    }

    /** Lets the value through, once. */
    void open() {
      if (opened) return;
      opened = true;
      logger.fine(() -> "Opening the presence gate at " + pc + " in " + node + ".");
      if (valueKeys == null) getSystem().newConstraint(resultKey, assignOperator, valueKey);
      else for (InstanceKey key : valueKeys) getSystem().newConstraint(resultKey, key);
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof PresenceGateOperator other && node.equals(other.node) && pc == other.pc;
    }

    @Override
    public String toString() {
      return "presence gate at " + pc + " in " + node;
    }
  }

  /**
   * Makes a dataset's element a pair of two leaves once a call of its node passes the literal
   * {@code True} as its flag, and marks the dataset's element as not mirrored once a call passes
   * anything else or nothing (wala/ML#164); see {@link #setElementSupervised}. The pair is a tuple
   * keyed by the call's callee, and each leaf is keyed by its position, so the two members are
   * distinct objects, typed by the dataset's generator at positions 0 and 1 as any mirrored leaf is
   * typed at its path.
   */
  private final class SupervisedElementCallOperator {
    private final CGNode node;
    private final int pc;
    private final InstanceKey callee;
    private final PointerKey resultKey;
    private final PointerKey datasetKey;
    private final Set<InstanceKey> markers;
    private boolean made;
    private boolean marked;

    private SupervisedElementCallOperator(
        CGNode node,
        int pc,
        InstanceKey callee,
        PointerKey resultKey,
        PointerKey datasetKey,
        Set<InstanceKey> markers) {
      this.node = node;
      this.pc = pc;
      this.callee = callee;
      this.resultKey = resultKey;
      this.datasetKey = datasetKey;
      this.markers = markers;
    }

    /** Registers the call, and applies what the calls of its node already decided. */
    private void start() {
      supervisedElementCalls.computeIfAbsent(node, n -> HashSetFactory.make()).add(this);
      if (supervisedElementNodes.contains(node)) supervised();
      if (unsupervisedElementNodes.contains(node)) unsupervised();
    }

    /** Makes the pair: a call of this node passes the literal {@code True} as its flag. */
    private void supervised() {
      if (made) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass tupleClass = cha.lookupClass(PythonTypes.tuple);
      IClass leafClass = cha.lookupClass(elementLeafType);
      if (tupleClass == null || leafClass == null) return;
      made = true;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      ElementMirrorKey pair =
          new ElementMirrorKey(
              node,
              NewSiteReference.make(pc, PythonTypes.tuple),
              tupleClass,
              callee,
              datasetKey,
              false);
      elementMirrorPaths.computeIfAbsent(pair, k -> HashSetFactory.make()).add(List.of());
      getSystem().newConstraint(resultKey, pair);
      // Each leaf copies a source of its own, the value the call makes, and is keyed by its
      // position, so the input and the label are distinct keys.
      NewSiteReference leafSite = NewSiteReference.make(pc, elementLeafType);
      InstanceKey source = new NormalAllocationInNode(node, leafSite, leafClass);
      for (int position = 0; position < 2; position++) {
        IField field = resolveRootField(cha, Integer.toString(position));
        if (field == null) continue;
        List<Object> path = List.of(position);
        ElementMirrorKey leaf =
            new ElementMirrorKey(node, leafSite, leafClass, source, datasetKey, true, path);
        elementMirrorPaths.computeIfAbsent(leaf, k -> HashSetFactory.make()).add(path);
        getSystem()
            .newConstraint(
                factory.getPointerKeyForObjectCatalog(pair),
                getInstanceKeyForConstant(
                    PythonLanguage.Python.getConstantType(position), position));
        getSystem().newConstraint(factory.getPointerKeyForInstanceField(pair, field), leaf);
      }
    }

    /**
     * Marks the dataset's element as not mirrored: a call of this node passes a flag other than the
     * literal {@code True}, or none, so an iterator over the dataset allocates the element its
     * generator types.
     */
    private void unsupervised() {
      if (marked) return;
      IField legacy = resolveRootField(getClassHierarchy(), elementSupervisedLegacyField);
      if (legacy == null) return;
      marked = true;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                @Override
                public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
                  if (rhs.getValue() == null) return NOT_CHANGED;
                  rhs.getValue()
                      .foreach(
                          i -> {
                            InstanceKey dataset = getSystem().getInstanceKey(i);
                            for (InstanceKey marker : markers)
                              getSystem()
                                  .newConstraint(
                                      factory.getPointerKeyForInstanceField(dataset, legacy),
                                      marker);
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return (node.hashCode() * 31 + pc) * 31 + datasetKey.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "unsupervised element marker at " + pc + " in " + node;
                }
              },
              datasetKey);
    }
  }

  /**
   * Spreads a dataset's element into the arguments of {@code map}'s function as {@code tf.data}
   * does, and mirrors the function's return into the mapped dataset's element (wala/ML#164); see
   * {@link #setElementMap}. Each arity has its own call in the summary, so the function's defaulted
   * and variadic parameters bind as they do at run time, and a key reaches an argument as an
   * instance, not along an assignment from the whole element. Equal for the same call.
   */
  public final class MapSpreadOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final PointerKey elementKey;
    private final Set<InstanceKey> holders;
    private final PointerKey legacyKey;
    private final PointerKey argumentKey;
    private final List<PointerKey> returns;
    private final PointerKey datasetKey;
    private final Set<InstanceKey> datasets;
    private final PointerKey structureKey;
    private final Set<Integer> arities = HashSetFactory.make();
    private final Set<Integer> legacyArities = HashSetFactory.make();
    private final Set<InstanceKey> spread = HashSetFactory.make();
    private boolean started;
    private boolean legacy;
    private boolean overflowed;

    private MapSpreadOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        PointerKey elementKey,
        Set<InstanceKey> holders,
        PointerKey legacyKey,
        PointerKey argumentKey,
        List<PointerKey> returns,
        PointerKey datasetKey,
        Set<InstanceKey> datasets,
        PointerKey structureKey) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.elementKey = elementKey;
      this.holders = holders;
      this.legacyKey = legacyKey;
      this.argumentKey = argumentKey;
      this.returns = returns;
      this.datasetKey = datasetKey;
      this.datasets = datasets;
      this.structureKey = structureKey;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> start(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Starts spreading when a key the callee may be is the spread class.
     *
     * @param callee A key the callee may be.
     */
    void start(InstanceKey callee) {
      if (started
          || holders == null
          || datasets == null
          || !callee.concreteType().getReference().equals(elementMapSpreadType)) return;
      started = true;
      // `tf.data` hands the function a fresh structure of the element's tensors, so the function
      // reads a copy of the element's containers sharing its leaves, and a container it mutates is
      // its own, not the receiver's element.
      IField received = resolveRootField(getClassHierarchy(), MAP_RECEIVED_FIELD);
      if (received == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey holder : holders) {
        PointerKey copy = factory.getPointerKeyForInstanceField(holder, received);
        getSystem()
            .newSideEffect(
                new ElementMirrorOperator(
                    node, pc, datasetKey, null, copy, List.of(), Set.of(), false, true),
                elementKey);
        spreadFrom(copy);
      }
      watchLegacy();
    }

    /**
     * Spreads each key of the function's copy of the element as it arrives.
     *
     * @param copy The holder's field holding the copy.
     */
    private void spreadFrom(PointerKey copy) {
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable element) {
                  if (element.getValue() != null)
                    element.getValue().foreach(i -> spread(getSystem().getInstanceKey(i)));
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return MapSpreadOperator.this.hashCode() * 31 + 1;
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "map spread of the element at " + pc + " in " + node;
                }
              },
              copy);
    }

    /** Passes the legacy argument once the receiver's marker says its element is not mirrored. */
    private void watchLegacy() {
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable marker) {
                  if (marker.getValue() != null && !marker.getValue().isEmpty()) passLegacy();
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return MapSpreadOperator.this.hashCode() * 31 + 2;
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "map spread of the legacy argument at " + pc + " in " + node;
                }
              },
              legacyKey);
    }

    /**
     * Spreads one key of the element: an exact tuple into the arguments of its arity, as its
     * catalogued positions arrive, and any other key whole into the single argument.
     *
     * @param key The key.
     */
    private void spread(InstanceKey key) {
      if (!spread.add(key)) return;
      IClassHierarchy cha = getClassHierarchy();
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClass tuple = cha.lookupClass(PythonTypes.tuple);
      if (tuple == null || !key.concreteType().equals(tuple)) {
        bind(1, 0, key);
        return;
      }
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Integer> positions = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (getSystem().getInstanceKey(c) instanceof ConstantKey<?> name
                                && name.getValue() instanceof Number number
                                && number.longValue() >= 0
                                && number.longValue() <= Integer.MAX_VALUE)
                              positions.add(number.intValue());
                          });
                  // The tuple's length is its positions so far, so a copy whose catalog fills over
                  // several rounds may first activate a lower arity, which only over-approximates.
                  // A tuple longer than the summary's calls spread into makes the mapped element
                  // unknown, since no call binds its members as the function receives them.
                  int n = positions.size();
                  if (n < 1) return NOT_CHANGED;
                  if (n > elementMapMaxArity) {
                    overflow();
                    return NOT_CHANGED;
                  }
                  for (int i = 0; i < n; i++) {
                    IField position = resolveRootField(cha, Integer.toString(i));
                    if (position == null) continue;
                    bindField(n, i, factory.getPointerKeyForInstanceField(key, position));
                  }
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return key.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "map spread of " + key;
                }
              },
              factory.getPointerKeyForObjectCatalog(key));
    }

    /**
     * Makes the mapped dataset's element unknown, for a tuple element longer than the summary's
     * calls spread into: the dataset is marked as not mirrored, so an iterator over it allocates
     * the element its generator types, and the generator reads it as unknown ({@link
     * #isMapOverflow}).
     */
    private void overflow() {
      if (overflowed) return;
      overflowed = true;
      IField legacyField = resolveRootField(getClassHierarchy(), ELEMENT_MAP_LEGACY_FIELD);
      if (legacyField == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey dataset : datasets) {
        mapOverflowDatasets.add(dataset);
        // Any key marks the field non-empty; the holder is one this call already allocated.
        for (InstanceKey holder : holders)
          getSystem()
              .newConstraint(factory.getPointerKeyForInstanceField(dataset, legacyField), holder);
      }
    }

    /**
     * Passes the argument a receiver whose element is not mirrored gives the function, its legacy
     * one, to the single argument, and stores that call's return unmirrored. A tuple of the element
     * structure the receiver carries, which an earlier function returned, is spread too, as {@code
     * tf.data} spreads it (wala/ML#1371).
     */
    private void passLegacy() {
      if (legacy) return;
      legacy = true;
      spreadStructure();
      IField field = resolveRootField(getClassHierarchy(), mapArgumentField(1, 0));
      IField returned = resolveRootField(getClassHierarchy(), elementMapReturnField);
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      if (field != null)
        for (InstanceKey holder : holders)
          getSystem()
              .newConstraint(
                  factory.getPointerKeyForInstanceField(holder, field),
                  assignOperator,
                  argumentKey);
      if (returned != null)
        for (InstanceKey dataset : datasets)
          getSystem()
              .newConstraint(
                  factory.getPointerKeyForInstanceField(dataset, returned),
                  assignOperator,
                  returns.get(0));
    }

    /**
     * Spreads each tuple of the element structure a receiver whose element is not mirrored carries
     * into the arguments of its arity, as its catalogued positions arrive, without mirroring the
     * return (wala/ML#1371). The structure is what an earlier function returned, so its positions
     * are that function's returns, typed by its own dataflow. Any other key of the structure stands
     * for an element that is one value, which the legacy argument already gives the single
     * argument. A tuple longer than the summary's calls spread into is not spread.
     */
    private void spreadStructure() {
      if (structureKey == null || holders == null || datasets == null) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass tuple = cha.lookupClass(PythonTypes.tuple);
      if (tuple == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      Set<InstanceKey> seen = HashSetFactory.make();
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable structure) {
                  if (structure.getValue() == null) return NOT_CHANGED;
                  structure
                      .getValue()
                      .foreach(
                          i -> {
                            InstanceKey key = getSystem().getInstanceKey(i);
                            if (key.concreteType().equals(tuple) && seen.add(key))
                              spreadLegacyTuple(key, factory);
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return MapSpreadOperator.this.hashCode() * 31 + 3;
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "map spread of the legacy element structure at " + pc + " in " + node;
                }
              },
              structureKey);
    }

    /**
     * Spreads a tuple of a legacy receiver's element structure into the arguments of its arity, as
     * its catalogued positions arrive.
     *
     * @param key The tuple.
     * @param factory The pointer key factory.
     */
    private void spreadLegacyTuple(InstanceKey key, AstPointerKeyFactory factory) {
      IClassHierarchy cha = getClassHierarchy();
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Integer> positions = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (getSystem().getInstanceKey(c) instanceof ConstantKey<?> name
                                && name.getValue() instanceof Number number
                                && number.longValue() >= 0
                                && number.longValue() <= Integer.MAX_VALUE)
                              positions.add(number.intValue());
                          });
                  // As for a mirrored tuple, a catalog filling over several rounds may first
                  // activate a lower arity, which only over-approximates.
                  int n = positions.size();
                  if (n < 1 || n > elementMapMaxArity) return NOT_CHANGED;
                  IField returned = resolveRootField(cha, elementMapReturnField);
                  for (int i = 0; i < n; i++) {
                    IField position = resolveRootField(cha, Integer.toString(i));
                    IField field = resolveRootField(cha, mapArgumentField(n, i));
                    if (position == null || field == null) continue;
                    for (InstanceKey holder : holders)
                      getSystem()
                          .newConstraint(
                              factory.getPointerKeyForInstanceField(holder, field),
                              assignOperator,
                              factory.getPointerKeyForInstanceField(key, position));
                  }
                  if (returned != null && legacyArities.add(n))
                    for (InstanceKey dataset : datasets)
                      getSystem()
                          .newConstraint(
                              factory.getPointerKeyForInstanceField(dataset, returned),
                              assignOperator,
                              returns.get(n - 1));
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return key.hashCode() * 31 + 5;
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "map spread of legacy structure tuple " + key;
                }
              },
              factory.getPointerKeyForObjectCatalog(key));
    }

    /**
     * Binds a key to argument {@code i} of the call of arity {@code n} and activates that arity.
     *
     * @param n The arity.
     * @param i The position.
     * @param key The key.
     */
    private void bind(int n, int i, InstanceKey key) {
      IField field = resolveRootField(getClassHierarchy(), mapArgumentField(n, i));
      if (field == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey holder : holders)
        getSystem().newConstraint(factory.getPointerKeyForInstanceField(holder, field), key);
      activate(n);
    }

    /**
     * Binds a tuple's position to argument {@code i} of the call of arity {@code n} and activates
     * that arity.
     *
     * @param n The arity.
     * @param i The position.
     * @param position The tuple's field at the position.
     */
    private void bindField(int n, int i, PointerKey position) {
      IField field = resolveRootField(getClassHierarchy(), mapArgumentField(n, i));
      if (field == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey holder : holders)
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(holder, field), assignOperator, position);
      activate(n);
    }

    /**
     * Takes the return of the call of arity {@code n} as the mapped dataset's element once that
     * arity occurs, and stores it on the mapped dataset for its generator.
     *
     * @param n The arity.
     */
    private void activate(int n) {
      if (!arities.add(n)) return;
      PointerKey returned = returns.get(n - 1);
      // The mapped element is what the function returns, not a copy: unlike a structure a dataset
      // is built from, it is not sliced, and the function's own dataflow types its members.
      getSystem().newConstraint(resultKey, assignOperator, returned);
      IField field = resolveRootField(getClassHierarchy(), elementMapReturnField);
      if (field == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey dataset : datasets)
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(dataset, field), assignOperator, returned);
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof MapSpreadOperator other && node.equals(other.node) && pc == other.pc;
    }

    @Override
    public String toString() {
      return "map spread call at " + pc + " in " + node;
    }
  }

  /**
   * Makes the element of an enumerated dataset (wala/ML#1190), {@code (index, element)} at run
   * time: a tuple, allocated at the call, whose position 0 is a leaf standing for the index and
   * whose position 1 mirrors the receiver's mirrored element at the paths below {@code [1]}. Both
   * are typed by the enumerated dataset's generator at their paths, as any mirrored key is. The
   * tuple is made once the receiver's element holds a key, so a receiver whose element is not
   * mirrored leaves this one unmirrored too, as a {@code batch} over it does. Keyed by the call and
   * the callee, which no other mirror copies.
   */
  private final class EnumeratedElementOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey datasetKey;
    private final PointerKey resultKey;
    private final PointerKey elementKey;
    private final InstanceKey callee;
    private boolean made;

    private EnumeratedElementOperator(
        CGNode node,
        int pc,
        PointerKey datasetKey,
        PointerKey resultKey,
        PointerKey elementKey,
        InstanceKey callee) {
      this.node = node;
      this.pc = pc;
      this.datasetKey = datasetKey;
      this.resultKey = resultKey;
      this.elementKey = elementKey;
      this.callee = callee;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (made || rhs.getValue() == null || rhs.getValue().isEmpty()) return NOT_CHANGED;
      IClassHierarchy cha = getClassHierarchy();
      IClass tupleClass = cha.lookupClass(PythonTypes.tuple);
      IClass leafClass = cha.lookupClass(elementLeafType);
      IField zero = resolveRootField(cha, "0");
      IField one = resolveRootField(cha, "1");
      if (tupleClass == null || leafClass == null || zero == null || one == null)
        return NOT_CHANGED;
      made = true;
      ElementMirrorKey tuple =
          new ElementMirrorKey(
              node,
              NewSiteReference.make(pc, PythonTypes.tuple),
              tupleClass,
              callee,
              datasetKey,
              false);
      // A key's site compares by its program counter alone, so the index copies a source of its
      // own, the value the enumeration makes at the call, and is a key distinct from the tuple.
      NewSiteReference indexSite = NewSiteReference.make(pc, elementLeafType);
      ElementMirrorKey index =
          new ElementMirrorKey(
              node,
              indexSite,
              leafClass,
              new NormalAllocationInNode(node, indexSite, leafClass),
              datasetKey,
              true);
      elementMirrorPaths.computeIfAbsent(tuple, k -> HashSetFactory.make()).add(List.of());
      elementMirrorPaths.computeIfAbsent(index, k -> HashSetFactory.make()).add(List.of(0));
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      PointerKey catalog = factory.getPointerKeyForObjectCatalog(tuple);
      getSystem().newConstraint(resultKey, tuple);
      getSystem()
          .newConstraint(
              catalog, getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(0), 0));
      getSystem()
          .newConstraint(
              catalog, getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(1), 1));
      getSystem().newConstraint(factory.getPointerKeyForInstanceField(tuple, zero), index);
      // The receiver's element, copied below position 1, so its members keep their own objects and
      // are typed at their paths in this dataset's element.
      getSystem()
          .newSideEffect(
              new ElementMirrorOperator(
                  node,
                  pc,
                  datasetKey,
                  null,
                  factory.getPointerKeyForInstanceField(tuple, one),
                  List.of(1),
                  Set.of(callee),
                  false),
              elementKey);
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + resultKey.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof EnumeratedElementOperator other
          && node.equals(other.node)
          && pc == other.pc
          && resultKey.equals(other.resultKey)
          && callee.equals(other.callee);
    }

    @Override
    public String toString() {
      return "enumerated element at " + pc + " into " + resultKey;
    }
  }

  /**
   * Mirrors a dataset's declared structures into its element (wala/ML#164), and marks the dataset's
   * element as not mirrored once a call of its node passes none of them; see {@link
   * #setElementDeclared}. Each structure's keys, but {@code None}, are copied as {@link
   * ElementMirrorOperator} copies a mirror call's one structure, into one copy, so a key both
   * structures hold is copied once.
   */
  private final class DeclaredElementCallOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final List<PointerKey> structureKeys;
    private final Set<InstanceKey> datasets;
    private final Set<InstanceKey> markers;
    private final ElementMirrorOperator mirror;

    private DeclaredElementCallOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        List<PointerKey> structureKeys,
        PointerKey datasetKey,
        Set<InstanceKey> datasets,
        Set<InstanceKey> markers) {
      this.node = node;
      this.structureKeys = structureKeys;
      this.datasets = datasets;
      this.markers = markers;
      this.mirror =
          new ElementMirrorOperator(
              node, pc, datasetKey, null, resultKey, List.of(), Set.of(), false);
    }

    /** Copies the structures as they arrive, and marks the dataset if its node is undeclared. */
    private void start() {
      for (PointerKey structure : structureKeys) getSystem().newSideEffect(this, structure);
      declaredElementCalls.computeIfAbsent(node, n -> HashSetFactory.make()).add(this);
      if (undeclaredElementNodes.contains(node)) undeclared();
    }

    /**
     * Marks the dataset's element as not mirrored: a call of this node passes no declared
     * structure, so an iterator over the dataset allocates the element its generator types.
     */
    private void undeclared() {
      IField legacy = resolveRootField(getClassHierarchy(), elementDeclaredLegacyField);
      if (legacy == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      for (InstanceKey dataset : datasets)
        for (InstanceKey marker : markers)
          getSystem().newConstraint(factory.getPointerKeyForInstanceField(dataset, legacy), marker);
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      rhs.getValue()
          .foreach(
              i -> {
                InstanceKey key = getSystem().getInstanceKey(i);
                // A structure argument of `None` declares nothing.
                if (!isNoneConstant(key)) mirror.copy(key);
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return mirror.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return this == o;
    }

    @Override
    public String toString() {
      return "declared element call in " + node;
    }
  }

  /**
   * Copies the keys of a value into a target, as a dataset's element mirrors the structure it was
   * built from (wala/ML#1190). A key whose class is a structure class (a tuple, a dict, a
   * namedtuple) is copied as an {@link ElementMirrorKey} of its class, whose fields copy the key's
   * catalogued fields as they arrive; any other key, a tensor, a list or an array that the dataset
   * stacks into one tensor, is copied as a leaf. The copies are typed by the dataset's generator at
   * their paths, not here. The catalog is order-free, so a key written into a source structure
   * after the dataset was built is a field of the element too, an over-approximation. Equal for the
   * same call, target and path.
   */
  private final class ElementMirrorOperator extends UnaryOperator<PointsToSetVariable> {
    /**
     * Paths longer than this are not recorded: a key reached only past it is a cutoff leaf, so a
     * cyclic or deeply nested structure records finitely many paths.
     */
    private static final int MAX_PATH = 8;

    private final CGNode node;
    private final int pc;
    private final PointerKey datasetKey;
    private final PointerKey target;
    private final List<Object> path;

    /**
     * The originals of the structures copied along {@link #path}. A source structure that is one of
     * them closes a cycle, which a flow-insensitive points-to set makes of a structure built in a
     * loop around itself, and no run-time element nests without end; the copy stops there.
     */
    private final Set<InstanceKey> ancestors;

    /**
     * Whether a leaf is shared rather than copied, so only the containers are fresh, as {@code map}
     * hands its function a fresh structure of the same tensors (wala/ML#164).
     */
    private final boolean shareLeaves;

    /**
     * Whether this copies a zip's element (wala/ML#164): a dataset in the structure is then
     * replaced by the copy of its element.
     */
    private final boolean zip;

    /**
     * The keys of the zip's dataset, which a zipped dataset whose element is not mirrored passes
     * its marker to, or {@code null} when this is no zip's copy or the value is not implicit.
     */
    private final Set<InstanceKey> zipDatasets;

    /**
     * Whether this joins a sequence's datasets' elements (wala/ML#1215): a sequence here is not
     * copied, but each dataset it holds is replaced by its element at this path, as a zip's is.
     */
    private final boolean join;

    private final Set<InstanceKey> copied = HashSetFactory.make();

    private ElementMirrorOperator(
        CGNode node,
        int pc,
        PointerKey datasetKey,
        Set<InstanceKey> zipDatasets,
        PointerKey target,
        List<Object> path,
        Set<InstanceKey> ancestors,
        boolean zip) {
      this(node, pc, datasetKey, zipDatasets, target, path, ancestors, zip, false);
    }

    private ElementMirrorOperator(
        CGNode node,
        int pc,
        PointerKey datasetKey,
        Set<InstanceKey> zipDatasets,
        PointerKey target,
        List<Object> path,
        Set<InstanceKey> ancestors,
        boolean zip,
        boolean shareLeaves) {
      this(node, pc, datasetKey, zipDatasets, target, path, ancestors, zip, shareLeaves, false);
    }

    private ElementMirrorOperator(
        CGNode node,
        int pc,
        PointerKey datasetKey,
        Set<InstanceKey> zipDatasets,
        PointerKey target,
        List<Object> path,
        Set<InstanceKey> ancestors,
        boolean zip,
        boolean shareLeaves,
        boolean join) {
      this.node = node;
      this.pc = pc;
      this.datasetKey = datasetKey;
      this.zipDatasets = zipDatasets;
      this.target = target;
      this.path = path;
      this.ancestors = ancestors;
      this.zip = zip;
      this.shareLeaves = shareLeaves;
      this.join = join;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> copy(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    private void copy(InstanceKey source) {
      if (!copied.add(source)) return;
      // A None member is no tensor and has no members, so the element holds it as it is.
      if (isNoneConstant(source)) {
        getSystem().newConstraint(target, source);
        return;
      }
      IClassHierarchy cha = getClassHierarchy();
      InstanceKey original = source;
      while (original instanceof ElementMirrorKey copy) original = copy.getSource();
      InstanceKey root = original;
      // Past the recorded length, or where the path returns to a structure it already copies, the
      // copy stops: the key is a leaf standing for the unknown rest.
      boolean beyond = path.size() > MAX_PATH || ancestors.contains(original);
      if (zip && !beyond && isZippedDataset(source.concreteType())) {
        zipDataset(source);
        return;
      }
      if (join && !beyond) {
        joinDatasets(source, root);
        return;
      }
      // A list a function with result types returns is a structure of its results, as a tuple is:
      // a dataset's element built from one holds each result as a component, which `padded_batch`
      // pads by position (wala/ML#1467).
      boolean structure =
          !beyond
              && (isStructure(source.concreteType())
                  || original instanceof FunctionResultKey result && result.isList());
      if (!structure && shareLeaves) {
        getSystem().newConstraint(target, source);
        return;
      }
      IClass type = structure ? source.concreteType() : cha.lookupClass(elementLeafType);
      if (type == null) return;
      // A copy is identified by the object it ultimately copies, not by the copy it was made from:
      // a dataset that feeds its own element back, such as a `batch` in a loop over its own
      // result, would otherwise copy its copies without end. A copy's types are read from its
      // dataset and path, which this does not change.
      // A leaf within the recorded length is keyed by its path as well, so a key the structure
      // holds at several paths, as a tuple of one dtype object twice, is a member at each.
      ElementMirrorKey mirror =
          new ElementMirrorKey(
              node,
              NewSiteReference.make(pc, type.getReference()),
              type,
              root,
              datasetKey,
              !structure,
              structure || beyond ? null : path);
      if (beyond) elementMirrorCutoffs.add(mirror);
      else elementMirrorPaths.computeIfAbsent(mirror, k -> HashSetFactory.make()).add(path);
      getSystem().newConstraint(target, mirror);
      if (!structure) return;
      if (type.getReference().equals(NAMED_TUPLE_INSTANCE)) copyNamedTupleNames(root, mirror);
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Object> names = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name))
                              return;
                            Object value = name.getValue();
                            // A tuple's fields are named by integers, a dict's by strings. The
                            // path keeps the value itself, so a dict's key "0" stays a key where
                            // the field it names is the one a tuple's position 0 names.
                            if (!(value instanceof String) && !(value instanceof Number)) return;
                            Object element = mirrorPathElement(value);
                            if (!names.add(element)) return;
                            IField f = resolveRootField(cha, value.toString());
                            if (f == null) return;
                            getSystem()
                                .newConstraint(factory.getPointerKeyForObjectCatalog(mirror), name);
                            List<Object> next = new ArrayList<>(path);
                            next.add(element);
                            Set<InstanceKey> above = HashSetFactory.make(ancestors);
                            above.add(root);
                            getSystem()
                                .newSideEffect(
                                    new ElementMirrorOperator(
                                        node,
                                        pc,
                                        datasetKey,
                                        zipDatasets,
                                        factory.getPointerKeyForInstanceField(mirror, f),
                                        List.copyOf(next),
                                        Set.copyOf(above),
                                        zip,
                                        shareLeaves),
                                    factory.getPointerKeyForInstanceField(source, f));
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return mirror.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "element mirror fields of " + source;
                }
              },
              factory.getPointerKeyForObjectCatalog(source));
    }

    /**
     * An element of a path (wala/ML#1198): a string is a dict's key, and an integral number in
     * {@code int} range a tuple's position. Any other number, a dict's key like {@code 1.5}, is
     * kept as its text.
     *
     * @param value A catalogued field's value, a string or a number.
     * @return The key or the position.
     */
    private static Object mirrorPathElement(Object value) {
      if (value instanceof String) return value;
      if ((value instanceof Integer
              || value instanceof Long
              || value instanceof Short
              || value instanceof Byte)
          && ((Number) value).longValue() == ((Number) value).intValue())
        return ((Number) value).intValue();
      return value.toString();
    }

    /**
     * Copies the element of each dataset a joined sequence holds into this copy's target, at its
     * path, so the target is any one of their elements (wala/ML#1215). A member that is no dataset
     * is copied as a zip's structure copies it.
     *
     * @param sequence The sequence, a list or a tuple of datasets.
     * @param root The object the sequence ultimately copies.
     */
    private void joinDatasets(InstanceKey sequence, InstanceKey root) {
      IClassHierarchy cha = getClassHierarchy();
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      Set<InstanceKey> above = HashSetFactory.make(ancestors);
      above.add(root);
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Object> names = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name))
                              return;
                            Object value = name.getValue();
                            if (!(value instanceof Number) || !names.add(value)) return;
                            IField f = resolveRootField(cha, value.toString());
                            if (f == null) return;
                            getSystem()
                                .newSideEffect(
                                    new ElementMirrorOperator(
                                        node,
                                        pc,
                                        datasetKey,
                                        zipDatasets,
                                        target,
                                        path,
                                        Set.copyOf(above),
                                        true,
                                        shareLeaves),
                                    factory.getPointerKeyForInstanceField(sequence, f));
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return sequence.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "element join of " + sequence;
                }
              },
              factory.getPointerKeyForObjectCatalog(sequence));
    }

    /**
     * Whether a zip's structure holds a dataset here, which the zip's element replaces by that
     * dataset's element (wala/ML#164).
     *
     * @param type The class of a key the structure holds.
     * @return {@code true} iff it is one of the dataset classes.
     */
    private boolean isZippedDataset(IClass type) {
      IClassHierarchy cha = getClassHierarchy();
      for (TypeReference datasetType : elementZipDatasetTypes) {
        IClass dataset = cha.lookupClass(datasetType);
        if (dataset != null && cha.isSubclassOf(type, dataset)) return true;
      }
      return false;
    }

    /**
     * Copies a zipped dataset's element where the zip's structure holds the dataset, at the same
     * path, and passes the dataset's marker that its element is not mirrored to the zip's dataset
     * (wala/ML#164).
     *
     * @param zipped The zipped dataset.
     */
    private void zipDataset(InstanceKey zipped) {
      IClassHierarchy cha = getClassHierarchy();
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField element = resolveRootField(cha, elementZipElementField);
      if (element != null)
        getSystem()
            .newSideEffect(
                new ElementMirrorOperator(
                    node, pc, datasetKey, null, target, path, ancestors, false),
                factory.getPointerKeyForInstanceField(zipped, element));
      // The zip's dataset is a summary's allocation, so its keys are known here; were it not, the
      // marker would not pass, and a zipped dataset whose element is not copied would read as ⊥.
      IField legacy = resolveRootField(cha, elementZipLegacyField);
      if (legacy == null || zipDatasets == null) return;
      for (InstanceKey dataset : zipDatasets)
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(dataset, legacy),
                assignOperator,
                factory.getPointerKeyForInstanceField(zipped, legacy));
    }

    private boolean isStructure(IClass type) {
      IClassHierarchy cha = getClassHierarchy();
      for (TypeReference structure : elementStructureTypes) {
        IClass c = cha.lookupClass(structure);
        if (c != null && cha.isSubclassOf(type, c)) return true;
      }
      return false;
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + target.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ElementMirrorOperator other
          && node.equals(other.node)
          && pc == other.pc
          && target.equals(other.target)
          && path.equals(other.path)
          && ancestors.equals(other.ancestors)
          && zip == other.zip
          && shareLeaves == other.shareLeaves
          && join == other.join;
    }

    @Override
    public String toString() {
      return "element mirror at " + pc + " into " + target + " at " + path;
    }
  }

  /** The name of the method a subscript of an instance calls. */
  private static final String SUBSCRIPT_METHOD_NAME = "__getitem__";

  /** The methods already made by {@link #subscriptCall}, by the calling method and the read. */
  private final Map<Pair<IMethod, Integer>, IMethod> subscriptCalls = HashMapFactory.make();

  /**
   * The constructors already scanned by {@link #holdsSubscriptMethod}, each with whether it gives
   * its instance a {@code __getitem__}.
   */
  private final Map<IMethod, Boolean> subscriptMethodHolders = HashMapFactory.make();

  /**
   * The method that stands for the call a subscript makes (wala/ML#1306): its second parameter is
   * the subscripted instance and its third the key, and it calls the instance's {@code __getitem__}
   * with the key and returns what the call returns. The call is an invoke instruction of the
   * method's own body, so it is resolved, and given its context, as a call the program writes is.
   *
   * @param caller The method that holds the subscript.
   * @param pc The index of the subscript's read in the method.
   * @return The method, one for each read.
   */
  private IMethod subscriptCall(IMethod caller, int pc) {
    return subscriptCalls.computeIfAbsent(
        Pair.make(caller, pc),
        k -> {
          MethodReference ref =
              MethodReference.findOrCreate(
                  PythonTypes.CodeBody,
                  Atom.findOrCreateUnicodeAtom(
                      SUBSCRIPT_METHOD_NAME + "@" + pc + " of " + caller.getSignature()),
                  AstMethodReference.fnDesc);
          PythonSummary body = new PythonSummary(ref, 3);
          int method = 4;
          int result = 5;
          int exception = 6;
          body.addStatement(
              PythonLanguage.Python.instructionFactory()
                  .GetInstruction(
                      0,
                      method,
                      2,
                      FieldReference.findOrCreate(
                          PythonTypes.Root,
                          Atom.findOrCreateUnicodeAtom(SUBSCRIPT_METHOD_NAME),
                          PythonTypes.Root)));
          @SuppressWarnings({"unchecked", "rawtypes"})
          Pair<String, Integer>[] keywords = new Pair[0];
          body.addStatement(
              new PythonInvokeInstruction(
                  1,
                  result,
                  exception,
                  new DynamicCallSiteReference(PythonTypes.CodeBody, 1),
                  new int[] {method, 3},
                  keywords));
          body.addStatement(
              PythonLanguage.Python.instructionFactory().ReturnInstruction(2, result, false));
          return new PythonSummarizedFunction(
              ref, body, getClassHierarchy().lookupClass(PythonTypes.CodeBody));
        });
  }

  /**
   * Whether an object is a dictionary: one of the {@code dict} class or of a subclass, or an
   * instance of a program class that extends {@code dict} (wala/ML#1500). A program class's
   * synthesized constructor allocates its instance as an {@code object}, so such an instance's
   * class is the constructor's.
   *
   * @param instance The object.
   * @param dict The {@code dict} class.
   * @return {@code true} iff the object is a dictionary.
   */
  private boolean isDictionary(InstanceKey instance, IClass dict) {
    IClassHierarchy cha = getClassHierarchy();
    if (cha.isSubclassOf(instance.concreteType(), dict)) return true;
    // An object with no allocation behind it is no instance of a program class (wala/ML#1448).
    AllocationSiteInNode site =
        com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode(instance);
    return site != null
        && site.getNode().getMethod() instanceof PythonConstructorFunction constructor
        && cha.isSubclassOf(constructor.getDeclaringClass(), dict);
  }

  /** The names each synthesized constructor stores on its instance; see {@link #attributeNames}. */
  private final Map<IMethod, Set<String>> constructorAttributeNames = HashMapFactory.make();

  /**
   * The names an object's synthesized constructor stores on it: its class's methods and attributes,
   * which are not entries of a dictionary its class extends (wala/ML#1500). A dictionary's entries
   * and an instance's attributes share its fields in the model, so a reader of the entries, such as
   * {@code values()}, leaves these out. Empty for any other object, whose fields are all it holds,
   * such as a named tuple's, which its constructor stores too (wala/ML#579).
   *
   * @param instance The object.
   * @return The names.
   */
  Set<String> attributeNames(InstanceKey instance) {
    AllocationSiteInNode site =
        com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode(instance);
    IClass dict = getClassHierarchy().lookupClass(PythonTypes.dict);
    if (site == null
        || dict == null
        || !(site.getNode().getMethod() instanceof PythonConstructorFunction constructor)
        || !getClassHierarchy().isSubclassOf(constructor.getDeclaringClass(), dict))
      return Collections.emptySet();
    return constructorAttributeNames.computeIfAbsent(
        site.getNode().getMethod(),
        method ->
            Set.copyOf(
                Arrays.stream(site.getNode().getIR().getInstructions())
                    .filter(s -> s instanceof SSAPutInstruction)
                    .map(s -> ((SSAPutInstruction) s).getDeclaredField().getName().toString())
                    .toList()));
  }

  /**
   * An assignment of a catalog that leaves out some names, those an object's constructor stores on
   * it rather than entries of the dictionary it is (wala/ML#1500); see {@link #attributeNames}.
   * Equal for the same names.
   */
  private final class ExcludingNamesOperator extends UnaryOperator<PointsToSetVariable> {
    private final Set<String> names;

    private ExcludingNamesOperator(Set<String> names) {
      this.names = names;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      MutableIntSet kept = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                if (!(getSystem().getInstanceKey(i) instanceof ConstantKey<?> name)
                    || !(name.getValue() instanceof String value)
                    || !names.contains(value)) kept.add(i);
              });
      return lhs.addAll(kept) ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return names.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ExcludingNamesOperator other && names.equals(other.names);
    }

    @Override
    public String toString() {
      return "catalog without " + names;
    }
  }

  /**
   * Whether an object was allocated by a constructor that gives its instance a {@code __getitem__}.
   * A constructor gives its instance each method its class declares or inherits, and the other
   * objects it allocates are the methods themselves, which no program subscripts.
   *
   * @param instance The object.
   * @return {@code true} iff a constructor that stores a {@code __getitem__} allocated it.
   */
  private boolean holdsSubscriptMethod(InstanceKey instance) {
    // An object with no allocation behind it, such as a builtin function, holds no method rather
    // than throws: the operator runs while the call graph is built, so a throw here aborts the
    // analysis (wala/ML#1448).
    AllocationSiteInNode site =
        com.ibm.wala.cast.python.util.Util.findAllocationSiteInNode(instance);
    if (site == null || !(site.getNode().getMethod() instanceof PythonConstructorFunction))
      return false;
    return subscriptMethodHolders.computeIfAbsent(
        site.getNode().getMethod(),
        constructor ->
            Arrays.stream(site.getNode().getIR().getInstructions())
                .anyMatch(
                    s ->
                        s instanceof SSAPutInstruction put
                            && put.getDeclaredField()
                                .getName()
                                .toString()
                                .equals(SUBSCRIPT_METHOD_NAME)));
  }

  /**
   * Calls the {@code __getitem__} of each receiver of a subscript that holds one (wala/ML#1306),
   * through the read's {@link #subscriptCall} method. The method's node has the context of the node
   * that holds the subscript, so there is one for each node that reads, and the edge to it is at a
   * call site of the read's own index, where the caller has no invoke instruction. The receiver and
   * the key are bound to the method's parameters and its returned value to the read's result. A
   * receiver that holds no {@code __getitem__} adds nothing. Equal for the same read, so the
   * propagation system keeps one per read.
   */
  public final class SubscriptCallOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final int result;
    private final int member;
    private final InstanceKey[] constantMember;

    private SubscriptCallOperator(
        CGNode node, int pc, int result, int member, InstanceKey[] constantMember) {
      this.node = node;
      this.pc = pc;
      this.result = result;
      this.member = member;
      this.constantMember = constantMember;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> call(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Calls a receiver's {@code __getitem__}, if it holds one.
     *
     * @param receiver A key the read's receiver may be.
     */
    private void call(InstanceKey receiver) {
      if (!holdsSubscriptMethod(receiver)) return;
      CGNode callee;
      try {
        callee =
            getCallGraph().findOrCreateNode(subscriptCall(node.getMethod(), pc), node.getContext());
      } catch (CancelException e) {
        throw new CancelRuntimeException(e);
      }
      node.addTarget(new DynamicCallSiteReference(PythonTypes.CodeBody, pc), callee);
      // A node that has been visited is skipped when the discovered nodes are next visited.
      markDiscovered(callee);
      getSystem().newConstraint(getPointerKeyForLocal(callee, 2), receiver);
      PointerKey key = getPointerKeyForLocal(callee, 3);
      if (constantMember != null)
        for (InstanceKey constant : constantMember) getSystem().newConstraint(key, constant);
      else getSystem().newConstraint(key, assignOperator, getPointerKeyForLocal(node, member));
      getSystem()
          .newConstraint(
              getPointerKeyForLocal(node, result),
              assignOperator,
              getPointerKeyForReturnValue(callee));
      getSystem()
          .newConstraint(
              getTrainingContextKey(callee), assignOperator, getTrainingContextKey(node));
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof SubscriptCallOperator other && node.equals(other.node) && pc == other.pc;
    }

    @Override
    public String toString() {
      return "subscript call at " + pc + " in " + node;
    }
  }

  /**
   * Starts the description of the structure each receiver of a describing attribute's read holds
   * (wala/ML#1280); see {@link DescriptorAttribute}. A receiver of none of the attribute's classes
   * adds nothing. Equal for the same read, so the propagation system keeps one per read.
   */
  public final class DescriptorReadOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final DescriptorAttribute attribute;

    private DescriptorReadOperator(
        CGNode node, int pc, PointerKey resultKey, DescriptorAttribute attribute) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.attribute = attribute;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue().foreach(i -> describe(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Describes the structure a receiver holds at each of the attribute's sources, if the receiver
     * is of one of the attribute's classes. A gated source is read once its gate holds a value.
     *
     * @param receiver A key the read's receiver may be.
     */
    private void describe(InstanceKey receiver) {
      if (!isOneOf(receiver.concreteType(), attribute.receivers())) return;
      for (DescriptorSource source : attribute.sources())
        if (source.gate() == null) follow(receiver, receiver, source, 0);
        else {
          IField gate = resolveRootField(getClassHierarchy(), source.gate());
          if (gate == null) continue;
          PointerKey key = getPointerKeyForInstanceField(receiver, gate);
          if (key != null) getSystem().newSideEffect(new SourceStep(receiver, source, -1), key);
        }
    }

    /**
     * Reads one field of a source's path off a key that holds it: the last field holds the
     * structure, which is copied into the read's result, and any other holds the keys the next
     * field is read off.
     *
     * @param holder The key the field is read off, the receiver for the first field.
     * @param receiver The receiver.
     * @param source The source.
     * @param index The field's position in the source's path.
     */
    private void follow(
        InstanceKey holder, InstanceKey receiver, DescriptorSource source, int index) {
      IField field = resolveRootField(getClassHierarchy(), source.path().get(index));
      if (field == null) return;
      PointerKey key = getPointerKeyForInstanceField(holder, field);
      if (key == null) return;
      if (index < source.path().size() - 1)
        getSystem().newSideEffect(new SourceStep(receiver, source, index), key);
      else
        getSystem()
            .newSideEffect(
                new DescriptorCopyOperator(
                    node,
                    pc,
                    resultKey,
                    attribute,
                    source.located() ? receiver : null,
                    source.located() ? List.of() : null),
                key);
    }

    /**
     * A step toward a receiver's source: on the gate, at position -1, it starts the source's path
     * once the gate holds a value, and on a field of the path it reads the next field off each key
     * the field holds. Equal for the same read, receiver, source and position, so the propagation
     * system keeps one per field it is on.
     */
    private final class SourceStep extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey receiver;
      private final DescriptorSource source;
      private final int index;

      private SourceStep(InstanceKey receiver, DescriptorSource source, int index) {
        this.receiver = receiver;
        this.source = source;
        this.index = index;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        if (rhs.getValue() == null || rhs.getValue().isEmpty()) return NOT_CHANGED;
        if (index < 0) follow(receiver, receiver, source, 0);
        else
          rhs.getValue()
              .foreach(i -> follow(getSystem().getInstanceKey(i), receiver, source, index + 1));
        return NOT_CHANGED;
      }

      private DescriptorReadOperator read() {
        return DescriptorReadOperator.this;
      }

      @Override
      public int hashCode() {
        return ((DescriptorReadOperator.this.hashCode() * 31 + receiver.hashCode()) * 31
                    + source.hashCode())
                * 31
            + index;
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof SourceStep other
            && read().equals(other.read())
            && receiver.equals(other.receiver)
            && source.equals(other.source)
            && index == other.index;
      }

      @Override
      public String toString() {
        return "descriptor source step " + index + " of " + source + " for " + receiver;
      }
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + resultKey.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DescriptorReadOperator other
          && node.equals(other.node)
          && pc == other.pc
          && resultKey.equals(other.resultKey)
          && attribute.equals(other.attribute);
    }

    @Override
    public String toString() {
      return "descriptor read at " + pc + " in " + node;
    }
  }

  /**
   * Copies the keys of a described structure into a target (wala/ML#1280); see {@link
   * DescriptorAttribute}. A key of a structure class is copied as a {@link DescriptorKey} of its
   * class, whose fields copy the key's catalogued fields as they arrive; any other key is copied as
   * a descriptor, a key of the descriptor class that describes it. A {@code None} is held as it is.
   * A copy is keyed by the read and the key it copies, so a structure that holds itself is copied
   * once. The catalog is order-free, so a member written into a structure after the read is
   * described too, an over-approximation. Equal for the same read and target, and for a located
   * source ({@link DescriptorSource#located}) the same receiver and path.
   *
   * <p>A copy from a located source is keyed by the read, the receiver, the path and the copy's
   * class in place of the key it copies (wala/ML#1300), so the keys a structure holds at one path
   * share a copy: the structures of one class there are one structure with the fields of each, and
   * the other values one descriptor. A path is recorded up to the length an element mirror records,
   * so a structure that holds itself is copied at finitely many paths, and a copy past that length
   * has no path and is keyed by the key it copies.
   */
  private final class DescriptorCopyOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey target;
    private final DescriptorAttribute attribute;
    private final InstanceKey receiver;
    private final List<Object> path;
    private final Set<InstanceKey> copied = HashSetFactory.make();

    /**
     * @param node The node of the read.
     * @param pc The read's instruction index.
     * @param target Where the copies go.
     * @param attribute The attribute read.
     * @param receiver The receiver for a located source, or {@code null}.
     * @param path The path of what the operator copies in the receiver's structure, or {@code null}
     *     for a source that is not located and past the length a path records.
     */
    private DescriptorCopyOperator(
        CGNode node,
        int pc,
        PointerKey target,
        DescriptorAttribute attribute,
        InstanceKey receiver,
        List<Object> path) {
      this.node = node;
      this.pc = pc;
      this.target = target;
      this.attribute = attribute;
      this.receiver = receiver;
      this.path = path;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> copy(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    private void copy(InstanceKey source) {
      if (!copied.add(source)) return;
      if (isNoneConstant(source)) {
        getSystem().newConstraint(target, source);
        return;
      }
      IClassHierarchy cha = getClassHierarchy();
      boolean structure = isOneOf(source.concreteType(), attribute.structures());
      IClass type = structure ? source.concreteType() : cha.lookupClass(attribute.descriptor());
      if (type == null) return;
      // A copy with a path is read from the receiver at the path, whatever key it copies, so the
      // keys at one path share a copy of each class.
      DescriptorKey copy =
          new DescriptorKey(
              node,
              NewSiteReference.make(pc, type.getReference()),
              type,
              receiver != null && path != null ? null : source,
              !structure,
              receiver,
              path);
      logger.fine(() -> "Describing " + source + " as " + copy + " at " + pc + " in " + node + ".");
      getSystem().newConstraint(target, copy);
      if (!structure) return;
      if (type.getReference().equals(NAMED_TUPLE_INSTANCE)) {
        // A namedtuple's names are kept by the instance, which a mirrored element copies.
        InstanceKey instance = source;
        while (instance instanceof ElementMirrorKey mirror) instance = mirror.getSource();
        copyNamedTupleNames(instance, copy);
      }
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newSideEffect(
              new UnaryOperator<PointsToSetVariable>() {
                private final Set<Object> names = HashSetFactory.make();

                @Override
                public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                  if (catalog.getValue() == null) return NOT_CHANGED;
                  catalog
                      .getValue()
                      .foreach(
                          c -> {
                            if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name))
                              return;
                            Object value = name.getValue();
                            // A tuple's fields are named by integers, a dict's by strings.
                            if (!(value instanceof String) && !(value instanceof Number)) return;
                            if (!names.add(value)) return;
                            IField f = resolveRootField(cha, value.toString());
                            if (f == null) return;
                            getSystem()
                                .newConstraint(factory.getPointerKeyForObjectCatalog(copy), name);
                            List<Object> next = null;
                            if (path != null && path.size() < ElementMirrorOperator.MAX_PATH) {
                              next = new ArrayList<>(path);
                              next.add(ElementMirrorOperator.mirrorPathElement(value));
                            }
                            getSystem()
                                .newSideEffect(
                                    new DescriptorCopyOperator(
                                        node,
                                        pc,
                                        factory.getPointerKeyForInstanceField(copy, f),
                                        attribute,
                                        receiver,
                                        next),
                                    factory.getPointerKeyForInstanceField(source, f));
                          });
                  return NOT_CHANGED;
                }

                @Override
                public int hashCode() {
                  return copy.hashCode();
                }

                @Override
                public boolean equals(Object o) {
                  return this == o;
                }

                @Override
                public String toString() {
                  return "descriptor fields of " + source;
                }
              },
              factory.getPointerKeyForObjectCatalog(source));
    }

    @Override
    public int hashCode() {
      return (((node.hashCode() * 31 + pc) * 31 + target.hashCode()) * 31
                  + Objects.hashCode(receiver))
              * 31
          + Objects.hashCode(path);
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DescriptorCopyOperator other
          && node.equals(other.node)
          && pc == other.pc
          && target.equals(other.target)
          && attribute.equals(other.attribute)
          && Objects.equals(receiver, other.receiver)
          && Objects.equals(path, other.path);
    }

    @Override
    public String toString() {
      return "descriptor copy at " + pc + " into " + target;
    }
  }

  /**
   * Whether a class is, or is a subclass of, one of the named classes.
   *
   * @param type A key's class, or {@code null}.
   * @param named The named classes.
   * @return {@code true} iff it is.
   */
  private boolean isOneOf(IClass type, Set<TypeReference> named) {
    if (type == null) return false;
    IClassHierarchy cha = getClassHierarchy();
    for (TypeReference reference : named) {
      IClass c = cha.lookupClass(reference);
      if (c != null && cha.isSubclassOf(type, c)) return true;
    }
    return false;
  }

  /**
   * Records a namedtuple instance's field name at a position, and makes the field readable by that
   * name on each copy of the instance in a dataset's element (wala/ML#1210).
   *
   * @param instance The namedtuple instance.
   * @param index The position.
   * @param name The field's name.
   */
  private void nameNamedTupleField(InstanceKey instance, int index, String name) {
    if (!namedTupleFieldNames
        .computeIfAbsent(instance, k -> HashMapFactory.make())
        .computeIfAbsent(index, k -> HashSetFactory.make())
        .add(name)) return;
    for (InstanceKey copy : List.copyOf(namedTupleCopies.getOrDefault(instance, Set.of())))
      nameNamedTupleCopyField(copy, index, name);
  }

  /**
   * Makes a namedtuple copy's field readable by a name ({@link #aliasNamedTupleField}). A
   * description that records no key it copies ({@link DescriptorKey#getDescribed}) is the instance
   * its own copies are made of ({@link #copiedInstance}), so it keeps the name as an instance does.
   *
   * @param copy The copy.
   * @param index The position.
   * @param name The field's name.
   */
  private void nameNamedTupleCopyField(InstanceKey copy, int index, String name) {
    aliasNamedTupleField(copy, index, name);
    if (copy instanceof DescriptorKey descriptor && descriptor.getDescribed() == null)
      nameNamedTupleField(copy, index, name);
  }

  /**
   * The instance a copy of a structure ultimately copies: a mirrored element's source, what a
   * description describes and what a rebuilt structure copies, through however many copies. A
   * description that records no key it copies ({@link DescriptorKey#getDescribed}) is the instance
   * itself.
   *
   * @param key A key that may be a copy.
   * @return The key no copy was made of.
   */
  private static InstanceKey copiedInstance(InstanceKey key) {
    while (true) {
      if (key instanceof ElementMirrorKey mirror) key = mirror.getSource();
      else if (key instanceof DescriptorKey descriptor && descriptor.getDescribed() != null)
        key = descriptor.getDescribed();
      else if (key instanceof RebuiltStructureKey rebuilt) key = rebuilt.getSource();
      else return key;
    }
  }

  /**
   * Makes a copy of a namedtuple instance in a dataset's element readable by the instance's field
   * names, as its positions are (wala/ML#1210): the copy walks the instance's catalog, which names
   * its positions alone. Names that arrive later are added as they do.
   *
   * @param instance The namedtuple instance the copy copies.
   * @param copy The copy.
   */
  private void copyNamedTupleNames(InstanceKey instance, InstanceKey copy) {
    if (!namedTupleCopies.computeIfAbsent(instance, k -> HashSetFactory.make()).add(copy)) return;
    for (Map.Entry<Integer, Set<String>> names :
        List.copyOf(namedTupleFieldNames.getOrDefault(instance, Map.of()).entrySet()))
      for (String name : List.copyOf(names.getValue()))
        nameNamedTupleCopyField(copy, names.getKey(), name);
  }

  /**
   * Makes a namedtuple copy's field named {@code name} hold what its position {@code index} does.
   *
   * @param copy The copy.
   * @param index The position.
   * @param name The field's name.
   */
  private void aliasNamedTupleField(InstanceKey copy, int index, String name) {
    IClassHierarchy cha = getClassHierarchy();
    IField named = resolveRootField(cha, name);
    IField numbered = resolveRootField(cha, Integer.toString(index));
    if (named == null || numbered == null) return;
    getSystem()
        .newConstraint(
            getPointerKeyForInstanceField(copy, named),
            assignOperator,
            getPointerKeyForInstanceField(copy, numbered));
  }

  /**
   * Constructs a {@code collections.namedtuple} instance (<a
   * href="https://github.com/wala/ML/issues/1031">wala/ML#1031</a>) at a call whose callee is a
   * namedtuple type: an instance allocated at the call, each positional argument bound to the field
   * the type names at its position and to that position, and each keyword argument to its own field
   * and to its name's position. The type keeps its field names on {@code _fields}, as the {@code
   * namedtuple} summary stores them: a sequence of name strings, or one string of names separated
   * by commas or spaces. Names that have not reached that field yet bind when they arrive.
   * Positions from a starred argument on are not bound, since the elements it spreads are not read
   * here. Equal for the same call, so the propagation system keeps one per call site.
   */
  public final class NamedTupleOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final Object[] positionalArguments;
    private final Map<String, Object> keywordArguments;
    private final Set<InstanceKey> constructed = HashSetFactory.make();

    private NamedTupleOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        Object[] positionalArguments,
        Map<String, Object> keywordArguments) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.positionalArguments = positionalArguments;
      this.keywordArguments = keywordArguments;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue().foreach(i -> construct(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Constructs an instance if a key the callee may be is a namedtuple type.
     *
     * @param type A key the callee may be.
     */
    void construct(InstanceKey type) {
      if (!type.concreteType().getReference().equals(NAMED_TUPLE_TYPE) || !constructed.add(type))
        return;
      InstanceKey instance =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, NAMED_TUPLE_INSTANCE));
      if (instance == null) return;
      getSystem().newConstraint(resultKey, instance);
      IField fields = resolveRootField(getClassHierarchy(), "_fields");
      if (fields == null) return;
      PointerKey fieldsKey = getPointerKeyForInstanceField(type, fields);
      NamesOperator names = new NamesOperator(instance);
      // A keyword argument names its field itself; its position waits for the type's names.
      for (Map.Entry<String, Object> keyword : keywordArguments.entrySet())
        names.bindField(
            instance, resolveRootField(getClassHierarchy(), keyword.getKey()), keyword.getValue());
      getSystem().newSideEffect(names, fieldsKey);
    }

    /** Binds the arguments to an instance as the type's field names arrive. */
    private final class NamesOperator extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey instance;
      private final Set<InstanceKey> read = HashSetFactory.make();

      private NamesOperator(InstanceKey instance) {
        this.instance = instance;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        if (rhs.getValue() != null)
          rhs.getValue().foreach(i -> readNames(getSystem().getInstanceKey(i)));
        return NOT_CHANGED;
      }

      private void readNames(InstanceKey fieldNames) {
        if (!read.add(fieldNames)) return;
        if (fieldNames instanceof ConstantKey<?> constant
            && constant.getValue() instanceof String text) {
          List<String> names = new ArrayList<>();
          for (String name : text.split("[,\\s]+")) if (!name.isEmpty()) names.add(name);
          bind(names);
          return;
        }
        // A sequence of names: each position's name, which may arrive after this read. A
        // namedtuple names few fields; positions past the bound bind nothing.
        IClassHierarchy cha = getClassHierarchy();
        for (int i = 0; i < MAX_NAMED_TUPLE_FIELDS; i++) {
          IField position = resolveRootField(cha, Integer.toString(i));
          if (position == null) continue;
          PointerKey positionKey = getPointerKeyForInstanceField(fieldNames, position);
          // Names that may be `None`, as a defaulted `names=None` reads, have no fields to read.
          if (positionKey == null) continue;
          final int index = i;
          getSystem()
              .newSideEffect(
                  new UnaryOperator<PointsToSetVariable>() {
                    @Override
                    public byte evaluate(PointsToSetVariable l, PointsToSetVariable r) {
                      if (r.getValue() != null)
                        r.getValue()
                            .foreach(
                                k -> {
                                  if (getSystem().getInstanceKey(k) instanceof ConstantKey<?> name
                                      && name.getValue() instanceof String text)
                                    bindName(index, text);
                                });
                      return NOT_CHANGED;
                    }

                    @Override
                    public int hashCode() {
                      return instance.hashCode() * 31 + index;
                    }

                    @Override
                    public boolean equals(Object o) {
                      return this == o;
                    }

                    @Override
                    public String toString() {
                      return "namedtuple field name " + index + " of " + instance;
                    }
                  },
                  positionKey);
        }
      }

      private void bind(List<String> names) {
        for (int i = 0; i < names.size(); i++) bindName(i, names.get(i));
      }

      /** Binds the argument for the field at a position, named {@code name}. */
      private void bindName(int index, String name) {
        Object argument =
            index < positionalArguments.length
                ? positionalArguments[index]
                : keywordArguments.get(name);
        if (argument == null) return;
        IClassHierarchy cha = getClassHierarchy();
        IField named = resolveRootField(cha, name);
        IField numbered = resolveRootField(cha, Integer.toString(index));
        AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
        getSystem()
            .newConstraint(
                factory.getPointerKeyForObjectCatalog(instance),
                getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(index), index));
        bindField(instance, named, argument);
        bindField(instance, numbered, argument);
        nameNamedTupleField(instance, index, name);
      }

      /** Binds an argument's value to a field of the instance. */
      private void bindField(InstanceKey instance, IField field, Object argument) {
        if (field == null || argument == null) return;
        PointerKey target = getPointerKeyForInstanceField(instance, field);
        if (argument instanceof InstanceKey[] keys)
          for (InstanceKey key : keys) getSystem().newConstraint(target, key);
        else getSystem().newConstraint(target, assignOperator, (PointerKey) argument);
      }

      @Override
      public int hashCode() {
        return instance.hashCode();
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof NamesOperator other && other.instance.equals(instance);
      }

      @Override
      public String toString() {
        return "namedtuple field names of " + instance;
      }
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof NamedTupleOperator other && other.node.equals(node) && other.pc == pc;
    }

    @Override
    public String toString() {
      return "namedtuple construction at " + node + "@" + pc;
    }
  }

  /**
   * Reads or writes a dictionary through one of its methods as the receiver's keys arrive; see
   * {@code PythonConstraintVisitor#processDictMethod} (wala/ML#997). Equal for the same call, so
   * the propagation system keeps one per call site.
   */
  public final class DictMethodOperator extends UnaryOperator<PointsToSetVariable> {
    public enum Kind {
      FIELD,
      ANY_FIELD,
      ITEMS,
      VALUES,
      UPDATE,
      COPY
    }

    private final CGNode node;
    private final int pc;
    private final Kind kind;
    private final String key;
    private final PointerKey resultKey;
    private final InstanceKey[] argumentKeys;
    private final PointerKey argumentKey;
    private final Set<InstanceKey> read = HashSetFactory.make();
    private boolean argumentFlowed;

    private DictMethodOperator(
        CGNode node,
        int pc,
        Kind kind,
        String key,
        PointerKey resultKey,
        InstanceKey[] argumentKeys,
        PointerKey argumentKey) {
      this.node = node;
      this.pc = pc;
      this.kind = kind;
      this.key = key;
      this.resultKey = resultKey;
      this.argumentKeys = argumentKeys;
      this.argumentKey = argumentKey;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      java.util.List<InstanceKey> receivers = new java.util.ArrayList<>();
      rhs.getValue().foreach(i -> receivers.add(getSystem().getInstanceKey(i)));
      apply(receivers.toArray(new InstanceKey[0]));
      return NOT_CHANGED;
    }

    /**
     * Applies the method to each dictionary the receiver may be.
     *
     * @param receivers The receiver's instance keys.
     */
    void apply(InstanceKey[] receivers) {
      if (receivers == null) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass dict = cha.lookupClass(PythonTypes.dict);
      if (dict == null) return;
      for (InstanceKey receiver : receivers) {
        if (receiver == null || !isDictionary(receiver, dict)) continue;
        if (!read.add(receiver)) continue;
        logger.fine(() -> "dict " + kind + " at " + pc + " in " + node + " on " + receiver);
        switch (kind) {
          case FIELD -> readField(receiver);
          case ANY_FIELD -> readAnyField(receiver);
          case ITEMS -> items(receiver);
          case UPDATE -> update(receiver);
          case COPY -> copy(receiver);
          case VALUES -> values(receiver);
        }
      }
    }

    /**
     * {@code d.pop(key, default)} and {@code d.get(key, default)}: the field, the values stored
     * under a key the analysis cannot read (wala/ML#1397), and the default.
     */
    private void readField(InstanceKey receiver) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField field = resolveRootField(getClassHierarchy(), key);
      if (field == null) return;
      getSystem()
          .newConstraint(
              resultKey, assignOperator, factory.getPointerKeyForInstanceField(receiver, field));
      readUnreadAndDefault(receiver);
    }

    /**
     * {@code d.pop(key, default)} and {@code d.get(key, default)} whose {@code key} is not a
     * constant string, so it may name any entry (wala/ML#1517): every field the dictionary's
     * catalogued keys name, as {@code d.values()} reads them, the values stored under a key the
     * analysis cannot read, and the default.
     */
    private void readAnyField(InstanceKey receiver) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newSideEffect(
              new DictValueCopyOperator(receiver, resultKey),
              factory.getPointerKeyForObjectCatalog(receiver));
      readUnreadAndDefault(receiver);
    }

    /**
     * The part of a read of {@code d.pop(key, default)} or {@code d.get(key, default)} that does
     * not depend on its key: the values stored under a key the analysis cannot read (wala/ML#1397),
     * and the default, once.
     */
    private void readUnreadAndDefault(InstanceKey receiver) {
      PointerKey unread = getUnreadKeyStoresKey(receiver);
      if (unread != null) getSystem().newConstraint(resultKey, assignOperator, unread);
      if (!argumentFlowed) {
        argumentFlowed = true;
        if (argumentKeys != null) {
          for (InstanceKey k : argumentKeys) if (k != null) getSystem().newConstraint(resultKey, k);
        } else if (argumentKey != null && !getSystem().isImplicit(argumentKey))
          getSystem().newConstraint(resultKey, assignOperator, argumentKey);
      }
    }

    /** {@code d.items()}: a list of one {@code (key, value)} tuple over the catalogued fields. */
    private void items(InstanceKey receiver) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      IField zero = resolveRootField(cha, "0");
      IField one = resolveRootField(cha, "1");
      if (zero == null || one == null) return;
      InstanceKey list =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, PythonTypes.list));
      InstanceKey tuple =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, PythonTypes.tuple));
      if (list == null || tuple == null) return;
      // Recorded before the tuple can reach a copy over it, and the dictionary it stands for kept
      // on
      // it, so that copy can go field by field (wala/ML#1107).
      itemsTuples.add(tuple);
      IField receiverField = resolveRootField(cha, ITEMS_RECEIVER_FIELD);
      if (receiverField != null)
        getSystem()
            .newConstraint(factory.getPointerKeyForInstanceField(tuple, receiverField), receiver);
      InstanceKey zeroKey = getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(0), 0);
      InstanceKey oneKey = getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(1), 1);
      getSystem().newConstraint(resultKey, list);
      getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(list), zeroKey);
      getSystem().newConstraint(factory.getPointerKeyForInstanceField(list, zero), tuple);
      getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(tuple), zeroKey);
      getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(tuple), oneKey);
      // The keys are the receiver's catalogued names, less an instance's attributes
      // (wala/ML#1500); the values are the fields they name.
      Set<String> attributes = attributeNames(receiver);
      getSystem()
          .newConstraint(
              factory.getPointerKeyForInstanceField(tuple, zero),
              attributes.isEmpty() ? assignOperator : new ExcludingNamesOperator(attributes),
              factory.getPointerKeyForObjectCatalog(receiver));
      getSystem()
          .newSideEffect(
              new DictValueCopyOperator(
                  receiver, factory.getPointerKeyForInstanceField(tuple, one)),
              factory.getPointerKeyForObjectCatalog(receiver));
    }

    /**
     * {@code d.values()}: a list, allocated at the call, holding every value of {@code d}, whatever
     * kind of object its key is (wala/ML#1431). The values are kept without positions, under the
     * order-free operation contents, since the order of a dictionary's keys is not modeled: every
     * index, every unpacked name and iteration read them all, and the list's length is unknown.
     */
    private void values(InstanceKey receiver) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField contents = resolveRootField(getClassHierarchy(), LIST_OPERATION_CONTENTS_FIELD);
      if (contents == null) return;
      InstanceKey list =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, PythonTypes.list));
      if (list == null) return;
      getSystem().newConstraint(resultKey, list);
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(list),
              getInstanceKeyForConstant(
                  PythonLanguage.Python.getConstantType(LIST_OPERATION_CONTENTS_FIELD),
                  LIST_OPERATION_CONTENTS_FIELD));
      getSystem()
          .newSideEffect(
              new DictValueCopyOperator(
                  receiver, factory.getPointerKeyForInstanceField(list, contents)),
              factory.getPointerKeyForObjectCatalog(receiver));
    }

    /**
     * {@code d.copy()}: a new dictionary, allocated at the call, holding each of {@code d}'s
     * catalogued fields under the same name (wala/ML#1082).
     */
    private void copy(InstanceKey receiver) {
      InstanceKey copy =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, PythonTypes.dict));
      if (copy == null) return;
      getSystem().newConstraint(resultKey, copy);
      copyDictInto(receiver, copy, pc);
    }

    /** {@code d.update(other)}: each of {@code other}'s catalogued fields into {@code d}'s. */
    private void update(InstanceKey receiver) {
      if (argumentKeys != null) for (InstanceKey other : argumentKeys) copyInto(other, receiver);
      else if (argumentKey != null && !getSystem().isImplicit(argumentKey))
        getSystem().newSideEffect(new DictArgumentOperator(receiver, pc), argumentKey);
    }

    /**
     * Flows every catalogued field of {@code other} into the field of the same name of {@code
     * receiver}, and {@code other}'s keys into {@code receiver}'s catalog.
     */
    private void copyInto(InstanceKey other, InstanceKey receiver) {
      copyDictInto(other, receiver, pc);
    }

    /** Applies {@link #copyInto} to each dictionary the update's argument may be. */
    private final class DictArgumentOperator extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey receiver;
      private final int pc;
      private final Set<InstanceKey> seen = HashSetFactory.make();

      private DictArgumentOperator(InstanceKey receiver, int pc) {
        this.receiver = receiver;
        this.pc = pc;
      }

      @Override
      public byte evaluate(PointsToSetVariable l, PointsToSetVariable r) {
        if (r.getValue() != null)
          r.getValue()
              .foreach(
                  i -> {
                    InstanceKey other = getSystem().getInstanceKey(i);
                    if (seen.add(other)) copyInto(other, receiver);
                  });
        return NOT_CHANGED;
      }

      @Override
      public int hashCode() {
        return receiver.hashCode() * 31 + pc;
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof DictArgumentOperator other
            && other.receiver.equals(receiver)
            && other.pc == pc;
      }

      @Override
      public String toString() {
        return "dict update argument at " + pc + " into " + receiver;
      }
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + kind.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DictMethodOperator other
          && other.node.equals(node)
          && other.pc == pc
          && other.kind == kind;
    }

    @Override
    public String toString() {
      return "dict " + kind + " at " + pc + " in " + node;
    }
  }

  /**
   * Adds a conditional allocation's instance to its result once the condition read may hold an
   * instance of the allocated type (wala/ML#1088), or any instance where no type is given
   * (wala/ML#1367); see {@link ConditionalAllocation}.
   */
  private static final class ConditionalAllocationOperator
      extends UnaryOperator<PointsToSetVariable> {
    private final PropagationSystem system;
    private final PointerKey result;
    private final InstanceKey instance;
    private final TypeReference type;

    private ConditionalAllocationOperator(
        PropagationSystem system, PointerKey result, InstanceKey instance, TypeReference type) {
      this.system = system;
      this.result = result;
      this.instance = instance;
      this.type = type;
    }

    @Override
    public byte evaluate(PointsToSetVariable l, PointsToSetVariable condition) {
      if (condition.getValue() == null) return NOT_CHANGED;
      boolean[] holds = {false};
      condition
          .getValue()
          .foreach(
              i -> {
                IClass klass = system.getInstanceKey(i).concreteType();
                if (type == null || (klass != null && klass.getReference().equals(type)))
                  holds[0] = true;
              });
      logger.finer(
          () ->
              "Conditional allocation of "
                  + instance
                  + ": condition holds "
                  + holds[0]
                  + " over "
                  + condition.getValue().size()
                  + " instance(s).");
      if (holds[0]) system.newConstraint(result, instance);
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return result.hashCode() * 31 + instance.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ConditionalAllocationOperator other
          && other.result.equals(result)
          && other.instance.equals(instance);
    }

    @Override
    public String toString() {
      return "conditional allocation of " + instance + " into " + result;
    }
  }

  /**
   * Flows every catalogued field of {@code other} into the field of the same name of {@code
   * receiver}, and {@code other}'s keys into {@code receiver}'s catalog (wala/ML#997).
   *
   * @param other The dictionary whose fields are copied.
   * @param receiver The object they are copied into.
   * @param pc The instruction index of the copy.
   */
  private void copyDictInto(InstanceKey other, InstanceKey receiver, int pc) {
    if (other == null || receiver == null) return;
    AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
    // An instance's attributes are not entries of the dictionary its class extends
    // (wala/ML#1500).
    Set<String> attributes = attributeNames(other);
    getSystem()
        .newConstraint(
            factory.getPointerKeyForObjectCatalog(receiver),
            attributes.isEmpty() ? assignOperator : new ExcludingNamesOperator(attributes),
            factory.getPointerKeyForObjectCatalog(other));
    getSystem()
        .newSideEffect(
            new DictFieldsOperator(other, receiver, pc),
            factory.getPointerKeyForObjectCatalog(other));
  }

  /**
   * A copy {@code copy[pair[0]] = pair[1]} over the pairs of a loop (wala/ML#1107); see {@code
   * PythonConstraintVisitor#processPairedWrite}. For each tuple the pair may be that {@code
   * d.items()} allocated, the copy goes field by field from the dictionaries the tuple stands for,
   * so each key keeps its own value. For any other pair the ordinary write is installed, once,
   * which writes every value the pair's second field may hold under every key its first may hold,
   * as before. Equal for the same write.
   */
  private final class PairedWriteOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final InstanceKey[] objectKeys;
    private final PointerKey objectKey;
    private final Runnable ordinaryWrite;
    private final Set<InstanceKey> pairs = HashSetFactory.make();
    private boolean ordinary;

    private PairedWriteOperator(
        CGNode node,
        int pc,
        InstanceKey[] objectKeys,
        PointerKey objectKey,
        Runnable ordinaryWrite) {
      this.node = node;
      this.pc = pc;
      this.objectKeys = objectKeys;
      this.objectKey = objectKey;
      this.ordinaryWrite = ordinaryWrite;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> pair(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers the copy for one key the pair may be.
     *
     * @param pair A key the pair may be.
     */
    private void pair(InstanceKey pair) {
      if (!pairs.add(pair)) return;
      if (!itemsTuples.contains(pair)) {
        if (!ordinary) {
          ordinary = true;
          logger.fine(() -> "ordinary write at " + pc + " in " + node + " for " + pair);
          ordinaryWrite.run();
        }
        return;
      }
      IField receiverField = resolveRootField(getClassHierarchy(), ITEMS_RECEIVER_FIELD);
      if (receiverField == null) return;
      logger.fine(() -> "paired write at " + pc + " in " + node + " over " + pair);
      getSystem()
          .newSideEffect(
              new ItemsReceiverOperator(),
              ((AstPointerKeyFactory) getPointerKeyFactory())
                  .getPointerKeyForInstanceField(pair, receiverField));
    }

    /** Copies each dictionary an {@code items()} tuple stands for into each object written. */
    private final class ItemsReceiverOperator extends UnaryOperator<PointsToSetVariable> {
      private final Set<InstanceKey> receivers = HashSetFactory.make();

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        if (rhs.getValue() != null)
          rhs.getValue()
              .foreach(
                  i -> {
                    InstanceKey receiver = getSystem().getInstanceKey(i);
                    if (!receivers.add(receiver)) return;
                    if (objectKeys != null)
                      for (InstanceKey object : objectKeys) copyDictInto(receiver, object, pc);
                    else getSystem().newSideEffect(new ObjectOperator(receiver), objectKey);
                  });
        return NOT_CHANGED;
      }

      @Override
      public int hashCode() {
        return PairedWriteOperator.this.hashCode() * 31 + 1;
      }

      @Override
      public boolean equals(Object o) {
        return o == this;
      }

      @Override
      public String toString() {
        return "items receivers of " + PairedWriteOperator.this;
      }
    }

    /** Copies one dictionary into each object the written object may be. */
    private final class ObjectOperator extends UnaryOperator<PointsToSetVariable> {
      private final InstanceKey receiver;
      private final Set<InstanceKey> objects = HashSetFactory.make();

      private ObjectOperator(InstanceKey receiver) {
        this.receiver = receiver;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        if (rhs.getValue() != null)
          rhs.getValue()
              .foreach(
                  i -> {
                    InstanceKey object = getSystem().getInstanceKey(i);
                    if (objects.add(object)) copyDictInto(receiver, object, pc);
                  });
        return NOT_CHANGED;
      }

      @Override
      public int hashCode() {
        return PairedWriteOperator.this.hashCode() * 31 + receiver.hashCode();
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof ObjectOperator other
            && other.receiver.equals(receiver)
            && other.outer() == PairedWriteOperator.this;
      }

      private PairedWriteOperator outer() {
        return PairedWriteOperator.this;
      }

      @Override
      public String toString() {
        return "paired write of " + receiver + " at " + pc + " in " + node;
      }
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof PairedWriteOperator other && other.node.equals(node) && other.pc == pc;
    }

    @Override
    public String toString() {
      return "paired write at " + pc + " in " + node;
    }
  }

  /**
   * Flows every catalogued field of one dictionary key into the field of the same name of another
   * as the catalog's names arrive (wala/ML#997). Equal for the same (from, to) pair.
   */
  private final class DictFieldsOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey from;
    private final InstanceKey to;
    private final int pc;

    private DictFieldsOperator(InstanceKey from, InstanceKey to, int pc) {
      this.from = from;
      this.to = to;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      catalog
          .getValue()
          .foreach(
              c -> {
                InstanceKey nameKey = getSystem().getInstanceKey(c);
                if (nameKey instanceof ConstantKey<?> constant
                    && (constant.getValue() instanceof String
                        || constant.getValue() instanceof Number)) {
                  // An instance's attributes are not entries of its dictionary (wala/ML#1500).
                  if (attributeNames(from).contains(constant.getValue().toString())) return;
                  IField f = resolveRootField(cha, constant.getValue().toString());
                  if (f == null) return;
                  getSystem()
                      .newConstraint(
                          factory.getPointerKeyForInstanceField(to, f),
                          assignOperator,
                          factory.getPointerKeyForInstanceField(from, f));
                  return;
                }
                // Another constant, such as True or None, names no field.
                if (nameKey instanceof ConstantKey) return;
                // A key that is any other object, such as a class, is read and written where a
                // subscript by that key reads and stores (wala/ML#1431).
                List<PointerKey> targets = reflectedWriteKeys(to, nameKey);
                for (Iterator<PointerKey> sources =
                        factory.getPointerKeysForReflectedFieldRead(from, nameKey);
                    sources.hasNext(); ) {
                  PointerKey source = sources.next();
                  for (PointerKey target : targets)
                    getSystem().newConstraint(target, assignOperator, source);
                }
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return from.hashCode() * 31 + to.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DictFieldsOperator other
          && other.from.equals(from)
          && other.to.equals(to);
    }

    @Override
    public String toString() {
      return "dict update at " + pc + ": " + from + " into " + to;
    }
  }

  /**
   * The methods of {@code str} that return a {@code str} (wala/ML#1242): <a
   * href="https://docs.python.org/3/library/stdtypes.html#string-methods">string methods</a>.
   */
  private static final Set<String> STRING_METHODS =
      Set.of(
          "capitalize",
          "casefold",
          "center",
          "expandtabs",
          "format",
          "format_map",
          "join",
          "ljust",
          "lower",
          "lstrip",
          "removeprefix",
          "removesuffix",
          "replace",
          "rjust",
          "rstrip",
          "strip",
          "swapcase",
          "title",
          "translate",
          "upper",
          "zfill");

  /**
   * Mints the result of a text read once its receiver is known (see {@code processTextRead}): a
   * string constant for a file's {@code read} or {@code readline}, and a fresh list holding a
   * string constant under index {@code 0} for a file's {@code readlines} or a string's {@code
   * splitlines}, {@code split} and {@code rsplit}. The list is populated as a literal list is (a
   * catalog entry and a numbered field), so every element reader sees the string. A string's method
   * that returns a string gives the type-level key of a {@code str} of unknown value (wala/ML#1232,
   * wala/ML#1242). A string receiver is a string constant or that key.
   */
  public final class TextReadOperator extends UnaryOperator<PointsToSetVariable> {
    public enum Kind {
      FILE_TEXT,
      FILE_LINES,
      STRING_PIECES,
      STRING
    }

    private static final String TEXT = "<text>";
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final Kind kind;
    private boolean contributed;

    private TextReadOperator(CGNode node, int pc, PointerKey resultKey, Kind kind) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.kind = kind;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (contributed || rhs.getValue() == null) return NOT_CHANGED;
      java.util.List<InstanceKey> receivers = new java.util.ArrayList<>();
      rhs.getValue().foreach(i -> receivers.add(getSystem().getInstanceKey(i)));
      apply(receivers.toArray(new InstanceKey[0]));
      return NOT_CHANGED;
    }

    /**
     * Applies the read once some receiver matches its kind.
     *
     * @param receivers The receiver's instance keys.
     */
    void apply(InstanceKey[] receivers) {
      if (contributed || receivers == null) return;
      boolean applies = false;
      for (InstanceKey receiver : receivers) if (receiverMatches(receiver)) applies = true;
      if (!applies) return;
      contributed = true;
      logger.fine(() -> "text read at " + pc + " in " + node + ": " + kind + " applies.");
      if (kind == Kind.STRING) {
        InstanceKey string = getScalarTypeKey(node, pc, PythonTypes.string);
        if (string != null) getSystem().newConstraint(resultKey, string);
        return;
      }
      InstanceKey text = getInstanceKeyForConstant(PythonTypes.string, TEXT);
      if (kind == Kind.FILE_TEXT) {
        getSystem().newConstraint(resultKey, text);
        return;
      }
      InstanceKey list =
          getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, PythonTypes.list));
      if (list == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField zero = resolveRootField(getClassHierarchy(), "0");
      if (zero == null) return;
      getSystem().newConstraint(resultKey, list);
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(list),
              getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(0), 0));
      getSystem().newConstraint(factory.getPointerKeyForInstanceField(list, zero), text);
      logger.fine(() -> "text read at " + pc + " in " + node + ": " + kind + " -> " + list);
    }

    private boolean receiverMatches(InstanceKey receiver) {
      if (kind == Kind.STRING_PIECES || kind == Kind.STRING)
        return PythonTypes.string.equals(scalarTypeOf(receiver));
      IClassHierarchy cha = getClassHierarchy();
      IClass fileClass = cha.lookupClass(PythonTypes.file);
      return fileClass != null && cha.isSubclassOf(receiver.concreteType(), fileClass);
    }

    @Override
    public int hashCode() {
      return (node.hashCode() * 31 + pc) * 31 + kind.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof TextReadOperator
          && ((TextReadOperator) o).node.equals(node)
          && ((TextReadOperator) o).pc == pc
          && ((TextReadOperator) o).kind == kind;
    }

    @Override
    public String toString() {
      return "text read " + kind + " at " + pc + " in " + node;
    }
  }

  /**
   * The field a read of a dictionary at a constant key also reads (wala/ML#1397), {@value
   * #DICT_UNREAD_KEY_STORES_FIELD}: the values stored into it under a key the analysis cannot read.
   * A name that is a dictionary's attribute or a dunder is read as the attribute, since the IR
   * reads {@code d.get} and {@code d["get"]} alike, and a method read must not see those values, or
   * a call of it would call them.
   *
   * @param I The receiver.
   * @param F The key.
   * @return The field, or {@code null} when the receiver is no dictionary or the key is no constant
   *     an element may be stored under.
   */
  private PointerKey getUnreadKeyStoresKeyForRead(InstanceKey I, InstanceKey F) {
    if (!(F instanceof ConstantKey<?> constant)) return null;
    Object name = constant.getValue();
    if (name instanceof String string) {
      if (DICT_ATTRIBUTES.contains(string) || string.startsWith("__")) return null;
    } else if (!(name instanceof Number)) return null;
    return getUnreadKeyStoresKey(I);
  }

  /**
   * The fields a subscript store into a dictionary by a key that is no constant writes, as the
   * constraint visitor's reflected write gives them (wala/ML#1431): the field the heap model maps
   * the key to, and, for a scalar whose value is unknown, such as a computed string, also the
   * {@value #DICT_UNREAD_KEY_STORES_FIELD} a read by any constant key reads (wala/ML#1397).
   *
   * @param dict The dictionary.
   * @param key The key.
   * @return The fields.
   */
  private List<PointerKey> reflectedWriteKeys(InstanceKey dict, InstanceKey key) {
    List<PointerKey> ret = new ArrayList<>();
    ((AstPointerKeyFactory) getPointerKeyFactory())
        .getPointerKeysForReflectedFieldWrite(dict, key)
        .forEachRemaining(ret::add);
    if (key instanceof ConcreteTypeKey
        && !(key instanceof ConstantKey)
        && scalarTypeOf(key) != null) {
      PointerKey unread = getUnreadKeyStoresKey(dict);
      if (unread != null) ret.add(unread);
    }
    return ret;
  }

  /**
   * A dictionary's {@value #DICT_UNREAD_KEY_STORES_FIELD} (wala/ML#1397).
   *
   * @param dict A key.
   * @return The field, or {@code null} when the key is no dictionary.
   */
  private PointerKey getUnreadKeyStoresKey(InstanceKey dict) {
    if (dict.concreteType() == null || !dict.concreteType().getReference().equals(PythonTypes.dict))
      return null;
    IField field = resolveRootField(getClassHierarchy(), DICT_UNREAD_KEY_STORES_FIELD);
    if (field == null) return null;
    return ((AstPointerKeyFactory) getPointerKeyFactory())
        .getPointerKeyForInstanceField(dict, field);
  }

  /**
   * Reads a negative constant subscript of a list or tuple, {@code xs[-k]}, as the elements it may
   * denote (wala/ML#988, wala/ML#1398). The elements are fields named by their index from {@code
   * 0}, so the ordinary field read names a field no list or tuple has, and the read's result was
   * empty; the elements kept without a position are read as for any subscript. Each key {@code xs}
   * may be is read by its kind:
   *
   * <ul>
   *   <li>A tuple of known length {@code n} gives element {@code n - k}. The length is taken from
   *       the tuple's allocation: the constant-index writes to the fresh tuple in the allocating
   *       method, which must be exactly {@code 0} through {@code n - 1}.
   *   <li>A list literal of length {@code n} gives element {@code n - k} while it may hold its
   *       literal's elements alone; see {@link LiteralNegativeRead}.
   *   <li>A list or tuple whose length is not known that way gives every element, as a read at an
   *       unknown index does.
   * </ul>
   *
   * Any other key contributes nothing.
   */
  public final class NegativeSubscriptOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey resultKey;
    private final int index;

    /** The program counter of the read, for the log. */
    private final int pc;

    private final Set<InstanceKey> read = HashSetFactory.make();

    private NegativeSubscriptOperator(PointerKey resultKey, int index, int pc) {
      this.resultKey = resultKey;
      this.index = index;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds the constraints reading the elements of the given key that the subscript may denote.
     *
     * @param key A key the subscripted object may be.
     */
    private void read(InstanceKey key) {
      if (!read.add(key)) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass listClass = cha.lookupClass(PythonTypes.list);
      IClass tupleClass = cha.lookupClass(PythonTypes.tuple);
      boolean isList = listClass != null && key.concreteType().equals(listClass);
      if (!isList && (tupleClass == null || !key.concreteType().equals(tupleClass))) return;
      int length = literalLength(key);
      if (length < 0) {
        logger.fine(() -> "negative subscript " + index + " of " + key + " reads every element");
        readEvery(key);
      } else if (isList) {
        literalNegativeReads.add(new LiteralNegativeRead(key, this, length));
        readElement(key, length + index);
      } else readElement(key, length + index);
    }

    /**
     * Adds the constraint reading the given element of the given key into the result, if the
     * element exists.
     *
     * @param key A list or tuple.
     * @param element The element's index.
     */
    private void readElement(InstanceKey key, int element) {
      if (element < 0) return;
      IField field = resolveRootField(getClassHierarchy(), Integer.toString(element));
      if (field == null) return;
      logger.fine(() -> "negative subscript " + index + " of " + key + " reads element " + element);
      getSystem()
          .newConstraint(
              resultKey,
              assignOperator,
              ((AstPointerKeyFactory) getPointerKeyFactory())
                  .getPointerKeyForInstanceField(key, field));
    }

    /**
     * Adds the constraints reading every element of the given key into the result, through its
     * catalog of field names as the names arrive.
     *
     * @param key A list or tuple.
     */
    private void readEvery(InstanceKey key) {
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(key, resultKey, pc),
              ((AstPointerKeyFactory) getPointerKeyFactory()).getPointerKeyForObjectCatalog(key));
    }

    @Override
    public int hashCode() {
      return resultKey.hashCode() * 31 + index;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof NegativeSubscriptOperator other
          && resultKey.equals(other.resultKey)
          && index == other.index;
    }

    @Override
    public String toString() {
      return "negative subscript " + index + " into " + resultKey;
    }
  }

  /**
   * Whether an object holds its element at a position alone, in the numbered field there, so a
   * constant subscript at the position reads that field without the order-free contents: an object
   * whose exact prefix covers the position (see {@link #exactListOperationPrefixes}). A copy of a
   * structure, such as a dataset's element, copies only its source's cataloged fields, so it has
   * its source's positions only when its source catalogs them, as a starred display does and a
   * concatenation does not.
   *
   * <p>A container whose positions the program may change, or that a slice's result may be, holds
   * none exactly (wala/ML#1486); see {@link #demotePositions}.
   *
   * @param key The object.
   * @param index The position.
   * @return {@code true} iff the object's exact prefix covers the position.
   */
  public boolean holdsExactPosition(InstanceKey key, int index) {
    InstanceKey source = positionSource(key);
    boolean copy = source != key;
    if (!(source instanceof AllocationSiteInNode asin) || demotedPositions.contains(source))
      return false;
    Pair<CGNode, Integer> site = Pair.make(asin.getNode(), asin.getSite().getProgramCounter());
    Integer prefix = exactListOperationPrefixes.get(site);
    return prefix != null && index < prefix && (!copy || starredDisplays.contains(site));
  }

  /**
   * The object whose positions an object has: the object itself, or the source a copy of a
   * structure mirrors.
   *
   * @param key The object.
   * @return The source of its positions.
   */
  private static InstanceKey positionSource(InstanceKey key) {
    InstanceKey source = key;
    while (source instanceof ElementMirrorKey mirror && !mirror.isLeaf())
      source = mirror.getSource();
    return source;
  }

  /**
   * The builtins whose summaries read their arguments' elements by position: {@code zip}, {@code
   * list} and {@code tuple} (wala/ML#1486).
   */
  private static final Set<TypeReference> POSITIONAL_BUILTINS =
      Set.of(
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/zip")),
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/list")),
          TypeReference.findOrCreate(
              PythonTypes.pythonLoader, TypeName.findOrCreate("Lwala/builtin/tuple")));

  /**
   * The containers whose numbered fields are no longer read as their positions (wala/ML#1486): each
   * may be a slice's result, whose numbered fields are its receiver's, or a list the program may
   * change; see {@link #demotePositions}.
   */
  private final Set<InstanceKey> demotedPositions = HashSetFactory.make();

  /** The positional reads that read a container's numbered field as its position, by container. */
  private final Map<InstanceKey, List<PositionalReadOperator>> positionalReads =
      HashMapFactory.make();

  /** The constant subscripts that skipped a container's contents under its exact prefix. */
  private final Map<InstanceKey, List<ConstantIndexContentsReadOperator>> skippedContentsReads =
      HashMapFactory.make();

  /**
   * Whether a container's numbered fields are its positions, so a positional read may read its
   * element at a position from the numbered field there (wala/ML#1486): a list or tuple display the
   * program's own code allocates, or a container whose exact prefix the builder records, such as
   * the one a {@code zip}, {@code list} or {@code tuple} summary returns, unless it is demoted. A
   * container a summary or the builder allocates otherwise holds placeholders there, as {@code
   * range}, {@code enumerate} and {@code d.items()} hold one element at position 0, and a copy of a
   * structure has only the fields its source catalogs.
   *
   * @param key The container.
   * @return {@code true} iff its numbered fields are its positions.
   */
  private boolean holdsPositions(InstanceKey key) {
    if (demotedPositions.contains(key) || !(key instanceof AllocationSiteInNode asin)) return false;
    TypeReference type = key.concreteType().getReference();
    if (!type.equals(PythonTypes.list) && !type.equals(PythonTypes.tuple)) return false;
    return !asin.getNode().getMethod().isWalaSynthetic()
            && !(asin.getSite() instanceof TypedSiteReference)
        || exactListOperationPrefixes.containsKey(
            Pair.make(asin.getNode(), asin.getSite().getProgramCounter()));
  }

  /**
   * Stops reading a container's numbered fields as its positions (wala/ML#1486): each positional
   * read that read one now reads every element of the container, and each constant subscript that
   * skipped its contents under its exact prefix now reads them. Both only add to what was read, so
   * the analysis stays monotone.
   *
   * @param key The container.
   * @return {@code true} iff the container was not demoted before.
   */
  private boolean demotePositions(InstanceKey key) {
    if (!demotedPositions.add(key)) return false;
    logger.fine(() -> "Demoting the positions of " + key + ".");
    List<PositionalReadOperator> reads = positionalReads.remove(key);
    if (reads != null) for (PositionalReadOperator read : reads) read.readEvery(key);
    List<ConstantIndexContentsReadOperator> skipped = skippedContentsReads.remove(key);
    if (skipped != null)
      for (ConstantIndexContentsReadOperator read : skipped) read.readContents(key);
    List<ExtremeReadOperator> extremes = extremeLiterals.remove(key);
    if (extremes != null) for (ExtremeReadOperator extreme : extremes) extreme.open();
    return true;
  }

  /**
   * Reads an element by position in the summary of {@code zip}, {@code list} or {@code tuple}
   * (wala/ML#1486), beside the ordinary read of the numbered field there: a container whose
   * numbered fields are not its positions ({@link #holdsPositions}) gives every element it holds,
   * read through its catalog as the names arrive. A container whose numbered fields are its
   * positions gives the field alone, until it is demoted ({@link #demotePositions}).
   */
  public final class PositionalReadOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey resultKey;
    private final int pc;
    private final Set<InstanceKey> read = HashSetFactory.make();

    private PositionalReadOperator(PointerKey resultKey, int pc) {
      this.resultKey = resultKey;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Reads a container the read's object may be.
     *
     * @param key The container.
     */
    private void read(InstanceKey key) {
      if (!read.add(key)) return;
      if (holdsPositions(key))
        positionalReads.computeIfAbsent(key, k -> new ArrayList<>()).add(this);
      else readEvery(key);
    }

    /**
     * Adds the constraints reading every element of the given container into the result.
     *
     * @param key The container.
     */
    private void readEvery(InstanceKey key) {
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(key, resultKey, pc),
              ((AstPointerKeyFactory) getPointerKeyFactory()).getPointerKeyForObjectCatalog(key));
    }

    @Override
    public int hashCode() {
      return resultKey.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof PositionalReadOperator other
          && resultKey.equals(other.resultKey)
          && pc == other.pc;
    }

    @Override
    public String toString() {
      return "positional read into " + resultKey;
    }
  }

  /**
   * Demotes the positions of every container a slice's result may be (wala/ML#1486): the result
   * holds its receiver's keys, whose numbered fields are the receiver's positions rather than the
   * slice's, and a fresh slice of a literal keeps the literal's numbering.
   */
  private final class SliceResultDemotion extends UnaryOperator<PointsToSetVariable> {
    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null)
        rhs.getValue().foreach(i -> demotePositions(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return SliceResultDemotion.class.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof SliceResultDemotion;
    }

    @Override
    public String toString() {
      return "slice result position demotion";
    }
  }

  /**
   * Reads the order-free contents of each object a constant subscript {@code xs[i]} may be into the
   * read's result, except an object whose exact prefix covers {@code i}: a tuple concatenation
   * whose left operand is a tuple literal at least {@code i + 1} long, whose element {@code i} is
   * the literal's (see {@link #exactListOperationPrefixes}). The ordinary read takes that element
   * from its numbered field. Every other object's appended and operation contents are read as the
   * read of an unknown position always read them.
   */
  public final class ConstantIndexContentsReadOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey resultKey;
    private final int index;
    private final Set<InstanceKey> read = HashSetFactory.make();

    private ConstantIndexContentsReadOperator(PointerKey resultKey, int index) {
      this.resultKey = resultKey;
      this.index = index;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds the constraints reading the given key's order-free contents into the result, unless the
     * key's exact prefix covers the index.
     *
     * @param key A key the subscripted object may be.
     */
    private void read(InstanceKey key) {
      if (!read.add(key)) return;
      if (holdsExactPosition(key, index)) {
        // Read again if the prefix stops being exact (wala/ML#1486).
        skippedContentsReads.computeIfAbsent(positionSource(key), k -> new ArrayList<>()).add(this);
        return;
      }
      readContents(key);
    }

    /**
     * Adds the constraints reading the given key's order-free contents into the result.
     *
     * @param key A key the subscripted object may be.
     */
    private void readContents(InstanceKey key) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field == null) continue;
        getSystem()
            .newConstraint(
                resultKey, assignOperator, factory.getPointerKeyForInstanceField(key, field));
      }
    }

    @Override
    public int hashCode() {
      return resultKey.hashCode() * 31 + index;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ConstantIndexContentsReadOperator other
          && resultKey.equals(other.resultKey)
          && index == other.index;
    }

    @Override
    public String toString() {
      return "constant index " + index + " contents read into " + resultKey;
    }
  }

  /**
   * Reads every element of each list or tuple a subscripted object may be into the result of a read
   * whose index is a loop variable (wala/ML#993). The elements are read through the collection's
   * catalog of field names as the names arrive, the way iteration and the list operations read
   * them, so elements written after the read is registered still reach it.
   */
  public final class UnknownIndexReadOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey resultKey;
    private final int pc;
    private final Set<InstanceKey> read = HashSetFactory.make();

    private UnknownIndexReadOperator(PointerKey resultKey, int pc) {
      this.resultKey = resultKey;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      // A side effect: the elements reach the result through the element copies registered here.
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers the read of every element of the given key, if it is a list or a tuple.
     *
     * @param key A key the subscripted object may be.
     */
    private void read(InstanceKey key) {
      if (!read.add(key)) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass list = cha.lookupClass(PythonTypes.list);
      IClass tuple = cha.lookupClass(PythonTypes.tuple);
      IClass type = key.concreteType();
      if (!(list != null && cha.isSubclassOf(type, list))
          && !(tuple != null && cha.isSubclassOf(type, tuple))) return;
      logger.fine(() -> "unknown-index read of every element of " + key + " into " + resultKey);
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(key, resultKey, pc),
              ((AstPointerKeyFactory) getPointerKeyFactory()).getPointerKeyForObjectCatalog(key));
    }

    @Override
    public int hashCode() {
      return resultKey.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof UnknownIndexReadOperator other
          && resultKey.equals(other.resultKey)
          && pc == other.pc;
    }

    @Override
    public String toString() {
      return "unknown-index read at " + pc + " into " + resultKey;
    }
  }

  /**
   * The length of a tuple: an {@code *args} pack's recorded length, else the length read off its
   * allocation by {@link #tupleLength(AllocationSiteInNode)}.
   *
   * @param asin The tuple's allocation.
   * @return The length, or {@code -1} when neither determines it.
   */
  private int knownTupleLength(AllocationSiteInNode asin) {
    Integer packed = packLengths.get(asin);
    return packed != null ? packed : tupleLength(asin);
  }

  /**
   * The length of a tuple, read off its allocation: the constant-index property writes to the fresh
   * tuple in the allocating method, which must be exactly {@code 0} through {@code n - 1}
   * (wala/ML#988).
   *
   * @param asin The tuple's allocation.
   * @return The length, or {@code -1} when the allocation does not determine it.
   */
  private static int tupleLength(AllocationSiteInNode asin) {
    CGNode node = asin.getNode();
    IR ir = node.getIR();
    if (ir == null || node.getDU() == null) return -1;
    // A tuple built by an operation (`(a,) + (b,)`, wala/ML#960) is allocated at a site that is not
    // a `new` of this IR, and `IR.getNew` throws rather than answering null for such a site.
    boolean allocatedHere = false;
    for (Iterator<NewSiteReference> sites = ir.iterateNewSites(); sites.hasNext(); )
      if (sites.next().equals(asin.getSite())) allocatedHere = true;
    if (!allocatedHere) return -1;
    SSANewInstruction alloc = ir.getNew(asin.getSite());
    if (alloc == null) return -1;
    return tupleElementCount(ir.getSymbolTable(), node.getDU(), alloc.getDef());
  }

  /**
   * The length of a tuple literal, a value a {@code new} of a tuple in the same IR defines, read
   * off its constant-index writes as {@link #tupleLength(AllocationSiteInNode)} reads them.
   *
   * @param symtab The symbol table of the IR that may define the value.
   * @param du The IR's def-use information.
   * @param vn The value number.
   * @return The length, or {@code -1} when the value is no tuple literal of a known length.
   */
  private static int literalTupleLength(SymbolTable symtab, DefUse du, int vn) {
    if (vn <= 0 || du == null) return -1;
    if (!(du.getDef(vn) instanceof SSANewInstruction alloc)
        || !alloc.getNewSite().getDeclaredType().equals(PythonTypes.tuple)) return -1;
    return tupleElementCount(symtab, du, vn);
  }

  /**
   * Counts a fresh tuple's elements by its constant-index property writes, which must be exactly
   * {@code 0} through {@code n - 1} (wala/ML#988).
   *
   * @param symtab The symbol table of the IR allocating the tuple.
   * @param du The IR's def-use information.
   * @param tupleVn The tuple's value number.
   * @return The length, or {@code -1} when the writes do not determine it.
   */
  private static int tupleElementCount(SymbolTable symtab, DefUse du, int tupleVn) {
    Set<Integer> indices = HashSetFactory.make();
    for (Iterator<SSAInstruction> uses = du.getUses(tupleVn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (!(use instanceof AstPropertyWrite write) || write.getObjectRef() != tupleVn) continue;
      if (!symtab.isConstant(write.getMemberRef())) return -1;
      Object member = symtab.getConstantValue(write.getMemberRef());
      // Every writer of a tuple's elements (the translator's literals, the `zip` and `enumerate`
      // summaries) names them by an Integer constant.
      if (!(member instanceof Integer index) || index < 0) return -1;
      indices.add(index);
    }
    for (int i = 0; i < indices.size(); i++) if (!indices.contains(i)) return -1;
    return indices.size();
  }

  /**
   * The scalar type of an instance key, for the operator rules of <a
   * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>: a type-level key of a Python
   * scalar type (wala/ML#1148, wala/ML#1232) has that type, and a numeric, Boolean or string
   * constant the type of its value.
   *
   * @param key An instance key.
   * @return {@link PythonTypes#PYTHON_INT}, {@link PythonTypes#PYTHON_FLOAT}, {@link
   *     PythonTypes#PYTHON_BOOL} or {@link PythonTypes#string}, or {@code null} when the key is no
   *     Python scalar.
   */
  static TypeReference scalarTypeOf(InstanceKey key) {
    if (key instanceof ConstantKey<?> constant) return scalarTypeOfValue(constant.getValue());
    if (key instanceof ConcreteTypeKey) {
      TypeReference type = key.concreteType().getReference();
      if (PythonTypes.isScalar(type)) return type;
    }
    return null;
  }

  /**
   * The scalar type of a constant value: {@code bool} for a {@link Boolean}, {@code float} for a
   * {@link Double} or {@link Float}, {@code int} for any other {@link Number}, and {@code str} for
   * a {@link String} (wala/ML#1232).
   *
   * @param value A constant value.
   * @return The value's scalar type, or {@code null} when it is no number, Boolean or string.
   */
  static TypeReference scalarTypeOfValue(Object value) {
    if (value instanceof String) return PythonTypes.string;
    if (value instanceof Boolean) return PYTHON_BOOL;
    if (value instanceof Double || value instanceof Float) return PYTHON_FLOAT;
    if (value instanceof Number) return PYTHON_INT;
    return null;
  }

  /**
   * Makes the two per-operand sets of scalar types an operator rule reads.
   *
   * @return Two empty sets.
   */
  @SuppressWarnings({"unchecked", "rawtypes"})
  static Set<TypeReference>[] newScalarTypeSets() {
    return new Set[] {HashSetFactory.make(), HashSetFactory.make()};
  }

  /**
   * The types of the result of an operator over Python scalars of the given types (<a
   * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>). A {@code bool} operand counts
   * as an {@code int}, except under a bitwise operator over two {@code bool}s.
   *
   * <ul>
   *   <li>A comparison gives a {@code bool}.
   *   <li>{@code &}, {@code |} and {@code ^} give a {@code bool} over two {@code bool}s, an {@code
   *       int} over other non-{@code float} operands, and nothing over a {@code float}, which
   *       raises.
   *   <li>A shift gives an {@code int}, and nothing over a {@code float}.
   *   <li>{@code +}, {@code -}, {@code *} and {@code %} give a {@code float} with a {@code float}
   *       operand and an {@code int} otherwise. The translator lowers {@code **} to {@code ADD}
   *       too, so an {@code int} raised to a negative {@code int}, a {@code float}, reads as an
   *       {@code int}.
   *   <li>{@code /} gives a {@code float}. The parser lowers {@code //} to the same {@code DIV}, so
   *       a division with no {@code float} operand gives an {@code int} or a {@code float}.
   *   <li>A unary sign gives its operand's type, with a {@code bool} as an {@code int}, and {@code
   *       ~} an {@code int}, and nothing over a {@code float}.
   * </ul>
   *
   * <p>With a {@code str} operand (<a
   * href="https://github.com/wala/ML/issues/1232">wala/ML#1232</a>), a comparison gives a {@code
   * bool}, {@code +} of two {@code str}s, {@code *} of a {@code str} and an {@code int} or {@code
   * bool}, and {@code %} with a {@code str} on the left give a {@code str}, and every other
   * operator, unary ones and the builtins included, raises and gives nothing.
   *
   * @param operator The binary or unary operator.
   * @param left The type of the first operand.
   * @param right The type of the second operand, or {@code null} for a unary operator.
   * @return The result's types, empty when the operation raises or is not one of these.
   */
  static Set<TypeReference> scalarResultTypes(
      Object operator, TypeReference left, TypeReference right) {
    if (PythonTypes.string.equals(left) || PythonTypes.string.equals(right))
      return stringResultTypes(operator, left, right);
    boolean anyFloat = PYTHON_FLOAT.equals(left) || PYTHON_FLOAT.equals(right);
    // The builtins whose result follows their arguments (wala/ML#1148).
    if (operator == ScalarBuiltin.ROUND) return Set.of(PYTHON_INT);
    if (operator == ScalarBuiltin.ROUND_TO_DIGITS)
      // A `float` digit count raises.
      return PYTHON_FLOAT.equals(right)
          ? Set.of()
          : Set.of(PYTHON_BOOL.equals(left) ? PYTHON_INT : left);
    if (operator == ScalarBuiltin.SUM) return Set.of(anyFloat ? PYTHON_FLOAT : PYTHON_INT);
    if (right == null) {
      if (operator == CAstUnaryOp.MINUS || operator == CAstUnaryOp.PLUS)
        return Set.of(PYTHON_BOOL.equals(left) ? PYTHON_INT : left);
      if (operator == CAstUnaryOp.BITNOT) return anyFloat ? Set.of() : Set.of(PYTHON_INT);
      return Set.of();
    }
    if (operator == CAstBinaryOp.EQ
        || operator == CAstBinaryOp.NE
        || operator == CAstBinaryOp.LT
        || operator == CAstBinaryOp.LE
        || operator == CAstBinaryOp.GT
        || operator == CAstBinaryOp.GE
        || operator == CAstBinaryOp.STRICT_EQ
        || operator == CAstBinaryOp.STRICT_NE) return Set.of(PYTHON_BOOL);
    if (operator == IBinaryOpInstruction.Operator.AND
        || operator == IBinaryOpInstruction.Operator.OR
        || operator == IBinaryOpInstruction.Operator.XOR) {
      if (anyFloat) return Set.of();
      return PYTHON_BOOL.equals(left) && PYTHON_BOOL.equals(right)
          ? Set.of(PYTHON_BOOL)
          : Set.of(PYTHON_INT);
    }
    if (operator instanceof IShiftInstruction.Operator)
      return anyFloat ? Set.of() : Set.of(PYTHON_INT);
    if (operator == IBinaryOpInstruction.Operator.ADD
        || operator == IBinaryOpInstruction.Operator.SUB
        || operator == IBinaryOpInstruction.Operator.MUL
        || operator == IBinaryOpInstruction.Operator.REM)
      return Set.of(anyFloat ? PYTHON_FLOAT : PYTHON_INT);
    if (operator == IBinaryOpInstruction.Operator.DIV)
      return anyFloat ? Set.of(PYTHON_FLOAT) : Set.of(PYTHON_FLOAT, PYTHON_INT);
    return Set.of();
  }

  /**
   * The types of the result of an operator with a {@code str} operand, as {@link
   * #scalarResultTypes} describes them (wala/ML#1232).
   *
   * @param operator The binary or unary operator.
   * @param left The type of the first operand.
   * @param right The type of the second operand, or {@code null} for a unary operator.
   * @return {@code bool} for a comparison, {@code str} for a concatenation, a repetition or a
   *     formatting, and nothing otherwise.
   */
  private static Set<TypeReference> stringResultTypes(
      Object operator, TypeReference left, TypeReference right) {
    if (right == null || operator instanceof ScalarBuiltin) return Set.of();
    if (operator == CAstBinaryOp.EQ
        || operator == CAstBinaryOp.NE
        || operator == CAstBinaryOp.LT
        || operator == CAstBinaryOp.LE
        || operator == CAstBinaryOp.GT
        || operator == CAstBinaryOp.GE
        || operator == CAstBinaryOp.STRICT_EQ
        || operator == CAstBinaryOp.STRICT_NE) return Set.of(PYTHON_BOOL);
    boolean leftString = PythonTypes.string.equals(left);
    boolean rightString = PythonTypes.string.equals(right);
    if (operator == IBinaryOpInstruction.Operator.ADD)
      return leftString && rightString ? Set.of(PythonTypes.string) : Set.of();
    if (operator == IBinaryOpInstruction.Operator.MUL) {
      TypeReference count = leftString ? right : left;
      return leftString != rightString && (PYTHON_INT.equals(count) || PYTHON_BOOL.equals(count))
          ? Set.of(PythonTypes.string)
          : Set.of();
    }
    if (operator == IBinaryOpInstruction.Operator.REM)
      return leftString ? Set.of(PythonTypes.string) : Set.of();
    return Set.of();
  }

  /**
   * The type-level key of a Python scalar type, as {@link PythonInstanceKeys} makes it for an
   * allocation of that type (wala/ML#1148).
   *
   * @param node The node of the operation.
   * @param pc The operation's instruction index.
   * @param type A Python scalar type.
   * @return The type's key, or {@code null} when the hierarchy has no class for it.
   */
  InstanceKey getScalarTypeKey(CGNode node, int pc, TypeReference type) {
    return getInstanceKeyForAllocation(node, NewSiteReference.make(pc, type));
  }

  /**
   * The result of an operator over Python scalars (<a
   * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>), attached to each represented
   * operand: whenever an operand's set changes, every pair of a scalar member of one operand and a
   * scalar member of the other adds the key of each type {@link #scalarResultTypes} gives the pair
   * to the result's points-to set, by an instance constraint. A unary operator's second operand is
   * absent. An operand's literal or invariant members are fixed when the operator is made.
   */
  public final class ScalarOperationOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final Object operator;
    private final PointerKey[] keys;
    private final Set<TypeReference>[] fixed;

    /**
     * Whether each operand has a fixed member of any kind, a scalar or not, which {@code %} with a
     * {@code str} on the left reads (wala/ML#1232).
     */
    private final boolean[] fixedMember;

    private final boolean unary;

    private ScalarOperationOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        Object operator,
        PointerKey[] keys,
        Set<TypeReference>[] fixed) {
      this(node, pc, resultKey, operator, keys, fixed, new boolean[2]);
    }

    private ScalarOperationOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        Object operator,
        PointerKey[] keys,
        Set<TypeReference>[] fixed,
        boolean[] fixedMember) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.operator = operator;
      this.keys = keys;
      this.fixed = fixed;
      this.fixedMember = fixedMember;
      this.unary =
          operator instanceof IUnaryOpInstruction.IOperator || operator == ScalarBuiltin.ROUND;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      apply();
      return NOT_CHANGED;
    }

    /** Adds the result keys of every pair of the operands' current scalar members. */
    void apply() {
      Set<TypeReference> left = operandTypes(0);
      if (left.isEmpty()) return;
      Set<TypeReference> results = HashSetFactory.make();
      if (unary) for (TypeReference l : left) results.addAll(scalarResultTypes(operator, l, null));
      else {
        Set<TypeReference> right = operandTypes(1);
        for (TypeReference l : left)
          for (TypeReference r : right) results.addAll(scalarResultTypes(operator, l, r));
        // `%` with a `str` on the left formats whatever is on the right, a tuple or a dict as well
        // as a scalar, and gives a `str` or raises (wala/ML#1232).
        if (operator == IBinaryOpInstruction.Operator.REM
            && left.contains(PythonTypes.string)
            && this.hasMember(1)) results.add(PythonTypes.string);
      }
      for (TypeReference type : results) {
        InstanceKey key = getScalarTypeKey(node, pc, type);
        if (key != null) getSystem().newConstraint(resultKey, key);
      }
    }

    /**
     * Whether an operand has a member of any kind: a fixed one, or one in its key's current
     * points-to set.
     *
     * @param i The operand's position.
     * @return {@code true} iff the operand has a member.
     */
    private boolean hasMember(int i) {
      if (fixedMember[i] || !fixed[i].isEmpty()) return true;
      if (keys[i] == null) return false;
      PointsToSetVariable variable = getSystem().findOrCreatePointsToSet(keys[i]);
      return variable.getValue() != null && !variable.getValue().isEmpty();
    }

    /**
     * The scalar types among an operand's members: its fixed ones, and those of its key's current
     * points-to set.
     *
     * @param i The operand's position.
     * @return The operand's scalar types.
     */
    private Set<TypeReference> operandTypes(int i) {
      Set<TypeReference> types = HashSetFactory.make(fixed[i]);
      if (keys[i] != null) {
        PointsToSetVariable variable = getSystem().findOrCreatePointsToSet(keys[i]);
        if (variable.getValue() != null)
          variable
              .getValue()
              .foreach(
                  k -> {
                    TypeReference type = scalarTypeOf(getSystem().getInstanceKey(k));
                    if (type != null) types.add(type);
                  });
      }
      return types;
    }

    @Override
    public int hashCode() {
      return ((node.hashCode() * 31 + pc) * 31 + resultKey.hashCode()) * 31 + operator.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ScalarOperationOperator other
          && node.equals(other.node)
          && pc == other.pc
          && resultKey.equals(other.resultKey)
          && operator.equals(other.operator);
    }

    @Override
    public String toString() {
      return "scalar operation@" + pc;
    }
  }

  /**
   * The result of a binary operator over an array (wala/ML#1009), attached to an operand: each
   * operand key of a type {@link #freshBinaryOpResultTypes} names yields a fresh key of the mapped
   * type at the operator's instruction index, added to the result's points-to set by an instance
   * constraint. Keys of other types contribute nothing.
   */
  public final class ArrayOperationOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final Map<TypeReference, TypeReference> types;

    /** Whether each result is a view of the operand it comes from; see {@link #VIEW_BASE_FIELD}. */
    private final boolean views;

    /**
     * The value number of the index a view is read by, in {@link #node}, when it is held in a value
     * the view may be retracted for (wala/ML#1493), else {@code -1}.
     */
    private final int index;

    private ArrayOperationOperator(
        CGNode node, int pc, PointerKey resultKey, Map<TypeReference, TypeReference> types) {
      this(node, pc, resultKey, types, false, -1);
    }

    /**
     * @param views Whether each result is a view of the operand it comes from, as an element read
     *     off an array is (wala/ML#1491).
     * @param index The value number of the index a view is read by, when it is held in a value,
     *     else {@code -1}.
     */
    private ArrayOperationOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        Map<TypeReference, TypeReference> types,
        boolean views,
        int index) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.types = types;
      this.views = views;
      this.index = index;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      rhs.getValue().foreach(i -> contribute(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds the fresh result an operand key yields, if its type is named, to the result's points-to
     * set.
     *
     * @param key An operand's instance key.
     */
    private void contribute(InstanceKey key) {
      TypeReference resultType = types.get(key.concreteType().getReference());
      if (resultType == null) return;
      InstanceKey fresh = getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, resultType));
      if (fresh == null) return;
      getSystem().newConstraint(resultKey, fresh);
      attachArrayAttributes(node, pc, fresh);
      if (!views) return;
      recordViewBase(fresh, key);
      if (index > 0)
        viewIndices.computeIfAbsent(fresh, k -> HashSetFactory.make()).add(Pair.make(node, index));
    }

    @Override
    public int hashCode() {
      return ((node.hashCode() * 31 + pc) * 31 + resultKey.hashCode()) * 31 + types.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      // The type map is part of the identity: an element read and an attribute read at one site
      // allocate under different maps (wala/ML#1104).
      return o instanceof ArrayOperationOperator other
          && node.equals(other.node)
          && pc == other.pc
          && resultKey.equals(other.resultKey)
          && types.equals(other.types)
          && views == other.views
          && index == other.index;
    }

    @Override
    public String toString() {
      return "array operation@" + pc;
    }
  }

  /**
   * The result of a list repetition or concatenation (wala/ML#960), attached to ONE operand: for
   * each list or tuple key flowing into that operand, when the operation's rule holds against the
   * other operand's contents, a fresh key of the same type allocated at the binop's instruction
   * index joins the result, and the operand key's elements, every field its object catalog names
   * plus its own appended and operation contents, flow into the fresh key's synthetic {@value
   * #LIST_OPERATION_CONTENTS_FIELD} field, which non-constant subscripts, iteration and {@code zip}
   * read and no shape reader interprets. Keys of other types contribute nothing, and a key already
   * contributed is not registered again.
   *
   * <p>The rule: {@code ADD} fires only when the other operand also carries a list or tuple (list
   * plus list); a list beside a tensor or an ndarray is that object's own addition, whose result is
   * no list. {@code MUL} fires only when the other operand carries neither a list or tuple nor a
   * tensor-like value (an object of a library {@link #setTensorLikeLibraries} names): repetition
   * takes an integer, and a list times a tensor is the tensor's multiplication.
   *
   * <p>A key declined because the other operand has not met the rule yet is kept pending and
   * retried when that operand's set changes. The converse is the monotone limit: a repetition
   * contributed while the other operand held only integers is not retracted if that operand later
   * grows a tensor member.
   */
  public final class ListOperationOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final int pc;
    private final PointerKey resultKey;
    private final IBinaryOpInstruction.IOperator operator;
    private final int operandIndex;

    /** The other operand's key, or {@code null} for a constant (the multiplier). */
    private final PointerKey otherKey;

    /** The other operand's contents when invariant or implicit, else {@code null}. */
    private final InstanceKey[] otherInvariant;

    private final Set<InstanceKey> contributed = HashSetFactory.make();

    /** Keys of this operand declined so far because the other operand had not met the rule. */
    private final Set<InstanceKey> pending = HashSetFactory.make();

    private ListOperationOperator(
        CGNode node,
        int pc,
        PointerKey resultKey,
        IBinaryOpInstruction.IOperator operator,
        int operandIndex,
        PointerKey otherKey,
        InstanceKey[] otherInvariant) {
      this.node = node;
      this.pc = pc;
      this.resultKey = resultKey;
      this.operator = operator;
      this.operandIndex = operandIndex;
      this.otherKey = otherKey;
      this.otherInvariant = otherInvariant;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      if (otherKey != null && otherKey.equals(rhs.getPointerKey())) {
        // The other operand grew: retry this operand's keys declined before.
        for (InstanceKey key : new java.util.ArrayList<>(pending)) contribute(key);
        return NOT_CHANGED;
      }
      rhs.getValue().foreach(i -> contribute(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds the fresh key an operand key contributes to the result, if any and if the operation's
     * rule holds against the other operand, to the result's points-to set by an instance
     * constraint, which is not an edge of the flow graph. A key seen before contributes nothing
     * again.
     *
     * @param key An operand's instance key.
     */
    private void contribute(InstanceKey key) {
      if (!isListOrTuple(key) || contributed.contains(key)) return;
      if (!ruleHolds()) {
        pending.add(key); // retried when the other operand's set changes
        return;
      }
      pending.remove(key);
      contributed.add(key);
      InstanceKey fresh =
          getInstanceKeyForAllocation(
              node, TypedSiteReference.at(pc, key.concreteType().getReference()));
      if (fresh == null) return;
      getSystem().newConstraint(resultKey, fresh);
      copyElements(key, fresh);
      // The left literal's elements keep their positions in the result as well.
      Integer prefix = exactListOperationPrefixes.get(Pair.make(node, pc));
      if (prefix != null && operandIndex == 0) copyPrefix(key, fresh, prefix);
    }

    /**
     * Flows element {@code i} of {@code from} into element {@code i} of {@code to} for each {@code
     * i} below {@code length}.
     */
    private void copyPrefix(InstanceKey from, InstanceKey to, int length) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (int i = 0; i < length; i++) {
        IField field = resolveRootField(cha, Integer.toString(i));
        if (field == null) continue;
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(to, field),
                assignOperator,
                factory.getPointerKeyForInstanceField(from, field));
      }
    }

    /** Whether the operation's rule holds against the other operand's current contents. */
    private boolean ruleHolds() {
      boolean otherList = false;
      boolean otherTensorLike = false;
      Iterable<InstanceKey> contents =
          otherInvariant == null ? null : java.util.Arrays.asList(otherInvariant);
      if (contents == null && otherKey != null) {
        PointsToSetVariable v = getSystem().findOrCreatePointsToSet(otherKey);
        java.util.List<InstanceKey> keys = new java.util.ArrayList<>();
        if (v.getValue() != null)
          v.getValue().foreach(i -> keys.add(getSystem().getInstanceKey(i)));
        contents = keys;
      }
      if (contents != null)
        for (InstanceKey ik : contents) {
          if (isListOrTuple(ik)) otherList = true;
          else if (isTensorLike(ik)) otherTensorLike = true;
        }
      if (operator == IBinaryOpInstruction.Operator.ADD) return otherList;
      return !otherList && !otherTensorLike;
    }

    private boolean isListOrTuple(InstanceKey key) {
      IClassHierarchy cha = getClassHierarchy();
      IClass type = key.concreteType();
      return cha.isSubclassOf(type, cha.lookupClass(PythonTypes.list))
          || cha.isSubclassOf(type, cha.lookupClass(PythonTypes.tuple));
    }

    /** An object of a library whose objects multiply elementwise ({@link #tensorLikeLibraries}). */
    private boolean isTensorLike(InstanceKey key) {
      return isIn(key.concreteType().getName().toString(), tensorLikeLibraries);
    }

    /**
     * Flows every catalogued field of {@code from}, and its appended and operation contents, into
     * {@code to}'s operation-contents field, which {@code to}'s catalog names. The catalog is read
     * by a side effect with value equality on (from, to), so re-evaluation registers nothing twice.
     */
    private void copyElements(InstanceKey from, InstanceKey to) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      IField contents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
      IField appended = resolveRootField(cha, LIST_APPEND_CONTENTS_FIELD);
      if (contents == null || appended == null) return;
      PointerKey contentsKey = factory.getPointerKeyForInstanceField(to, contents);
      logger.fine(() -> "list operation at " + pc + " in " + node + ": " + to + " from " + from);
      // Catalogued, as a literal's write of the field is, so a reader of the result's fields reads
      // its elements, and a store into it at an index the analysis cannot read reaches them
      // (wala/ML#1546): the store may replace any of them (wala/ML#1394).
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(to),
              getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD));
      // The operand's own appended contents and operation contents flow through unchanged, so a
      // chain of operations, or an operation over an appended list, keeps every element.
      getSystem()
          .newConstraint(
              contentsKey, assignOperator, factory.getPointerKeyForInstanceField(from, contents));
      getSystem()
          .newConstraint(
              contentsKey, assignOperator, factory.getPointerKeyForInstanceField(from, appended));
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(from, contentsKey, pc),
              factory.getPointerKeyForObjectCatalog(from));
    }

    @Override
    public int hashCode() {
      return ((node.hashCode() * 31 + pc) * 31 + resultKey.hashCode()) * 31 + operandIndex;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ListOperationOperator
          && ((ListOperationOperator) o).node.equals(node)
          && ((ListOperationOperator) o).pc == pc
          && ((ListOperationOperator) o).resultKey.equals(resultKey)
          && ((ListOperationOperator) o).operandIndex == operandIndex;
    }

    @Override
    public String toString() {
      return "list operation result at " + pc + " in " + node + " (operand " + operandIndex + ")";
    }
  }

  /**
   * Binds a call's arguments to a target's {@code *args} and {@code **kwargs} formals, and unpacks
   * a call's starred arguments into the target's formals (wala/ML#991). Before, a {@code *args}
   * formal bound the one positional argument at its own index, every later one bound the formals
   * after it (the {@code **kwargs} formal first) or nothing, a keyword naming no formal was
   * dropped, and a starred argument bound its whole iterable to one formal; so a wrapper {@code def
   * w(*args, **kwargs): return f(*args, **kwargs)} forwarded only its first argument.
   *
   * <p>The positional arguments from the {@code *args} formal's index on are packed into a tuple,
   * and the keywords naming no formal into a dict, each allocated at the call (one per caller
   * context) and bound to its formal. The site is the call's alone, so two targets of one
   * polymorphic call with different {@code *args} indices share one pack and their elements merge
   * (sound, and rare). A starred argument's elements bind the target's positional formals from its
   * slot on, by the iterable's element index, those past a {@code *args} formal joining its pack;
   * elements of unknown index (appended or operation contents) may bind any of them. A {@code **}
   * argument binds each named formal its dict has a key for, and its whole dict to a {@code
   * **kwargs} formal. The arguments after a starred one keep the alignment by slot they had
   * (wala/ML#751), and an iterable whose elements are not indexed fields (a list built by an
   * operation, wala/ML#960) binds through its unknown-index contents only.
   */
  private final class StarArguments {
    private final CGNode caller;
    private final PythonInvokeInstruction call;
    private final CGNode target;
    private final InstanceKey[][] constParams;
    private final int varargs;
    private final int keywords;
    private final int firstStarred;
    private final boolean forwardingBody;
    private final int formals;
    private InstanceKey pack;
    private InstanceKey keywordPack;

    private StarArguments(
        CGNode caller, PythonInvokeInstruction call, CGNode target, InstanceKey[][] constParams) {
      this.caller = caller;
      this.call = call;
      this.target = target;
      this.constParams = constParams;
      IMethod method = target.getMethod();
      this.varargs =
          method instanceof StarFormalDeclaration declaration
              ? declaration.getVarargsParameter()
              : -1;
      this.keywords =
          method instanceof StarFormalDeclaration declaration
              ? declaration.getKeywordsParameter()
              : -1;
      // A synthesized forwarding body (a method or callable trampoline) receives a starred or
      // `**` argument intact and forwards it still marked, so the target it forwards to unpacks
      // it; unpacking it here as well would spread it twice. A synthesized constructor forwards
      // its own formals to `__init__` positionally and by `__init__`'s names, so a starred or `**`
      // argument is unpacked at the call to it instead. A builtin's summary forwards nothing: it
      // reads its own formals, so a starred argument is unpacked at the call to it, as at a program
      // function's, and `zip(*rows)` reads each row as its own argument.
      this.forwardingBody =
          method instanceof PythonSummarizedFunction
              && !(method instanceof PythonConstructorFunction)
              && !(method.getDeclaringClass() instanceof BuiltinFunctions.BuiltinFunction);
      this.firstStarred = this.forwardingBody ? -1 : call.firstStarredPosition();
      this.formals = method.getNumberOfParameters();
      // A `*args` formal is a tuple even when no argument reaches it.
      if (this.varargs >= 0 && this.varargs < this.formals) this.pack();
    }

    /**
     * Binds a positional slot that the starred and packed arguments govern.
     *
     * @param slot The positional slot.
     * @return {@code true} iff the slot was bound here.
     */
    private boolean bindPositional(int slot) {
      if (slot == this.firstStarred && slot > 0) {
        this.unpack(slot);
        return true;
      }
      if (this.varargs >= 0 && slot >= this.varargs && slot > 0) {
        InstanceKey tuple = this.pack();
        if (tuple == null) return false;
        if (this.constParams != null
            && slot < this.constParams.length
            && this.constParams[slot] != null)
          for (InstanceKey element : this.constParams[slot])
            this.packElement(tuple, slot - this.varargs, element);
        else
          this.packElement(
              tuple,
              slot - this.varargs,
              getPointerKeyForLocal(this.caller, this.call.getUse(slot)));
        return true;
      }
      return false;
    }

    /**
     * Whether a method is a library summary body as the bypass selector presents one, a method read
     * from a summary file, as opposed to a program method or a trampoline or constructor the front
     * end synthesizes, which forward the program's arguments as the program passed them. A summary
     * body wrapped another way (a synthesized constructor copying a summary's statements) is not
     * recognized, and its pack keeps the call's padded length.
     *
     * @param method The method.
     * @return {@code true} iff the method is a library summary body.
     */
    private boolean isLibrarySummaryBody(IMethod method) {
      return method instanceof SummarizedMethodWithNames
          && !(method instanceof PythonSummarizedFunction);
    }

    /** The positional pack, allocated and bound to the {@code *args} formal on first use. */
    private InstanceKey pack() {
      if (this.pack == null) {
        this.pack =
            getInstanceKeyForAllocation(
                this.caller, TypedSiteReference.at(this.call.iIndex(), PythonTypes.tuple));
        if (this.pack != null) {
          // Without a starred argument, the pack holds exactly the positional arguments from the
          // `*args` formal's index on. A library summary's call is the exception: it pads its
          // arguments to a fixed count (`strategy.run`, `tf.while_loop`), so its positions are not
          // the program's.
          int length =
              this.call.firstStarredPosition() < 0
                      && (!isLibrarySummaryBody(this.caller.getMethod())
                          || exactArityCallers.contains(
                              this.caller.getMethod().getDeclaringClass().getReference()))
                  ? Math.max(
                      0, this.call.getNumberOfPositionalParameters() - Math.max(1, this.varargs))
                  : -1;
          packLengths.merge(this.pack, length, (a, b) -> a.equals(b) ? a : -1);
          getSystem()
              .newConstraint(getPointerKeyForLocal(this.target, this.varargs + 1), this.pack);
        }
      }
      return this.pack;
    }

    private void packElement(InstanceKey tuple, int index, Object value) {
      IField field = resolveRootField(getClassHierarchy(), Integer.toString(index));
      if (field == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(tuple),
              getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(index), index));
      PointerKey slot = factory.getPointerKeyForInstanceField(tuple, field);
      if (value instanceof InstanceKey element) getSystem().newConstraint(slot, element);
      else getSystem().newConstraint(slot, assignOperator, (PointerKey) value);
    }

    /** Unpacks the starred argument at a slot into the target's formals and pack. */
    private void unpack(int slot) {
      UnaryOperator<PointsToSetVariable> operator = new UnpackOperator(slot);
      if (this.constParams != null
          && slot < this.constParams.length
          && this.constParams[slot] != null)
        for (InstanceKey iterable : this.constParams[slot])
          ((UnpackOperator) operator).read(iterable);
      else
        getSystem()
            .newSideEffect(operator, getPointerKeyForLocal(this.caller, this.call.getUse(slot)));
    }

    /** The target's formal at a positional index, or {@code null} past the plain formals. */
    private PointerKey positionalFormal(int index) {
      int limit = this.varargs >= 0 ? this.varargs : this.formals;
      return index > 0 && index < limit ? getPointerKeyForLocal(this.target, index + 1) : null;
    }

    /**
     * Unpacks a starred argument's iterables: each element at index {@code m} binds the formal at
     * {@code slot + m}, or the pack past a {@code *args} formal; an element of unknown index binds
     * every formal from the slot on and the pack.
     */
    private final class UnpackOperator extends UnaryOperator<PointsToSetVariable> {
      private final int slot;
      private final Set<InstanceKey> read = HashSetFactory.make();

      private UnpackOperator(int slot) {
        this.slot = slot;
      }

      @Override
      public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
        // A side effect: the elements reach the formals through the constraints registered here.
        if (rhs.getValue() != null)
          rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
        return NOT_CHANGED;
      }

      private void read(InstanceKey iterable) {
        if (!this.read.add(iterable)) return;
        IClassHierarchy cha = getClassHierarchy();
        AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
        for (String unindexed :
            new String[] {LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD}) {
          IField field = resolveRootField(cha, unindexed);
          if (field == null) continue;
          PointerKey contents = factory.getPointerKeyForInstanceField(iterable, field);
          int limit = varargs >= 0 ? varargs : formals;
          for (int index = this.slot; index < limit; index++) {
            PointerKey formal = positionalFormal(index);
            if (formal != null) getSystem().newConstraint(formal, assignOperator, contents);
          }
          if (varargs >= 0) {
            InstanceKey tuple = pack();
            IField packContents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
            if (tuple != null && packContents != null) {
              getSystem()
                  .newConstraint(
                      factory.getPointerKeyForObjectCatalog(tuple),
                      getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD));
              getSystem()
                  .newConstraint(
                      factory.getPointerKeyForInstanceField(tuple, packContents),
                      assignOperator,
                      contents);
            }
          }
        }
        getSystem()
            .newSideEffect(
                new UnaryOperator<PointsToSetVariable>() {
                  private final Set<Integer> bound = HashSetFactory.make();

                  @Override
                  public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
                    if (catalog.getValue() == null) return NOT_CHANGED;
                    catalog
                        .getValue()
                        .foreach(
                            c -> {
                              InstanceKey name = getSystem().getInstanceKey(c);
                              if (!(name instanceof ConstantKey<?> constant)
                                  || !(constant.getValue() instanceof Number number)) return;
                              int m = number.intValue();
                              if (m < 0 || !bound.add(m)) return;
                              IField source = resolveRootField(cha, Integer.toString(m));
                              if (source == null) return;
                              PointerKey element =
                                  factory.getPointerKeyForInstanceField(iterable, source);
                              int index = slot + m;
                              if (varargs >= 0 && index >= varargs) {
                                InstanceKey tuple = pack();
                                if (tuple != null) packElement(tuple, index - varargs, element);
                              } else {
                                PointerKey formal = positionalFormal(index);
                                if (formal != null)
                                  getSystem().newConstraint(formal, assignOperator, element);
                              }
                            });
                    return NOT_CHANGED;
                  }

                  @Override
                  public int hashCode() {
                    return System.identityHashCode(this);
                  }

                  @Override
                  public boolean equals(Object o) {
                    return this == o;
                  }

                  @Override
                  public String toString() {
                    return "unpack elements of " + iterable + " at slot " + slot;
                  }
                },
                factory.getPointerKeyForObjectCatalog(iterable));
      }

      @Override
      public int hashCode() {
        return (caller.hashCode() * 31 + call.iIndex()) * 31 + target.hashCode() + this.slot;
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof UnpackOperator other
            && Objects.equals(other.outer(), StarArguments.this.identity())
            && other.slot == this.slot;
      }

      private Object outer() {
        return StarArguments.this.identity();
      }

      @Override
      public String toString() {
        return "unpack starred slot " + this.slot + " at " + call.iIndex() + " in " + caller;
      }
    }

    /** The (caller, call, target) triple identifying these bindings. */
    private Object identity() {
      return java.util.List.of(this.caller, this.call.iIndex(), this.target);
    }

    /**
     * Binds a {@code **} argument (the keyword the front end names {@code null}): each named formal
     * the dict has a key for, and the whole dict to a {@code **kwargs} formal.
     *
     * @return {@code true} iff the keyword was a {@code **} argument and is bound here.
     */
    private boolean bindDoubleStarred(String argName, int src, InstanceKey[] constants) {
      if (!"null".equals(argName) || this.forwardingBody) return false;
      PointerKey dict = getPointerKeyForLocal(this.caller, src);
      // A dict built in the caller's own body is an invariant argument: its keys arrive as
      // constants and its pointer key is implicit, which no constraint may name (wala/ML#925).
      boolean implicit = constants == null && getSystem().isImplicit(dict);
      if (this.keywords >= 0) {
        PointerKey formal = getPointerKeyForLocal(this.target, this.keywords + 1);
        if (constants != null)
          for (InstanceKey key : constants) getSystem().newConstraint(formal, key);
        else if (!implicit) getSystem().newConstraint(formal, assignOperator, dict);
      }
      Map<String, PointerKey> named = HashMapFactory.make();
      for (int index = 1; index < this.formals; index++) {
        if (index == this.varargs || index == this.keywords) continue;
        String[] names = this.target.getIR().getLocalNames(0, index + 1);
        if (names == null) continue;
        for (String name : names)
          if (name != null) named.put(name, getPointerKeyForLocal(this.target, index + 1));
      }
      if (named.isEmpty()) return true;
      DoubleStarOperator operator = new DoubleStarOperator(named);
      if (constants != null) for (InstanceKey key : constants) operator.read(key);
      else if (!implicit) getSystem().newSideEffect(operator, dict);
      return true;
    }

    /** Binds each named formal from the field of that name of each dict a {@code **} value is. */
    private final class DoubleStarOperator extends UnaryOperator<PointsToSetVariable> {
      private final Map<String, PointerKey> named;
      private final Set<InstanceKey> read = HashSetFactory.make();

      private DoubleStarOperator(Map<String, PointerKey> named) {
        this.named = named;
      }

      @Override
      public byte evaluate(PointsToSetVariable l, PointsToSetVariable r) {
        // A side effect: the entries reach the formals through the constraints registered here.
        if (r.getValue() != null) r.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
        return NOT_CHANGED;
      }

      private void read(InstanceKey dict) {
        if (!this.read.add(dict)) return;
        IClassHierarchy cha = getClassHierarchy();
        AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
        for (Map.Entry<String, PointerKey> entry : this.named.entrySet()) {
          IField field = resolveRootField(cha, entry.getKey());
          if (field != null)
            getSystem()
                .newConstraint(
                    entry.getValue(),
                    assignOperator,
                    factory.getPointerKeyForInstanceField(dict, field));
        }
      }

      @Override
      public int hashCode() {
        return Objects.hash(identity(), this.named.keySet());
      }

      @Override
      public boolean equals(Object o) {
        return o instanceof DoubleStarOperator other
            && Objects.equals(other.outer(), identity())
            && other.named.keySet().equals(this.named.keySet());
      }

      private Object outer() {
        return identity();
      }

      @Override
      public String toString() {
        return "unpack ** at " + call.iIndex() + " in " + caller;
      }
    }

    /** Collects a keyword that names no formal into the {@code **kwargs} formal's dict. */
    private void packKeyword(String argName, InstanceKey[] constants, int src) {
      if (this.keywords < 0 || "null".equals(argName)) return;
      if (this.keywordPack == null) {
        this.keywordPack =
            getInstanceKeyForAllocation(
                this.caller, TypedSiteReference.at(this.call.iIndex(), PythonTypes.dict));
        if (this.keywordPack == null) return;
        getSystem()
            .newConstraint(getPointerKeyForLocal(this.target, this.keywords + 1), this.keywordPack);
      }
      IField field = resolveRootField(getClassHierarchy(), argName);
      if (field == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(this.keywordPack),
              getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(argName), argName));
      PointerKey slot = factory.getPointerKeyForInstanceField(this.keywordPack, field);
      if (constants != null)
        for (InstanceKey constant : constants) getSystem().newConstraint(slot, constant);
      else getSystem().newConstraint(slot, assignOperator, getPointerKeyForLocal(this.caller, src));
    }
  }

  /**
   * Gives a loop's result list the positions of each list or tuple its loop variables may be
   * (wala/ML#1379); see {@link #setLoopResult}. The loop variables' points-to set is this
   * operator's input; each list or tuple arriving there passes its appended contents on, and its
   * catalog's positions arrive through a {@link LoopPositionsOperator}, and its appended or
   * operation contents pass on as they are. A namedtuple's positions pass on as a tuple's do, and
   * its names too, as TensorFlow returns one of its type, so a field read by name reads the loop
   * variable at its position. Loop variables of any other kind, which TensorFlow rejects, are the
   * result as they are, as a summary returning them would make it. Equal for the same result.
   */
  final class LoopResultOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final InstanceKey result;
    private final PointerKey loopVariables;

    /** The positions each list or tuple the loop variables may be has named so far. */
    private final Map<InstanceKey, Set<Integer>> positions = HashMapFactory.make();

    /** Whether the result is also the loop variables, as their lengths differ. */
    private boolean passedThrough;

    /**
     * Whether the result is also the loop variables, as they may be neither a list, a tuple nor a
     * namedtuple.
     */
    private boolean passedOthers;

    private LoopResultOperator(CGNode node, InstanceKey result, PointerKey loopVariables) {
      this.node = node;
      this.result = result;
      this.loopVariables = loopVariables;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      List<IField> contents = new ArrayList<>();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(getClassHierarchy(), name);
        if (field != null) contents.add(field);
      }
      rhs.getValue()
          .foreach(
              i -> {
                InstanceKey source = getSystem().getInstanceKey(i);
                if (source.concreteType() == null) return;
                TypeReference type = source.concreteType().getReference();
                if (!type.equals(PythonTypes.list)
                    && !type.equals(PythonTypes.tuple)
                    && !type.equals(NAMED_TUPLE_INSTANCE)) {
                  if (!passedOthers) {
                    passedOthers = true;
                    logger.fine(
                        () ->
                            "wala/ML#1379 the loop variables of "
                                + node
                                + " may be "
                                + source
                                + ", neither a list, a tuple nor a namedtuple, so its result is"
                                + " also the loop variables.");
                    // An assignment, not the key alone, so what flows to the loop variables, such
                    // as a tensor's type, flows on to the result.
                    getSystem()
                        .newConstraint(
                            factory.getPointerKeyForReturnValue(node),
                            assignOperator,
                            loopVariables);
                  }
                  return;
                }
                if (positions.putIfAbsent(source, HashSetFactory.make()) != null) return;
                // A namedtuple's names, as they arrive, read the result's positions.
                if (type.equals(NAMED_TUPLE_INSTANCE)) copyNamedTupleNames(source, result);
                logger.fine(
                    () -> "Giving the loop result " + result + " the positions of " + source + ".");
                // A list the program appended to, or built by an operation such as a repetition,
                // has its elements in contents, not at positions.
                for (IField field : contents)
                  getSystem()
                      .newConstraint(
                          factory.getPointerKeyForInstanceField(result, field),
                          assignOperator,
                          factory.getPointerKeyForInstanceField(source, field));
                getSystem()
                    .newSideEffect(
                        new LoopPositionsOperator(this, source),
                        factory.getPointerKeyForObjectCatalog(source));
              });
      return NOT_CHANGED;
    }

    /**
     * Names a position of one list or tuple the loop variables may be in the result's catalog, and
     * gives the result's field there that list's initial value, which is what the loop passes on
     * past the positions its summary reads. Where the loop variables' lists differ in length, the
     * result is also those lists, as a summary returning them would make it. The lengths are
     * compared as the positions arrive, so a list whose catalog is still filling can set this off
     * although its final length equals the others': sound, but imprecise in a way that depends on
     * the order the solver delivers them, so the log names the lists and positions that set it off.
     *
     * @param source The list or tuple.
     * @param name The catalog's key naming the position.
     * @param position The position.
     */
    private void named(InstanceKey source, ConstantKey<?> name, int position) {
      positions.get(source).add(position);
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(result), name);
      IField field = resolveRootField(getClassHierarchy(), String.valueOf(position));
      if (field != null)
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(result, field),
                assignOperator,
                factory.getPointerKeyForInstanceField(source, field));
      if (!passedThrough && positions.values().stream().distinct().count() > 1) {
        passedThrough = true;
        Map<InstanceKey, Set<Integer>> lengths = Map.copyOf(positions);
        logger.fine(
            () ->
                "wala/ML#1379 the loop variables of "
                    + node
                    + " may be lists of different lengths, "
                    + lengths
                    + ", so its result is also those lists.");
        getSystem()
            .newConstraint(
                factory.getPointerKeyForReturnValue(node), assignOperator, loopVariables);
      }
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + result.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof LoopResultOperator other
          && node.equals(other.node)
          && result.equals(other.result);
    }

    @Override
    public String toString() {
      return "loop result positions of " + result;
    }
  }

  /**
   * Passes the positions one list or tuple's catalog names on to a loop's result (wala/ML#1379);
   * see {@link LoopResultOperator}. Equal for the same result and list.
   */
  private final class LoopPositionsOperator extends UnaryOperator<PointsToSetVariable> {
    private final LoopResultOperator owner;
    private final InstanceKey source;

    /** The positions passed on so far. */
    private final Set<Integer> named = HashSetFactory.make();

    private LoopPositionsOperator(LoopResultOperator owner, InstanceKey source) {
      this.owner = owner;
      this.source = source;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      catalog
          .getValue()
          .foreach(
              c -> {
                // A catalog also names attributes; only an integer names a position.
                if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name)) return;
                Integer position = loopPosition(name.getValue());
                if (position != null && named.add(position)) owner.named(source, name, position);
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return owner.hashCode() * 31 + source.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof LoopPositionsOperator other
          && owner.equals(other.owner)
          && source.equals(other.source);
    }

    @Override
    public String toString() {
      return "loop result positions of " + owner.result + " from " + source;
    }
  }

  /**
   * Adds to the result of a function with {@linkplain #setFunctionResults result types}
   * (wala/ML#1436), as its result types arrive, a list of its own ({@link FunctionResultKey}) for
   * each list or tuple they may be, whose positions arrive with the result types' ({@link
   * FunctionPositionsOperator}). The summary's own value reaches the result through its return,
   * whatever the result types are. Equal for the same summary node and allocation.
   */
  final class FunctionResultOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final NewSiteReference site;
    private final InstanceKey value;

    /** The result types answered so far. */
    private final Set<InstanceKey> answered = HashSetFactory.make();

    private FunctionResultOperator(CGNode node, NewSiteReference site, InstanceKey value) {
      this.node = node;
      this.site = site;
      this.value = value;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      rhs.getValue().foreach(i -> answer(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Supplies the result for one value the result types may be.
     *
     * @param types The value.
     */
    private void answer(InstanceKey types) {
      if (!answered.add(types)) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      PointerKey result = factory.getPointerKeyForReturnValue(node);
      TypeReference type =
          types.concreteType() == null ? null : types.concreteType().getReference();
      IClass list = getClassHierarchy().lookupClass(PythonTypes.list);
      // The summary's return gives the result its value whatever the result types are; a list or
      // tuple adds a list of its own.
      if (list == null || !(PythonTypes.list.equals(type) || PythonTypes.tuple.equals(type)))
        return;
      FunctionResultKey returned =
          new FunctionResultKey(
              node,
              NewSiteReference.make(site.getProgramCounter(), PythonTypes.list),
              list,
              types,
              -1);
      logger.fine(() -> "wala/ML#1436 the result of " + node + " for " + types + " is " + returned);
      getSystem().newConstraint(result, returned);
      getSystem()
          .newSideEffect(
              new FunctionPositionsOperator(this, returned),
              factory.getPointerKeyForObjectCatalog(types));
      // A list of result types the program appended to, or built by an operation such as a
      // repetition, has its entries in contents, not at positions, so the returned list holds one
      // tensor there for them all, typed by those entries (position {@code -2}).
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField contents = resolveRootField(getClassHierarchy(), name);
        if (contents == null) continue;
        PointerKey returnedContents = factory.getPointerKeyForInstanceField(returned, contents);
        FunctionResultKey joined =
            new FunctionResultKey(node, site, value.concreteType(), types, -2);
        getSystem()
            .newSideEffect(
                new UnaryOperator<PointsToSetVariable>() {
                  private boolean held;

                  @Override
                  public byte evaluate(PointsToSetVariable l, PointsToSetVariable entries) {
                    if (held || entries.getValue() == null || entries.getValue().isEmpty())
                      return NOT_CHANGED;
                    held = true;
                    getSystem().newConstraint(returnedContents, joined);
                    return NOT_CHANGED;
                  }

                  @Override
                  public int hashCode() {
                    return returnedContents.hashCode();
                  }

                  @Override
                  public boolean equals(Object o) {
                    return this == o;
                  }

                  @Override
                  public String toString() {
                    return "function result contents of " + returned;
                  }
                },
                factory.getPointerKeyForInstanceField(types, contents));
      }
    }

    /**
     * Gives a returned list a position its result types name, holding a value of its own.
     *
     * @param returned The list.
     * @param name The catalog's key naming the position.
     * @param position The position.
     */
    private void named(FunctionResultKey returned, ConstantKey<?> name, int position) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      getSystem().newConstraint(factory.getPointerKeyForObjectCatalog(returned), name);
      IField field = resolveRootField(getClassHierarchy(), String.valueOf(position));
      if (field == null) return;
      getSystem()
          .newConstraint(
              factory.getPointerKeyForInstanceField(returned, field),
              new FunctionResultKey(
                  node, site, value.concreteType(), returned.getResultTypes(), position));
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + site.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof FunctionResultOperator other
          && node.equals(other.node)
          && site.equals(other.site);
    }

    @Override
    public String toString() {
      return "function result of " + node;
    }
  }

  /**
   * Passes the positions a list or tuple of result types names on to the list a function returns
   * for it (wala/ML#1436); see {@link FunctionResultOperator}. Equal for the same returned list.
   */
  private final class FunctionPositionsOperator extends UnaryOperator<PointsToSetVariable> {
    private final FunctionResultOperator owner;
    private final FunctionResultKey returned;

    /** The positions passed on so far. */
    private final Set<Integer> named = HashSetFactory.make();

    private FunctionPositionsOperator(FunctionResultOperator owner, FunctionResultKey returned) {
      this.owner = owner;
      this.returned = returned;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      catalog
          .getValue()
          .foreach(
              c -> {
                // A catalog also names attributes; only an integer names a position.
                if (!(getSystem().getInstanceKey(c) instanceof ConstantKey<?> name)) return;
                Integer position = loopPosition(name.getValue());
                if (position != null && named.add(position)) owner.named(returned, name, position);
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return returned.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof FunctionPositionsOperator other && returned.equals(other.returned);
    }

    @Override
    public String toString() {
      return "function result positions of " + returned;
    }
  }

  /**
   * The position a catalog key names, if it names one: an integer, or a string of digits.
   *
   * @param value The catalog key's value.
   * @return The position, or {@code null} where the key names none, as for a value past an {@code
   *     int}'s range.
   */
  private static Integer loopPosition(Object value) {
    if (value instanceof Integer || value instanceof Long || value instanceof Short) {
      long position = ((Number) value).longValue();
      return position == (int) position ? (int) position : null;
    }
    if (value instanceof String s && !s.isEmpty() && s.chars().allMatch(Character::isDigit))
      try {
        return Integer.parseInt(s);
      } catch (NumberFormatException e) {
        return null;
      }
    return null;
  }

  private static IField resolveRootField(IClassHierarchy cha, String name) {
    return cha.resolveField(
        FieldReference.findOrCreate(
            PythonTypes.Root, Atom.findOrCreateUnicodeAtom(name), PythonTypes.Root));
  }

  /**
   * The store of a value into a slice of each list a subscripted object may be, {@code l[i:j] = m}
   * (wala/ML#1130): the value's elements flow into the list's operation contents, as {@link
   * StarredElementOperator} flows a starred element's, so a value that is no list or tuple is kept
   * whole. An object that is no list takes nothing.
   */
  public final class SliceStoreOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey value;

    /** The value's keys when its contents are invariant, else {@code null}. */
    private final InstanceKey[] values;

    private final int pc;
    private final Set<InstanceKey> stored = HashSetFactory.make();

    private SliceStoreOperator(PointerKey value, InstanceKey[] values, int pc) {
      this.value = value;
      this.values = values;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      // A side effect: the elements reach the list through the constraints registered here.
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> store(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers the store into one object the subscripted value may be.
     *
     * @param object The object.
     */
    private void store(InstanceKey object) {
      if (!stored.add(object)) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass list = cha.lookupClass(PythonTypes.list);
      if (list == null || !cha.isSubclassOf(object.concreteType(), list)) return;
      IField contents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
      if (contents == null) return;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      // Catalogued, as a literal's write of the field is, so a reader of the list's fields reads
      // the stored elements, at positions it does not know.
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(object),
              getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD));
      PointerKey target = factory.getPointerKeyForInstanceField(object, contents);
      StarredElementOperator operator = new StarredElementOperator(target, value, pc);
      if (values != null) for (InstanceKey v : values) operator.read(v);
      else getSystem().newSideEffect(operator, value);
    }

    @Override
    public int hashCode() {
      return value.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof SliceStoreOperator other && value.equals(other.value) && pc == other.pc;
    }

    @Override
    public String toString() {
      return "slice store at " + pc + " of " + value;
    }
  }

  /**
   * Flows the elements of each iterable a starred literal element may be into the literal's
   * operation contents (wala/ML#989): a list's or tuple's catalogued fields and its own appended
   * and operation contents. Any other iterable (an ndarray, a tensor shape, a generator) is stored
   * itself, as the literal stored it before, since its elements are not fields the analysis knows.
   */
  public final class StarredElementOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey target;
    private final PointerKey value;
    private final int pc;
    private final Set<InstanceKey> read = HashSetFactory.make();
    private boolean keptWhole;

    private StarredElementOperator(PointerKey target, PointerKey value, int pc) {
      this.target = target;
      this.value = value;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      // A side effect: the elements reach the literal through the constraints registered here.
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Registers the flow of one iterable's elements into the literal.
     *
     * @param iterable A key the starred value may be.
     */
    private void read(InstanceKey iterable) {
      if (!read.add(iterable)) return;
      IClassHierarchy cha = getClassHierarchy();
      IClass list = cha.lookupClass(PythonTypes.list);
      IClass tuple = cha.lookupClass(PythonTypes.tuple);
      IClass type = iterable.concreteType();
      if (!(list != null && cha.isSubclassOf(type, list))
          && !(tuple != null && cha.isSubclassOf(type, tuple))) {
        // Kept whole through an assignment from the starred value, so the tensor dataflow, which
        // walks assignments, sees it as it did when the literal stored the value as one element.
        // The assignment carries the value's whole points-to set: when it mixes a collection with
        // a non-collection, the collection is stored whole as well as unpacked (a superset).
        if (!keptWhole) {
          keptWhole = true;
          getSystem().newConstraint(target, assignOperator, value);
        }
        return;
      }
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField contents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
      IField appended = resolveRootField(cha, LIST_APPEND_CONTENTS_FIELD);
      if (contents != null)
        getSystem()
            .newConstraint(
                target, assignOperator, factory.getPointerKeyForInstanceField(iterable, contents));
      if (appended != null)
        getSystem()
            .newConstraint(
                target, assignOperator, factory.getPointerKeyForInstanceField(iterable, appended));
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(iterable, target, pc),
              factory.getPointerKeyForObjectCatalog(iterable));
    }

    @Override
    public int hashCode() {
      return target.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof StarredElementOperator other
          && target.equals(other.target)
          && pc == other.pc;
    }

    @Override
    public String toString() {
      return "starred element at " + pc + " into " + target;
    }
  }

  /**
   * Attaches to a fresh array the methods its type's model attaches per instance (wala/ML#1009):
   * each named attribute receives a fresh instance of the summary class the model's own allocators
   * attach, allocated at the same site, so a slice or an arithmetic result dispatches its methods
   * as an array the summaries allocate does. Per-instance attachment mirrors the NumPy summaries;
   * wala/ML#551 replaces both with class-level methods.
   *
   * @param node The node allocating the array.
   * @param pc The allocation's site.
   * @param array The fresh array.
   */
  private void attachArrayAttributes(CGNode node, int pc, InstanceKey array) {
    Map<String, TypeReference> attributes =
        freshArrayAttributes.get(array.concreteType().getReference());
    if (attributes == null) return;
    AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
    IClassHierarchy cha = getClassHierarchy();
    attributes.forEach(
        (name, type) -> {
          IField f = resolveRootField(cha, name);
          InstanceKey method = getInstanceKeyForAllocation(node, TypedSiteReference.at(pc, type));
          if (f != null && method != null)
            getSystem().newConstraint(factory.getPointerKeyForInstanceField(array, f), method);
        });
  }

  /**
   * Flows every value of a dictionary into a target as the dictionary's catalog names its keys, as
   * {@code d.items()}'s second component and {@code d.values()} hold them (wala/ML#1431). A key
   * that is a string or number constant names its value's field, as an element copy reads it. A key
   * that is any other object, such as a class, names its value through the reflected read that a
   * subscript by that key makes, so a value stored under a class is copied too. Equal for the same
   * (dictionary, target) pair, so the propagation system keeps one.
   */
  private final class DictValueCopyOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey dict;
    private final PointerKey target;

    private DictValueCopyOperator(InstanceKey dict, PointerKey target) {
      this.dict = dict;
      this.target = target;
    }

    @Override
    public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      // An instance's attributes are not the entries of the dictionary its class extends
      // (wala/ML#1500).
      Set<String> attributes = attributeNames(dict);
      catalog
          .getValue()
          .foreach(
              c -> {
                InstanceKey key = getSystem().getInstanceKey(c);
                if (key instanceof ConstantKey<?> constant
                    && (constant.getValue() instanceof String
                        || constant.getValue() instanceof Number)) {
                  if (attributes.contains(constant.getValue().toString())) return;
                  IField f = resolveRootField(cha, constant.getValue().toString());
                  if (f != null)
                    getSystem()
                        .newConstraint(
                            target, assignOperator, factory.getPointerKeyForInstanceField(dict, f));
                  return;
                }
                // Another constant, such as True or None, names no field, as an element copy reads
                // it; the reflected read would take the field of the string the constant prints as.
                if (key instanceof ConstantKey) return;
                for (Iterator<PointerKey> fields =
                        factory.getPointerKeysForReflectedFieldRead(dict, key);
                    fields.hasNext(); )
                  getSystem().newConstraint(target, assignOperator, fields.next());
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return dict.hashCode() * 31 + target.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DictValueCopyOperator other
          && dict.equals(other.dict)
          && target.equals(other.target);
    }

    @Override
    public String toString() {
      return "values of " + dict + " into " + target;
    }
  }

  /**
   * Flows every catalogued field of a list key into a contents field as the catalog's names arrive
   * (wala/ML#960). Equal for the same (from, contents) pair, so the propagation system keeps one.
   */
  private final class ElementCopyOperator extends UnaryOperator<PointsToSetVariable> {
    private final InstanceKey from;
    private final PointerKey contentsKey;
    private final int pc;

    private ElementCopyOperator(InstanceKey from, PointerKey contentsKey, int pc) {
      this.from = from;
      this.contentsKey = contentsKey;
      this.pc = pc;
    }

    @Override
    public byte evaluate(PointsToSetVariable l, PointsToSetVariable catalog) {
      if (catalog.getValue() == null) return NOT_CHANGED;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      catalog
          .getValue()
          .foreach(
              c -> {
                InstanceKey nameKey = getSystem().getInstanceKey(c);
                if (!(nameKey instanceof ConstantKey)) return;
                Object value = ((ConstantKey<?>) nameKey).getValue();
                // A literal's element fields are named by integer constants, a dictionary's by
                // strings; both name a field.
                if (!(value instanceof String) && !(value instanceof Number)) return;
                String name = value.toString();
                IField f = resolveRootField(cha, name);
                if (f == null) return;
                logger.fine(
                    () ->
                        "list operation at "
                            + pc
                            + ": field "
                            + name
                            + " of "
                            + from
                            + " into "
                            + contentsKey);
                getSystem()
                    .newConstraint(
                        contentsKey,
                        assignOperator,
                        factory.getPointerKeyForInstanceField(from, f));
              });
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return from.hashCode() * 31 + contentsKey.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ElementCopyOperator
          && ((ElementCopyOperator) o).from.equals(from)
          && ((ElementCopyOperator) o).contentsKey.equals(contentsKey);
    }

    @Override
    public String toString() {
      return "list-operation elements of " + from + " into " + contentsKey;
    }
  }

  /**
   * Whether a key is an instance of one of some classes or of their subclasses.
   *
   * @param key A key.
   * @param types The classes.
   * @return {@code true} iff the key's concrete type is one of the classes or a subclass of one.
   */
  private boolean isInstanceOf(InstanceKey key, Set<IClass> types) {
    IClass concrete = key.concreteType();
    if (concrete == null) return false;
    for (IClass type : types) if (getClassHierarchy().isSubclassOf(concrete, type)) return true;
    return false;
  }

  /**
   * An assignment that leaves out the instances of some classes and of their subclasses
   * (wala/ML#997); see {@link #setExcludingStores}. Equal for the same classes, so the propagation
   * system keeps one constraint per pair of variables, as for an assignment.
   */
  public final class ExcludingAssignOperator extends UnaryOperator<PointsToSetVariable> {
    /** The classes whose instances are left out. */
    private final Set<IClass> excluded;

    private ExcludingAssignOperator(Set<IClass> excluded) {
      this.excluded = excluded;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      MutableIntSet out = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                if (!isInstanceOf(getSystem().getInstanceKey(i), excluded)) out.add(i);
              });
      return lhs.addAll(out) ? CHANGED : NOT_CHANGED;
    }

    /**
     * Whether this assignment leaves out every value a variable holds, so that nothing flows across
     * it from that variable.
     *
     * @param rhs The variable assigned from.
     * @return {@code true} iff the variable holds a value and every one is left out.
     */
    public boolean excludesAll(PointsToSetVariable rhs) {
      IntSet values = rhs.getValue();
      if (values == null || values.isEmpty()) return false;
      IntIterator it = values.intIterator();
      while (it.hasNext())
        if (!isInstanceOf(getSystem().getInstanceKey(it.next()), excluded)) return false;
      return true;
    }

    /**
     * Whether this assignment leaves out a value.
     *
     * @param key The value.
     * @return {@code true} iff it is an instance of one of the classes left out.
     */
    public boolean excludes(InstanceKey key) {
      return isInstanceOf(key, excluded);
    }

    /**
     * Whether this assignment leaves out the instances of a class.
     *
     * @param type The class.
     * @return {@code true} iff the class is one of those left out.
     */
    public boolean excludesClass(TypeReference type) {
      IClass c = getClassHierarchy().lookupClass(type);
      return c != null && excluded.contains(c);
    }

    @Override
    public int hashCode() {
      return excluded.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ExcludingAssignOperator other && excluded.equals(other.excluded);
    }

    @Override
    public String toString() {
      return "assignment leaving out instances of " + excluded;
    }
  }

  /**
   * The parameter Keras's layer call protocol resolves for a layer's {@code call} (wala/ML#1249).
   */
  private static final String TRAINING_PARAMETER_NAME = "training";

  /**
   * The Keras functions that set the global learning phase, which a layer's {@code training} takes
   * in place of its default (wala/ML#1249).
   */
  private static final Set<String> LEARNING_PHASE_SETTERS =
      Set.of("set_learning_phase", "learning_phase_scope");

  /**
   * The {@code training} value of Keras's call context while a node runs (wala/ML#1249): the value
   * the innermost layer call the node runs inside resolved, which a layer called there without
   * {@code training}, or with {@code None}, takes in place of its default. {@code None} when no
   * enclosing layer call has a value.
   */
  public static final class TrainingContextKey implements PointerKey {

    /** The node. */
    private final CGNode node;

    private TrainingContextKey(CGNode node) {
      this.node = node;
    }

    /**
     * The node whose context this is.
     *
     * @return The node.
     */
    public CGNode getNode() {
      return this.node;
    }

    @Override
    public int hashCode() {
      return this.node.hashCode() * 4211;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof TrainingContextKey other && this.node.equals(other.node);
    }

    @Override
    public String toString() {
      return "[training context of " + this.node + "]";
    }
  }

  /**
   * The values the program may set as Keras's learning phase (wala/ML#1249), which a layer's {@code
   * training} takes where it would take its default.
   */
  private final PointerKey learningPhase =
      new PointerKey() {
        @Override
        public String toString() {
          return "[learning phase]";
        }
      };

  /**
   * The edges whose {@code training} resolution is installed (wala/ML#1249), each by its caller,
   * the call's instruction index and its target.
   */
  private final Set<List<Object>> resolvedTrainingEdges = HashSetFactory.make();

  /**
   * The values passed as {@code training} on a layer call (wala/ML#1249), each checked once the
   * analysis is solved: one the analysis cannot read may be any value.
   */
  private final List<PassedTraining> passedTrainings = new ArrayList<>();

  /** The nodes already read for a call that sets the learning phase (wala/ML#1249). */
  private final Set<CGNode> learningPhaseScanned = HashSetFactory.make();

  /**
   * The context key of a node (wala/ML#1249).
   *
   * @param node The node.
   * @return Its {@link TrainingContextKey}.
   */
  public PointerKey getTrainingContextKey(CGNode node) {
    return new TrainingContextKey(node);
  }

  /**
   * The learning phase key (wala/ML#1249).
   *
   * @return The key holding the values the program may set as Keras's learning phase.
   */
  public PointerKey getLearningPhaseKey() {
    return this.learningPhase;
  }

  /**
   * The key of the {@code None} constant.
   *
   * @return The key.
   */
  private InstanceKey noneKey() {
    return getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(null), null);
  }

  /**
   * Whether a formal of a layer call's target takes its argument converted, as {@code
   * Layer.__call__} converts its first argument, {@code inputs}, before it runs a program layer's
   * {@code call} (wala/ML#1428). A library layer's summary takes its input as it is.
   *
   * @param layerCall The layer call the edge makes, or {@code null}.
   * @param starred Whether a starred argument may bind the formal.
   * @param formal The formal's value number.
   * @return {@code true} iff the formal is a program layer's {@code inputs} and a conversion is
   *     named.
   */
  private boolean convertsInput(LayerCall layerCall, boolean starred, int formal) {
    return layerCall != null
        && !layerCall.summary()
        && !starred
        && formal == KERAS_CALL_INPUT_FORMAL
        && !callInputConversions.isEmpty();
  }

  /**
   * Binds a layer's {@code inputs} to the conversion of its argument (wala/ML#1428): a statement
   * over the argument, not a side effect, so the flow graph keeps the argument's edge to the formal
   * and its tensor state still reaches {@code call}, while {@link CallInputOperator} decides the
   * members. The caller's IR is untouched, so every walk from the formal back to its argument
   * crosses the call as before.
   *
   * @param caller The trampoline that applies the layer.
   * @param call Its call of {@code call}.
   * @param formal The formal {@code inputs}.
   * @param argument The argument.
   */
  private void bindConvertedInput(
      CGNode caller, PythonInvokeInstruction call, PointerKey formal, PointerKey argument) {
    synchronized (callInputArguments) {
      callInputArguments.computeIfAbsent(formal, k -> HashSetFactory.make()).add(argument);
    }
    getSystem()
        .newConstraint(
            formal,
            new CallInputOperator(
                caller, call.getCallSite().getProgramCounter(), List.of(), Set.of()),
            argument);
  }

  /**
   * The value number of a program layer's {@code inputs} in its {@code call}: after the function
   * object and {@code self}.
   */
  private static final int KERAS_CALL_INPUT_FORMAL = 3;

  /**
   * A call edge under Keras's layer call protocol (wala/ML#1249): a call of a program layer through
   * the object, {@code layer(x)}, which runs {@code Layer.__call__}, or a call of a library layer's
   * summary. A call of {@code layer.call(x)} or {@code super().call(x)} runs {@code call} alone and
   * is none.
   *
   * @param formal The value number of the target's {@code training} parameter, or {@code -1} when
   *     it declares none.
   * @param summary Whether the target is a library summary, whose {@code training} parameter has no
   *     default and whose body reads none, so the resolution goes to its context alone.
   */
  private record LayerCall(int formal, boolean summary) {}

  /**
   * The layer call an edge makes, if it makes one (wala/ML#1249). A library layer's is a call of a
   * {@code __call__} or {@code call} summary of a layer library ({@link #setLayerLibraries}). The
   * edge into a program layer's {@code call}, a method no summary declares, comes from the
   * trampoline that serves a call of the object, the one that also builds the layer lazily ({@link
   * PythonInstanceMethodTrampolineTargetSelector}).
   *
   * @param caller The caller.
   * @param target The target.
   * @return The layer call, or {@code null} when the edge is none.
   */
  private LayerCall layerCall(CGNode caller, CGNode target) {
    String type = target.getMethod().getDeclaringClass().getName().toString();
    boolean summary =
        isIn(type, layerLibraries)
            && (type.endsWith("/" + CALLABLE_METHOD_NAME)
                || type.endsWith("/" + CALLABLE_METHOD_NAME_FOR_KERAS_MODELS));
    boolean program =
        !TrampolineReceiverContextSelector.isSummaryBody(target.getMethod())
            && type.endsWith("/" + CALLABLE_METHOD_NAME_FOR_KERAS_MODELS)
            && caller.getMethod().getDeclaringClass() instanceof PythonInstanceMethodTrampoline
            && caller.getMethod().getName().toString().endsWith("$object");
    if (!summary && !program) return null;
    return new LayerCall(trainingFormal(target), summary);
  }

  /**
   * The value number of a node's {@code training} parameter.
   *
   * @param node The node.
   * @return The value number, or {@code -1} when the node declares no such parameter.
   */
  private static int trainingFormal(CGNode node) {
    IR ir = node.getIR();
    if (ir == null) return -1;
    for (int vn = 2; vn <= node.getMethod().getNumberOfParameters(); vn++) {
      String[] names = ir.getLocalNames(0, vn);
      if (names != null && Arrays.asList(names).contains(TRAINING_PARAMETER_NAME)) return vn;
    }
    return -1;
  }

  /**
   * The constants an argument holds when its pointer key is implicit, as a constant's is.
   *
   * @param caller The caller.
   * @param use The argument's value number.
   * @return The constants, or {@code null} when the key is not implicit.
   */
  private InstanceKey[] implicitArgumentConstants(CGNode caller, int use) {
    if (!getSystem().isImplicit(getPointerKeyForLocal(caller, use))) return null;
    SymbolTable symbolTable = caller.getIR().getSymbolTable();
    if (!symbolTable.isConstant(use)) return new InstanceKey[0];
    Object value = symbolTable.getConstantValue(use);
    return new InstanceKey[] {
      getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(value), value)
    };
  }

  /**
   * Installs Keras's resolution of a layer's {@code training} on a layer call edge (wala/ML#1249):
   * an explicit value other than {@code None}; else, for a value passed as {@code None} or not
   * passed, the caller's context other than {@code None}; else the learning phase the program may
   * set and the default of the layer's {@code call}, or {@code None} without one. Keras 2.9's
   * {@code Layer._set_training_mode} resolves it so, and the layer's call runs in the resolved
   * value as its context. A layer whose {@code call} declares no {@code training} sets its context
   * to the value passed as {@code training}, {@code None} included, or else keeps its caller's.
   *
   * @param caller The caller.
   * @param call The call.
   * @param target The layer's node.
   * @param layerCall The layer call.
   * @param explicitKey The key of the value passed as {@code training}, or {@code null}.
   * @param explicitConstants The constants passed as {@code training}, or {@code null}.
   * @param defaultKey The key of the default of the target's {@code training}, or {@code null}.
   */
  private void resolveTraining(
      CGNode caller,
      SSAAbstractInvokeInstruction call,
      CGNode target,
      LayerCall layerCall,
      PointerKey explicitKey,
      InstanceKey[] explicitConstants,
      PointerKey defaultKey) {
    if (!resolvedTrainingEdges.add(List.of(caller, call.iIndex(), target))) return;
    PointerKey context = getTrainingContextKey(target);
    boolean passed = explicitKey != null || explicitConstants != null;
    if (layerCall.formal() < 0) {
      if (explicitConstants != null)
        for (InstanceKey constant : explicitConstants) getSystem().newConstraint(context, constant);
      else if (explicitKey != null) getSystem().newConstraint(context, assignOperator, explicitKey);
      else getSystem().newConstraint(context, assignOperator, getTrainingContextKey(caller));
      return;
    }
    PointerKey resolved =
        layerCall.summary() ? context : getPointerKeyForLocal(target, layerCall.formal());
    if (!layerCall.summary()) getSystem().newConstraint(context, assignOperator, resolved);
    addTrainingResolution(
        resolved,
        caller,
        passed ? explicitKey : null,
        passed ? explicitConstants : null,
        defaultKey,
        passed);
    if (explicitKey != null)
      passedTrainings.add(new PassedTraining(explicitKey, resolved, caller, defaultKey));
  }

  /**
   * Adds the side effect that resolves a layer's {@code training} into a key (wala/ML#1249); see
   * {@link #resolveTraining}.
   *
   * @param resolved The key the resolved values go to.
   * @param caller The caller, whose context a value not passed or passed as {@code None} takes.
   * @param explicitKey The key of the value passed, or {@code null}.
   * @param explicitConstants The constants passed, or {@code null}.
   * @param defaultKey The key of the default, or {@code null} for none, which is {@code None}.
   * @param passed Whether a value is passed.
   */
  private void addTrainingResolution(
      PointerKey resolved,
      CGNode caller,
      PointerKey explicitKey,
      InstanceKey[] explicitConstants,
      PointerKey defaultKey,
      boolean passed) {
    List<PointerKey> inputs = new ArrayList<>();
    inputs.add(getTrainingContextKey(caller));
    inputs.add(this.learningPhase);
    int defaultIndex = -1, explicitIndex = -1;
    if (defaultKey != null) {
      defaultIndex = inputs.size();
      inputs.add(defaultKey);
    }
    if (explicitKey != null) {
      explicitIndex = inputs.size();
      inputs.add(explicitKey);
    }
    getSystem()
        .newSideEffect(
            new TrainingResolutionOperator(
                resolved, passed, explicitConstants, defaultIndex, explicitIndex),
            inputs.toArray(new PointerKey[0]));
  }

  /**
   * Resolves a layer's {@code training} from the value passed, the caller's context, the learning
   * phase and the default (wala/ML#1249); see {@link #resolveTraining}. Its inputs are the caller's
   * context, the learning phase, then the default and the value passed when there are such.
   */
  private final class TrainingResolutionOperator extends AbstractOperator<PointsToSetVariable> {
    private final PointerKey resolved;
    private final boolean passed;
    private final InstanceKey[] explicitConstants;
    private final int defaultIndex;
    private final int explicitIndex;

    private TrainingResolutionOperator(
        PointerKey resolved,
        boolean passed,
        InstanceKey[] explicitConstants,
        int defaultIndex,
        int explicitIndex) {
      this.resolved = resolved;
      this.passed = passed;
      this.explicitConstants = explicitConstants;
      this.defaultIndex = defaultIndex;
      this.explicitIndex = explicitIndex;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable[] rhs) {
      InstanceKey none = noneKey();
      Set<InstanceKey> ret = HashSetFactory.make();
      boolean unresolved = !this.passed;
      if (this.explicitConstants != null)
        for (InstanceKey constant : this.explicitConstants)
          if (none.equals(constant)) unresolved = true;
          else ret.add(constant);
      if (this.explicitIndex >= 0) {
        for (InstanceKey key : instances(rhs[this.explicitIndex]))
          if (none.equals(key)) unresolved = true;
          else ret.add(key);
      }
      if (unresolved) {
        boolean contextNone = false;
        for (InstanceKey key : instances(rhs[0]))
          if (none.equals(key)) contextNone = true;
          else ret.add(key);
        if (contextNone) {
          ret.addAll(instances(rhs[1]));
          if (this.defaultIndex >= 0) ret.addAll(instances(rhs[this.defaultIndex]));
          else ret.add(none);
        }
      }
      for (InstanceKey key : ret) getSystem().newConstraint(this.resolved, key);
      return NOT_CHANGED;
    }

    /**
     * The instances a variable holds.
     *
     * @param variable The variable.
     * @return Its instances.
     */
    private Set<InstanceKey> instances(PointsToSetVariable variable) {
      Set<InstanceKey> ret = HashSetFactory.make();
      if (variable.getValue() != null)
        variable.getValue().foreach(i -> ret.add(getSystem().getInstanceKey(i)));
      return ret;
    }

    @Override
    public int hashCode() {
      return this.resolved.hashCode() * 7907;
    }

    @Override
    public boolean equals(Object o) {
      return this == o;
    }

    @Override
    public String toString() {
      return "training resolution into " + this.resolved;
    }
  }

  /**
   * A value passed as {@code training} on a layer call (wala/ML#1249), which may be any value when
   * the analysis cannot read it.
   */
  private static final class PassedTraining {

    /** The value passed. */
    private final PointerKey passed;

    /** The key the resolved values go to. */
    private final PointerKey resolved;

    /** The caller. */
    private final CGNode caller;

    /** The key of the default, or {@code null}. */
    private final PointerKey defaultKey;

    /** Whether it was read as any value. */
    private boolean opened;

    private PassedTraining(
        PointerKey passed, PointerKey resolved, CGNode caller, PointerKey defaultKey) {
      this.passed = passed;
      this.resolved = resolved;
      this.caller = caller;
      this.defaultKey = defaultKey;
    }
  }

  /**
   * Revises what the {@code training} resolution read once the analysis is solved (wala/ML#1249),
   * so the analysis solves again:
   *
   * <ul>
   *   <li>A value passed as {@code training} that holds nothing may be any {@code bool}, and may be
   *       {@code None}, so it also resolves as one not passed.
   *   <li>A reached node whose context holds nothing may run in any context.
   *   <li>A call of a reached node that sets the learning phase gives it the values it passes.
   * </ul>
   *
   * @return {@code true} iff something was revised, so the analysis must be solved again.
   */
  private boolean reviseTrainingContexts() {
    boolean revised = false;
    InstanceKey bool = null;
    for (PassedTraining passed : passedTrainings) {
      if (passed.opened) continue;
      IntSet value = getSystem().findOrCreatePointsToSet(passed.passed).getValue();
      if (value != null && !value.isEmpty()) continue;
      passed.opened = true;
      if (bool == null) bool = getScalarTypeKey(passed.caller, 0, PYTHON_BOOL);
      if (bool != null) getSystem().newConstraint(passed.resolved, bool);
      addTrainingResolution(passed.resolved, passed.caller, null, null, passed.defaultKey, false);
      revised = true;
    }
    // A node whose context holds nothing, which an edge that passes no context on may leave it,
    // may run in any, as may every node it calls; the layer calls it makes then resolve as in one.
    for (CGNode node : getCallGraph()) {
      PointerKey context = getTrainingContextKey(node);
      IntSet value = getSystem().findOrCreatePointsToSet(context).getValue();
      if (value != null && !value.isEmpty()) continue;
      if (bool == null) bool = getScalarTypeKey(node, 0, PYTHON_BOOL);
      if (bool != null) getSystem().newConstraint(context, bool);
      getSystem().newConstraint(context, noneKey());
      revised = true;
    }
    for (CGNode node : getCallGraph()) {
      if (!learningPhaseScanned.add(node)) continue;
      IR ir = node.getIR();
      if (ir == null) continue;
      DefUse du = node.getDU();
      for (SSAInstruction inst : ir.getInstructions())
        if (inst instanceof PythonInvokeInstruction call
            && setsLearningPhase(ir.getSymbolTable(), du.getDef(call.getUse(0)))) {
          int value = -1;
          if (call.getNumberOfPositionalParameters() > 1) value = call.getUse(1);
          else if (call.getKeywords().contains("value")) value = call.getUse("value");
          logger.fine(() -> "Learning phase set by " + call + " in " + node + ".");
          if (value < 0) continue;
          InstanceKey[] constants = implicitArgumentConstants(node, value);
          if (constants != null)
            for (InstanceKey constant : constants)
              revised |= getSystem().newConstraint(this.learningPhase, constant);
          else
            revised |=
                getSystem()
                    .newConstraint(
                        this.learningPhase, assignOperator, getPointerKeyForLocal(node, value));
        }
    }
    return revised;
  }

  /**
   * Whether an instruction reads a function that sets Keras's learning phase off an object, as
   * {@code tf.keras.backend.set_learning_phase} is read off {@code tf.keras.backend}.
   *
   * @param symbolTable The symbol table of the instruction's body.
   * @param def The instruction defining a call's function.
   * @return {@code true} iff it reads such a function.
   */
  private static boolean setsLearningPhase(SymbolTable symbolTable, SSAInstruction def) {
    if (def instanceof AstPropertyRead read)
      return symbolTable.isStringConstant(read.getMemberRef())
          && LEARNING_PHASE_SETTERS.contains(symbolTable.getStringValue(read.getMemberRef()));
    if (def instanceof SSAGetInstruction get)
      return LEARNING_PHASE_SETTERS.contains(get.getDeclaredField().getName().toString());
    return false;
  }

  /**
   * Solves, then revises what was read off a list literal that the program may change in a way the
   * analysis does not record, and solves again, until nothing is left to revise: each slice of such
   * a literal is widened (wala/ML#1250), and each count of one, an {@code enumerate} index or a
   * {@code len}, may be any {@code int} (wala/ML#1246), and each negative subscript of one is read
   * as more of its elements (wala/ML#1398). A slice trims a literal to its elements in range, and a
   * count takes its length, only while nothing may have grown, shrunk or reordered the list ({@link
   * SliceResultOperator}, {@link ContainerCountOperator}), and whether something may is known only
   * once the call graph is built: the routes include {@code extend} and {@code insert}, a slice
   * assignment, a call that resolves to no target, and a function the call graph does not reach
   * ({@link ContainerMutations}). It also revises the {@code training} values Keras's call context
   * gives layers, which can be read only once the analysis is solved (wala/ML#1249). When nothing
   * is left to revise, the mutations the last check read are recorded as those of the built call
   * graph, but only when no solve ran after they were read; otherwise they are read again on first
   * use.
   *
   * @return The solver.
   */
  @Override
  protected IPointsToSolver makeSolver() {
    IPointsToSolver solver = super.makeSolver();
    return monitor -> {
      solver.solve(monitor);
      solves++;
      while (true) {
        // Both checks run every round, so one's revision does not put off the other's.
        boolean lists = reviseForChangedLists();
        boolean contexts = reviseTrainingContexts();
        boolean guards = validateGuards();
        boolean defaults = reviseUnseenDefaults();
        if (!lists && !contexts && !guards && !defaults) break;
        solver.solve(monitor);
        solves++;
      }
      if (scannedMutations != null && scannedMutationsSolves == solves)
        ContainerMutations.remember(this, scannedMutations);
    };
  }

  /** How many times the analysis was solved, so a scan read before the last solve is not kept. */
  private int solves;

  /** The mutations the last check read, or {@code null}. */
  private ContainerMutations scannedMutations;

  /** The value of {@link #solves} when {@link #scannedMutations} was read. */
  private int scannedMutationsSolves;

  /**
   * Widens each slice, opens each count, and widens each negative subscript of a list literal that
   * the program may change unrecorded and that is not revised yet, and opens each count and grows
   * each negative subscript of one an {@code append} is called on; see {@link #makeSolver}. It also
   * demotes the positions of each list a read trusted them of that the program may change
   * (wala/ML#1486); see {@link #demotePositions}.
   *
   * @return {@code true} iff something was revised, so the analysis must be solved again.
   */
  private boolean reviseForChangedLists() {
    boolean revised = false;
    // A count of an argument that holds no container, such as `len` of a value the analysis does
    // not
    // model, may be any `int`, as the summary's allocation was.
    // An index whose call passes a `start` does not count from `0`.
    for (StartedIndex started : startedIndices)
      if (!started.opened && mayPassStart(started.node)) {
        started.opened = true;
        getSystem().newConstraint(started.result, started.unknown);
        revised = true;
      }
    // An extreme is any element once its call may pass a `key` or a `default`, or once a position
    // of a literal it read holds no constant after the solve (wala/ML#1521).
    for (ExtremeReadOperator extreme : extremeReads)
      if (!extreme.opened && (!extreme.pending.isEmpty() || mayPassKeyword(extreme.node))) {
        extreme.open();
        revised = true;
      }
    for (UncountedArgument uncounted : uncountedArguments) {
      if (uncounted.opened) continue;
      IntSet argument = getSystem().findOrCreatePointsToSet(uncounted.argument).getValue();
      if (argument == null || argument.isEmpty()) {
        uncounted.opened = true;
        getSystem().newConstraint(uncounted.result, uncounted.unknown);
        revised = true;
      }
    }
    if (revised) return true;
    List<LiteralSlice> slices = literalSlices.stream().filter(s -> !s.widened).toList();
    List<LiteralCount> counts = literalCounts.stream().filter(c -> !c.opened).toList();
    List<LiteralNegativeRead> negatives =
        literalNegativeReads.stream().filter(n -> !n.widened).toList();
    List<InstanceKey> positioned = positionedLists();
    if (slices.isEmpty() && counts.isEmpty() && negatives.isEmpty() && positioned.isEmpty())
      return false;
    ContainerMutations mutations = ContainerMutations.compute(this, nonResizingLibraries);
    scannedMutations = mutations;
    scannedMutationsSolves = solves;
    for (LiteralSlice slice : slices)
      if (mutations.mayRepositionUnappended(this, slice.literal)) {
        slice.widen();
        revised = true;
      }
    // A count is opened on an `append` as well, whatever it appends: one of a value whose
    // points-to set is empty grows the list but adds nothing to its appended contents, whose
    // growth `ContainerCountOperator` watches (wala/ML#1412).
    for (LiteralCount count : counts)
      if (mutations.mayRepositionUnappended(this, count.literal)
          || mutations.isAppended(this, count.literal)) {
        count.open();
        revised = true;
      }
    for (LiteralNegativeRead negative : negatives)
      if (mutations.mayRepositionUnappended(this, negative.literal)) {
        negative.widen();
        revised = true;
      } else if (!negative.grown && mutations.isAppended(this, negative.literal)) {
        negative.grow();
        revised = true;
      }
    // A list whose positions a read trusted holds them no longer once the program may change it
    // (wala/ML#1486).
    for (InstanceKey list : positioned)
      if ((mutations.isAppended(this, list)
              || mutations.mayRepositionUnappended(this, list)
              || mutations.mayHoldUnrecordedElement(this, list))
          && demotePositions(list)) revised = true;
    return revised;
  }

  /**
   * The lists whose numbered fields a positional read or a constant subscript under an exact prefix
   * read as their positions, and that are not demoted (wala/ML#1486). A tuple cannot change.
   *
   * @return The lists.
   */
  private List<InstanceKey> positionedLists() {
    Set<InstanceKey> keys = HashSetFactory.make(positionalReads.keySet());
    keys.addAll(skippedContentsReads.keySet());
    keys.addAll(extremeLiterals.keySet());
    List<InstanceKey> ret = new ArrayList<>();
    for (InstanceKey key : keys)
      if (!demotedPositions.contains(key)
          && key.concreteType().getReference().equals(PythonTypes.list)) ret.add(key);
    return ret;
  }

  /**
   * The literal lists and tuples an {@code enumerate} index or a {@code len} took its values from
   * (wala/ML#1246), each opened to any {@code int} once the program may change the list unrecorded;
   * see {@link #makeSolver}.
   */
  private final List<LiteralCount> literalCounts = new ArrayList<>();

  /**
   * Supplies the values of an {@code enumerate} index or a {@code len} result, which their
   * builtins' summaries allocate as an {@code int} of unknown value, from the container counted
   * (wala/ML#1246); see {@link ContainerCountOperator}.
   *
   * @param result The index or the result.
   * @param unknown The {@code int} of unknown value the summary allocates, or {@code null}.
   * @param argument The container counted.
   * @param indices Whether the values are the indices of the container's elements, as an {@code
   *     enumerate} index's are, rather than its length.
   */
  void addCountConstraints(
      PointerKey result, InstanceKey unknown, PointerKey argument, boolean indices, CGNode node) {
    getSystem().newSideEffect(new ContainerCountOperator(result, unknown, indices), argument);
    if (unknown != null) {
      uncountedArguments.add(new UncountedArgument(argument, result, unknown));
      if (indices) startedIndices.add(new StartedIndex(node, result, unknown));
    }
  }

  /**
   * The {@code enumerate} indices whose call may pass a {@code start}, each given any {@code int}
   * if one does once the analysis is solved (wala/ML#1246); see {@link #makeSolver}.
   */
  private final List<StartedIndex> startedIndices = new ArrayList<>();

  /**
   * An {@code enumerate} index, which counts from {@code 0} only when its call passes no {@code
   * start}. The summary reads no {@code start}, so the calls of its node are read for one.
   */
  private static final class StartedIndex {

    /** The {@code enumerate} summary's node. */
    private final CGNode node;

    /** The index. */
    private final PointerKey result;

    /** The {@code int} of unknown value. */
    private final InstanceKey unknown;

    /** Whether the index was given any {@code int}. */
    private boolean opened;

    private StartedIndex(CGNode node, PointerKey result, InstanceKey unknown) {
      this.node = node;
      this.result = result;
      this.unknown = unknown;
    }
  }

  /**
   * Whether a call of an {@code enumerate} node may pass a {@code start}: by position, by keyword,
   * through a starred or a double-starred argument, or by a call this cannot read, such as one a
   * summary makes.
   *
   * @param node The {@code enumerate} summary's node.
   * @return {@code true} iff a call of the node may pass a {@code start}.
   */
  private boolean mayPassStart(CGNode node) {
    return someCallMay(
        node,
        // The function, the iterable and a `start` are the positional arguments.
        invoke ->
            invoke.getNumberOfPositionalParameters() > 2
                || invoke.getKeywords().contains("start")
                // A `**` argument is the keyword the front end names "null".
                || invoke.getKeywords().contains("null")
                || invoke.getStarredPositions().length > 0);
  }

  /**
   * Whether a call of a node may do what a test tells: one the test holds of, or one this cannot
   * read, such as one a summary makes.
   *
   * @param node A summary's node.
   * @param test The test of a call.
   * @return {@code true} iff a call of the node may do it.
   */
  private boolean someCallMay(CGNode node, Predicate<PythonInvokeInstruction> test) {
    CallGraph cg = getCallGraph();
    for (Iterator<CGNode> callers = cg.getPredNodes(node); callers.hasNext(); ) {
      CGNode caller = callers.next();
      IR ir = caller.getIR();
      for (Iterator<CallSiteReference> sites = cg.getPossibleSites(caller, node);
          sites.hasNext(); ) {
        CallSiteReference site = sites.next();
        if (ir == null) return true;
        for (SSAAbstractInvokeInstruction call : ir.getCalls(site))
          if (!(call instanceof PythonInvokeInstruction invoke) || test.test(invoke)) return true;
      }
    }
    return false;
  }

  /**
   * The counts whose argument may turn out to hold no container, each given any {@code int} if it
   * holds none once the analysis is solved (wala/ML#1246); see {@link #makeSolver}.
   */
  private final List<UncountedArgument> uncountedArguments = new ArrayList<>();

  /**
   * The argument of an {@code enumerate} index or a {@code len} result, which gives the count any
   * {@code int} if it holds no container once the analysis is solved.
   */
  private static final class UncountedArgument {

    /** The container counted. */
    private final PointerKey argument;

    /** The index or the length. */
    private final PointerKey result;

    /** The {@code int} of unknown value. */
    private final InstanceKey unknown;

    /** Whether the count was given any {@code int}. */
    private boolean opened;

    private UncountedArgument(PointerKey argument, PointerKey result, InstanceKey unknown) {
      this.argument = argument;
      this.result = result;
      this.unknown = unknown;
    }
  }

  /**
   * The values of an {@code enumerate} index or a {@code len} result, by the containers the
   * argument may be (wala/ML#1246). A list or tuple literal of known length {@code n} gives the
   * constants {@code 0} through {@code n - 1} to an index and {@code n} to a length, until the list
   * may have grown: once its appended or operation contents fill, as the analysis solves, or once
   * the scan of the built call graph finds the program may change it otherwise ({@link
   * #makeSolver}), the values include any {@code int}. Any other container gives any {@code int},
   * as the summary's allocation did.
   */
  private final class ContainerCountOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey result;
    private final InstanceKey unknown;
    private final boolean indices;
    private final Set<InstanceKey> counted = HashSetFactory.make();

    private ContainerCountOperator(PointerKey result, InstanceKey unknown, boolean indices) {
      this.result = result;
      this.unknown = unknown;
      this.indices = indices;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> count(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Adds the values a container gives.
     *
     * @param container A container the argument may be.
     */
    private void count(InstanceKey container) {
      if (!counted.add(container)) return;
      int length = literalLength(container);
      if (length < 0) {
        if (unknown != null) getSystem().newConstraint(result, unknown);
        return;
      }
      logger.fine(() -> "count of " + container + " of length " + length + " into " + result);
      if (indices)
        for (int i = 0; i < length; i++)
          getSystem()
              .newConstraint(
                  result, getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(i), i));
      else
        getSystem()
            .newConstraint(
                result,
                getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(length), length));
      LiteralCount literalCount = new LiteralCount(container, result, unknown);
      literalCounts.add(literalCount);
      // A list that grows as the analysis solves, by `append` or an operation, has no fixed length.
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field == null) continue;
        getSystem()
            .newSideEffect(
                new UnaryOperator<PointsToSetVariable>() {
                  @Override
                  public byte evaluate(PointsToSetVariable l, PointsToSetVariable contents) {
                    if (contents.getValue() != null && !contents.getValue().isEmpty())
                      literalCount.open();
                    return NOT_CHANGED;
                  }

                  @Override
                  public int hashCode() {
                    return literalCount.hashCode();
                  }

                  @Override
                  public boolean equals(Object o) {
                    return this == o;
                  }

                  @Override
                  public String toString() {
                    return "growth of " + container + " opening " + result;
                  }
                },
                factory.getPointerKeyForInstanceField(container, field));
      }
    }

    @Override
    public int hashCode() {
      return result.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ContainerCountOperator other
          && result.equals(other.result)
          && indices == other.indices;
    }

    @Override
    public String toString() {
      return (indices ? "indices" : "length") + " of the argument into " + result;
    }
  }

  /**
   * A count of a list or tuple literal, which can be opened to any {@code int} once the list may
   * have changed (wala/ML#1246).
   */
  private final class LiteralCount {

    /** The counted literal. */
    private final InstanceKey literal;

    /** The index or the length. */
    private final PointerKey result;

    /** The {@code int} of unknown value, or {@code null}. */
    private final InstanceKey unknown;

    /** Whether the count may be any {@code int}. */
    private boolean opened;

    private LiteralCount(InstanceKey literal, PointerKey result, InstanceKey unknown) {
      this.literal = literal;
      this.result = result;
      this.unknown = unknown;
    }

    /** Adds the {@code int} of unknown value to the count. */
    private void open() {
      if (opened) return;
      opened = true;
      logger.fine(() -> "opening the count of " + literal + " in " + result);
      if (unknown != null) getSystem().newConstraint(result, unknown);
    }
  }

  /**
   * The length of a list or tuple literal: one program code allocates, whose elements sit at the
   * constant indices {@code 0} through {@code n - 1}. A list a summary allocates stands in for a
   * value whose length the summary does not model (`tf.unstack` writes one stand-in piece at a few
   * constant indices), so its constant writes are not its length (wala/ML#993). A summary's tuple
   * keeps its length: {@code zip} and {@code enumerate} pairs are fixed.
   *
   * @param key A key.
   * @return The length, or {@code -1} when the key is no such literal.
   */
  private int literalLength(InstanceKey key) {
    // A copy `Layer.__call__` makes of a structure in its input has its source's positions
    // (wala/ML#1428).
    if (key instanceof CallInputKey copy && !copy.isLeaf()) return literalLength(copy.getSource());
    if (!(key instanceof AllocationSiteInNode asin)) return -1;
    IClassHierarchy cha = getClassHierarchy();
    IClass list = cha.lookupClass(PythonTypes.list);
    IClass tuple = cha.lookupClass(PythonTypes.tuple);
    IClass type = key.concreteType();
    boolean isList = list != null && cha.isSubclassOf(type, list);
    if (!isList && !(tuple != null && cha.isSubclassOf(type, tuple))) return -1;
    if (isList && asin.getNode().getMethod().isWalaSynthetic()) return -1;
    return knownTupleLength(asin);
  }

  /** The extremes of {@code min} and {@code max} calls with one positional argument. */
  private final List<ExtremeReadOperator> extremeReads = new ArrayList<>();

  /**
   * The extremes that read a literal's positions, by literal, each opened once the literal is
   * demoted ({@link #demotePositions}).
   */
  private final Map<InstanceKey, List<ExtremeReadOperator>> extremeLiterals = HashMapFactory.make();

  /**
   * Supplies the result of a {@code min} or {@code max} call with one positional argument, the
   * element its summary reads (wala/ML#1521); see {@link ExtremeReadOperator}.
   *
   * @param result The result.
   * @param element The field holding every element of the argument, as the summary copies them.
   * @param argument The argument.
   * @param max Whether the call is to {@code max} rather than {@code min}.
   * @param node The summary's node.
   */
  void addExtremeConstraints(
      PointerKey result, PointerKey element, PointerKey argument, boolean max, CGNode node) {
    ExtremeReadOperator extreme = new ExtremeReadOperator(result, element, max, node);
    extremeReads.add(extreme);
    getSystem().newSideEffect(extreme, argument);
  }

  /**
   * Whether a call of a node may pass a keyword argument, such as the {@code key} or {@code
   * default} of {@code min} and {@code max}: by keyword, through a starred or a double-starred
   * argument, or by a call this cannot read, such as one a summary makes.
   *
   * @param node The summary's node.
   * @return {@code true} iff a call of the node may pass a keyword argument.
   */
  private boolean mayPassKeyword(CGNode node) {
    return someCallMay(
        node, invoke -> !invoke.getKeywords().isEmpty() || invoke.getStarredPositions().length > 0);
  }

  /**
   * The value a numeric constant compares by, exactly.
   *
   * @param key An instance key.
   * @return The value, or {@code null} when the key is no finite numeric constant. A Boolean is no
   *     numeric constant here.
   */
  private static BigDecimal numericValue(InstanceKey key) {
    if (!(key instanceof ConstantKey<?> constant)) return null;
    Object value = constant.getValue();
    if (value instanceof Double || value instanceof Float) {
      double d = ((Number) value).doubleValue();
      return Double.isFinite(d) ? new BigDecimal(d) : null;
    }
    if (value instanceof Integer || value instanceof Long || value instanceof BigInteger)
      return new BigDecimal(value.toString());
    return null;
  }

  /**
   * The result of a {@code min} or {@code max} call with one positional argument, by the containers
   * the argument may be (wala/ML#1521). A list or tuple display whose positions each hold one
   * numeric constant gives its extreme element alone: the first largest for {@code max}, the first
   * smallest for {@code min}, as the builtins return. The result is opened to any element of the
   * argument, as the summary reads it, once the argument may be any other container, once a
   * position holds anything else, once the literal is demoted because the program may change it
   * ({@link #demotePositions}), or, as the analysis is solved ({@link #reviseForChangedLists}),
   * once a position holds nothing or a call of the node may pass a {@code key} or a {@code
   * default}, either of which may return another value.
   */
  private final class ExtremeReadOperator extends UnaryOperator<PointsToSetVariable> {
    private final PointerKey result;
    private final PointerKey element;
    private final boolean max;
    private final CGNode node;
    private final Set<InstanceKey> read = HashSetFactory.make();

    /** The literals read whose positions do not each hold one numeric constant yet. */
    private final Set<InstanceKey> pending = HashSetFactory.make();

    /** Whether the result may be any element. */
    private boolean opened;

    private ExtremeReadOperator(PointerKey result, PointerKey element, boolean max, CGNode node) {
      this.result = result;
      this.element = element;
      this.max = max;
      this.node = node;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() != null) rhs.getValue().foreach(i -> read(getSystem().getInstanceKey(i)));
      return NOT_CHANGED;
    }

    /**
     * Reads a container the argument may be.
     *
     * @param container The container.
     */
    private void read(InstanceKey container) {
      if (opened || !read.add(container)) return;
      int length = holdsPositions(container) ? literalLength(container) : -1;
      if (length < 1) {
        open();
        return;
      }
      List<PointerKey> positions = positions(container, length);
      if (positions == null) {
        open();
        return;
      }
      pending.add(container);
      extremeLiterals.computeIfAbsent(container, k -> new ArrayList<>()).add(this);
      ExtremeReadOperator extreme = this;
      for (PointerKey position : positions)
        getSystem()
            .newSideEffect(
                new UnaryOperator<PointsToSetVariable>() {
                  @Override
                  public byte evaluate(PointsToSetVariable l, PointsToSetVariable r) {
                    fold(container, positions);
                    return NOT_CHANGED;
                  }

                  @Override
                  public int hashCode() {
                    return extreme.hashCode() * 31 + container.hashCode();
                  }

                  @Override
                  public boolean equals(Object o) {
                    return this == o;
                  }

                  @Override
                  public String toString() {
                    return "position of " + container + " folding into " + result;
                  }
                },
                position);
      fold(container, positions);
    }

    /**
     * The numbered fields of a literal.
     *
     * @param container The literal.
     * @param length Its length.
     * @return The fields' pointer keys, or {@code null} when a field does not resolve.
     */
    private List<PointerKey> positions(InstanceKey container, int length) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      List<PointerKey> ret = new ArrayList<>();
      for (int i = 0; i < length; i++) {
        IField field = resolveRootField(cha, Integer.toString(i));
        if (field == null) return null;
        ret.add(factory.getPointerKeyForInstanceField(container, field));
      }
      return ret;
    }

    /**
     * Adds a literal's extreme element to the result once each position holds one numeric constant,
     * and opens the result once one holds anything else.
     *
     * @param container The literal.
     * @param positions Its numbered fields.
     */
    private void fold(InstanceKey container, List<PointerKey> positions) {
      if (opened) return;
      InstanceKey best = null;
      BigDecimal bestValue = null;
      for (PointerKey position : positions) {
        IntSet values = getSystem().findOrCreatePointsToSet(position).getValue();
        if (values == null || values.isEmpty()) return;
        if (values.size() > 1) {
          open();
          return;
        }
        InstanceKey value = getSystem().getInstanceKey(values.intIterator().next());
        BigDecimal number = numericValue(value);
        if (number == null) {
          open();
          return;
        }
        if (bestValue == null
            || (max ? number.compareTo(bestValue) > 0 : number.compareTo(bestValue) < 0)) {
          best = value;
          bestValue = number;
        }
      }
      pending.remove(container);
      InstanceKey extreme = best;
      logger.fine(() -> "extreme " + extreme + " of " + container + " into " + result);
      getSystem().newConstraint(result, best);
    }

    /** Adds every element of the argument to the result. */
    private void open() {
      if (opened) return;
      opened = true;
      logger.fine(() -> "opening the extreme in " + result);
      getSystem().newConstraint(result, assignOperator, element);
    }

    @Override
    public int hashCode() {
      return result.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ExtremeReadOperator other
          && result.equals(other.result)
          && max == other.max;
    }

    @Override
    public String toString() {
      return (max ? "max" : "min") + " of the argument into " + result;
    }
  }

  /**
   * A slice of a list or tuple literal trimmed to the literal's elements in range (wala/ML#993),
   * which can be widened to all of them (wala/ML#1250).
   */
  private final class LiteralSlice {

    /** The sliced literal. */
    private final InstanceKey literal;

    /** The slice. */
    private final InstanceKey slice;

    /** The program counter of the slice's call. */
    private final int pc;

    /** Whether the slice holds all the literal's elements. */
    private boolean widened;

    private LiteralSlice(InstanceKey literal, InstanceKey slice, int pc) {
      this.literal = literal;
      this.slice = slice;
      this.pc = pc;
    }

    /**
     * Flows every element of the literal into the slice's operation contents, whose position is not
     * known, so every read of the slice, by index or by iteration, may read any of them.
     */
    private void widen() {
      widened = true;
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IField contents = resolveRootField(getClassHierarchy(), LIST_OPERATION_CONTENTS_FIELD);
      if (contents == null) return;
      logger.fine(() -> "widening the slice " + slice + " of " + literal + " at " + pc);
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(slice),
              getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD));
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(
                  literal, factory.getPointerKeyForInstanceField(slice, contents), pc),
              factory.getPointerKeyForObjectCatalog(literal));
    }
  }

  /**
   * The negative subscripts of list literals, each read as one element while the list may hold its
   * literal's elements alone (wala/ML#1398); see {@link LiteralNegativeRead}.
   */
  private final Set<LiteralNegativeRead> literalNegativeReads = HashSetFactory.make();

  /**
   * A negative constant subscript {@code xs[-k]} of a list literal of length {@code n}, which reads
   * the literal's element {@code n - k} while the list may hold its literal's elements alone
   * (wala/ML#1398). A list can change after it is built, so the read is widened twice over:
   *
   * <ul>
   *   <li>Once an {@code append} is called on the list, it is read as any of the literal's elements
   *       from {@code n - k} on: each element appended pushes the position back by one, and the
   *       appended elements themselves are read as for any subscript. The call is what is read, not
   *       the list's appended contents, since an appended value whose points-to set is empty grows
   *       the list but adds nothing to them (wala/ML#1404).
   *   <li>Once the program may change the list by a route the analysis does not record among its
   *       positioned elements, such as {@code insert}, {@code pop} or a call that resolves to no
   *       target, it is read as any element ({@link ContainerMutations}).
   * </ul>
   *
   * Equal for the same literal and read.
   */
  private static final class LiteralNegativeRead {

    /** The subscripted literal. */
    private final InstanceKey literal;

    /** The subscript. */
    private final NegativeSubscriptOperator read;

    /** The literal's length. */
    private final int length;

    /** Whether the read takes the literal's elements from {@code n - k} on. */
    private boolean grown;

    /** Whether the read takes every element. */
    private boolean widened;

    private LiteralNegativeRead(InstanceKey literal, NegativeSubscriptOperator read, int length) {
      this.literal = literal;
      this.read = read;
      this.length = length;
    }

    /** Reads the literal's elements from {@code n - k} on. */
    private void grow() {
      if (grown || widened) return;
      grown = true;
      logger.fine(() -> "growing " + read + " over the literal " + literal);
      for (int element = Math.max(0, length + read.index); element < length; element++)
        read.readElement(literal, element);
    }

    /** Reads every element of the list. */
    private void widen() {
      if (widened) return;
      widened = true;
      logger.fine(() -> "widening " + read + " over the literal " + literal);
      read.readEvery(literal);
    }

    @Override
    public int hashCode() {
      return literal.hashCode() * 31 + read.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof LiteralNegativeRead other
          && literal.equals(other.literal)
          && read.equals(other.read);
    }
  }

  /**
   * The assignment from a {@code slice} call's receiver to its result (wala/ML#916): every key
   * passes through except a list or a tuple, which becomes a fresh one of the same type at the call
   * ({@link #sliceOfLiteral}, {@link #sliceOfContainer}), and one of a {@link
   * #freshSliceResultTypes fresh type}, which becomes the fresh allocation of the type it maps to
   * at the call. Equal for the same call, so the constraint is idempotent like an assignment.
   *
   * <p>Every key of a fresh type in the receiver's set maps to the ONE allocation of that type at
   * this call, so two distinct tensors reaching the slice through a merge are one object after it.
   * That is a deliberate precision choice, not an accident: the result's shape and dtype are
   * resolved from the call itself (the slice operation over the whole receiver), never from the
   * individual key, so per-key allocations would multiply objects without sharpening a reading.
   *
   * <p>When the instance-key factory declines the allocation (a {@code null} key), the receiver's
   * key passes through instead: the result then aliases its receiver at that key exactly as before
   * this change, a decline rather than a failure inside the solver.
   */
  private final class SliceResultOperator extends UnaryOperator<PointsToSetVariable> {
    private final CGNode caller;
    private final int pc;

    /** Whether the slice shares its receiver's storage; see {@link #VIEW_BASE_FIELD}. */
    private final boolean view;

    private SliceResultOperator(CGNode caller, int pc, boolean view) {
      this.caller = caller;
      this.pc = pc;
      this.view = view;
    }

    /** The literal list and tuple keys already sliced, mapped to their slice's key. */
    private final Map<InstanceKey, InstanceKey> sliced = HashMapFactory.make();

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      Map<TypeReference, TypeReference> fresh = freshSliceResultTypes;
      MutableIntSet out = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                InstanceKey key = getSystem().getInstanceKey(i);
                InstanceKey slice = sliceOfLiteral(key);
                if (slice == null) slice = sliceOfContainer(key);
                if (slice != null) {
                  out.add(getSystem().findOrCreateIndexForInstanceKey(slice));
                  return;
                }
                TypeReference type = fresh.get(key.concreteType().getReference());
                InstanceKey allocation =
                    type != null
                        ? getInstanceKeyForAllocation(caller, TypedSiteReference.at(pc, type))
                        : null;
                // The slice is an array of the receiver's kind, with its methods (wala/ML#1009),
                // and shares the receiver's storage when the receiver's type says so
                // (wala/ML#1491).
                if (allocation != null) {
                  attachArrayAttributes(caller, pc, allocation);
                  if (view) recordViewBase(allocation, key);
                }
                // A declined allocation (null) falls back to the receiver's own key: the type came
                // off an existing key, so the class resolves and this is not expected to happen,
                // but a null inside the solver would take the whole analysis down (the wala/ML#925
                // class) where aliasing the receiver merely loses this change at one key.
                out.add(
                    allocation == null
                        ? i
                        : getSystem().findOrCreateIndexForInstanceKey(allocation));
              });
      return lhs.addAll(out) ? CHANGED : NOT_CHANGED;
    }

    /**
     * The slice of a list or tuple literal by constant bounds, as a fresh collection of the same
     * type allocated at the slice's call holding only the elements in range (wala/ML#993), where
     * the result aliased the whole receiver and so carried the elements the slice drops. The fresh
     * collection is populated as a literal is, a catalog entry and a numbered field per element.
     * The receiver's appended and operation contents, whose positions are not known, flow into the
     * slice's as well. A list can grow past its literal after it is built, so once any such
     * contents reach the receiver, the elements past the upper bound are kept as well: a bound
     * counted from the end no longer names the literal's elements.
     *
     * @param key A key the sliced object may be.
     * @return The slice's key, or {@code null} when the key is not a list or tuple literal of known
     *     length, the bounds are not constants, or the step is not one; the caller then slices it
     *     as a container ({@link #sliceOfContainer}).
     */
    private InstanceKey sliceOfLiteral(InstanceKey key) {
      if (sliced.containsKey(key)) return sliced.get(key);
      InstanceKey slice = null;
      int[] range = literalRange(key);
      if (range != null) {
        slice =
            getInstanceKeyForAllocation(
                caller, TypedSiteReference.at(pc, key.concreteType().getReference()));
        if (slice != null) populate(key, slice, range[0], range[1], range[2]);
      }
      sliced.put(key, slice);
      return slice;
    }

    /** The list and tuple keys already sliced as containers, mapped to their slice's key. */
    private final Map<InstanceKey, InstanceKey> containerSlices = HashMapFactory.make();

    /**
     * The slice of a list or tuple that {@link #sliceOfLiteral} does not slice, as a fresh
     * collection of the same type allocated at the slice's call holding every element the receiver
     * may hold in its operation contents, whose positions are not known (wala/ML#1487). A slice of
     * a list or a tuple is a new one, so the result no longer aliases its receiver: a constant
     * subscript of the slice reads every element rather than the receiver's element at the same
     * index, and the receiver keeps its own positions, which a slice result that was the receiver
     * demoted (wala/ML#1486).
     *
     * <p>A list or tuple a summary allocates stands in for a value whose length the summary does
     * not model, such as a shape, so its slice stays the receiver, as {@link #literalLength} keeps
     * it from being a literal (wala/ML#993).
     *
     * @param key A key the sliced object may be.
     * @return The slice's key, or {@code null} when the key is not a list or a tuple the program's
     *     code allocates, or the instance-key factory declines the allocation; the caller then
     *     aliases the receiver as before.
     */
    private InstanceKey sliceOfContainer(InstanceKey key) {
      if (containerSlices.containsKey(key)) return containerSlices.get(key);
      InstanceKey slice = null;
      TypeReference type = key.concreteType().getReference();
      if ((type.equals(PythonTypes.list) || type.equals(PythonTypes.tuple))
          && isProgramAllocation(key)) {
        slice = getInstanceKeyForAllocation(caller, TypedSiteReference.at(pc, type));
        if (slice != null) copyContents(key, slice);
      }
      containerSlices.put(key, slice);
      return slice;
    }

    /**
     * Whether the program's code allocates a key, rather than a summary. A copy {@code
     * Layer.__call__} makes of a structure in its input is judged by its source (wala/ML#1428).
     *
     * @param key A key.
     * @return {@code true} iff the key is allocated in a method that is not synthetic.
     */
    private boolean isProgramAllocation(InstanceKey key) {
      if (key instanceof CallInputKey copy && !copy.isLeaf())
        return isProgramAllocation(copy.getSource());
      return key instanceof AllocationSiteInNode asin
          && !asin.getNode().getMethod().isWalaSynthetic();
    }

    /**
     * Flows every element a list or tuple may hold, its catalogued fields as their names arrive and
     * its appended and operation contents, into a slice's operation contents.
     */
    private void copyContents(InstanceKey from, InstanceKey slice) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      IField contents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
      if (contents == null) return;
      PointerKey sliceContents = factory.getPointerKeyForInstanceField(slice, contents);
      // Catalogued, as a slice store's write of the field is, so a reader of the slice's fields
      // reads them.
      getSystem()
          .newConstraint(
              factory.getPointerKeyForObjectCatalog(slice),
              getInstanceKeyForConstant(PythonTypes.string, LIST_OPERATION_CONTENTS_FIELD));
      for (String name : List.of(LIST_APPEND_CONTENTS_FIELD, LIST_OPERATION_CONTENTS_FIELD)) {
        IField field = resolveRootField(cha, name);
        if (field != null)
          getSystem()
              .newConstraint(
                  sliceContents,
                  assignOperator,
                  factory.getPointerKeyForInstanceField(from, field));
      }
      getSystem()
          .newSideEffect(
              new ElementCopyOperator(from, sliceContents, pc),
              factory.getPointerKeyForObjectCatalog(from));
    }

    /**
     * The {@code [start, stop)} range of literal elements this slice keeps of a key, with the
     * literal's length, or {@code null} when the key or the bounds do not determine it.
     */
    private int[] literalRange(InstanceKey key) {
      int length = literalLength(key);
      if (length < 0) return null;
      SSAInstruction inst = caller.getIR().getInstructions()[pc];
      if (!(inst instanceof PythonInvokeInstruction call)
          || call.getNumberOfPositionalParameters() < 3) return null;
      SymbolTable symtab = caller.getIR().getSymbolTable();
      Integer lower = bound(symtab, call, 2, 0);
      Integer upper = bound(symtab, call, 3, length);
      Integer step = bound(symtab, call, 4, 1);
      if (lower == null || upper == null || step == null || step != 1) return null;
      int start = clamp(lower < 0 ? lower + length : lower, length);
      int stop = clamp(upper < 0 ? upper + length : upper, length);
      return new int[] {start, Math.max(start, stop), length};
    }

    /** A slice bound: its integer constant, the default when it is absent or {@code None}. */
    private Integer bound(SymbolTable symtab, PythonInvokeInstruction call, int use, int dflt) {
      if (use >= call.getNumberOfPositionalParameters()) return dflt;
      int vn = call.getUse(use);
      if (vn <= 0 || symtab.isNullConstant(vn)) return dflt;
      if (!symtab.isConstant(vn)) return null;
      Object value = symtab.getConstantValue(vn);
      if (value == null) return dflt;
      return value instanceof Number number ? number.intValue() : null;
    }

    private static int clamp(int index, int length) {
      return Math.max(0, Math.min(index, length));
    }

    private void populate(InstanceKey from, InstanceKey slice, int start, int stop, int length) {
      AstPointerKeyFactory factory = (AstPointerKeyFactory) getPointerKeyFactory();
      IClassHierarchy cha = getClassHierarchy();
      logger.fine(() -> "slice [" + start + ", " + stop + ") of " + from + " at " + pc);
      copyElements(from, slice, start, stop, start, factory, cha);
      literalSlices.add(new LiteralSlice(from, slice, pc));
      IField contents = resolveRootField(cha, LIST_OPERATION_CONTENTS_FIELD);
      IField appended = resolveRootField(cha, LIST_APPEND_CONTENTS_FIELD);
      if (contents == null || appended == null) return;
      PointerKey sliceContents = factory.getPointerKeyForInstanceField(slice, contents);
      PointerKey fromContents = factory.getPointerKeyForInstanceField(from, contents);
      PointerKey fromAppended = factory.getPointerKeyForInstanceField(from, appended);
      getSystem().newConstraint(sliceContents, assignOperator, fromContents);
      getSystem().newConstraint(sliceContents, assignOperator, fromAppended);
      if (stop < length) {
        // Once the receiver may have grown, keep the literal's elements past the upper bound too.
        UnaryOperator<PointsToSetVariable> grown =
            new UnaryOperator<>() {
              private boolean widened;

              @Override
              public byte evaluate(PointsToSetVariable l, PointsToSetVariable r) {
                if (widened || r.getValue() == null || r.getValue().isEmpty()) return NOT_CHANGED;
                widened = true;
                copyElements(from, slice, stop, length, start, factory, cha);
                return NOT_CHANGED;
              }

              @Override
              public int hashCode() {
                return from.hashCode() * 31 + slice.hashCode();
              }

              @Override
              public boolean equals(Object o) {
                return this == o;
              }

              @Override
              public String toString() {
                return "slice widening of " + from + " into " + slice;
              }
            };
        getSystem().newSideEffect(grown, fromContents);
        getSystem().newSideEffect(grown, fromAppended);
      }
    }

    /**
     * Copies elements {@code [lo, hi)} of a literal into the slice, renumbered from the slice's
     * start: element {@code j} becomes the slice's element {@code j - start}.
     */
    private void copyElements(
        InstanceKey from,
        InstanceKey slice,
        int lo,
        int hi,
        int start,
        AstPointerKeyFactory factory,
        IClassHierarchy cha) {
      for (int j = lo; j < hi; j++) {
        int index = j - start;
        IField source = resolveRootField(cha, Integer.toString(j));
        IField target = resolveRootField(cha, Integer.toString(index));
        if (source == null || target == null) continue;
        getSystem()
            .newConstraint(
                factory.getPointerKeyForObjectCatalog(slice),
                getInstanceKeyForConstant(PythonLanguage.Python.getConstantType(index), index));
        getSystem()
            .newConstraint(
                factory.getPointerKeyForInstanceField(slice, target),
                assignOperator,
                factory.getPointerKeyForInstanceField(from, source));
      }
    }

    @Override
    public int hashCode() {
      return caller.hashCode() * 31 + pc;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof SliceResultOperator
          && ((SliceResultOperator) o).caller.equals(caller)
          && ((SliceResultOperator) o).pc == pc;
    }

    @Override
    public String toString() {
      return "slice result at " + pc + " in " + caller;
    }
  }

  /**
   * Returns the {@link PointerKey} to bind for the given target's dispatched (position-0)
   * parameter, honoring a receiver filter the target's context carries (<a
   * href="https://github.com/wala/ML/issues/679">wala/ML#679</a>). The filter applies only to
   * trampoline targets: their first parameter <em>is</em> the dispatched object the context is
   * keyed on. A real method body inheriting a per-receiver context has the same context item, but
   * its first parameter is the function object, which the receiver filter would wrongly empty.
   *
   * <p>A synthesized constructor's first parameter is the class object called, and the selector
   * picks the constructor of a class only for that class's class object, so the parameter is
   * filtered to it. Unfiltered, a call site that may construct either of several classes, {@code
   * cls()} with {@code cls} bound to one or another, binds every class's object there, and each
   * constructor reads every class's own {@code __init__} and methods off it.
   *
   * @param target The callee {@link CGNode}.
   * @param dflt The unfiltered {@link PointerKey} for the target's first parameter.
   * @return A {@link FilteredPointerKey} restricted to the context's receiver when the target is a
   *     trampoline whose context supplies a parameter-0 filter, or to the constructed class's own
   *     class object when the target is a synthesized constructor; otherwise {@code dflt}.
   */
  private PointerKey getReceiverFilteredPointerKey(CGNode target, PointerKey dflt) {
    if (target.getMethod() instanceof PythonConstructorFunction constructor)
      return getFilteredPointerKeyForLocal(
          target, 1, new FilteredPointerKey.SingleClassFilter(constructor.getDeclaringClass()));
    if (!(target.getMethod().getDeclaringClass() instanceof PythonInstanceMethodTrampoline))
      return dflt;
    TypeFilter filter = (TypeFilter) target.getContext().get(ContextKey.PARAMETERS[0]);
    if (filter != null && !filter.isRootFilter())
      return getFilteredPointerKeyForLocal(target, 1, filter);
    return dflt;
  }

  /**
   * Returns true iff the given {@link MethodReference} is a "callable" method, i.e., a method that
   * is used to implement the __call__ functionality of a callable object.
   *
   * @param methodReference The {@link MethodReference} in question.
   * @return True iff the given {@link MethodReference} is a "callable" method.
   */
  private static boolean isCallable(MethodReference methodReference) {
    String name = methodReference.getDeclaringClass().getName().toString();
    return name.endsWith(CALLABLE_METHOD_NAME)
        || name.endsWith(CALLABLE_METHOD_NAME_FOR_KERAS_MODELS);
  }

  /**
   * Returns true iff the given {@link PointerKey} points to at least one instance whose concrete
   * type equals {@link PythonTypes#object}.
   *
   * @param pointerKey The {@link PointerKey} in question.
   * @return True iff the given {@link PointerKey} points to at least one object whose concrete type
   *     equals {@link PythonTypes#object}.,
   */
  protected boolean refersToAnObject(PointerKey pointerKey) {
    PointerAnalysis<InstanceKey> pointerAnalysis = this.getPointerAnalysis();
    OrdinalSet<InstanceKey> pointsToSet = pointerAnalysis.getPointsToSet(pointerKey);

    for (InstanceKey instanceKey : pointsToSet) {
      IClass concreteType = instanceKey.concreteType();
      TypeReference reference = concreteType.getReference();

      // If it's an "object" method.
      if (reference.equals(PythonTypes.object)) return true;

      // Handle synthetic classes (e.g., from XML summaries) which inherit from object
      // but are not functions or trampolines.
      IClassHierarchy cha = pointerAnalysis.getClassHierarchy();
      IClass objClass = cha.lookupClass(PythonTypes.object);
      IClass trampClass = cha.lookupClass(PythonTypes.trampoline);

      if (objClass != null && cha.isSubclassOf(concreteType, objClass)) {
        if (trampClass == null || !cha.isSubclassOf(concreteType, trampClass)) {
          // Do not treat generated trampoline classes (which contain '$') as generic objects
          if (!concreteType.getName().toString().contains("$")) {
            return true;
          }
        }
      }
    }

    return false;
  }

  @Override
  public PythonConstraintVisitor makeVisitor(CGNode node) {
    return new PythonConstraintVisitor(this, node);
  }

  /**
   * Decides, once the analysis is solved, whether a guard's operand may take a value no points-to
   * set holds, so that its points-to set does not stand for every value it takes (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). The tensor analysis installs
   * one, since it reads what makes a value unseen; without one, no arm is cut.
   */
  public interface GuardValidator {

    /**
     * Starts a round of checks, after a solve: what earlier rounds read may have grown since. An
     * answer may change from one round to the next, as when it reads what the solve found, so each
     * guard that keeps an arm closed is read again after this (<a
     * href="https://github.com/wala/ML/issues/1526">wala/ML#1526</a>).
     */
    void beginRound();

    /**
     * Whether a value may take a value no points-to set holds.
     *
     * @param node The node whose IR defines the value.
     * @param vn The value.
     * @return {@code true} iff such a value may reach it.
     */
    boolean mayTakeUnseenValue(CGNode node, int vn);

    /**
     * Whether a dictionary the analysis allocates may hold, under a key, a value no points-to set
     * holds, as a copy of a parsed configuration's items may (<a
     * href="https://github.com/wala/ML/issues/1339">wala/ML#1339</a>).
     *
     * @param node The node whose IR holds the dictionary's value and the key's.
     * @param receiver The dictionary's value number.
     * @param key The key's value number.
     * @return {@code true} iff such an entry may be read under the key.
     */
    default boolean mayHoldUnseenEntry(CGNode node, int receiver, int key) {
      return false;
    }

    /**
     * Whether an object is an instance of a class an {@code isinstance} test names (<a
     * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), read off the current
     * points-to sets. Without an answer, the test decides nothing.
     *
     * @param object The object.
     * @param classObject The class object.
     * @param reader Reads another value's set, which the guard then watches and checks.
     * @return {@link Truth#TRUE} or {@link Truth#FALSE} when the sets decide it, {@link
     *     Truth#NEITHER} when a set the answer reads holds nothing yet, and {@link Truth#BOTH}
     *     otherwise.
     */
    default Truth isInstance(InstanceKey object, InstanceKey classObject, SetReader reader) {
      return Truth.BOTH;
    }

    /**
     * Whether a function object is a predicate that answers whether its one argument is a tensor,
     * such as {@code tf.is_tensor} (<a
     * href="https://github.com/wala/ML/issues/1415">wala/ML#1415</a>). Without an answer, no call
     * is read as such a test.
     *
     * @param callee The function object.
     * @return {@code true} iff a call of it is a tensor test.
     */
    default boolean isTensorPredicate(InstanceKey callee) {
      return false;
    }

    /**
     * Whether an object is a tensor, as a tensor test answers it (<a
     * href="https://github.com/wala/ML/issues/1415">wala/ML#1415</a>). Without an answer, the test
     * decides nothing.
     *
     * @param object The object.
     * @return {@link Truth#TRUE} or {@link Truth#FALSE} when the object decides it, and {@link
     *     Truth#BOTH} otherwise.
     */
    default Truth isTensor(InstanceKey object) {
      return Truth.BOTH;
    }
  }

  /** Reads a value's points-to set for a guard (wala/ML#1053). */
  @FunctionalInterface
  public interface SetReader {

    /**
     * The objects a value holds now. The guard reading them is read again when the set grows, and
     * opened once the analysis is solved if the value may take a value no set holds.
     *
     * @param node The node whose IR defines the value.
     * @param vn The value.
     * @return The objects, or {@code null} when the value has no set of its own.
     */
    Collection<InstanceKey> read(CGNode node, int vn);
  }

  /** The guard validator, or {@code null}, in which case no arm is cut (wala/ML#1256). */
  private GuardValidator guardValidator;

  /**
   * Sets the guard validator, which turns on cutting the arms a guard rules out (wala/ML#1256).
   *
   * @param guardValidator The validator.
   */
  public void setGuardValidator(GuardValidator guardValidator) {
    this.guardValidator = guardValidator;
  }

  /** The arms each node's guards rule out, by node (wala/ML#1256). */
  private final Map<CGNode, ArmPruning> armPrunings = HashMapFactory.make();

  /**
   * Whether a block of a node is in an arm its guards rule out, so that its instructions added no
   * constraints (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). A reader of a
   * node's instructions after the analysis, such as a pass that seeds a call's result, skips such a
   * block, as the pointer analysis did.
   *
   * @param node The node.
   * @param block The block, of the node's IR.
   * @return {@code true} iff the block is deferred.
   */
  public boolean isDeferred(CGNode node, ISSABasicBlock block) {
    ArmPruning pruning = armPrunings.get(node);
    return pruning != null && !pruning.visited.get(block.getNumber());
  }

  /**
   * Whether an edge of a node is in an arm its guards rule out, so that the φs of its target took
   * no operand from it (<a href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). An edge
   * out of a block that runs can be ruled out, as the edge of {@code if flag: y = a} straight into
   * the merge where {@code flag} is decided true, so a reader of a φ's operand {@code i} asks about
   * the edge from the {@code i}th predecessor of the φ's block, not about that block alone.
   *
   * @param node The node.
   * @param from The edge's source, a block of the node's IR.
   * @param to The edge's target, a block of the node's IR.
   * @return {@code true} iff the edge is deferred.
   */
  public boolean isDeferred(CGNode node, ISSABasicBlock from, ISSABasicBlock to) {
    ArmPruning pruning = armPrunings.get(node);
    return pruning != null && !pruning.edges.contains(Pair.make(from.getNumber(), to.getNumber()));
  }

  /**
   * The indices of the instructions of a node that are in deferred blocks ({@link #isDeferred}).
   *
   * @param node The node.
   * @return The indices, empty when no block of the node is deferred.
   */
  public BitSet deferredInstructions(CGNode node) {
    BitSet deferred = new BitSet();
    ArmPruning pruning = armPrunings.get(node);
    IR ir = node.getIR();
    if (pruning == null || ir == null) return deferred;
    for (ISSABasicBlock block : ir.getControlFlowGraph())
      if (!pruning.visited.get(block.getNumber()))
        for (SSAInstruction instruction : block)
          if (instruction != null && instruction.iIndex() >= 0) deferred.set(instruction.iIndex());
    return deferred;
  }

  /**
   * Adds a block's constraints as the superclass does, its φ operands by {@link
   * PythonConstraintVisitor#addPhiOperands}, which leaves out the {@code None} a variable takes on
   * a path that never binds it (wala/ML#1565), as the guarded visit of {@link
   * #addNodeInstructionConstraints} does.
   */
  @Override
  protected void addBlockInstructionConstraints(
      CGNode node, IRView ir, SSACFG.BasicBlock b, ConstraintVisitor v, IProgressMonitor monitor)
      throws CancelException {
    if (!(v instanceof PythonConstraintVisitor visitor)) {
      super.addBlockInstructionConstraints(node, ir, b, v, monitor);
      return;
    }
    this.monitor = monitor;
    MonitorUtil.throwExceptionIfCanceled(monitor);
    if (!visitor.addBlockInstructions(b)) return;
    for (ISSABasicBlock successor :
        Iterator2Iterable.make(ir.getControlFlowGraph().getSuccNodes(b)))
      visitor.addPhiOperands(b, successor);
  }

  /**
   * Adds a node's constraints from the blocks its guards do not rule out, and defers the others
   * until a guard's operand grows so that an arm may be taken (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). Without a guard validator,
   * every block is visited, as before.
   */
  @Override
  protected void addNodeInstructionConstraints(CGNode node, IProgressMonitor monitor)
      throws CancelException {
    if (guardValidator == null) {
      super.addNodeInstructionConstraints(node, monitor);
      return;
    }
    this.monitor = monitor;
    ArmPruning pruning = armPrunings.computeIfAbsent(node, ArmPruning::new);
    pruning.restart();
    pruning.refresh(makeVisitor(node));
  }

  /**
   * The arms a node's guards rule out, read off the points-to sets as they grow (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>). A block is visited once some
   * path of edges that may be taken reaches it from the entry or from a block with no normal
   * predecessor, as a handler has none; an edge is never taken when the branch ending its source
   * cannot take it, read by {@link #decideBranch}. A φ takes its operand for an edge once the edge
   * may be taken. Sets only grow, so arms only open: an arm that has not run cannot have made the
   * value that first makes its test true, and every other maker of that value is in the solution.
   * Each guard that keeps an arm closed watches its operands' sets, and is checked by the guard
   * validator after each solve; one whose operand may take an unseen value is opened for good.
   */
  private final class ArmPruning {

    /** The node. */
    private final CGNode node;

    /** The blocks whose instructions' constraints were added, by number. */
    private final BitSet visited = new BitSet();

    /** The edges whose φ operands were added, as source and target block numbers. */
    private final Set<Pair<Integer, Integer>> edges = HashSetFactory.make();

    /** The sets a guard watches. */
    private final Set<PointerKey> watched = HashSetFactory.make();

    /** The branches the guard validator opened, by instruction index. */
    private final Set<Integer> forcedOpen = HashSetFactory.make();

    /** The branches that close an edge, by instruction index, with the values they read. */
    private final Map<Integer, Set<GuardRead>> closing = HashMapFactory.make();

    /** Whether a refresh is in progress, as one that registers a watch evaluates it at once. */
    private boolean refreshing;

    /** Whether a refresh was asked for while one was in progress. */
    private boolean pending;

    private ArmPruning(CGNode node) {
      this.node = node;
    }

    /**
     * Forgets what was visited and watched, as the builder visits the node again from the start,
     * possibly over a changed IR, whose value numbers may name other values. A watch registered
     * again is the same operator, so the system keeps one.
     */
    private void restart() {
      visited.clear();
      edges.clear();
      watched.clear();
    }

    /**
     * Visits the blocks and edges that may be taken and were not visited yet, and watches the
     * operands of the guards that close the others.
     *
     * @param visitor A visitor of the node.
     */
    private void refresh(PythonConstraintVisitor visitor) {
      if (refreshing) {
        pending = true;
        return;
      }
      refreshing = true;
      try {
        do {
          pending = false;
          if (!refreshOnce(visitor)) return;
        } while (pending);
      } finally {
        refreshing = false;
      }
    }

    /**
     * One pass of {@link #refresh}.
     *
     * @param visitor A visitor of the node.
     * @return {@code false} iff the node changed, so that the builder visits it again.
     */
    private boolean refreshOnce(PythonConstraintVisitor visitor) {
      IRView ir = getCFAContextInterpreter().getIRView(node);
      DefUse du = getCFAContextInterpreter().getDU(node);
      if (ir == null || du == null) return true;
      ControlFlowGraph<SSAInstruction, ISSABasicBlock> cfg = ir.getControlFlowGraph();
      SymbolTable symbolTable = ir.getSymbolTable();
      // A φ's truth reads the operands of its live, open edges, and which blocks are live depends
      // on the branches such truths decide, so the walk repeats with the blocks the last one found
      // live until no more are: more live blocks only add operands and open edges, so the blocks
      // found live only grow, to the least set closed under the edges that may be taken.
      this.cfg = cfg;
      BitSet live = new BitSet();
      Set<Pair<Integer, Integer>> closed = HashSetFactory.make();
      do {
        assumed = live;
        closing.clear();
        closed.clear();
        live = new BitSet();
        Deque<ISSABasicBlock> work = new ArrayDeque<>();
        for (ISSABasicBlock block : cfg)
          if (block.equals(cfg.entry()) || cfg.getNormalPredecessors(block).isEmpty()) {
            live.set(block.getNumber());
            work.push(block);
          }
        while (!work.isEmpty()) {
          ISSABasicBlock block = work.pop();
          for (ISSABasicBlock successor : Iterator2Iterable.make(cfg.getSuccNodes(block))) {
            Set<GuardRead> operands = HashSetFactory.make();
            Integer branch = closingBranch(symbolTable, du, block, successor, operands, 0);
            if (branch != null) {
              closing.computeIfAbsent(branch, k -> HashSetFactory.make()).addAll(operands);
              closed.add(Pair.make(block.getNumber(), successor.getNumber()));
              continue;
            }
            if (live.get(successor.getNumber())) continue;
            live.set(successor.getNumber());
            work.push(successor);
          }
        }
      } while (!live.equals(assumed));
      for (ISSABasicBlock block : cfg) {
        if (!live.get(block.getNumber())) continue;
        if (!visited.get(block.getNumber())) {
          visited.set(block.getNumber());
          if (!visitor.addBlockInstructions(block)) return false;
        }
        for (ISSABasicBlock successor : Iterator2Iterable.make(cfg.getSuccNodes(block))) {
          Pair<Integer, Integer> edge = Pair.make(block.getNumber(), successor.getNumber());
          if (closed.contains(edge) || !edges.add(edge)) continue;
          visitor.addPhiOperands(block, successor);
        }
      }
      Set<GuardRead> operands = HashSetFactory.make();
      for (Set<GuardRead> read : closing.values()) operands.addAll(read);
      if (!closing.isEmpty()) {
        Set<Integer> branches = new HashSet<>(closing.keySet());
        logger.fine(() -> "Arms closed in " + node + " by the branches at " + branches + ".");
      }
      for (GuardRead operand : operands) watch(symbolTable, du, operand);
      return true;
    }

    /** The control-flow graph of the walk in progress. */
    private ControlFlowGraph<SSAInstruction, ISSABasicBlock> cfg;

    /** The blocks the last walk found live, which the walk in progress reads φs against. */
    private BitSet assumed = new BitSet();

    /**
     * The branch that closes an edge out of a block: the block ends in a two-way branch that cannot
     * take the edge.
     *
     * @param operands The values the branch reads; gains them.
     * @return The branch's instruction index, or {@code null} when the edge may be taken.
     */
    private Integer closingBranch(
        SymbolTable symbolTable,
        DefUse du,
        ISSABasicBlock block,
        ISSABasicBlock successor,
        Set<GuardRead> operands,
        int depth) {
      if (block.getLastInstructionIndex() < 0
          || block.getLastInstructionIndex() < block.getFirstInstructionIndex()
          || !(block.getLastInstruction() instanceof SSAConditionalBranchInstruction branch)
          || forcedOpen.contains(branch.iIndex())) return null;
      Collection<ISSABasicBlock> normal = cfg.getNormalSuccessors(block);
      if (normal.size() != 2 || !normal.contains(successor)) return null;
      ISSABasicBlock target = cfg.getBlockForInstruction(branch.getTarget());
      if (target == null) return null;
      Truth holds = decideBranch(node, symbolTable, du, branch, operands, this, depth);
      if (holds == Truth.BOTH || holds == Truth.of(successor.equals(target))) return null;
      return branch.iIndex();
    }

    /**
     * The operands of a φ that its live, open edges bring, read against the blocks the last walk
     * found live.
     *
     * @param phi The φ.
     * @param operands The values the edges' branches read; gains them.
     * @return The operands' value numbers, or {@code null} when the φ's block is not found.
     */
    private List<Integer> liveOperands(
        SymbolTable symbolTable,
        DefUse du,
        SSAPhiInstruction phi,
        Set<GuardRead> operands,
        int depth) {
      for (ISSABasicBlock block : cfg)
        for (SSAPhiInstruction candidate : Iterator2Iterable.make(block.iteratePhis()))
          if (candidate != null && candidate.getDef() == phi.getDef()) {
            List<Integer> live = new ArrayList<>();
            int n = 0;
            for (ISSABasicBlock pred : Iterator2Iterable.make(cfg.getPredNodes(block))) {
              int i = n++;
              if (!assumed.get(pred.getNumber())
                  || closingBranch(symbolTable, du, pred, block, operands, depth + 1) != null)
                continue;
              if (i < phi.getNumberOfUses()) live.add(phi.getUse(i));
            }
            return live;
          }
      return null;
    }

    /** Watches a read value's set, unless it is fixed. */
    private void watch(SymbolTable symbolTable, DefUse du, GuardRead read) {
      PointerKey key = getPointerKeyForLocal(read.node(), read.vn());
      if ((read.node().equals(node) && contentsAreInvariant(symbolTable, du, read.vn()))
          || system.isImplicit(key)
          || !watched.add(key)) return;
      system.newSideEffect(new GuardWatch(node, key), key);
    }

    /**
     * Reads the closing branches again, as the guard validator's answers may have changed since the
     * last solve (wala/ML#1526), and opens each closing branch an operand of which may take an
     * unseen value.
     *
     * @return {@code true} iff a branch was opened.
     */
    private boolean validate() {
      boolean opened = false;
      if (!closing.isEmpty()) {
        int before = visited.cardinality() + edges.size();
        refresh(makeVisitor(node));
        if (visited.cardinality() + edges.size() > before) {
          opened = true;
          logger.fine(() -> "Opened an arm in " + node + " on reading its guards again.");
        }
      }
      for (Map.Entry<Integer, Set<GuardRead>> guard : new ArrayList<>(closing.entrySet()))
        for (GuardRead operand : guard.getValue())
          if (guardValidator.mayTakeUnseenValue(operand.node(), operand.vn())) {
            forcedOpen.add(guard.getKey());
            opened = true;
            logger.fine(
                () ->
                    "Opening the branch at "
                        + guard.getKey()
                        + " in "
                        + node
                        + ": its operand "
                        + operand
                        + " may take an unseen value.");
            break;
          }
      if (opened) refresh(makeVisitor(node));
      return opened;
    }
  }

  /**
   * A value a node's guards read: a local of the node, or of another node whose set a guard reads
   * through, as the input of a call that made an object the guard tests (wala/ML#1053).
   *
   * @param node The node whose IR defines the value.
   * @param vn The value.
   */
  private record GuardRead(CGNode node, int vn) {}

  /** Reads a node's guards again when a set they read grows (wala/ML#1256). */
  private final class GuardWatch extends UnaryOperator<PointsToSetVariable> {
    private final CGNode node;
    private final PointerKey key;

    private GuardWatch(CGNode node, PointerKey key) {
      this.node = node;
      this.key = key;
    }

    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable operand) {
      ArmPruning pruning = armPrunings.get(node);
      if (pruning != null) pruning.refresh(makeVisitor(node));
      return NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return node.hashCode() * 31 + key.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof GuardWatch other && node.equals(other.node) && key.equals(other.key);
    }

    @Override
    public String toString() {
      return "guard watch of " + key + " for " + node;
    }
  }

  /**
   * What the current points-to sets say of a condition's truth (wala/ML#1256): known true or false,
   * either, or not yet anything, when a set it reads holds nothing yet.
   */
  public enum Truth {
    TRUE,
    FALSE,
    BOTH,
    NEITHER;

    /** The truth of a {@code bool}. */
    public static Truth of(boolean b) {
      return b ? TRUE : FALSE;
    }

    /** The truth of one value or another: the join, with {@link #NEITHER} at the bottom. */
    public Truth or(Truth other) {
      if (this == NEITHER) return other;
      if (other == NEITHER || this == other) return this;
      return BOTH;
    }

    /** The truth of the negation. */
    public Truth not() {
      return this == TRUE ? FALSE : this == FALSE ? TRUE : this;
    }
  }

  /**
   * Decides a two-way branch off the current points-to sets (wala/ML#1256): the branch compares a
   * condition with {@code 0}, so it holds iff the condition is false, or true for {@code !=}.
   *
   * @param node The node.
   * @param symbolTable The node's symbol table.
   * @param du The node's def-use.
   * @param branch The branch.
   * @param operands The values read; gains them.
   * @param pruning The node's arm pruning, which reads a φ's live operands.
   * @param depth How deep the reading is.
   * @return Whether the branch's comparison holds: {@link Truth#BOTH} when it is not decided, and
   *     {@link Truth#NEITHER} when a set it reads holds nothing yet, so neither edge is taken yet.
   */
  private Truth decideBranch(
      CGNode node,
      SymbolTable symbolTable,
      DefUse du,
      SSAConditionalBranchInstruction branch,
      Set<GuardRead> operands,
      ArmPruning pruning,
      int depth) {
    if (!(branch.getOperator() instanceof IConditionalBranchInstruction.Operator operator)
        || (operator != IConditionalBranchInstruction.Operator.EQ
            && operator != IConditionalBranchInstruction.Operator.NE)) return Truth.BOTH;
    int condition;
    if (isZero(symbolTable, branch.getUse(1))) condition = branch.getUse(0);
    else if (isZero(symbolTable, branch.getUse(0))) condition = branch.getUse(1);
    else return Truth.BOTH;
    Truth truth = guardTruth(node, symbolTable, du, condition, operands, pruning, depth);
    return operator == IConditionalBranchInstruction.Operator.EQ ? truth.not() : truth;
  }

  /** Whether a value is the constant {@code 0} or {@code False} a branch tests a condition with. */
  private static boolean isZero(SymbolTable symbolTable, int vn) {
    if (vn <= 0 || !symbolTable.isConstant(vn)) return false;
    Object value = symbolTable.getConstantValue(vn);
    return Boolean.FALSE.equals(value)
        || (value instanceof Number number && number.doubleValue() == 0);
  }

  /**
   * The truth of a condition off the current points-to sets (wala/ML#1256), for four forms only:
   * {@code not x}; a φ, as an {@code or} or an {@code and} makes, which is as true as the operands
   * its live, open edges bring; {@code x is None}, {@code x is not None} and their {@code ==}
   * forms, when every member of {@code x}'s set is the {@code None} constant, or every one is
   * another constant; and any other value but a comparison, when its set holds only constants of
   * one truth. A set that holds nothing yet makes the condition {@link Truth#NEITHER} true nor
   * false yet: no edge is taken until the set grows, and one that never does is opened once the
   * analysis is solved, since it may take a value no set holds. A {@code @click.option} default
   * (wala/ML#971) decides nothing. A loop's end test, a comparison of the key it takes with {@code
   * None}, never folds: the key's set never holds the {@code None} that ends the loop.
   *
   * @return The condition's truth.
   */
  private Truth guardTruth(
      CGNode node,
      SymbolTable symbolTable,
      DefUse du,
      int vn,
      Set<GuardRead> operands,
      ArmPruning pruning,
      int depth) {
    if (vn <= 0 || depth > 4) return Truth.BOTH;
    SSAInstruction def = du.getDef(vn);
    if (def instanceof SSAUnaryOpInstruction not)
      return not.getOpcode() == IUnaryOpInstruction.Operator.NEG
          ? guardTruth(node, symbolTable, du, not.getUse(0), operands, pruning, depth + 1).not()
          : Truth.BOTH;
    if (def instanceof SSAPhiInstruction phi) {
      List<Integer> live = pruning.liveOperands(symbolTable, du, phi, operands, depth);
      if (live == null) return Truth.BOTH;
      Truth truth = Truth.NEITHER;
      for (int operand : live)
        truth = truth.or(guardTruth(node, symbolTable, du, operand, operands, pruning, depth + 1));
      return truth;
    }
    if (def instanceof SSABinaryOpInstruction binary) {
      if (!(binary.getOperator() instanceof CAstBinaryOp op)) return Truth.BOTH;
      boolean equal;
      switch (op) {
        case EQ:
        case STRICT_EQ:
          equal = true;
          break;
        case NE:
        case STRICT_NE:
          equal = false;
          break;
        default:
          return Truth.BOTH;
      }
      int tested;
      if (symbolTable.isNullConstant(binary.getUse(1))) tested = binary.getUse(0);
      else if (symbolTable.isNullConstant(binary.getUse(0))) tested = binary.getUse(1);
      else return Truth.BOTH;
      SSAInstruction testedDef = du.getDef(tested);
      if (testedDef instanceof EachElementGetInstruction
          || testedDef instanceof ForElementGetInstruction) return Truth.BOTH;
      Collection<InstanceKey> keys = guardContents(node, symbolTable, du, tested);
      if (keys == null) return Truth.BOTH;
      operands.add(new GuardRead(node, tested));
      if (keys.isEmpty()) return Truth.NEITHER;
      boolean none = false, other = false;
      for (InstanceKey key : keys) {
        if (!(key instanceof ConstantKey<?> constant) || isClickDefault(key)) return Truth.BOTH;
        if (constant.getValue() == null) none = true;
        else other = true;
      }
      if (none == other) return Truth.BOTH;
      return Truth.of(none == equal);
    }
    if (def instanceof PythonInvokeInstruction call) {
      Truth truth = isInstanceTruth(node, symbolTable, du, call, operands);
      if (truth != null) return truth;
      truth = isTensorTruth(node, symbolTable, du, call, operands);
      if (truth != null) return truth;
    }
    if (def instanceof EachElementGetInstruction || def instanceof ForElementGetInstruction)
      return Truth.BOTH;
    Collection<InstanceKey> keys = guardContents(node, symbolTable, du, vn);
    if (keys == null) return Truth.BOTH;
    operands.add(new GuardRead(node, vn));
    if (keys.isEmpty()) return Truth.NEITHER;
    Truth truth = Truth.NEITHER;
    for (InstanceKey key : keys) {
      if (!(key instanceof ConstantKey<?> constant) || isClickDefault(key)) return Truth.BOTH;
      Boolean member = truthOf(constant.getValue());
      if (member == null) return Truth.BOTH;
      truth = truth.or(Truth.of(member));
    }
    return truth;
  }

  /**
   * The truth of a tensor test, such as {@code tf.is_tensor(x)}, off the current points-to sets (<a
   * href="https://github.com/wala/ML/issues/1415">wala/ML#1415</a>), as the guard validator answers
   * whether each object {@code x} may be is a tensor. The test holds when every object is, fails
   * when none is, and is {@link Truth#NEITHER} while {@code x} holds nothing yet.
   *
   * @return The truth, or {@code null} when the call is not such a test.
   */
  private Truth isTensorTruth(
      CGNode node,
      SymbolTable symbolTable,
      DefUse du,
      PythonInvokeInstruction call,
      Set<GuardRead> operands) {
    if (guardValidator == null
        || call.getNumberOfUses() != 2
        || call.getNumberOfKeywordParameters() != 0
        || call.firstStarredPosition() != -1) return null;
    Collection<InstanceKey> callees = guardContents(node, symbolTable, du, call.getUse(0));
    if (callees == null || callees.isEmpty()) return null;
    for (InstanceKey callee : callees) if (!guardValidator.isTensorPredicate(callee)) return null;
    Collection<InstanceKey> objects = guardContents(node, symbolTable, du, call.getUse(1));
    if (objects == null) return Truth.BOTH;
    operands.add(new GuardRead(node, call.getUse(1)));
    if (objects.isEmpty()) return Truth.NEITHER;
    Truth truth = Truth.NEITHER;
    for (InstanceKey object : objects) {
      // A value the analysis does not see may or may not be a tensor (wala/ML#1339).
      truth = truth.or(isUnknownValue(object) ? Truth.BOTH : guardValidator.isTensor(object));
      if (truth == Truth.BOTH) break;
    }
    return truth;
  }

  /**
   * Whether one object passes an {@code isinstance} test (<a
   * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>). The test's classes are read as
   * {@link #isInstanceTruth} reads them, but the test is asked of the given object alone rather
   * than of every object the tested value holds, so that a guard can be decided object by object.
   * Read once the analysis is solved.
   *
   * @param node The node whose IR holds the call.
   * @param call The call.
   * @param object The object.
   * @return The truth, or {@code null} when the call is not an {@code isinstance} test.
   */
  public Truth isInstanceFor(CGNode node, PythonInvokeInstruction call, InstanceKey object) {
    return this.isInstanceFor(node, call, object, (o, c) -> Truth.BOTH);
  }

  /**
   * Whether one object passes an {@code isinstance} test, as {@link #isInstanceFor(CGNode,
   * PythonInvokeInstruction, InstanceKey)} decides it, but asking a reader of the solved analysis
   * of each class the guard validator leaves undecided for the object (<a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>).
   *
   * @param node The node whose IR holds the call.
   * @param call The call.
   * @param object The object.
   * @param undecided Whether the object is an instance of a class object, asked when the guard
   *     validator answers {@link Truth#BOTH}.
   * @return The truth, or {@code null} when the call is not an {@code isinstance} test.
   */
  public Truth isInstanceFor(
      CGNode node,
      PythonInvokeInstruction call,
      InstanceKey object,
      BiFunction<InstanceKey, InstanceKey, Truth> undecided) {
    if (guardValidator == null
        || call.getNumberOfUses() != 3
        || call.getNumberOfKeywordParameters() != 0
        || call.firstStarredPosition() != -1) return null;
    SymbolTable symbolTable = node.getIR().getSymbolTable();
    DefUse du = node.getDU();
    Collection<InstanceKey> callees = guardContents(node, symbolTable, du, call.getUse(0));
    if (callees == null || callees.isEmpty()) return null;
    for (InstanceKey callee : callees)
      if (!ISINSTANCE_BUILTIN_TYPE_NAME.equals(
          callee.concreteType().getReference().getName().toString())) return null;
    List<Integer> classValues = classValues(symbolTable, du, call.getUse(2));
    if (classValues == null) return Truth.BOTH;
    SetReader reader = (n, v) -> guardContents(n, n.getIR().getSymbolTable(), n.getDU(), v);
    Truth member = Truth.FALSE;
    for (int classValue : classValues) {
      Collection<InstanceKey> classes = guardContents(node, symbolTable, du, classValue);
      if (classes == null || classes.isEmpty()) return Truth.BOTH;
      Truth answer = instanceOfOneOf(object, classes, reader, undecided);
      // An instance of one element of the tuple is an instance of the tuple.
      if (answer == Truth.TRUE) return Truth.TRUE;
      if (answer != Truth.FALSE) member = Truth.BOTH;
    }
    return member;
  }

  /**
   * Whether one object passes a tensor test, such as {@code tf.is_tensor(x)} (<a
   * href="https://github.com/wala/ML/issues/1443">wala/ML#1443</a>), as {@link #isTensorTruth}
   * decides it, but for the given object alone. Read once the analysis is solved.
   *
   * @param node The node whose IR holds the call.
   * @param call The call.
   * @param object The object.
   * @return The truth, or {@code null} when the call is not a tensor test.
   */
  public Truth isTensorFor(CGNode node, PythonInvokeInstruction call, InstanceKey object) {
    if (guardValidator == null
        || call.getNumberOfUses() != 2
        || call.getNumberOfKeywordParameters() != 0
        || call.firstStarredPosition() != -1) return null;
    Collection<InstanceKey> callees =
        guardContents(node, node.getIR().getSymbolTable(), node.getDU(), call.getUse(0));
    if (callees == null || callees.isEmpty()) return null;
    for (InstanceKey callee : callees) if (!guardValidator.isTensorPredicate(callee)) return null;
    return isUnknownValue(object) ? Truth.BOTH : guardValidator.isTensor(object);
  }

  /** The type of the {@code isinstance} builtin's function object. */
  private static final String ISINSTANCE_BUILTIN_TYPE_NAME = "Lwala/builtin/isinstance";

  /**
   * The truth of {@code isinstance(x, C)} off the current points-to sets (<a
   * href="https://github.com/wala/ML/issues/1053">wala/ML#1053</a>), where {@code C} is a class or
   * a tuple literal of classes, as the guard validator answers whether each object {@code x} may be
   * is an instance of each class. An object is an instance when it is one of some class; the test
   * holds when every object is, fails when none is, and is {@link Truth#NEITHER} while {@code x}, a
   * class, or a set an answer reads holds nothing yet.
   *
   * @return The truth, or {@code null} when the call is not such a test.
   */
  private Truth isInstanceTruth(
      CGNode node,
      SymbolTable symbolTable,
      DefUse du,
      PythonInvokeInstruction call,
      Set<GuardRead> operands) {
    if (guardValidator == null
        || call.getNumberOfUses() != 3
        || call.getNumberOfKeywordParameters() != 0
        || call.firstStarredPosition() != -1) return null;
    Collection<InstanceKey> callees = guardContents(node, symbolTable, du, call.getUse(0));
    if (callees == null || callees.isEmpty()) return null;
    for (InstanceKey callee : callees)
      if (!ISINSTANCE_BUILTIN_TYPE_NAME.equals(
          callee.concreteType().getReference().getName().toString())) return null;
    Collection<InstanceKey> objects = guardContents(node, symbolTable, du, call.getUse(1));
    if (objects == null) return Truth.BOTH;
    operands.add(new GuardRead(node, call.getUse(1)));
    List<Integer> classValues = classValues(symbolTable, du, call.getUse(2));
    if (classValues == null) return Truth.BOTH;
    boolean empty = objects.isEmpty();
    List<Collection<InstanceKey>> classes = new ArrayList<>();
    for (int classValue : classValues) {
      Collection<InstanceKey> read = guardContents(node, symbolTable, du, classValue);
      if (read == null) return Truth.BOTH;
      operands.add(new GuardRead(node, classValue));
      if (read.isEmpty()) empty = true;
      classes.add(read);
    }
    if (empty) return Truth.NEITHER;
    SetReader reader =
        (n, v) -> {
          PointerKey key = getPointerKeyForLocal(n, v);
          if (system.isImplicit(key)) return null;
          operands.add(new GuardRead(n, v));
          List<InstanceKey> keys = new ArrayList<>();
          IntSet set = system.findOrCreatePointsToSet(key).getValue();
          if (set != null) set.foreach(i -> keys.add(system.getInstanceKey(i)));
          return keys;
        };
    Truth truth = Truth.NEITHER;
    for (InstanceKey object : objects) {
      // An instance of one element of the tuple is an instance of the tuple; else any element's
      // doubt is the object's, and a set still to fill makes it wait.
      Truth member = Truth.FALSE;
      for (Collection<InstanceKey> classValue : classes) {
        Truth answer = instanceOfOneOf(object, classValue, reader, (o, c) -> Truth.BOTH);
        if (answer == Truth.TRUE) {
          member = Truth.TRUE;
          break;
        }
        if (answer == Truth.BOTH) member = Truth.BOTH;
        else if (answer == Truth.NEITHER && member == Truth.FALSE) member = Truth.NEITHER;
      }
      truth = truth.or(member);
      if (truth == Truth.BOTH) break;
    }
    return truth;
  }

  /**
   * Whether an object is an instance of the class a value holds, where the value holds one of
   * several class objects at run time, unknown which: it is when it is an instance of each, is not
   * when it is an instance of none, and is either way otherwise.
   *
   * @param object The object.
   * @param classObjects The class objects the value may be.
   * @param reader Reads another value's set.
   * @param undecided Whether the object is an instance of a class object the guard validator leaves
   *     undecided.
   * @return The answer, {@link Truth#NEITHER} while one it reads holds nothing yet.
   */
  private Truth instanceOfOneOf(
      InstanceKey object,
      Collection<InstanceKey> classObjects,
      SetReader reader,
      BiFunction<InstanceKey, InstanceKey, Truth> undecided) {
    // A value the analysis does not see may be of any class (wala/ML#1339).
    if (isUnknownValue(object)) return Truth.BOTH;
    boolean isOne = false, isNotOne = false, pending = false;
    for (InstanceKey classObject : classObjects) {
      Truth answer = guardValidator.isInstance(object, classObject, reader);
      if (answer == Truth.BOTH) answer = undecided.apply(object, classObject);
      if (answer == Truth.BOTH) return Truth.BOTH;
      if (answer == Truth.TRUE) isOne = true;
      else if (answer == Truth.FALSE) isNotOne = true;
      else pending = true;
    }
    if (isOne && isNotOne) return Truth.BOTH;
    if (pending) return Truth.NEITHER;
    return Truth.of(isOne);
  }

  /**
   * The values an {@code isinstance} test's class operand names: the elements of a tuple literal
   * the node builds, or the operand itself when it is no literal.
   *
   * @return The values, or {@code null} for a literal whose elements cannot be read, as a starred
   *     one.
   */
  private static List<Integer> classValues(SymbolTable symbolTable, DefUse du, int vn) {
    if (!(du.getDef(vn) instanceof SSANewInstruction literal)
        || !literal.getConcreteType().equals(PythonTypes.tuple)) return List.of(vn);
    List<Integer> elements = new ArrayList<>();
    for (Iterator<SSAInstruction> uses = du.getUses(vn); uses.hasNext(); ) {
      SSAInstruction use = uses.next();
      if (use instanceof SSAPutInstruction put && !put.isStatic() && put.getRef() == vn) {
        if (!isPosition(put.getDeclaredField().getName().toString())) return null;
        elements.add(put.getVal());
      } else if (use instanceof PythonPropertyWrite write && write.getObjectRef() == vn) {
        int member = write.getMemberRef();
        if (!symbolTable.isNumberConstant(member)
            && !(symbolTable.isStringConstant(member)
                && isPosition(symbolTable.getStringValue(member)))) return null;
        elements.add(write.getValue());
      }
    }
    return elements.isEmpty() ? null : elements;
  }

  /** Whether a field name is a non-negative integer, a position in a tuple. */
  private static boolean isPosition(String name) {
    return !name.isEmpty() && name.chars().allMatch(Character::isDigit);
  }

  /**
   * The truth of a constant: {@code None}, a {@code bool}, a number or a string; else {@code null}.
   */
  private static Boolean truthOf(Object value) {
    if (value == null) return false;
    if (value instanceof Boolean b) return b;
    if (value instanceof Number number) return number.doubleValue() != 0;
    if (value instanceof String string) return !string.isEmpty();
    return null;
  }

  /**
   * The objects a value holds now: its constant, its invariant contents, or its points-to set.
   *
   * @return The objects, empty when the set holds none yet, or {@code null} when the value has no
   *     set of its own to read.
   */
  private Collection<InstanceKey> guardContents(
      CGNode node, SymbolTable symbolTable, DefUse du, int vn) {
    PointerKey key = getPointerKeyForLocal(node, vn);
    List<InstanceKey> keys = new ArrayList<>();
    if (contentsAreInvariant(symbolTable, du, vn))
      Collections.addAll(keys, getInvariantContents(symbolTable, du, node, vn, this));
    // A value with no set of its own, as one with no interesting use, is not read.
    else if (system.isImplicit(key)) return null;
    else {
      IntSet set = system.findOrCreatePointsToSet(key).getValue();
      if (set != null) set.foreach(i -> keys.add(system.getInstanceKey(i)));
    }
    return keys;
  }

  /**
   * Checks each guard that keeps an arm closed with the guard validator, once the analysis is
   * solved, and opens those whose operands may take an unseen value (wala/ML#1256).
   *
   * @return {@code true} iff an arm was opened, so the analysis must be solved again.
   */
  private boolean validateGuards() {
    if (guardValidator == null) return false;
    guardValidator.beginRound();
    boolean opened = false;
    for (ArmPruning pruning : new ArrayList<>(armPrunings.values())) opened |= pruning.validate();
    return opened;
  }

  /**
   * Whether a key stands for a value the analysis does not see, of {@link PythonTypes#unknownValue}
   * (wala/ML#1339): no fold decides a type or a value from it.
   *
   * @param key The instance key.
   * @return {@code true} for such a key.
   */
  public static boolean isUnknownValue(InstanceKey key) {
    return key != null
        && key.concreteType() != null
        && key.concreteType().getReference().equals(PythonTypes.unknownValue);
  }

  /**
   * Revises each {@code d.pop(key, default)} and {@code d.get(key, default)} whose dictionary may
   * be one the analysis doesn't allocate, such as a parsed configuration, or one it allocates but
   * may hold an entry no points-to set holds under the key, as a copy of such a configuration's
   * items does ({@link GuardValidator#mayHoldUnseenEntry}), once the analysis is solved
   * (wala/ML#1339): the read yields its default, since the key may be absent, and a key of {@link
   * PythonTypes#unknownValue}, since the dictionary may hold any value under the key. Without the
   * second, a reader would take the default as the only value. A read is revised once; one whose
   * dictionary is not yet found unseen is checked again after the next solve.
   *
   * @return {@code true} iff a read was revised, so the analysis must be solved again.
   */
  private boolean reviseUnseenDefaults() {
    if (guardValidator == null || unseenDefaultReads.isEmpty()) return false;
    boolean revised = false;
    for (Iterator<UnseenDefaultRead> reads = unseenDefaultReads.iterator(); reads.hasNext(); ) {
      UnseenDefaultRead read = reads.next();
      if (!guardValidator.mayTakeUnseenValue(read.node(), read.receiver())
          && !guardValidator.mayHoldUnseenEntry(read.node(), read.receiver(), read.key())) continue;
      reads.remove();
      revised = true;
      if (read.defaultKeys() != null) {
        for (InstanceKey k : read.defaultKeys())
          if (k != null) system.newConstraint(read.result(), k);
      } else if (read.defaultKey() != null && !system.isImplicit(read.defaultKey()))
        system.newConstraint(read.result(), assignOperator, read.defaultKey());
      InstanceKey unknown =
          getInstanceKeyForAllocation(
              read.node(), TypedSiteReference.at(read.pc(), PythonTypes.unknownValue));
      if (unknown != null) system.newConstraint(read.result(), unknown);
    }
    return revised;
  }

  public static class PythonInterestingVisitor extends AstInterestingVisitor
      implements PythonInstructionVisitor {
    public PythonInterestingVisitor(int vn) {
      super(vn);
    }

    @Override
    public void visitBinaryOp(final SSABinaryOpInstruction instruction) {
      bingo = true;
    }

    @Override
    public void visitPythonBinaryOp(PythonBinaryOpInstruction binop) {
      bingo = true;
    }

    @Override
    public void visitPythonInvoke(PythonInvokeInstruction inst) {
      bingo = true;
    }
  }

  @Override
  protected InterestingVisitor makeInterestingVisitor(CGNode node, int vn) {
    return new PythonInterestingVisitor(vn);
  }

  /**
   * The name of the global holding a defaulted parameter's materialized default: {@code
   * <entity>_defaults_<i>} for a Python default, {@code <entity>_click_defaults_<i>} for a {@code
   * @click.option} default (wala/ML#971). A synthesized constructor's trailing formal i mirrors
   * {@code __init__}'s parameter i + 1, and the default globals are written under {@code
   * __init__}'s entity name, so the lookup follows that mapping (wala/ML#762). That entity is the
   * {@code __init__} the constructor runs, which for a class that defines none is the one it
   * inherits, not one named after the constructed class (wala/ML#1496). Every other target reads
   * its own entity's global.
   *
   * @param target The callee.
   * @param i The zero-based parameter index in the callee's formals.
   * @param infix {@code "_defaults_"} or {@code "_click_defaults_"}.
   * @return The global's name, without the {@code global } prefix.
   */
  private static String defaultsGlobalName(CGNode target, int i, String infix) {
    return target.getMethod() instanceof PythonConstructorFunction constructor
        ? constructor.getInitName() + infix + (i + 1)
        : target.getMethod().getDeclaringClass().getName() + infix + i;
  }

  /**
   * Resolves a global by name to its field on {@code Root}.
   *
   * @param name The global's name, without the {@code global } prefix.
   * @return The field; never {@code null}, since globals are dynamic fields created on lookup.
   */
  private IField resolveGlobal(String name) {
    FieldReference global =
        FieldReference.findOrCreate(
            PythonTypes.Root, Atom.findOrCreateUnicodeAtom("global " + name), PythonTypes.Root);
    return getClassHierarchy().resolveField(global);
  }

  /**
   * Whether a key is a materialized {@code @click.option} default (wala/ML#971): a constant key of
   * the {@link PythonTypes#clickDefault} or {@link PythonTypes#clickDefaultString} class. Such a
   * key carries its value like any constant key, so a shape or dtype reader takes it as it takes a
   * Python default, but a comparison fold must decline it: the default is the value of the one
   * invocation that passes no option, and every other invocation the command line admits binds the
   * parameter otherwise, so a guard folded from it prunes arms the program runs.
   *
   * @param key The instance key.
   * @return {@code true} for a click default's constant key.
   */
  public static boolean isClickDefault(InstanceKey key) {
    if (!(key instanceof ConstantKey)) return false;
    TypeReference type = key.concreteType().getReference();
    return type.equals(PythonTypes.clickDefault) || type.equals(PythonTypes.clickDefaultString);
  }

  /**
   * Binds a {@code @click.option} default to its parameter under a constant key of the click
   * default's own class (wala/ML#971): each constant key in the click-defaults global becomes the
   * same value under {@link PythonTypes#clickDefaultString} for a string and {@link
   * PythonTypes#clickDefault} otherwise, so {@link #isClickDefault(InstanceKey)} tells it from an
   * ordinary constant while its value reads unchanged. A member that is not a constant key (a list
   * or tuple default) passes through as it is.
   *
   * <p>The operator is wired on every unpassed defaulted parameter, not only on those with a click
   * option, because the reader cannot tell them apart by name: a parameter without a click option
   * has an empty click-defaults global, so the operator contributes nothing there. It also binds
   * the Python default of a parameter of a component that {@code fire.Fire} runs, which the command
   * line supplies the same way (wala/ML#1498).
   */
  private final class ClickDefaultOperator extends UnaryOperator<PointsToSetVariable> {
    @Override
    public byte evaluate(PointsToSetVariable lhs, PointsToSetVariable rhs) {
      if (rhs.getValue() == null) return NOT_CHANGED;
      MutableIntSet out = IntSetUtil.make();
      rhs.getValue()
          .foreach(
              i -> {
                InstanceKey key = getSystem().getInstanceKey(i);
                if (!(key instanceof ConstantKey) || isClickDefault(key)) {
                  out.add(i);
                  return;
                }
                Object value = ((ConstantKey<?>) key).getValue();
                TypeReference type =
                    value instanceof String
                        ? PythonTypes.clickDefaultString
                        : PythonTypes.clickDefault;
                out.add(
                    getSystem()
                        .findOrCreateIndexForInstanceKey(getInstanceKeyForConstant(type, value)));
              });
      return lhs.addAll(out) ? CHANGED : NOT_CHANGED;
    }

    @Override
    public int hashCode() {
      return ClickDefaultOperator.class.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ClickDefaultOperator;
    }

    @Override
    public String toString() {
      return "click default";
    }
  }

  /**
   * Whether an instance key is the None constant. {@code None} is one global {@link ConstantKey}
   * whose concrete type is {@code Root}, so the core builder's null-receiver filter, which asks the
   * language whether the key's <em>type</em> is the null type, does not recognize it.
   *
   * @param key The instance key.
   * @return {@code true} iff the key is the None constant.
   */
  public static boolean isNoneConstant(InstanceKey key) {
    return key instanceof ConstantKey && ((ConstantKey<?>) key).getValue() == null;
  }

  /**
   * The pointer analysis makes no field key for the None constant (wala/ML#964): an attribute write
   * on {@code None} raises at run time and so does a read, so neither carries a value. The core put
   * and get operators call this method and skip a {@code null} key. Without this, a write whose
   * receiver set merely includes {@code None} (a function object local also bound to {@code None},
   * a defaulted parameter) lands its value on the one global {@code None} key, and every wildcard
   * element read over a container that may be {@code None} (a {@code zip} or {@code for} over a
   * list that is {@code None} on one arm) reads that value back as an element of an unrelated
   * container. The heap model, which ModRef and other consumers read, still resolves the key
   * through the factory, so no {@code null} leaves the analysis.
   *
   * @param I The instance key.
   * @param field The field.
   * @return The pointer key, or {@code null} for the None constant.
   */
  @Override
  public PointerKey getPointerKeyForInstanceField(InstanceKey I, IField field) {
    if (isNoneConstant(I)) return null;
    return super.getPointerKeyForInstanceField(I, field);
  }

  /**
   * A mapping of script names to wildcard imports included in the script.
   *
   * @return A mapping of script names to wildcard imports included in the corresponding script.
   */
  protected Map<String, Deque<MethodReference>> getScriptToWildcardImports() {
    return scriptToWildcardImports;
  }
}
