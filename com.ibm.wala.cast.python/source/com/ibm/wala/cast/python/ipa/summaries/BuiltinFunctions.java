package com.ibm.wala.cast.python.ipa.summaries;

import com.ibm.wala.cast.ir.ssa.AstInstructionFactory;
import com.ibm.wala.cast.loader.AstDynamicField;
import com.ibm.wala.cast.loader.DynamicCallSiteReference;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ir.PythonLanguage;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IClassLoader;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.ClassTargetSelector;
import com.ibm.wala.ipa.callgraph.MethodTargetSelector;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ssa.ConstantValue;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.Selector;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.types.annotations.Annotation;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.Pair;
import java.io.Reader;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import org.eclipse.lsp4j.jsonrpc.messages.Either;

public class BuiltinFunctions {

  private final IClassHierarchy cha;

  public BuiltinFunctions(IClassHierarchy cha) {
    this.cha = cha;
  }

  private static IMethod typeSummary(IClass cls, String name, TypeReference type) {
    PythonSummary S = typeSummary(cls, builtinFunction(name), type);
    return new PythonSummarizedFunction(S.getMethod(), S, cls);
  }

  private static PythonSummary typeSummary(
      IClass cls, TypeReference type, TypeReference returnedType) {
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    x.addStatement(factory.NewInstruction(0, 11, NewSiteReference.make(0, returnedType)));
    x.addStatement(factory.ReturnInstruction(1, 11, false));

    return x;
  }

  private static IMethod iterableSummary(
      IClass cls, String name, TypeReference containerType, TypeReference elementType) {
    PythonSummary S = iterableSummary(builtinFunction(name), containerType, elementType);
    return new PythonSummarizedFunction(S.getMethod(), S, cls);
  }

  /**
   * Builds a summary for a builtin that returns a freshly-allocated container holding one element
   * of the given element type, written under a constant key.
   *
   * <p>Unlike {@link #typeSummary(IClass, TypeReference, TypeReference)}, which returns an
   * <em>empty</em> container, this populates the container so that iterating it (via {@code
   * EachElementGetInstruction}) yields the element. {@code range} needs this: a comprehension or
   * {@code for} loop over {@code range(n)} reads each element's key off the result, and an empty
   * container starves that read, which in turn starves any downstream element write (e.g., a list
   * comprehension building {@code self.my_layers}). See wala/ML#599.
   *
   * @param type The {@link TypeReference} of the builtin function whose summary this is.
   * @param containerType The type of the returned container (e.g., {@link PythonTypes#list}).
   * @param elementType The type allocated for the container's single element (e.g., {@link
   *     TypeReference#Int}).
   * @return A {@link PythonSummary} returning a one-element container.
   */
  private static PythonSummary iterableSummary(
      TypeReference type, TypeReference containerType, TypeReference elementType) {
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int container = 11;
    int element = 12;
    int key = 13;

    x.addStatement(factory.NewInstruction(0, container, NewSiteReference.make(0, containerType)));
    x.addStatement(factory.NewInstruction(1, element, NewSiteReference.make(1, elementType)));
    x.addConstant(key, new ConstantValue(0));
    x.addStatement(factory.PropertyWrite(2, container, key, element));
    x.addStatement(factory.ReturnInstruction(3, container, false));

    return x;
  }

  /**
   * The positions the containers {@code zip}, {@code list} and {@code tuple} return hold one by one
   * (wala/ML#1486). Each holds its element at a position below this in the numbered field there,
   * which a constant subscript below it reads alone, and holds every element in the order-free
   * contents, which iteration and any other subscript read.
   */
  public static final int POSITIONS = 4;

  /**
   * Whether an allocation in a builtin's summary is a container whose positions below {@link
   * #POSITIONS} are exact (wala/ML#1486): the list {@code zip} returns, or the copy {@code list} or
   * {@code tuple} returns. A constant subscript below them reads the numbered field alone.
   *
   * @param builtin The type of the builtin whose summary allocates.
   * @param site The allocation's site.
   * @return {@code true} iff the allocation is such a container.
   */
  public static boolean holdsExactPositions(TypeReference builtin, NewSiteReference site) {
    return site.getProgramCounter() == 0
        && (builtin.equals(builtinFunction("zip"))
            || builtin.equals(builtinFunction("list"))
            || builtin.equals(builtinFunction("tuple")));
  }

  /**
   * Builds the summary for {@code zip}: a freshly-allocated list whose tuple at position {@code k}
   * holds, in field {@code j}, the element of {@code zip}'s argument {@code j} at position {@code
   * k}, for each position below {@link #POSITIONS} (wala/ML#1486). An argument that is a list or a
   * tuple gives its element there, read by a constant subscript, when the builder reads its
   * numbered fields as its positions, and every element it holds otherwise, as a {@code range}'s or
   * a slice's (see {@link PythonSSAPropagationCallGraphBuilder#holdsExactPosition}); any other
   * argument gives every element it yields, as {@link #copyElements} reads them. The list also
   * holds, in its order-free contents, a tuple whose field {@code j} is any element of argument
   * {@code j}, which iteration and a later position read. Iterating the result and unpacking each
   * element (the {@code for a, b in zip(xs, ys)} idiom) then recovers the input lists' element
   * values. Up to four arguments are wired; an unbound argument's element read has an empty
   * points-to set and contributes nothing. A starred argument, {@code zip(*rows)}, is unpacked into
   * these formals at the call, as a program function's is, so each row is an argument; a row whose
   * index is not known binds every formal, so each field then holds the elements of every such row
   * at the field's position. Without this, {@code zip} returned an <em>empty</em> list and every
   * value flowing through it unraveled (wala/ML#618; the same starvation shape as {@code range},
   * wala/ML#599).
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code zip}).
   * @return The populated summary.
   */
  private static IMethod zipSummary(IClass cls, String name) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int container = 11;
    int tuple = 12;
    int nullKey = 13;
    int contentsKey = 14;
    int v = 15;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, container, NewSiteReference.make(0, PythonTypes.list)));
    x.addStatement(
        factory.NewInstruction(idx++, tuple, NewSiteReference.make(1, PythonTypes.tuple)));
    x.addConstant(nullKey, new ConstantValue(null));

    // The constant keys 0 through 3, for the tuples' fields and the list's positions alike.
    int[] keys = new int[Math.max(POSITIONS, 4)];
    for (int i = 0; i < keys.length; i++) {
      keys[i] = v++;
      x.addConstant(keys[i], new ConstantValue(i));
    }

    for (int arg = 2; arg <= 5; arg++) {
      int elementKey = v++;
      int element = v++;
      x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, arg, nullKey));
      x.addStatement(factory.PropertyRead(idx++, element, arg, elementKey));
      x.addStatement(factory.PropertyWrite(idx++, tuple, keys[arg - 2], element));
      // The iteration protocol (wala/ML#1010): an argument whose class declares `__iter__` and
      // `__next__` contributes what `next(iter(arg))` yields, beside the sequence read above, which
      // the builder leaves empty for such an argument.
      idx = protocolElement(x, factory, idx, arg, tuple, keys[arg - 2], v);
      v += 8;
    }

    // Each argument's lists and tuples, read by position below, and the elements its other kinds
    // yield, which every position holds.
    int[][] sequences = new int[4][];
    int[] others = new int[4];
    for (int arg = 2; arg <= 5; arg++) {
      sequences[arg - 2] = new int[] {v++, v++};
      x.addStatement(
          factory.CheckCastInstruction(idx++, sequences[arg - 2][0], arg, PythonTypes.list, true));
      x.addStatement(
          factory.CheckCastInstruction(idx++, sequences[arg - 2][1], arg, PythonTypes.tuple, true));
      int holder = v++;
      x.addStatement(
          factory.NewInstruction(idx++, holder, NewSiteReference.make(arg, PythonTypes.object)));
      idx = otherElements(x, factory, idx, arg, holder, keys[0], nullKey, v);
      v += OTHER_ELEMENTS_VALUES;
      others[arg - 2] = v++;
      x.addStatement(factory.PropertyRead(idx++, others[arg - 2], holder, keys[0]));
    }

    for (int k = 0; k < POSITIONS; k++) {
      int position = v++;
      x.addStatement(
          factory.NewInstruction(idx++, position, NewSiteReference.make(6 + k, PythonTypes.tuple)));
      for (int arg = 2; arg <= 5; arg++) {
        for (int sequence : sequences[arg - 2]) {
          int element = v++;
          x.addStatement(factory.PropertyRead(idx++, element, sequence, keys[k]));
          x.addStatement(factory.PropertyWrite(idx++, position, keys[arg - 2], element));
        }
        x.addStatement(factory.PropertyWrite(idx++, position, keys[arg - 2], others[arg - 2]));
      }
      x.addStatement(factory.PropertyWrite(idx++, container, keys[k], position));
    }

    x.addConstant(
        contentsKey,
        new ConstantValue(PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD));
    x.addStatement(factory.PropertyWrite(idx++, container, contentsKey, tuple));
    x.addStatement(factory.ReturnInstruction(idx++, container, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Builds the summary for {@code enumerate}: a freshly-allocated list holding one tuple whose
   * field 0 is an {@code int} index and whose field 1 is an element of the argument. Iterating the
   * result and unpacking each element (the {@code for i, x in enumerate(xs)} idiom) then binds
   * {@code i} to the index and {@code x} to the input's element. The call-graph builder gives the
   * index its values in place of the {@code int} allocated here: {@code 0} through {@code n - 1}
   * over a list or tuple literal of length {@code n}, until the list may grow (wala/ML#1246).
   *
   * <p>Previously {@code enumerate} returned its argument, so iterating it yielded the sequence's
   * elements rather than {@code (index, element)} pairs, and the destructuring read fields 0 and 1
   * off the element itself. Both reads were empty, so {@code x} was untyped and the element's type
   * was stranded on the value nothing read. Same shape as {@code zip} (wala/ML#618), and the same
   * starvation as {@code range} (wala/ML#599). See <a
   * href="https://github.com/wala/ML/issues/826">wala/ML#826</a>.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code enumerate}).
   * @return The populated summary.
   */
  private static IMethod enumerateSummary(IClass cls, String name) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int container = 11;
    int tuple = 12;
    int index = 13;
    int nullKey = 14;
    int zero = 15;
    int one = 16;
    int elementKey = 17;
    int element = 18;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, container, NewSiteReference.make(0, PythonTypes.list)));
    x.addStatement(
        factory.NewInstruction(idx++, tuple, NewSiteReference.make(1, PythonTypes.tuple)));
    // The counter `enumerate` supplies, which is an int regardless of what is being enumerated.
    x.addStatement(
        factory.NewInstruction(idx++, index, NewSiteReference.make(2, PythonTypes.PYTHON_INT)));
    x.addConstant(nullKey, new ConstantValue(null));
    x.addConstant(zero, new ConstantValue(0));
    x.addConstant(one, new ConstantValue(1));

    // The element of the enumerated argument, read the way `zip` reads its inputs'.
    x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, 2, nullKey));
    x.addStatement(factory.PropertyRead(idx++, element, 2, elementKey));

    x.addStatement(factory.PropertyWrite(idx++, tuple, zero, index));
    x.addStatement(factory.PropertyWrite(idx++, tuple, one, element));
    // The iteration protocol (wala/ML#1010); see `zipSummary`.
    idx = protocolElement(x, factory, idx, 2, tuple, one, 19);
    x.addStatement(factory.PropertyWrite(idx++, container, zero, tuple));
    x.addStatement(factory.ReturnInstruction(idx++, container, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Builds the summary for {@code reversed}: a freshly-allocated list whose element is an element
   * of the argument, read the way {@link #enumerateSummary} reads it. Iterating the result then
   * binds the loop variable to the argument's elements, and the summary iterates its argument, as
   * {@code reversed} does at run time (<a
   * href="https://github.com/wala/ML/issues/1099">wala/ML#1099</a>). The order the elements come in
   * is not modeled.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code reversed}).
   * @return The populated summary.
   */
  private static IMethod reversedSummary(IClass cls, String name) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int container = 11;
    int nullKey = 12;
    int zero = 13;
    int elementKey = 14;
    int element = 15;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, container, NewSiteReference.make(0, PythonTypes.list)));
    x.addConstant(nullKey, new ConstantValue(null));
    x.addConstant(zero, new ConstantValue(0));

    // The element of the reversed argument, read the way `enumerate` reads it.
    x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, 2, nullKey));
    x.addStatement(factory.PropertyRead(idx++, element, 2, elementKey));
    x.addStatement(factory.PropertyWrite(idx++, container, zero, element));
    // The iteration protocol (wala/ML#1010); see `zipSummary`.
    idx = protocolElement(x, factory, idx, 2, container, zero, 16);
    x.addStatement(factory.ReturnInstruction(idx++, container, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Builds the summary for {@code list} or {@code tuple}: a freshly-allocated container of the
   * given type whose elements are the elements of the argument, read by {@link #copyElements}.
   * Iterating or subscripting the result then reads the argument's elements, so {@code list(zip(xs,
   * ys))[0]} is a tuple {@code zip} built and {@code list(t)} over a tuple {@code t} holds {@code
   * t}'s fields. Before, {@code list} returned a fresh, empty list and every value flowing through
   * it was lost (<a href="https://github.com/wala/ML/issues/1102">wala/ML#1102</a>), and {@code
   * tuple} had no summary, so its call reached nothing (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>).
   *
   * <p>The elements are written under {@link
   * PythonSSAPropagationCallGraphBuilder#LIST_APPEND_CONTENTS_FIELD}, the order-free property an
   * appended or comprehension-built list keeps its elements in (wala/ML#773), rather than under the
   * index 0 the {@code reversed} summary uses: the copy's length is not known here, and a numbered
   * element would let a shape reader count it as a one-element container. Under the append
   * property, the readers that know a list or tuple of unknown length read it as one, so {@code
   * tf.concat(list(t), axis)} keeps its elements' dtype, rank and other extents. A call with no
   * argument reads nothing and returns an empty container, as before.
   *
   * <p>The copy also holds its element at each position below {@link #POSITIONS} in the numbered
   * field there, read by {@link #copyPositions}, so {@code list(zip(xs, ys))[1]} is the tuple
   * {@code zip} holds at position 1 alone (wala/ML#1486). The contents stay, so the copy's length
   * is still unknown to a reader that counts it.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code list} or {@code tuple}).
   * @param containerType The type of the returned container.
   * @return The populated summary.
   */
  private static IMethod copySummary(IClass cls, String name, TypeReference containerType) {
    return elementsSummary(
        cls,
        name,
        containerType,
        (x, factory, idx, elements, contentsKey, result) ->
            x.addStatement(
                factory.ReturnInstruction(
                    copyPositions(x, factory, idx, elements, ELEMENTS_FREE_VALUE),
                    elements,
                    false)));
  }

  /**
   * Adds to a summary the copy of the first argument's element at each position below {@link
   * #POSITIONS} into the given container's numbered field there (wala/ML#1486). A list or a tuple
   * gives its element at the position, read by a constant subscript, when the builder reads its
   * numbered fields as its positions, and every element it holds otherwise; any other argument
   * gives every element it yields, as {@link #otherElements} reads them, since the summary reads no
   * positions of it.
   *
   * @param x The summary.
   * @param factory The instruction factory.
   * @param idx The next instruction index.
   * @param container The value number of the container the elements are written into.
   * @param firstValue The first of the free value numbers this uses.
   * @return The next instruction index.
   */
  private static int copyPositions(
      PythonSummary x, AstInstructionFactory factory, int idx, int container, int firstValue) {
    int v = firstValue;
    int nullKey = v++;
    x.addConstant(nullKey, new ConstantValue(null));
    int[] keys = new int[POSITIONS];
    for (int k = 0; k < POSITIONS; k++) {
      keys[k] = v++;
      x.addConstant(keys[k], new ConstantValue(k));
    }
    int[] sequences = {v++, v++};
    x.addStatement(factory.CheckCastInstruction(idx++, sequences[0], 2, PythonTypes.list, true));
    x.addStatement(factory.CheckCastInstruction(idx++, sequences[1], 2, PythonTypes.tuple, true));
    int holder = v++;
    x.addStatement(
        factory.NewInstruction(idx++, holder, NewSiteReference.make(1, PythonTypes.object)));
    idx = otherElements(x, factory, idx, 2, holder, keys[0], nullKey, v);
    v += OTHER_ELEMENTS_VALUES;
    int others = v++;
    x.addStatement(factory.PropertyRead(idx++, others, holder, keys[0]));
    for (int k = 0; k < POSITIONS; k++) {
      for (int sequence : sequences) {
        int element = v++;
        x.addStatement(factory.PropertyRead(idx++, element, sequence, keys[k]));
        x.addStatement(factory.PropertyWrite(idx++, container, keys[k], element));
      }
      x.addStatement(factory.PropertyWrite(idx++, container, keys[k], others));
    }
    return idx;
  }

  /**
   * Builds the summary for {@code any} or {@code all}: the argument's elements are read by {@link
   * #copyElements} into a list the summary keeps to itself, so the summary iterates its argument,
   * as these builtins do at run time, and a fresh Boolean is returned (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). No element reaches the result.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code any} or {@code all}).
   * @return The populated summary.
   */
  private static IMethod iteratingSummary(IClass cls, String name) {
    return elementsSummary(
        cls,
        name,
        PythonTypes.list,
        (x, factory, idx, elements, contentsKey, result) -> {
          x.addStatement(
              factory.NewInstruction(
                  idx, result, NewSiteReference.make(1, PythonTypes.PYTHON_BOOL)));
          x.addStatement(factory.ReturnInstruction(idx + 1, result, false));
        });
  }

  /**
   * Builds the summary for {@code min} or {@code max} called with one positional argument, an
   * iterable: its elements are read by {@link #copyElements} into a list the summary keeps to
   * itself, and the result is any of them (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). A call with several positional
   * arguments takes {@link #minMaxArgumentsSummary} instead; see {@link
   * #builtinMethodTargetSelector}.
   *
   * <p>The builder supplies the values of the element read ({@link #ELEMENTS_RESULT},
   * wala/ML#1521): the extreme element of a list or tuple display of numeric constants that nothing
   * may change, and any element otherwise.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1129; a tensor argument gives no element, since
   * {@link #copyElements} reads none off a tensor, so {@code max(t)} over a tensor {@code t} still
   * returns nothing rather than a row of {@code t}. The {@code default} keyword argument is not
   * read either.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code min} or {@code max}).
   * @return The populated summary.
   */
  private static IMethod elementSummary(IClass cls, String name) {
    return elementsSummary(
        cls,
        name,
        PythonTypes.list,
        (x, factory, idx, elements, contentsKey, result) -> {
          x.addStatement(factory.PropertyRead(idx, result, elements, contentsKey));
          x.addStatement(factory.ReturnInstruction(idx + 1, result, false));
        });
  }

  /**
   * The free value number {@link #elementsSummary} gives its tail for a result. In the summary of a
   * {@code min} or {@code max} call with one positional argument ({@link #elementSummary}), it is
   * the element read and returned, whose values the builder supplies (wala/ML#1521).
   */
  public static final int ELEMENTS_RESULT = 13;

  /**
   * The first value number {@link #elementsSummary} leaves free for its tail, after the twenty-five
   * {@link #copyElements} uses from {@code 14}.
   */
  private static final int ELEMENTS_FREE_VALUE = 39;

  /** The statements that end a summary built by {@link #elementsSummary}, its return included. */
  @FunctionalInterface
  private interface ElementsTail {

    /**
     * Adds the statements.
     *
     * @param x The summary.
     * @param factory The instruction factory.
     * @param idx The next instruction index.
     * @param elements The value number of the container holding the argument's elements.
     * @param contentsKey The value number of the constant key of the elements' field.
     * @param result A free value number for the result.
     */
    void add(
        PythonSummary x,
        AstInstructionFactory factory,
        int idx,
        int elements,
        int contentsKey,
        int result);
  }

  /**
   * Builds the summary of a builtin that iterates its argument: a fresh container of the given type
   * receives the argument's elements, read by {@link #copyElements}, and the given tail ends the
   * summary.
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name.
   * @param containerType The type of the container the elements are read into.
   * @param tail The statements that end the summary.
   * @return The populated summary.
   */
  private static IMethod elementsSummary(
      IClass cls, String name, TypeReference containerType, ElementsTail tail) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int elements = 11;
    int contentsKey = 12;
    int result = ELEMENTS_RESULT;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, elements, NewSiteReference.make(0, containerType)));
    idx = copyElements(x, factory, idx, elements, contentsKey, 14);
    tail.add(x, factory, idx, elements, contentsKey, result);

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Adds to a summary the reads of the first argument's elements, each written into the given
   * container under {@link PythonSSAPropagationCallGraphBuilder#LIST_APPEND_CONTENTS_FIELD}. The
   * elements are read the way {@link #reversedSummary} reads them, so the summary iterates the
   * argument.
   *
   * <p>What is read depends on the argument's kind, which the summary tells apart by filtering the
   * argument through a cast to each kind. A list, tuple or set gives its elements. A dict gives its
   * keys, as iterating it does at run time: the key the element iteration yields is written itself,
   * not the value read under it, so a dict of tensors does not give tensors. A generator gives its
   * yields, read the way {@link #nextSummary} reads them, if it is a code body or an iterator, the
   * types a generator function's object and a generator expression have. Any other argument gives
   * what the iteration protocol yields, if its class declares {@code __iter__}, and nothing
   * otherwise; in particular a tensor's rows are not read (see wala/ML#1102), nor a string's
   * characters.
   *
   * @param x The summary.
   * @param factory The instruction factory.
   * @param idx The next instruction index.
   * @param container The value number of the container the elements are written into.
   * @param contentsKey The value number this defines as the constant key of the elements' field.
   * @param firstValue The first of twenty-five free value numbers.
   * @return The next instruction index.
   */
  private static int copyElements(
      PythonSummary x,
      AstInstructionFactory factory,
      int idx,
      int container,
      int contentsKey,
      int firstValue) {
    int v = firstValue;
    int nullKey = v++;
    x.addConstant(nullKey, new ConstantValue(null));
    x.addConstant(
        contentsKey,
        new ConstantValue(PythonSSAPropagationCallGraphBuilder.LIST_APPEND_CONTENTS_FIELD));

    // A list's or tuple's elements, read the way `reversed` reads them.
    for (TypeReference kind : List.of(PythonTypes.list, PythonTypes.tuple)) {
      int sequence = v++;
      int elementKey = v++;
      int element = v++;
      x.addStatement(factory.CheckCastInstruction(idx++, sequence, 2, kind, true));
      x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, sequence, nullKey));
      x.addStatement(factory.PropertyRead(idx++, element, sequence, elementKey));
      x.addStatement(factory.PropertyWrite(idx++, container, contentsKey, element));
    }
    return otherElements(x, factory, idx, 2, container, contentsKey, nullKey, v);
  }

  /** The free value numbers {@link #otherElements} uses. */
  private static final int OTHER_ELEMENTS_VALUES = 18;

  /**
   * Adds to a summary the reads of the elements an argument that is no list or tuple yields when
   * iterated, each written into the given field of the given object, as {@link #copyElements} reads
   * them. Such an argument's elements have no positions the summary reads.
   *
   * @param x The summary.
   * @param factory The instruction factory.
   * @param idx The next instruction index.
   * @param arg The argument's value number.
   * @param target The value number of the object the elements are written into.
   * @param fieldKey The value number of the constant key of the field they are written under.
   * @param nullKey The value number of the constant {@code null}.
   * @param firstValue The first of {@link #OTHER_ELEMENTS_VALUES} free value numbers.
   * @return The next instruction index.
   */
  private static int otherElements(
      PythonSummary x,
      AstInstructionFactory factory,
      int idx,
      int arg,
      int target,
      int fieldKey,
      int nullKey,
      int firstValue) {
    int v = firstValue;
    // A set's elements, read the way `reversed` reads them.
    int set = v++;
    int elementKey = v++;
    int element = v++;
    x.addStatement(factory.CheckCastInstruction(idx++, set, arg, PythonTypes.set, true));
    x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, set, nullKey));
    x.addStatement(factory.PropertyRead(idx++, element, set, elementKey));
    x.addStatement(factory.PropertyWrite(idx++, target, fieldKey, element));
    // A dict's keys, which are what iterating it yields.
    int dictionary = v++;
    int dictionaryKey = v++;
    x.addStatement(factory.CheckCastInstruction(idx++, dictionary, arg, PythonTypes.dict, true));
    x.addStatement(factory.EachElementGetInstruction(idx++, dictionaryKey, dictionary, nullKey));
    x.addStatement(factory.PropertyWrite(idx++, target, fieldKey, dictionaryKey));
    // A generator's yields, read the way `next` reads them. A generator function's object is a
    // code body, and a generator expression's an iterator; no other argument is read, so a
    // dataset or any other object contributes no read of the field.
    int generatorKey = v++;
    x.addConstant(generatorKey, new ConstantValue(PythonTypes.GENERATOR_CONTENT_FIELD_NAME));
    for (TypeReference kind : List.of(PythonTypes.CodeBody, PythonTypes.iterator)) {
      int generator = v++;
      int yielded = v++;
      x.addStatement(factory.CheckCastInstruction(idx++, generator, arg, kind, true));
      x.addStatement(factory.PropertyRead(idx++, yielded, generator, generatorKey));
      x.addStatement(factory.PropertyWrite(idx++, target, fieldKey, yielded));
    }
    // The iteration protocol (wala/ML#1010); see `zipSummary`.
    return protocolElement(x, factory, idx, arg, target, fieldKey, v);
  }

  /**
   * Adds to a summary the iteration-protocol read of one argument's element (wala/ML#1010): {@code
   * arg.__iter__()} then {@code .__next__()} on its result, each a call of the bound method value,
   * with the yield written into the given field of the given tuple. Eight value numbers from {@code
   * firstValue} are used.
   *
   * @param x The summary.
   * @param factory The instruction factory.
   * @param idx The next instruction index.
   * @param arg The iterable argument's value number.
   * @param tuple The tuple the element is written into.
   * @param fieldKey The value number of the field's constant key.
   * @param firstValue The first of eight free value numbers.
   * @return The next instruction index.
   */
  private static int protocolElement(
      PythonSummary x,
      AstInstructionFactory factory,
      int idx,
      int arg,
      int tuple,
      int fieldKey,
      int firstValue) {
    int iterName = firstValue;
    int iterMethod = firstValue + 1;
    int iterator = firstValue + 2;
    int iterException = firstValue + 3;
    int nextName = firstValue + 4;
    int nextMethod = firstValue + 5;
    int element = firstValue + 6;
    int nextException = firstValue + 7;
    x.addConstant(iterName, new ConstantValue(ITER_METHOD_NAME));
    x.addStatement(factory.PropertyRead(idx++, iterMethod, arg, iterName));
    x.addStatement(protocolCall(idx++, iterator, iterException, iterMethod));
    x.addConstant(nextName, new ConstantValue(NEXT_METHOD_NAME));
    x.addStatement(factory.PropertyRead(idx++, nextMethod, iterator, nextName));
    x.addStatement(protocolCall(idx++, element, nextException, nextMethod));
    x.addStatement(factory.PropertyWrite(idx++, tuple, fieldKey, element));
    return idx;
  }

  /**
   * Builds the summary for {@code next}: a read of the {@value
   * PythonTypes#GENERATOR_CONTENT_FIELD_NAME} field off the argument. A generator function's object
   * accumulates every yielded value in that field (the front-end translates {@code yield x} as a
   * write to it and calling a generator evaluates to that object), so {@code next(gen)} recovers
   * the yields. Without this, {@code next} returned a freshly-allocated opaque {@code object} and
   * every value flowing through it unraveled (wala/ML#696). On arguments lacking the field (e.g.,
   * dataset iterators), the read has an empty points-to set and contributes nothing, matching the
   * previous behavior for the dataflow analysis.
   *
   * <p>The two-argument form {@code next(it, default)} returns {@code default} when the iterator is
   * exhausted, so the yields are unioned with the default (arg 3) through a common box field. The
   * union is a reachable join rather than a second, unreachable return, which would be dropped
   * (wala/ML#699).
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code next}).
   * @return The populated summary.
   */
  private static IMethod nextSummary(IClass cls, String name) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int content = 11;
    int fieldKey = 12;
    int box = 13;
    int joinKey = 14;
    int result = 15;
    int idx = 0;

    // content = arg2[GENERATOR_CONTENT_FIELD_NAME] -- the generator's accumulated yields.
    x.addConstant(fieldKey, new ConstantValue(PythonTypes.GENERATOR_CONTENT_FIELD_NAME));
    x.addStatement(factory.PropertyRead(idx++, content, 2, fieldKey));

    // Union the yields with the two-argument default (`next(it, default)`, arg 3) through a common
    // box field, so the default reaches the result via a reachable join rather than a second,
    // unreachable return (which would be dropped -- the trap that forced the guarded prepended
    // return of wala/ML#696). When `next` is called with one argument, arg 3 is unbound: its read
    // has an empty points-to set and contributes nothing, so the same summary serves both call
    // forms. See wala/ML#699.
    x.addStatement(
        factory.NewInstruction(idx++, box, NewSiteReference.make(0, PythonTypes.object)));
    x.addConstant(joinKey, new ConstantValue(0));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, content));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, 3));

    // The iteration protocol (wala/ML#1010): an iterator whose class declares `__next__` yields
    // what that method returns.
    int nextName = 16;
    int nextMethod = 17;
    int nextResult = 18;
    int nextException = 19;
    x.addConstant(nextName, new ConstantValue(NEXT_METHOD_NAME));
    x.addStatement(factory.PropertyRead(idx++, nextMethod, 2, nextName));
    x.addStatement(protocolCall(idx++, nextResult, nextException, nextMethod));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, nextResult));

    // The sequence route: an iterator `iter` made over a sequence yields the sequence's elements,
    // read as a loop reads them; the builder reads none off an object whose class declares the
    // protocol, whose elements come from `__next__` instead.
    int iterated = 20;
    int elementKey = 21;
    int element = 22;
    int nullKey = 23;
    x.addConstant(nullKey, new ConstantValue(null));
    x.addStatement(factory.GetInstruction(idx++, iterated, 2, ITERATED_FIELD));
    x.addStatement(factory.EachElementGetInstruction(idx++, elementKey, iterated, nullKey));
    x.addStatement(factory.PropertyRead(idx++, element, iterated, elementKey));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, element));

    x.addStatement(factory.PropertyRead(idx++, result, box, joinKey));
    x.addStatement(factory.ReturnInstruction(idx++, result, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /** The name of the method an iterator yields its next element through. */
  public static final String NEXT_METHOD_NAME = "__next__";

  /** The name of the method an iterable returns its iterator through. */
  public static final String ITER_METHOD_NAME = "__iter__";

  /** The {@code start} attribute of a {@code range} object (wala/ML#1566). */
  public static final FieldReference RANGE_START_FIELD =
      FieldReference.findOrCreate(
          PythonTypes.Root, Atom.findOrCreateUnicodeAtom("start"), PythonTypes.Root);

  /** The {@code stop} attribute of a {@code range} object (wala/ML#1566). */
  public static final FieldReference RANGE_STOP_FIELD =
      FieldReference.findOrCreate(
          PythonTypes.Root, Atom.findOrCreateUnicodeAtom("stop"), PythonTypes.Root);

  /** The {@code step} attribute of a {@code range} object (wala/ML#1566). */
  public static final FieldReference RANGE_STEP_FIELD =
      FieldReference.findOrCreate(
          PythonTypes.Root, Atom.findOrCreateUnicodeAtom("step"), PythonTypes.Root);

  /**
   * The attributes a builtin's summary writes as ordinary fields of a container it allocates, keyed
   * by the builtin, which name no element of the container's catalog, so iterating or copying the
   * container yields none of them (wala/ML#1566). They are keyed by the builtin because the
   * program's own writes, such as a namespace package's binding of a submodule named {@code start},
   * have the same field references.
   */
  public static final Map<TypeReference, Set<FieldReference>> ATTRIBUTE_FIELDS =
      Map.of(
          builtinFunction("range"), Set.of(RANGE_START_FIELD, RANGE_STOP_FIELD, RANGE_STEP_FIELD));

  /**
   * The field of an iterator {@code iter} allocates holding the iterable it was made over
   * (wala/ML#1010): an ordinary field rather than a property, so it is no element of the iterator's
   * catalog and iterating the iterator does not yield the iterable itself.
   */
  public static final FieldReference ITERATED_FIELD =
      FieldReference.findOrCreate(
          PythonTypes.Root, Atom.findOrCreateUnicodeAtom("__iterated__"), PythonTypes.Root);

  /**
   * A call of a method value with no arguments, as {@code x.__iter__()} or {@code it.__next__()}
   * dispatches: the bound method supplies its receiver.
   *
   * @param iindex The instruction index.
   * @param result The result's value number.
   * @param exception The exception's value number.
   * @param method The method value's value number.
   * @return The call.
   */
  @SuppressWarnings({"unchecked", "rawtypes"})
  private static PythonInvokeInstruction protocolCall(
      int iindex, int result, int exception, int method) {
    return new PythonInvokeInstruction(
        iindex,
        result,
        exception,
        new DynamicCallSiteReference(PythonTypes.CodeBody, iindex),
        new int[] {method},
        new Pair[0]);
  }

  /**
   * Builds the summary for {@code iter}: a freshly-allocated {@code iterator} that carries a copy
   * of the argument's {@link PythonTypes#GENERATOR_CONTENT_FIELD_NAME} field. A generator is its
   * own iterator, accumulating every yielded value in that field, so copying it through lets {@code
   * next(iter(gen()))} recover the yields exactly as {@code next(gen())} does. Without this, {@code
   * iter} returned a fresh, empty iterator disconnected from its argument and the element flow died
   * at the hop (wala/ML#698). An argument lacking the field (e.g., a {@code tf.data} dataset)
   * copies nothing, leaving the fresh iterator empty; that preserves the dataset-iterator seeding,
   * which recovers element types by chasing {@code iter}'s argument rather than its result, and
   * avoids aliasing the iterator with the dataset (which would leak the dataset's tensor type onto
   * the iterator variable).
   *
   * @param cls The builtin function class whose summary this is.
   * @param name The builtin's name ({@code iter}).
   * @return The populated summary.
   */
  private static IMethod iterSummary(IClass cls, String name) {
    TypeReference type = builtinFunction(name);
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int iterator = 11;
    int content = 12;
    int fieldKey = 13;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, iterator, NewSiteReference.make(0, PythonTypes.iterator)));
    x.addConstant(fieldKey, new ConstantValue(PythonTypes.GENERATOR_CONTENT_FIELD_NAME));
    x.addStatement(factory.PropertyRead(idx++, content, 2, fieldKey));
    x.addStatement(factory.PropertyWrite(idx++, iterator, fieldKey, content));
    // The sequence route (wala/ML#1010): the iterator holds its iterable, which `next` reads.
    x.addStatement(factory.PutInstruction(idx++, iterator, 2, ITERATED_FIELD));

    // The iteration protocol: an iterable whose class declares `__iter__` iterates through what
    // that method returns, joined with the fresh iterator through a common box field.
    int iterName = 14;
    int iterMethod = 15;
    int protocolIterator = 16;
    int iterException = 17;
    int box = 18;
    int joinKey = 19;
    int result = 20;
    x.addConstant(iterName, new ConstantValue(ITER_METHOD_NAME));
    x.addStatement(factory.PropertyRead(idx++, iterMethod, 2, iterName));
    x.addStatement(protocolCall(idx++, protocolIterator, iterException, iterMethod));
    x.addStatement(
        factory.NewInstruction(idx++, box, NewSiteReference.make(1, PythonTypes.object)));
    x.addConstant(joinKey, new ConstantValue(0));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, iterator));
    x.addStatement(factory.PropertyWrite(idx++, box, joinKey, protocolIterator));
    x.addStatement(factory.PropertyRead(idx++, result, box, joinKey));
    x.addStatement(factory.ReturnInstruction(idx++, result, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /** The builtins whose call with several positional arguments returns one of the arguments. */
  private static final Set<String> MIN_MAX = Set.of("min", "max");

  /** The builtins that iterate their argument and return a Boolean. */
  private static final Set<String> ANY_ALL = Set.of("any", "all");

  /**
   * Builds the summary for {@code min} or {@code max} called with {@code positional - 1} positional
   * arguments, two or more, which returns one of them (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). The result joins the arguments
   * through a common box field, so each argument's values, a literal's constant among them, reach
   * it; none is iterated.
   *
   * @param cls The builtin function class whose summary this is.
   * @param positional The call's positional parameter count, the function itself included.
   * @return The populated summary.
   */
  private static IMethod minMaxArgumentsSummary(IClass cls, int positional) {
    MethodReference ref =
        MethodReference.findOrCreate(
            cls.getReference(),
            new Selector(
                Atom.findOrCreateUnicodeAtom("__" + positional),
                AstMethodReference.fnSelector.descriptor()));
    // Room for the `key` and `default` keyword arguments besides the positional ones, so every call
    // of this arity fits the one summary.
    int declared = Math.max(10, positional + 2);
    PythonSummary x = new PythonSummary(ref, declared);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int box = declared + 1;
    int zero = declared + 2;
    int result = declared + 3;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, box, NewSiteReference.make(0, PythonTypes.object)));
    x.addConstant(zero, new ConstantValue(0));
    for (int argument = 2; argument <= positional; argument++)
      x.addStatement(factory.PropertyWrite(idx++, box, zero, argument));
    x.addStatement(factory.PropertyRead(idx++, result, box, zero));
    x.addStatement(factory.ReturnInstruction(idx++, result, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Builds the summary for a {@code min} or {@code max} call with a starred argument, which returns
   * nothing; see {@link #builtinMethodTargetSelector}.
   *
   * @param cls The builtin function class whose summary this is.
   * @return The summary.
   */
  private static IMethod minMaxStarredSummary(IClass cls) {
    MethodReference ref =
        MethodReference.findOrCreate(
            cls.getReference(),
            new Selector(
                Atom.findOrCreateUnicodeAtom("__starred"),
                AstMethodReference.fnSelector.descriptor()));
    PythonSummary x = new PythonSummary(ref, 10);
    x.addStatement(PythonLanguage.Python.instructionFactory().ReturnInstruction(0));
    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Builds the summary for {@code range} called with {@code positional - 1} positional arguments,
   * one to three (<a href="https://github.com/wala/ML/issues/1566">wala/ML#1566</a>). It returns
   * the populated container of {@link #iterableSummary(TypeReference, TypeReference,
   * TypeReference)}, with its {@code start}, {@code stop} and {@code step} attributes written: the
   * arguments that give them, and {@code 0} and {@code 1} for an omitted {@code start} and {@code
   * step}, as Python's {@code range(stop)} and {@code range(start, stop[, step])} do. They are
   * {@link #ATTRIBUTE_FIELDS}, so iterating or copying the range yields none of them.
   *
   * @param cls The builtin function class whose summary this is.
   * @param positional The call's positional parameter count, the function itself included.
   * @return The populated summary.
   */
  private static IMethod rangeArgumentsSummary(IClass cls, int positional) {
    MethodReference ref =
        MethodReference.findOrCreate(
            cls.getReference(),
            new Selector(
                Atom.findOrCreateUnicodeAtom("__" + positional),
                AstMethodReference.fnSelector.descriptor()));
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    int container = 11;
    int element = 12;
    int key = 13;
    int zero = 14;
    int one = 15;
    int idx = 0;

    x.addStatement(
        factory.NewInstruction(idx++, container, NewSiteReference.make(0, PythonTypes.list)));
    x.addStatement(
        factory.NewInstruction(idx++, element, NewSiteReference.make(1, PythonTypes.PYTHON_INT)));
    x.addConstant(key, new ConstantValue(0));
    x.addStatement(factory.PropertyWrite(idx++, container, key, element));
    x.addConstant(zero, new ConstantValue(0));
    x.addConstant(one, new ConstantValue(1));
    // The function is parameter 1, so the arguments start at 2.
    int start = positional == 2 ? zero : 2;
    int stop = positional == 2 ? 2 : 3;
    int step = positional == 4 ? 4 : one;
    x.addStatement(factory.PutInstruction(idx++, container, start, RANGE_START_FIELD));
    x.addStatement(factory.PutInstruction(idx++, container, stop, RANGE_STOP_FIELD));
    x.addStatement(factory.PutInstruction(idx++, container, step, RANGE_STEP_FIELD));
    x.addStatement(factory.ReturnInstruction(idx++, container, false));

    return new PythonSummarizedFunction(ref, x, cls);
  }

  /**
   * Selects the summary of a {@code min} or {@code max} call by its positional argument count (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). Several positional arguments
   * are the candidates themselves, which {@link #minMaxArgumentsSummary} joins; one is an iterable,
   * whose call keeps the builtin's own summary, {@link #elementSummary}, returning one of its
   * elements. A summary that took both forms would read a candidate's elements, or return the
   * iterable, as a member of the result.
   *
   * <p>A {@code range} call with one to three positional arguments gets {@link
   * #rangeArgumentsSummary}, which writes the arguments to the {@code start}, {@code stop} and
   * {@code step} attributes they give (<a
   * href="https://github.com/wala/ML/issues/1566">wala/ML#1566</a>). A call with a starred argument
   * keeps the builtin's own summary, whose attributes are unwritten.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1129; a call with a starred argument gets a summary
   * that returns nothing. Its slots do not line up with its candidates: joined by slot, {@code
   * max(1, *[8, 2])} read {@code 1} and {@code 8}, without {@code 2}; and read as one iterable,
   * {@code max(*[xs, ys])} would return an element of {@code xs} rather than {@code xs} or {@code
   * ys}.
   *
   * @param current The selector for every other call.
   * @return The selector.
   */
  public MethodTargetSelector builtinMethodTargetSelector(MethodTargetSelector current) {
    Map<Pair<IClass, Integer>, IMethod> summaries = new ConcurrentHashMap<>();
    return new MethodTargetSelector() {
      @Override
      public IMethod getCalleeTarget(CGNode caller, CallSiteReference site, IClass receiver) {
        if (receiver instanceof BuiltinFunction
            && MIN_MAX.contains(receiver.getName().getClassName().toString())
            && site.getDeclaredTarget().getSelector().equals(AstMethodReference.fnSelector)) {
          SSAAbstractInvokeInstruction[] calls = caller.getIR().getCalls(site);
          if (calls.length > 0 && calls[0] instanceof PythonInvokeInstruction) {
            PythonInvokeInstruction call = (PythonInvokeInstruction) calls[0];
            int positional = call.getNumberOfPositionalParameters();
            int[] starred = call.getStarredPositions();
            if (starred != null && starred.length > 0)
              return summaries.computeIfAbsent(
                  Pair.make(receiver, 0), k -> minMaxStarredSummary(receiver));
            if (positional > 2)
              return summaries.computeIfAbsent(
                  Pair.make(receiver, positional),
                  k -> minMaxArgumentsSummary(receiver, positional));
          }
        }
        if (receiver instanceof BuiltinFunction
            && receiver.getName().getClassName().toString().equals("range")
            && site.getDeclaredTarget().getSelector().equals(AstMethodReference.fnSelector)) {
          SSAAbstractInvokeInstruction[] calls = caller.getIR().getCalls(site);
          if (calls.length > 0 && calls[0] instanceof PythonInvokeInstruction call) {
            int positional = call.getNumberOfPositionalParameters();
            int[] starred = call.getStarredPositions();
            if ((starred == null || starred.length == 0) && positional >= 2 && positional <= 4)
              return summaries.computeIfAbsent(
                  Pair.make(receiver, positional),
                  k -> rangeArgumentsSummary(receiver, positional));
          }
        }
        return current.getCalleeTarget(caller, site, receiver);
      }
    };
  }

  private static IMethod argSummary(IClass cls, String name, int arg) {
    PythonSummary S = argSummary(cls, builtinFunction(name), arg);
    return new PythonSummarizedFunction(S.getMethod(), S, cls);
  }

  private static PythonSummary argSummary(IClass cls, TypeReference type, int arg) {
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    x.addStatement(factory.ReturnInstruction(0, arg, false));

    return x;
  }

  private static IMethod noopSummary(IClass cls, String name) {
    PythonSummary S = noopSummary(cls, builtinFunction(name));
    return new PythonSummarizedFunction(S.getMethod(), S, cls);
  }

  private static PythonSummary noopSummary(IClass cls, TypeReference type) {
    MethodReference ref = MethodReference.findOrCreate(type, AstMethodReference.fnSelector);
    PythonSummary x = new PythonSummary(ref, 10);

    AstInstructionFactory factory = PythonLanguage.Python.instructionFactory();
    x.addStatement(factory.ReturnInstruction(0));

    return x;
  }

  public static class BuiltinFunction implements IClass {
    private final TypeReference ref;
    private final IMethod builtinCode;
    private final IClassHierarchy cha;

    private BuiltinFunction(IClassHierarchy cha, String name, TypeReference returnedType) {
      this.cha = cha;
      this.ref = builtinFunction(name);
      this.builtinCode =
          returnedType == null || name.equals("slice") || name.equals("dict") || name.equals("vars")
              ? noopSummary(this, name)
              // `range` must return an iterable (non-empty) container so that loops and
              // comprehensions over it can recover element keys. See wala/ML#599.
              : name.equals("range")
                  ? iterableSummary(this, name, returnedType, PythonTypes.PYTHON_INT)
                  // `zip` must return a list of tuples wiring the inputs' elements through;
                  // see `zipSummary` (wala/ML#618).
                  : name.equals("zip")
                      ? zipSummary(this, name)
                      // `enumerate` must return a list of (index, element) tuples rather than its
                      // argument; see `enumerateSummary` (wala/ML#826).
                      : name.equals("enumerate")
                          ? enumerateSummary(this, name)
                          // `reversed` must iterate its argument and return a list of its
                          // elements; see `reversedSummary` (wala/ML#1099).
                          : name.equals("reversed")
                              ? reversedSummary(this, name)
                              // `list` and `tuple` must copy their argument's elements into
                              // the container they return; see `copySummary`.
                              : name.equals("list") || name.equals("tuple")
                                  ? copySummary(this, name, returnedType)
                                  // `next` must read the yields accumulated on a generator
                                  // object; see `nextSummary` (wala/ML#696).
                                  : name.equals("next")
                                      ? nextSummary(this, name)
                                      // `iter` must carry its argument's generator content
                                      // through the fresh iterator so that `next(iter(gen()))`
                                      // recovers the yields; see `iterSummary` (wala/ML#698).
                                      : name.equals("iter")
                                          ? iterSummary(this, name)
                                          // `min` and `max` over one iterable return one
                                          // of its elements; see `builtinMethodTargetSelector`
                                          // for their calls with several arguments
                                          // (wala/ML#1129).
                                          : MIN_MAX.contains(name)
                                              ? elementSummary(this, name)
                                              // `any` and `all` iterate their argument; see
                                              // `iteratingSummary` (wala/ML#1129).
                                              : ANY_ALL.contains(name)
                                                  ? iteratingSummary(this, name)
                                                  : typeSummary(this, name, returnedType);
    }

    private BuiltinFunction(IClassHierarchy cha, String name, int arg) {
      this.cha = cha;
      this.ref = builtinFunction(name);
      this.builtinCode = argSummary(this, name, arg);
    }

    private BuiltinFunction(IClassHierarchy cha, String name) {
      this(cha, name, null);
    }

    @Override
    public IClassHierarchy getClassHierarchy() {
      return cha;
    }

    @Override
    public IClassLoader getClassLoader() {
      return cha.getLoader(PythonTypes.pythonLoader);
    }

    @Override
    public boolean isInterface() {
      return false;
    }

    @Override
    public boolean isAbstract() {
      return false;
    }

    @Override
    public boolean isPublic() {
      return true;
    }

    @Override
    public boolean isPrivate() {
      return false;
    }

    @Override
    public boolean isSynthetic() {
      return false;
    }

    @Override
    public int getModifiers() throws UnsupportedOperationException {
      return 0;
    }

    @Override
    public IClass getSuperclass() {
      return cha.lookupClass(PythonTypes.CodeBody);
    }

    @Override
    public Collection<? extends IClass> getDirectInterfaces() {
      return Collections.emptySet();
    }

    @Override
    public Collection<IClass> getAllImplementedInterfaces() {
      return Collections.emptySet();
    }

    @Override
    public IMethod getMethod(Selector selector) {
      return AstMethodReference.fnSelector.equals(selector) ? builtinCode : null;
    }

    /**
     * The fields created on a lookup miss, by name, safe to create from several threads at once.
     */
    protected final Map<Atom, IField> declaredFields = new ConcurrentHashMap<>();

    @Override
    public IField getField(final Atom name) {
      IField x = declaredFields.get(name);
      if (x != null) return x;
      if (getSuperclass() != null && (x = getSuperclass().getField(name)) != null) return x;
      return declaredFields.computeIfAbsent(
          name, n -> new AstDynamicField(false, this, n, PythonTypes.Root));
    }

    @Override
    public IField getField(Atom name, TypeName type) {
      return null;
    }

    @Override
    public TypeReference getReference() {
      return ref;
    }

    @Override
    public String getSourceFileName() throws NoSuchElementException {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public Reader getSource() throws NoSuchElementException {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public IMethod getClassInitializer() {
      return null;
    }

    @Override
    public boolean isArrayClass() {
      return false;
    }

    @Override
    public Collection<? extends IMethod> getDeclaredMethods() {
      return Collections.singleton(builtinCode);
    }

    @Override
    public Collection<IField> getAllInstanceFields() {
      return Collections.emptySet();
    }

    @Override
    public Collection<IField> getAllStaticFields() {
      return Collections.emptySet();
    }

    @Override
    public Collection<IField> getAllFields() {
      return Collections.emptySet();
    }

    @Override
    public Collection<? extends IMethod> getAllMethods() {
      return Collections.singleton(builtinCode);
    }

    @Override
    public Collection<IField> getDeclaredInstanceFields() {
      return Collections.emptySet();
    }

    @Override
    public Collection<IField> getDeclaredStaticFields() {
      return Collections.emptySet();
    }

    @Override
    public TypeName getName() {
      return ref.getName();
    }

    @Override
    public boolean isReferenceType() {
      return true;
    }

    @Override
    public Collection<Annotation> getAnnotations() {
      return Collections.emptySet();
    }
  }

  private static TypeReference builtinFunction(String name) {
    return TypeReference.findOrCreate(PythonTypes.pythonLoader, "Lwala/builtin/" + name);
  }

  private static final Map<String, Either<TypeReference, Integer>> builtinFunctions =
      HashMapFactory.make();

  static {
    // Returns a list of `(index, element)` tuples, built by `enumerateSummary` (wala/ML#826). The
    // previous `forRight(2)` returned the argument itself, so iterating the result yielded the
    // sequence's elements and the `for i, x in enumerate(xs)` destructuring read empty fields off
    // one of them.
    builtinFunctions.put("enumerate", Either.forLeft(PythonTypes.list));
    builtinFunctions.put("int", Either.forLeft(PythonTypes.PYTHON_INT));
    // https://docs.python.org/3/library/functions.html#float
    builtinFunctions.put("float", Either.forLeft(PythonTypes.PYTHON_FLOAT));
    // https://docs.python.org/3/library/functions.html#bool
    builtinFunctions.put("bool", Either.forLeft(PythonTypes.PYTHON_BOOL));
    builtinFunctions.put("round", Either.forLeft(TypeReference.Int));
    builtinFunctions.put("len", Either.forLeft(PythonTypes.PYTHON_INT));
    builtinFunctions.put("list", Either.forLeft(PythonTypes.list));
    builtinFunctions.put("range", Either.forLeft(PythonTypes.list));
    builtinFunctions.put("reversed", Either.forLeft(PythonTypes.list));
    builtinFunctions.put("sorted", Either.forLeft(PythonTypes.list));
    builtinFunctions.put("str", Either.forLeft(PythonTypes.string));
    builtinFunctions.put("sum", Either.forLeft(TypeReference.Int));
    builtinFunctions.put("type", Either.forLeft(PythonTypes.object));
    builtinFunctions.put("zip", Either.forLeft(PythonTypes.list));
    // `slice` used to return its first argument (the subscripted object), so a slice result's
    // points-to set was its receiver's: a generator reading `x[:, :-1]` through the points-to set
    // saw the receiver's pre-slice window (wala/ML#916). The body now returns nothing; the builder
    // supplies the result at the call site (`processSliceResult`): the receiver's keys pass through
    // as before, except that a key of a configured element type (a tensor) becomes a
    // fresh allocation of that type at the call, so the slice has an allocation of its own.
    builtinFunctions.put("slice", Either.forLeft(TypeReference.Void));
    // https://docs.python.org/3/library/stdtypes.html#dict
    // The body returns nothing; the builder supplies the dictionary at the call site
    // (`processDictResult`), allocated there and holding the call's values (wala/ML#1307).
    builtinFunctions.put("dict", Either.forLeft(TypeReference.Void));
    // https://docs.python.org/3/library/functions.html#vars
    // The body returns nothing; the builder supplies the dictionary at the call site
    // (`processVarsResult`), holding the argument's attributes (wala/ML#1497).
    builtinFunctions.put("vars", Either.forLeft(TypeReference.Void));
    builtinFunctions.put("__delete__", Either.forRight(2));
    // https://docs.python.org/3/library/functions.html#print
    builtinFunctions.put("print", Either.forLeft(TypeReference.Void));
    // https://docs.python.org/3/library/functions.html#iter
    // `iter` allocates an `iterator`, but its body (see `iterSummary`) copies the argument's
    // generator content field through so that `next(iter(gen()))` recovers the yields
    // (wala/ML#698).
    builtinFunctions.put("iter", Either.forLeft(PythonTypes.iterator));
    builtinFunctions.put("open", Either.forLeft(PythonTypes.file));
    // https://docs.python.org/3/library/functions.html#next
    builtinFunctions.put("next", Either.forLeft(PythonTypes.object));
    // https://docs.python.org/3/library/functions.html#isinstance
    builtinFunctions.put("isinstance", Either.forLeft(PythonTypes.PYTHON_BOOL));
    // https://docs.python.org/3/library/functions.html#max
    // One of the positional arguments; see `builtinMethodTargetSelector` (wala/ML#1129).
    builtinFunctions.put("max", Either.forLeft(PythonTypes.object));
    // https://docs.python.org/3/library/functions.html#min
    builtinFunctions.put("min", Either.forLeft(PythonTypes.object));
    // https://docs.python.org/3/library/functions.html#func-tuple
    // A tuple of the argument's elements; see `copySummary` (wala/ML#1129).
    builtinFunctions.put("tuple", Either.forLeft(PythonTypes.tuple));
    // https://docs.python.org/3/library/functions.html#any
    // A Boolean, after iterating the argument; see `iteratingSummary` (wala/ML#1129).
    builtinFunctions.put("any", Either.forLeft(PythonTypes.PYTHON_BOOL));
    // https://docs.python.org/3/library/functions.html#all
    builtinFunctions.put("all", Either.forLeft(PythonTypes.PYTHON_BOOL));
  }

  public static Set<String> builtins() {
    return builtinFunctions.keySet();
  }

  public ClassTargetSelector builtinClassTargetSelector(ClassTargetSelector current) {
    Map<TypeReference, IClass> builtins = HashMapFactory.make();
    builtinFunctions
        .entrySet()
        .forEach(
            (bf) -> {
              Either<TypeReference, Integer> v = bf.getValue();
              builtins.put(
                  builtinFunction(bf.getKey()),
                  v.isLeft()
                      ? new BuiltinFunction(cha, bf.getKey(), v.getLeft())
                      : new BuiltinFunction(cha, bf.getKey(), v.getRight()));
            });

    return new ClassTargetSelector() {
      @Override
      public IClass getAllocatedTarget(CGNode caller, NewSiteReference site) {
        if (builtins.containsKey(site.getDeclaredType())) {
          return builtins.get(site.getDeclaredType());
        } else {
          return current.getAllocatedTarget(caller, site);
        }
      }
    };
  }
}
