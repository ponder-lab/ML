package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;

import com.ibm.wala.cast.ipa.callgraph.CAstCallGraphUtil;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.python.client.PythonAnalysisEngine;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.ArrayContentsKey;
import com.ibm.wala.ipa.callgraph.propagation.ConcreteTypeKey;
import com.ibm.wala.ipa.callgraph.propagation.ConstantKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceFieldKey;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.SSAContextInterpreter;
import com.ibm.wala.ipa.callgraph.propagation.SSAPropagationCallGraphBuilder;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import org.junit.Test;

public class TestPrimitives extends TestJythonCallGraphShape {

  @Test
  public void testSource1()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("prim1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    CAstCallGraphUtil.AVOID_DUMP.set(false);
    CAstCallGraphUtil.dumpCG(
        (SSAContextInterpreter) builder.getContextInterpreter(), builder.getPointerAnalysis(), CG);
    // verifyGraphAssertions(CG, assertionsCalls1);
  }

  /**
   * A binary operation over two literals folds to its own value: a float to a {@link Double} rather
   * than a truncated integer. A comparison, and a float that overflows to infinity, stay unfolded
   * (<a href="https://github.com/wala/ML/issues/1143">wala/ML#1143</a>). The arguments of the calls
   * to {@code sink} in {@code fold1.py} are read in program order.
   */
  @Test
  public void testFloatFolding()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    CallGraph CG = process("fold1.py");
    CGNode script = getNodes(CG, "script fold1.py").iterator().next();
    IR ir = script.getIR();
    SymbolTable symtab = ir.getSymbolTable();
    // Each call to `sink` has its own context, so its own node.
    Set<SSAAbstractInvokeInstruction> calls = new HashSet<>();
    for (CGNode sink : getNodes(CG, "script fold1.py/sink"))
      CG.getPossibleSites(script, sink)
          .forEachRemaining(site -> calls.addAll(List.of(ir.getCalls(site))));
    List<SSAAbstractInvokeInstruction> ordered = new ArrayList<>(calls);
    ordered.sort(Comparator.comparingInt(SSAAbstractInvokeInstruction::iIndex));
    List<Object> arguments = new ArrayList<>();
    for (SSAAbstractInvokeInstruction call : ordered) {
      int argument = call.getUse(1);
      arguments.add(symtab.isConstant(argument) ? symtab.getConstantValue(argument) : "unfolded");
    }
    assertEquals(List.of(0.75, 0.1 + 0.2, 0.4 + 0.5, 2, "unfolded", "unfolded"), arguments);
  }

  /**
   * A Python scalar whose value is not a literal points to one type-level key per type: the result
   * of a scalar builtin, an element of a {@code range} and an index {@code enumerate} supplies. A
   * literal keeps its constant key. The results of {@code isinstance}, {@code round} and {@code
   * sum} have keys too, the latter two of the type their arguments give; a sum of objects that are
   * not scalars has none (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>). Each
   * {@code sink_*} function in {@code scalar_keys1.py} is read for what its parameter points to.
   */
  @Test
  public void testScalarKeys()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("scalar_keys1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "len",
            "int",
            "float",
            "bool",
            "range",
            "enumerate",
            "literal",
            "sum",
            "sum_floats",
            "sum_objects",
            "isinstance",
            "round",
            "round_digits",
            "round_keyword",
            "sum_start",
            "sum_start_keyword")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script scalar_keys1.py/sink_" + sink);
      // An unreached sink would read as an empty set, so its presence is asserted.
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        // The parameter is value number 2; value number 1 is the function object.
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey
                  ? "constant"
                  : ik instanceof ConcreteTypeKey
                      ? ik.concreteType().getName().toString()
                      : ik.getClass().getSimpleName());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("len", Set.of("Lint"));
    expected.put("int", Set.of("Lint"));
    expected.put("float", Set.of("Lfloat"));
    expected.put("bool", Set.of("Lbool"));
    expected.put("range", Set.of("Lint"));
    expected.put("enumerate", Set.of("Lint"));
    expected.put("literal", Set.of("constant"));
    expected.put("sum", Set.of("Lint"));
    expected.put("sum_floats", Set.of("Lfloat"));
    expected.put("sum_objects", Set.of());
    expected.put("isinstance", Set.of("Lbool"));
    expected.put("round", Set.of("Lint"));
    expected.put("round_digits", Set.of("Lfloat"));
    expected.put("round_keyword", Set.of("Lfloat"));
    expected.put("sum_start", Set.of("Lfloat"));
    expected.put("sum_start_keyword", Set.of("Lfloat"));
    assertEquals(expected, pointees);
  }

  /**
   * A call to {@code min} or {@code max} with several positional arguments points to the values it
   * may return, its arguments' values, a literal's constant among them. Neither builtin had a
   * summary, so the call reached nothing and its result pointed to nothing (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). Each {@code sink_*} function
   * in {@code min_max1.py} is read for what its parameter points to: a constant as its value, any
   * other key as its type.
   */
  @Test
  public void testMinMax()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("min_max1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "max_literals",
            "min_literals",
            "max_parameters",
            "max_accumulated",
            "max_list",
            "min_tuple",
            "max_default",
            "max_key",
            "max_starred",
            "max_generator_expression",
            "max_generator")) {
      Set<String> values = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script min_max1.py/sink_" + sink);
      // An unreached sink would read as an empty set, so its presence is asserted.
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        // The parameter is value number 2; value number 1 is the function object.
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          values.add(
              ik instanceof ConstantKey
                  ? String.valueOf(((ConstantKey<?>) ik).getValue())
                  : ik.concreteType().getName().toString());
      pointees.put(sink, values);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("max_literals", Set.of("3", "5"));
    expected.put("min_literals", Set.of("2", "6", "8"));
    expected.put("max_parameters", Set.of("4", "7"));
    // The loop's initial `0` and each list's length.
    expected.put("max_accumulated", Set.of("0", "1", "2"));
    // A display of numeric constants gives its extreme element (wala/ML#1521).
    expected.put("max_list", Set.of("6"));
    expected.put("min_tuple", Set.of("10"));
    // TODO: https://github.com/wala/ML/issues/1129; a call with one positional argument does not
    // return the `default`.
    expected.put("max_default", Set.of());
    expected.put("max_key", Set.of("-11", "1"));
    // TODO: https://github.com/wala/ML/issues/1129; a call with a starred argument still returns
    // nothing, where it returns `1`, `8` or `2`. Joined by slot, it read `1` and `8` alone.
    expected.put("max_starred", Set.of());
    // Each list's length, folded.
    expected.put("max_generator_expression", Set.of("1", "2"));
    // The generator's yields, each list's length, folded.
    expected.put("max_generator", Set.of("1", "3"));
    assertEquals(expected, pointees);
  }

  /**
   * A call to {@code tuple} points to a tuple of its argument's elements: a list's elements, a
   * dict's keys, and what a class's iteration protocol yields. The builtin had no summary, so the
   * call reached nothing and its result pointed to nothing (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). Each {@code sink_*} function
   * in {@code tuple1.py} is read for what its parameter points to, as in {@link #testMinMax}.
   */
  @Test
  public void testTuple()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("tuple1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "tuple_list",
            "tuple_dict",
            "tuple_iterated",
            "tuple_unpacked",
            "tuple_loop",
            "tuple_attribute")) {
      Set<String> values = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script tuple1.py/sink_" + sink);
      // An unreached sink would read as an empty set, so its presence is asserted.
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        // The parameter is value number 2; value number 1 is the function object.
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          values.add(
              ik instanceof ConstantKey
                  ? String.valueOf(((ConstantKey<?>) ik).getValue())
                  : ik.concreteType().getName().toString());
      pointees.put(sink, values);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    // The copy holds the literal's element at each leading position alone (wala/ML#1486).
    expected.put("tuple_list", Set.of("4"));
    expected.put("tuple_dict", Set.of("a"));
    // The counter `__next__` decrements, which has no literal value.
    expected.put("tuple_iterated", Set.of("Lint"));
    // Each unpacked name reads the literal's element at its position alone (wala/ML#1486).
    expected.put("tuple_unpacked", Set.of("7"));
    expected.put("tuple_loop", Set.of("8", "9"));
    // An attribute named like a generator's yields is not read off an object that is no generator.
    expected.put("tuple_attribute", Set.of("8"));
    assertEquals(expected, pointees);
  }

  /**
   * A call to {@code any} iterates its argument and points to a Boolean. The builtin had no
   * summary, so the call reached nothing, iterated nothing and pointed to nothing (<a
   * href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>). The iteration is read off the
   * call graph: {@code any1.py} calls {@code Flags.__next__} only through {@code any}.
   */
  @Test
  public void testAny()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testIteratingBuiltin("any");
  }

  /**
   * A call to {@code all} iterates its argument and points to a Boolean, as {@link #testAny}
   * describes for {@code any} (<a href="https://github.com/wala/ML/issues/1129">wala/ML#1129</a>).
   */
  @Test
  public void testAll()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testIteratingBuiltin("all");
  }

  /**
   * Checks a builtin that iterates its argument and returns a Boolean, over the fixture {@code
   * <name>1.py}: its {@code sink_<name>} parameter points to a Boolean, and {@code Flags.__next__},
   * which only the builtin's call iterates, is reached.
   *
   * @param name The builtin's name.
   */
  private void testIteratingBuiltin(String name)
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    String file = name + "1.py";
    PythonAnalysisEngine<?> engine = makeEngine(file);
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<String> values = new TreeSet<>();
    Collection<CGNode> nodes = getNodes(CG, "script " + file + "/sink_" + name);
    // An unreached sink would read as an empty set, so its presence is asserted.
    assertFalse("sink_" + name + " is unreached", nodes.isEmpty());
    for (CGNode node : nodes)
      // The parameter is value number 2; value number 1 is the function object.
      for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
        values.add(
            ik instanceof ConstantKey
                ? String.valueOf(((ConstantKey<?>) ik).getValue())
                : ik.concreteType().getName().toString());
    assertEquals(Set.of("Lbool"), values);
    assertFalse(
        "Flags.__next__ is unreached",
        getNodes(CG, "script " + file + "/Flags/__next__").isEmpty());
  }

  /**
   * The result of an operator over Python scalars points to the type-level key of its type: a loop
   * counter to its literal and an {@code int}, a comparison to a {@code bool}, and an arithmetic
   * operation with a {@code float} operand to a {@code float}. A division gives an {@code int} or a
   * {@code float}, since {@code //} and {@code /} share one operator in the IR. An operator over a
   * value of no scalar kind gives nothing (<a
   * href="https://github.com/wala/ML/issues/1149">wala/ML#1149</a>). Each {@code sink_*} function
   * in {@code scalar_ops1.py} is read for what its parameter points to.
   */
  @Test
  public void testScalarOperations()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("scalar_ops1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "counter",
            "compare",
            "scaled",
            "quotient",
            "floor",
            "negated",
            "not",
            "both",
            "unknown",
            "inverted",
            "shifted",
            "masked",
            "sign_of_flag",
            "negated_length")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script scalar_ops1.py/sink_" + sink);
      // An unreached sink would read as an empty set, so its presence is asserted.
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        // The parameter is value number 2; value number 1 is the function object.
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey
                  ? "constant"
                  : ik instanceof ConcreteTypeKey
                      ? ik.concreteType().getName().toString()
                      : ik.getClass().getSimpleName());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("counter", Set.of("constant", "Lint"));
    expected.put("compare", Set.of("Lbool"));
    expected.put("scaled", Set.of("Lfloat"));
    expected.put("quotient", Set.of("Lfloat", "Lint"));
    expected.put("floor", Set.of("Lfloat", "Lint"));
    expected.put("negated", Set.of("Lint"));
    expected.put("not", Set.of("Lbool"));
    expected.put("both", Set.of("Lbool"));
    expected.put("unknown", Set.of());
    expected.put("inverted", Set.of("Lint"));
    expected.put("shifted", Set.of("Lint"));
    expected.put("masked", Set.of("Lint"));
    expected.put("sign_of_flag", Set.of("Lint"));
    expected.put("negated_length", Set.of("Lint"));
    assertEquals(expected, pointees);
  }

  /**
   * A keyword argument stores nothing in the string constant naming the keyword: no field or
   * contents key of the constant {@code "learning_rate"} has a member, while each callee's
   * parameter still receives its own call's value (<a
   * href="https://github.com/wala/ML/issues/1151">wala/ML#1151</a>).
   */
  @Test
  public void testKeywordNameHoldsNothing()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("kwarg_names1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Set<String> held = new TreeSet<>();
    for (PointerKey key : pa.getPointerKeys()) {
      InstanceKey owner =
          key instanceof InstanceFieldKey field
              ? field.getInstanceKey()
              : key instanceof ArrayContentsKey contents ? contents.getInstanceKey() : null;
      if (owner instanceof ConstantKey<?> constant
          && "learning_rate".equals(constant.getValue())
          && !pa.getPointsToSet(key).isEmpty()) held.add(key.toString());
    }
    assertEquals(Set.of(), held);
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String callee : List.of("f", "g")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script kwarg_names1.py/" + callee);
      assertFalse(callee + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey<?> c
                  ? String.valueOf(c.getValue())
                  : ik.concreteType().getName().toString());
      pointees.put(callee, kinds);
    }
    assertEquals(Map.of("f", Set.of("Llist"), "g", Set.of("0.1")), pointees);
  }

  /**
   * An f-string with a replacement field is a string the program computes: it points to a string of
   * unknown content, the one the builtin {@code str} makes, not to a constant, and every expression
   * in its fields is evaluated where the program writes it, so a function called only there is
   * reached, at its own line and column. That holds for a field in a format specification, one with
   * a conversion or a {@code =} specifier, one in an f-string joined to a plain string beside it,
   * one on a later line of a triple-quoted f-string, one under a {@code try}, one in an f-string
   * joined to a raw string, and one holding a triple-quoted string. A field the front end cannot
   * parse, such as one with {@code :=}, still leaves a string of unknown content. An f-string with
   * no field is the constant it denotes, its doubled braces read as single ones (<a
   * href="https://github.com/wala/ML/issues/1231">wala/ML#1231</a>). Each {@code sink_*} function
   * in {@code fstring1.py} is read for what its parameter points to.
   */
  @Test
  public void testFStrings()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("fstring1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    for (String callee :
        List.of(
            "side",
            "side_concatenated",
            "width",
            "shown",
            "debugged",
            "side_multiline",
            "side_guarded",
            "table",
            "compared",
            "unequal",
            "bounded",
            "keyed",
            "nested",
            "side_raw",
            "side_triple"))
      assertFalse(callee + " is unreached", getNodes(CG, "script fstring1.py/" + callee).isEmpty());
    // A call in a field is where the program writes it: past the plain string an f-string is
    // joined to, and on the later line of a triple-quoted one.
    CGNode script = getNodes(CG, "script fstring1.py").iterator().next();
    Map<String, String> positions = new TreeMap<>();
    for (String callee : List.of("side_concatenated", "side_multiline"))
      for (CGNode target : getNodes(CG, "script fstring1.py/" + callee))
        CG.getPossibleSites(script, target)
            .forEachRemaining(
                site -> {
                  for (SSAAbstractInvokeInstruction call : script.getIR().getCalls(site)) {
                    Position at = ((AstMethod) script.getMethod()).getSourcePosition(call.iIndex());
                    positions.put(callee, at.getFirstLine() + ":" + at.getFirstCol());
                  }
                });
    assertEquals(Map.of("side_concatenated", "103:25", "side_multiline", "120:1"), positions);
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "fstring",
            "plain",
            "literal",
            "escaped",
            "call",
            "concatenated",
            "spec",
            "conversion",
            "debug",
            "multiline",
            "guarded",
            "subscript",
            "operators",
            "nested",
            "raw_joined",
            "triple_quoted",
            "unparsed")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script fstring1.py/sink_" + sink);
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey<?> c
                  ? "constant " + c.getValue()
                  : ik.concreteType().getName().toString());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("fstring", Set.of("Lstring"));
    expected.put("plain", Set.of("constant plain"));
    expected.put("literal", Set.of("constant h"));
    expected.put("escaped", Set.of("constant {h}"));
    expected.put("call", Set.of("Lstring"));
    expected.put("concatenated", Set.of("Lstring"));
    expected.put("spec", Set.of("Lstring"));
    expected.put("conversion", Set.of("Lstring"));
    expected.put("debug", Set.of("Lstring"));
    expected.put("multiline", Set.of("Lstring"));
    // The `except ValueError:` handler that sets `guarded` to `None` is reached (wala/ML#1005).
    expected.put("guarded", Set.of("Lstring", "constant null"));
    expected.put("subscript", Set.of("Lstring"));
    expected.put("operators", Set.of("Lstring"));
    expected.put("nested", Set.of("Lstring"));
    expected.put("raw_joined", Set.of("Lstring"));
    expected.put("triple_quoted", Set.of("Lstring"));
    expected.put("unparsed", Set.of("Lstring"));
    assertEquals(expected, pointees);
  }

  /**
   * A call in an f-string's field is at its own line and column in a file that starts with blank
   * lines, which the copy a field's expression is parsed from keeps as they are (<a
   * href="https://github.com/wala/ML/issues/1231">wala/ML#1231</a>). The source is written at run
   * time, since a fixture formatted as the repository's are cannot start with a blank line; it runs
   * under Python 3.10.
   */
  @Test
  public void testFStringAfterBlankLines()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    Path directory = Files.createTempDirectory("fstring");
    Path source = directory.resolve("fstring_blank_start.py");
    try {
      Files.writeString(
          source,
          """



          def side():
              return "s"


          sink = f"x{side()}"
          assert sink == "xs"
          """);
      CallGraph CG = process(source.toString());
      CGNode script = getNodes(CG, "script fstring_blank_start.py").iterator().next();
      Set<String> positions = new TreeSet<>();
      for (CGNode target : getNodes(CG, "script fstring_blank_start.py/side"))
        CG.getPossibleSites(script, target)
            .forEachRemaining(
                site -> {
                  for (SSAAbstractInvokeInstruction call : script.getIR().getCalls(site)) {
                    Position at = ((AstMethod) script.getMethod()).getSourcePosition(call.iIndex());
                    positions.add(at.getFirstLine() + ":" + at.getFirstCol());
                  }
                });
      assertEquals(Set.of("8:11"), positions);
    } finally {
      Files.deleteIfExists(source);
      Files.deleteIfExists(directory);
    }
  }

  /**
   * A Python {@code str} whose value is not a literal points to one type-level key, as an {@code
   * int} does: the result of {@code str(...)}, of concatenating two strings, of repeating one, and
   * of formatting one with {@code %}, over a scalar, a tuple or a dict, and an f-string with a
   * field (<a href="https://github.com/wala/ML/issues/1231">wala/ML#1231</a>). A comparison of one
   * gives a {@code bool}, parsing one with {@code int} an {@code int}, and a literal keeps its
   * constant key (<a href="https://github.com/wala/ML/issues/1232">wala/ML#1232</a>). Each {@code
   * sink_*} function in {@code string_keys1.py} is read for what its parameter points to, and the
   * kind of each key.
   */
  @Test
  public void testStringKeys()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("string_keys1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "str",
            "str_literal",
            "concatenated",
            "repeated",
            "formatted",
            "formatted_tuple",
            "formatted_dict",
            "fstring",
            "compared",
            "parsed",
            "literal")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script string_keys1.py/sink_" + sink);
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey<?> c
                  ? "constant " + c.getValue()
                  : ik.getClass().getSimpleName() + " " + ik.concreteType().getName());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("str", Set.of("ConcreteTypeKey Lstring"));
    expected.put("str_literal", Set.of("ConcreteTypeKey Lstring"));
    expected.put("concatenated", Set.of("ConcreteTypeKey Lstring"));
    expected.put("repeated", Set.of("ConcreteTypeKey Lstring"));
    expected.put("formatted", Set.of("ConcreteTypeKey Lstring"));
    expected.put("formatted_tuple", Set.of("ConcreteTypeKey Lstring"));
    expected.put("formatted_dict", Set.of("ConcreteTypeKey Lstring"));
    expected.put("fstring", Set.of("ConcreteTypeKey Lstring"));
    expected.put("compared", Set.of("ConcreteTypeKey Lbool"));
    expected.put("parsed", Set.of("ConcreteTypeKey Lint"));
    expected.put("literal", Set.of("constant h"));
    assertEquals(expected, pointees);
  }

  /**
   * A method of {@code str} that returns a {@code str} gives the type-level key of a {@code str} of
   * unknown value, on a string of unknown value, a literal and a line read from a file, and so does
   * each element of a list built from such results; {@code split} on a string of unknown value
   * gives a list of strings; and a user class's method of the same name keeps its own result (<a
   * href="https://github.com/wala/ML/issues/1242">wala/ML#1242</a>). Each {@code sink_*} function
   * in {@code string_methods1.py} is read for what its parameter points to.
   */
  @Test
  public void testStringMethods()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("string_methods1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink :
        List.of(
            "stripped",
            "stripped_literal",
            "replaced",
            "joined",
            "upper",
            "piece",
            "line_stripped",
            "listed_line",
            "not_a_string")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script string_methods1.py/sink_" + sink);
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey<?> c
                  ? "constant " + c.getValue()
                  : ik.getClass().getSimpleName() + " " + ik.concreteType().getName());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    expected.put("stripped", Set.of("ConcreteTypeKey Lstring"));
    expected.put("stripped_literal", Set.of("ConcreteTypeKey Lstring"));
    expected.put("replaced", Set.of("ConcreteTypeKey Lstring"));
    expected.put("joined", Set.of("ConcreteTypeKey Lstring"));
    expected.put("upper", Set.of("ConcreteTypeKey Lstring"));
    expected.put("piece", Set.of("constant <text>"));
    expected.put("line_stripped", Set.of("ConcreteTypeKey Lstring"));
    expected.put("listed_line", Set.of("ConcreteTypeKey Lstring"));
    expected.put("not_a_string", Set.of("constant 1"));
    assertEquals(expected, pointees);
  }

  /**
   * Each name {@code glob.glob}, {@code glob.iglob} and {@code glob.glob1} return is a {@code str}
   * of unknown value, and so is what {@code glob.escape} returns and a name joined to a literal (<a
   * href="https://github.com/wala/ML/issues/782">wala/ML#782</a>). Each {@code sink_*} function in
   * {@code glob1.py} is read for what its parameter points to.
   */
  @Test
  public void testGlob()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    PythonAnalysisEngine<?> engine = makeEngine("glob1.py");
    SSAPropagationCallGraphBuilder builder =
        (SSAPropagationCallGraphBuilder) engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    PointerAnalysis<InstanceKey> pa = builder.getPointerAnalysis();
    Map<String, Set<String>> pointees = new TreeMap<>();
    for (String sink : List.of("name", "iname", "name1", "escaped", "joined")) {
      Set<String> kinds = new TreeSet<>();
      Collection<CGNode> nodes = getNodes(CG, "script glob1.py/sink_" + sink);
      assertFalse("sink_" + sink + " is unreached", nodes.isEmpty());
      for (CGNode node : nodes)
        for (InstanceKey ik : pa.getPointsToSet(pa.getHeapModel().getPointerKeyForLocal(node, 2)))
          kinds.add(
              ik instanceof ConstantKey<?> c
                  ? "constant " + c.getValue()
                  : ik.getClass().getSimpleName() + " " + ik.concreteType().getName());
      pointees.put(sink, kinds);
    }
    Map<String, Set<String>> expected = new TreeMap<>();
    for (String sink : List.of("name", "iname", "name1", "escaped", "joined"))
      expected.put(sink, Set.of("ConcreteTypeKey Lstring"));
    assertEquals(expected, pointees);
  }
}
