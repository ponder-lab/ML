package com.ibm.wala.cast.python.ml.test;

import static java.util.Collections.emptyList;
import static java.util.Collections.nCopies;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.analysis.TensorVariable;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorOrigin;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerKey;
import com.ibm.wala.ipa.callgraph.propagation.PointsToSetVariable;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.util.CancelException;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.stream.Collectors;
import org.junit.Test;

/**
 * Tests for the origin record on tensor-typed values (wala/ML#724, wala/ML#726).
 *
 * <p>The fixture routes each value of interest through a sink function ({@code consume_np(x)}
 * etc.), per the calling-context convention. A sink's <em>parameter</em> pins the wala/ML#726
 * boundary semantics: it reads exactly its seeded {@link TensorOrigin#PARAMETER}, since the
 * parameter barrier blocks caller-side origin inflow. The routed value's <em>producing</em> origin
 * is therefore observed on the caller-side argument local at each sink call site &mdash; the
 * parameter's immediate dataflow predecessor, and the consumer's view of a def in the calling
 * function's body.
 *
 * @author <a href="mailto:khatchad@hunter.cuny.edu">Raffi Khatchadourian</a>
 */
public class TestTensorOrigins extends TestPythonMLCallGraphShape {

  /**
   * The origins observed at a fixture's sink functions.
   *
   * @param parameterOrigins Per sink, the first parameter's origins (value number 2), unioned
   *     across calling contexts; a sink absent from the map received no tensor-typed state at all.
   * @param argumentOrigins Per sink, the first argument's origins at each call site of the sink, in
   *     source order.
   */
  private record SinkOrigins(
      Map<String, Set<TensorOrigin>> parameterOrigins,
      Map<String, List<Set<TensorOrigin>>> argumentOrigins) {}

  /**
   * The three instruction shapes from wala/ML#724 flow to {@code consume_np}: a binary operator
   * ({@code a + b}), an ndarray method ({@code m.reshape(...)}), and an interprocedural return of
   * {@code np.array(...)}. The invoke-produced values are numpy-origin; the operator cases run over
   * their enclosing helpers' parameters, so under wala/ML#726 their results carry the
   * hybridization-frame origin instead (the traced operator is a TensorFlow op whatever the eager
   * feeds). The mixed binary operator ({@code a + t} in {@code mixed}) likewise runs over
   * parameters now that they classify first; the local-level mixed-dispatch pin lives in {@code
   * tf2_test_parameter_origin.py}.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testNumpyOrigin() throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins =
        getSinkOrigins(
            "tf2_test_numpy_origin.py",
            "consume_np",
            "consume_np_opaque",
            "consume_np_loader",
            "consume_tf");

    // Every sink parameter reads exactly its seed: the barrier blocks the callers' origins
    // (wala/ML#726), including the six loaders' numpy inflow.
    for (String sink :
        List.of("consume_np", "consume_np_opaque", "consume_np_loader", "consume_tf"))
      assertEquals(EnumSet.of(TensorOrigin.PARAMETER), sinkOrigins.parameterOrigins().get(sink));

    assertEquals(
        List.of(
            EnumSet.of(TensorOrigin.PARAMETER), // np_add(m, m): `a + b` over parameters
            EnumSet.of(TensorOrigin.NUMPY), // np_method(m): `m.reshape(...)`
            EnumSet.of(TensorOrigin.NUMPY), // make_array(): `np.array(...)` returned
            EnumSet.of(TensorOrigin.PARAMETER), // np_add3(m, m, m): nested operator over parameters
            EnumSet.of(TensorOrigin.PARAMETER)), // scale(m): scalar co-operand keeps `m`'s origin
        sinkOrigins.argumentOrigins().get("consume_np"));
    // The opaque value is an unknown-shape ndarray: provenance must survive even though the shape
    // does not resolve, since a consumer needs the origin most exactly when the type is ⊤.
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)),
        sinkOrigins.argumentOrigins().get("consume_np_opaque"));
    // All six Keras dataset loaders route here: `load_data` returns ndarrays, so their results
    // are numpy-origin by the consumer-ratified runtime-type rule.
    assertEquals(
        nCopies(6, EnumSet.of(TensorOrigin.NUMPY)),
        sinkOrigins.argumentOrigins().get("consume_np_loader"));
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.PARAMETER)),
        sinkOrigins.argumentOrigins().get("consume_tf"));
  }

  /**
   * The wala/ML#726 pins. The {@code f(x): return x + 1} distillation fed {@code np.ones(...)}
   * carries the hybridization-frame origin: under {@code tf.function} tracing the parameter is a
   * symbolic tensor and the {@code +} lowers to {@code tf.add}, so the eager numpy feed must not
   * classify the result numpy-only. The numpy-body counter-case (numpy literals, an operator over
   * locals, an interprocedural numpy return &mdash; no parameter provenance in any def) keeps
   * reading pure numpy, pinning the decline a consumer still needs. The local-level mixed operator
   * ({@code ndarray + Tensor}) pins runtime dispatch below the parameter boundary.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testParameterOrigin() throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins =
        getSinkOrigins("tf2_test_parameter_origin.py", "consume_param", "consume_np", "consume_tf");

    for (String sink : List.of("consume_param", "consume_np", "consume_tf"))
      assertEquals(EnumSet.of(TensorOrigin.PARAMETER), sinkOrigins.parameterOrigins().get(sink));

    assertEquals(
        List.of(EnumSet.of(TensorOrigin.PARAMETER)),
        sinkOrigins.argumentOrigins().get("consume_param"));
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume_np"));
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.TENSORFLOW)),
        sinkOrigins.argumentOrigins().get("consume_tf"));
  }

  /**
   * The results of {@code np.vstack} and {@code np.concatenate} are ndarrays and carry the NumPy
   * origin, and a value a function computes from a stacked array carries it to the call site, as
   * one computed from an {@code np.array} does (wala/ML#1180).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testConcatenateOrigin() throws ClassHierarchyException, CancelException, IOException {
    List<String> sinks =
        List.of("consume_vstack", "consume_concatenate", "consume_vstack_wh", "consume_array_wh");
    SinkOrigins sinkOrigins =
        getSinkOrigins("tf2_test_concatenate_origin.py", sinks.toArray(new String[0]));

    Map<String, List<Set<TensorOrigin>>> expected = new HashMap<>();
    Map<String, List<Set<TensorOrigin>>> actual = new HashMap<>();
    for (String sink : sinks) {
      expected.put(sink, List.of(EnumSet.of(TensorOrigin.NUMPY)));
      actual.put(sink, sinkOrigins.argumentOrigins().get(sink));
    }
    assertEquals(expected, actual);
  }

  /**
   * The wala/ML#726 consumer contract on the vendored {@code deep_recommenders} Cora subject (the
   * Hybridize-Functions-Refactoring#774 methods), anchored in-repo so the consumer's re-measure is
   * corroboration rather than the gate. The nested helpers ({@code _sample_mask}, {@code
   * _get_labels}), {@code encode_labels}, and {@code build_graph} all satisfy the contract: every
   * tensor-typed local reads exactly {@code {NUMPY}} (an origin-keyed consumer declines all four as
   * convertible data preparation) and every tensor-typed parameter reads {@code {PARAMETER}}.
   * Reaching this took the whole wala/ML#728&ndash;wala/ML#732 arc: an unresolved enumerate
   * iterable became ⊥ on every axis (wala/ML#730), the hybridization-frame origin became
   * user-code-only and slices classify through their receiver (wala/ML#731), and the non-tensor
   * slice-constructor and iterator objects pin empty via {@code drops} (wala/ML#732).
   *
   * <p>Assertions are per-method censuses (how many locals read each origin set) rather than
   * per-value-number, so front-end numbering drift does not break the anchor.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testCoraDataPrepOrigins()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> methodOrigins =
        getMethodOrigins(
            "tr_proj",
            new String[] {
              "tr_proj/deep_recommenders/__init__.py",
              "tr_proj/deep_recommenders/datasets/__init__.py",
              "tr_proj/deep_recommenders/datasets/cora.py",
              "tr_proj/tf2_test_cora_origins.py"
            },
            ".Cora.build_graph.do(",
            ".Cora.encode_labels.do(",
            "._sample_mask",
            "._get_labels");

    // The nested helpers' `index_ls` is a Python list of indices, no tensor: `split_labels` passes
    // `sample_train_nodes`'s `train_nodes += cls_sample.tolist()` and slices of a list. While
    // `np.random.choice` was unmodeled, the list sum read an opaque operand and was typed an
    // unknown tensor, which reached the parameter; with the draw modeled it no longer is
    // (wala/ML#1008).
    MethodOrigins sampleMask = methodOrigins.get("._sample_mask");
    assertEquals(Map.of(), census(sampleMask.parameters()));
    assertEquals(Map.of(EnumSet.of(TensorOrigin.NUMPY), 2L), census(sampleMask.locals()));

    MethodOrigins getLabels = methodOrigins.get("._get_labels");
    assertEquals(Map.of(), census(getLabels.parameters()));
    assertEquals(Map.of(EnumSet.of(TensorOrigin.NUMPY), 4L), census(getLabels.locals()));

    MethodOrigins encodeLabels = methodOrigins.get(".Cora.encode_labels.do(");
    assertEquals(Map.of(EnumSet.of(TensorOrigin.PARAMETER), 1L), census(encodeLabels.parameters()));
    assertEquals(Map.of(EnumSet.of(TensorOrigin.NUMPY), 2L), census(encodeLabels.locals()));

    MethodOrigins buildGraph = methodOrigins.get(".Cora.build_graph.do(");
    assertEquals(Map.of(EnumSet.of(TensorOrigin.PARAMETER), 1L), census(buildGraph.parameters()));
    // The `j` of `enumerate(nodes)` is an element of `ids`, the `content[:, 0]` that `load_content`
    // returns in a tuple and the driver unpacks, now typed through the returned literal
    // (wala/ML#1261). With `np.genfromtxt` unmodeled, the slice of its result falls back to the
    // TensorFlow origin, so `j` reads as a TensorFlow tensor of unknown type.
    // TODO: https://github.com/wala/ML/issues/1263; once `np.genfromtxt` is modeled, `j` is NumPy,
    // so the census is NUMPY=7.
    assertEquals(
        Map.of(EnumSet.of(TensorOrigin.NUMPY), 6L, EnumSet.of(TensorOrigin.TENSORFLOW), 1L),
        census(buildGraph.locals()));
  }

  /**
   * The {@link TensorOrigin#ANNOTATION} provenance marker crosses the parameter barrier
   * (wala/ML#901), exactly where the evidence is and no further. In {@code driver_image.py} the
   * module-level {@code img_array} is sidecar-typed and carries {@code {NUMPY, ANNOTATION}}, and it
   * flows into the {@code image} parameter of every augmentation function it reaches. Three
   * assertions pin the fix from three sides, and each fails on a different regression:
   *
   * <ul>
   *   <li><b>Positive</b>: the four parameters downstream of {@code img_array} read {@code
   *       {PARAMETER, ANNOTATION}}. Fails if the marker stops crossing (verified: it reads {@code
   *       {PARAMETER}} alone with {@code crossAnnotation} neutered).
   *   <li><b>Negative</b>: {@code unannotated_transform}'s parameter, fed a plain {@code tf.ones}
   *       that never flows from {@code img_array}, reads {@code {PARAMETER}} alone. Fails if the
   *       marker crosses onto every parameter rather than only where an annotation reaches it.
   *   <li><b>Selective</b>: {@code NUMPY} does NOT appear in the positive case, though {@code
   *       img_array} carries it. Fails if the barrier is opened generally rather than only to
   *       {@code ANNOTATION}, so it shows wala/ML#726's producing-library invariant is intact.
   * </ul>
   *
   * <p>This covers {@code driver_image.py}'s four; the real subject has seven such parameters. The
   * fixture is the fast in-module witness; the paired run (the marker present with the sidecar,
   * absent without) is the acceptance, and the negative direction is the same discriminator at the
   * subject level.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test files cannot be read.
   */
  @Test
  public void testAnnotationCrossesParameterBarrier()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> mo =
        getMethodOrigins(
            "sidecar_proj",
            new String[] {"sidecar_proj/driver_image.py"},
            "random_flip_left_right",
            "transform_image",
            "distorted_random_crop",
            ".consume.do(",
            "unannotated_transform");
    // Positive and selective: parameters downstream of the annotated img_array carry ANNOTATION
    // alongside PARAMETER, and NUMPY (which img_array also carries) does not cross.
    for (String fragment :
        List.of(
            "random_flip_left_right", "transform_image", "distorted_random_crop", ".consume.do(")) {
      MethodOrigins m = mo.get(fragment);
      assertEquals(
          "parameter origins for " + fragment,
          Map.of(EnumSet.of(TensorOrigin.PARAMETER, TensorOrigin.ANNOTATION), 1L),
          census(m.parameters()));
    }
    // Negative: a parameter fed a value that never flows from the annotation reads PARAMETER alone.
    assertEquals(
        "negative-case parameter origins (unannotated_transform)",
        Map.of(EnumSet.of(TensorOrigin.PARAMETER), 1L),
        census(mo.get("unannotated_transform").parameters()));
  }

  /**
   * The wala/ML#729 pin: a def derived by {@code enumerate}-iterating a numpy-fed tensor parameter
   * reads numpy-only origins. Iterating a symbolic tensor raises under {@code tf.function} tracing,
   * so an iteration product is an eager-only value of the fed data: the PA aliases it with its
   * iterable, and without the iteration-product filter the parameter constant crossed onto it (the
   * pre-fix reading was {@code {NUMPY, PARAMETER}}). The parameter itself keeps its {@code
   * {PARAMETER}} seed; the {@code map} contrast function carries no tensor-typed local, and the
   * {@code for}-loop contrast's element reads numpy-only as the comprehension's does.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testEnumerateOrigin() throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> methodOrigins =
        getMethodOrigins("tf2_test_enumerate_origin.py", ".f.do(", ".g.do(", ".h.do(");

    MethodOrigins f = methodOrigins.get(".f.do(");
    assertEquals(Map.of(EnumSet.of(TensorOrigin.PARAMETER), 1L), census(f.parameters()));
    // One numpy-only local: the comprehension def. The enumerate result itself is an iterator
    // object, pinned non-tensor since wala/ML#732.
    assertEquals(Map.of(EnumSet.of(TensorOrigin.NUMPY), 1L), census(f.locals()));

    for (String fragment : List.of(".g.do(", ".h.do(")) {
      MethodOrigins contrast = methodOrigins.get(fragment);
      assertEquals(Map.of(EnumSet.of(TensorOrigin.PARAMETER), 1L), census(contrast.parameters()));
    }
    // The map contrast carries no tensor-typed local. The for-loop's element is numpy-only like
    // the comprehension's: a loop reads its element through `next` (wala/ML#1010), which types it.
    // The census counts SSA values, and the loop variable is two: the `next` result and the φ at
    // the loop header that carries it.
    assertEquals(Map.of(), census(methodOrigins.get(".g.do(").locals()));
    assertEquals(
        Map.of(EnumSet.of(TensorOrigin.NUMPY), 2L), census(methodOrigins.get(".h.do(").locals()));
  }

  /** Temporary probe for wala/ML#731: dump build_graph's typed locals with their defs. */
  @Test
  public void observeBuildGraphDefs() throws ClassHierarchyException, CancelException, IOException {
    List<File> pathFiles =
        List.of(new File(TestTensorOrigins.class.getResource("/tr_proj").getPath()));
    PythonTensorAnalysisEngine engine =
        makeEngine(
            pathFiles,
            "tr_proj/deep_recommenders/__init__.py",
            "tr_proj/deep_recommenders/datasets/__init__.py",
            "tr_proj/deep_recommenders/datasets/cora.py",
            "tr_proj/tf2_test_cora_origins.py");
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);
    TensorTypeAnalysis analysis = engine.performAnalysis(builder);
    analysis.forEach(
        pt -> {
          if (!(pt.fst instanceof LocalPointerKey)) return;
          LocalPointerKey k = (LocalPointerKey) pt.fst;
          if (!k.getNode().getMethod().getSignature().contains(".Cora.build_graph.do(")) return;
          SSAInstruction def =
              k.getNode().getDU() == null ? null : k.getNode().getDU().getDef(k.getValueNumber());
          System.err.println(
              "BG vn=" + k.getValueNumber() + " origins=" + pt.snd.getOrigins() + " def=" + def);
        });
  }

  /**
   * Counts how many value numbers read each origin set.
   *
   * @param side The per-value-number origins of one method side (parameters or locals).
   * @return The census, keyed by origin set.
   */
  private static Map<Set<TensorOrigin>, Long> census(Map<Integer, Set<TensorOrigin>> side) {
    return side.values().stream().collect(Collectors.groupingBy(s -> s, Collectors.counting()));
  }

  /**
   * The origins observed in one method under test.
   *
   * @param parameters Per parameter value number, the origins union across contexts.
   * @param locals Per non-parameter value number with tensor-typed state, the origins union across
   *     contexts.
   */
  private record MethodOrigins(
      Map<Integer, Set<TensorOrigin>> parameters, Map<Integer, Set<TensorOrigin>> locals) {}

  /**
   * Runs the tensor analysis over the given project files and collects, for each method whose
   * signature contains one of the given fragments, the per-value-number origins of its tensor-typed
   * parameters and locals (unioned across calling contexts).
   *
   * @param pythonPath The Python path root for module resolution (a test-resources directory).
   * @param projectFilenames The script module file names making up the project.
   * @param methodFragments The signature fragments naming the methods under test.
   * @return The observed origins, keyed by fragment; a fragment absent from the map matched no
   *     tensor-typed state at all.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test files cannot be read.
   */
  private Map<String, MethodOrigins> getMethodOrigins(
      String pythonPath, String[] projectFilenames, String... methodFragments)
      throws ClassHierarchyException, CancelException, IOException {
    List<File> pathFiles =
        List.of(new File(TestTensorOrigins.class.getResource("/" + pythonPath).getPath()));
    return getMethodOrigins(makeEngine(pathFiles, projectFilenames), methodFragments);
  }

  /**
   * Single-file variant of {@link #getMethodOrigins(String, String[], String...)}.
   *
   * @param filename The Python test file to analyze.
   * @param methodFragments The signature fragments naming the methods under test.
   * @return The observed origins, keyed by fragment.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  private Map<String, MethodOrigins> getMethodOrigins(String filename, String... methodFragments)
      throws ClassHierarchyException, CancelException, IOException {
    return getMethodOrigins(makeEngine(emptyList(), filename), methodFragments);
  }

  /**
   * Core of the {@code getMethodOrigins} variants: builds the call graph, runs the analysis, and
   * collects the per-method origins.
   *
   * @param engine The analysis engine over the files under test.
   * @param methodFragments The signature fragments naming the methods under test.
   * @return The observed origins, keyed by fragment.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test files cannot be read.
   */
  private Map<String, MethodOrigins> getMethodOrigins(
      PythonTensorAnalysisEngine engine, String... methodFragments)
      throws ClassHierarchyException, CancelException, IOException {
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();

    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);

    TensorTypeAnalysis analysis = engine.performAnalysis(builder);

    Map<String, MethodOrigins> ret = new HashMap<>();

    analysis.forEach(
        pt -> {
          if (!(pt.fst instanceof LocalPointerKey)) return;
          LocalPointerKey localPointerKey = (LocalPointerKey) pt.fst;
          String signature = localPointerKey.getNode().getMethod().getSignature();

          for (String fragment : methodFragments) {
            if (!signature.contains(fragment)) continue;
            MethodOrigins origins =
                ret.computeIfAbsent(
                    fragment, k -> new MethodOrigins(new HashMap<>(), new HashMap<>()));
            Map<Integer, Set<TensorOrigin>> side =
                localPointerKey.isParameter() ? origins.parameters() : origins.locals();
            side.computeIfAbsent(
                    localPointerKey.getValueNumber(), k -> EnumSet.noneOf(TensorOrigin.class))
                .addAll(pt.snd.getOrigins());
          }
        });

    return ret;
  }

  /** A Keras symbolic tensor passed through functions beside an eager tensor (wala/ML#1101). */
  private static final String KERAS_SYMBOLIC_FILE = "tf2_test_keras_symbolic_origin.py";

  /**
   * The parameters of the functions a Keras symbolic tensor is passed to carry {@link
   * TensorOrigin#KERAS_SYMBOLIC} (wala/ML#1101): {@code model_fn} receives {@code
   * tf.keras.layers.Input}'s value directly, {@code backbone} receives it through {@code model_fn},
   * and {@code decode} receives {@code backbone}'s result, a layer application and a resize of it,
   * through a container. Each function is also called with an eager tensor, or with a value derived
   * from one, but the origin records that some call passes a symbolic value.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicParameters()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> origins =
        getMethodOrigins(
            KERAS_SYMBOLIC_FILE,
            "keras_symbolic_origin.py.model_fn.do",
            "keras_symbolic_origin.py.backbone.do",
            "keras_symbolic_origin.py.decode.do");
    for (String function : List.of("model_fn", "backbone", "decode")) {
      MethodOrigins method = origins.get("keras_symbolic_origin.py." + function + ".do");
      assertNotNull(function + " has tensor-typed values.", method);
      Set<TensorOrigin> parameter = EnumSet.noneOf(TensorOrigin.class);
      method.parameters().values().forEach(parameter::addAll);
      assertTrue(
          function + "'s parameter carries the Keras symbolic origin: " + parameter,
          parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
    }
  }

  /**
   * A control: a function only ever called with an eager tensor has a tensor parameter without
   * {@link TensorOrigin#KERAS_SYMBOLIC} (wala/ML#1101).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testEagerOnlyParameter()
      throws ClassHierarchyException, CancelException, IOException {
    MethodOrigins method =
        getMethodOrigins(KERAS_SYMBOLIC_FILE, "keras_symbolic_origin.py.eager_only.do")
            .get("keras_symbolic_origin.py.eager_only.do");
    assertNotNull("eager_only has tensor-typed values.", method);
    assertFalse("eager_only has a tensor parameter.", method.parameters().isEmpty());
    Set<TensorOrigin> parameter = EnumSet.noneOf(TensorOrigin.class);
    method.parameters().values().forEach(parameter::addAll);
    assertFalse(
        "eager_only's parameter carries no Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /** A program-defined Keras layer applied to a Keras symbolic tensor (wala/ML#1109). */
  private static final String KERAS_SYMBOLIC_LAYER_CALL_FILE =
      "tf2_test_keras_symbolic_layer_call.py";

  /**
   * The input parameter of a program-defined layer's {@code call}, and a function {@code call}
   * passes it to, carry no {@link TensorOrigin#KERAS_SYMBOLIC} when the layer is applied to a Keras
   * symbolic tensor (wala/ML#1109): {@code Layer.__call__} runs {@code call} on a graph tensor.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicNotIntoLayerCall()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> origins =
        getMethodOrigins(
            KERAS_SYMBOLIC_LAYER_CALL_FILE,
            "keras_symbolic_layer_call.py.scale_inside.do",
            "keras_symbolic_layer_call.py.Scaled.call.do",
            "keras_symbolic_layer_call.py.Relu.call.do");
    for (String function : List.of("scale_inside", "Scaled.call", "Relu.call")) {
      MethodOrigins method = origins.get("keras_symbolic_layer_call.py." + function + ".do");
      assertNotNull(function + " has tensor-typed values.", method);
      assertFalse(function + " has a tensor parameter.", method.parameters().isEmpty());
    }
    // Every parameter, `self` included, whether or not its tensor state is empty.
    Map<String, Set<TensorOrigin>> parameters =
        getParameterOrigins(
            KERAS_SYMBOLIC_LAYER_CALL_FILE,
            "keras_symbolic_layer_call.py.scale_inside.do",
            "keras_symbolic_layer_call.py.Scaled.call.do",
            "keras_symbolic_layer_call.py.Relu.call.do");
    for (String function : List.of("scale_inside", "Scaled.call", "Relu.call")) {
      Set<TensorOrigin> parameter =
          parameters.get("keras_symbolic_layer_call.py." + function + ".do");
      assertNotNull(function + " has parameters in the flow graph.", parameter);
      assertFalse(
          function + "'s parameters carry no Keras symbolic origin: " + parameter,
          parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
    }
  }

  /**
   * A layer's {@code call} invoked directly, {@code Direct().call(inp)}, receives the Keras
   * symbolic tensor itself, since the call bypasses {@code Layer.__call__}, so the function {@code
   * call} passes it to receives one too (wala/ML#1114).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicIntoDirectCall()
      throws ClassHierarchyException, CancelException, IOException {
    Set<TensorOrigin> parameter =
        getParameterOrigins(
                KERAS_SYMBOLIC_LAYER_CALL_FILE, "keras_symbolic_layer_call.py.direct_inside.do")
            .get("keras_symbolic_layer_call.py.direct_inside.do");
    assertNotNull("direct_inside has parameters in the flow graph.", parameter);
    assertTrue(
        "direct_inside's parameter carries the Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /**
   * Asserts that no parameter of the given functions, {@code self} included, carries {@link
   * TensorOrigin#KERAS_SYMBOLIC}.
   *
   * @param filename The fixture.
   * @param functions The functions, by their names in the fixture's script.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  private void assertNoKerasSymbolicParameter(String filename, String... functions)
      throws ClassHierarchyException, CancelException, IOException {
    String script = filename.substring("tf2_test_".length());
    String[] fragments = new String[functions.length];
    for (int i = 0; i < functions.length; i++) fragments[i] = script + "." + functions[i] + ".do";
    Map<String, Set<TensorOrigin>> parameters = getParameterOrigins(filename, fragments);
    Map<String, Set<TensorOrigin>> symbolic = new TreeMap<>();
    for (int i = 0; i < functions.length; i++) {
      Set<TensorOrigin> parameter = parameters.get(fragments[i]);
      assertNotNull(functions[i] + " has parameters in the flow graph.", parameter);
      if (parameter.contains(TensorOrigin.KERAS_SYMBOLIC)) symbolic.put(functions[i], parameter);
    }
    assertEquals(
        "The functions whose parameters carry a Keras symbolic origin.", Map.of(), symbolic);
  }

  /**
   * Every argument of a program-defined layer's {@code call}, not only the first, carries no {@link
   * TensorOrigin#KERAS_SYMBOLIC} when the layer is applied to Keras symbolic tensors, whether the
   * argument is positional or a keyword (wala/ML#1134): {@code Layer.__call__} runs {@code call} on
   * graph tensors in every argument.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicNotIntoLaterCallArguments()
      throws ClassHierarchyException, CancelException, IOException {
    assertNoKerasSymbolicParameter(
        "tf2_test_keras_symbolic_later_call_args.py",
        "Pair.call",
        "second_inside",
        "Keyed.call",
        "keyword_inside");
  }

  /**
   * A control: applying a layer whose {@code call} takes several arguments still gives a result
   * with {@link TensorOrigin#KERAS_SYMBOLIC}, which the function it is passed to receives
   * (wala/ML#1134), as a one-argument layer's does (wala/ML#1109).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicMultipleArgumentLayerApplication()
      throws ClassHierarchyException, CancelException, IOException {
    String file = "tf2_test_keras_symbolic_later_call_args.py";
    Map<String, Set<TensorOrigin>> parameters =
        getParameterOrigins(
            file,
            "keras_symbolic_later_call_args.py.after_pair.do",
            "keras_symbolic_later_call_args.py.after_keyed.do");
    for (String function : List.of("after_pair", "after_keyed")) {
      Set<TensorOrigin> parameter =
          parameters.get("keras_symbolic_later_call_args.py." + function + ".do");
      assertNotNull(function + " has parameters in the flow graph.", parameter);
      assertTrue(
          function + "'s parameter carries the Keras symbolic origin: " + parameter,
          parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
    }
  }

  /**
   * The elements a program-defined layer's {@code call} reads or iterates from a list or a tuple
   * input carry no {@link TensorOrigin#KERAS_SYMBOLIC} when the layer is applied to a container of
   * Keras symbolic tensors, so neither do the method and the functions {@code call} passes them to
   * (wala/ML#1134): {@code Layer.__call__} converts the container's elements too.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicNotIntoCallContainerElements()
      throws ClassHierarchyException, CancelException, IOException {
    assertNoKerasSymbolicParameter(
        "tf2_test_keras_symbolic_call_container.py",
        "FromList.masked",
        "list_inside",
        "tuple_inside",
        "iterated_inside");
  }

  /**
   * The fields a program-defined layer's {@code call} reads from a named tuple input, a {@code
   * typing.NamedTuple} or a {@code collections.namedtuple}, carry no {@link
   * TensorOrigin#KERAS_SYMBOLIC}, so neither do the functions {@code call} passes them to
   * (wala/ML#1134): a named tuple is a nested structure, whose fields {@code Layer.__call__}
   * converts.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicNotIntoCallNamedTupleFields()
      throws ClassHierarchyException, CancelException, IOException {
    assertNoKerasSymbolicParameter(
        "tf2_test_keras_symbolic_call_named.py", "typed_inside", "plain_inside");
  }

  /**
   * A control: an attribute a program-defined layer's {@code call} reads from a plain object
   * argument keeps {@link TensorOrigin#KERAS_SYMBOLIC}, so the function {@code call} passes it to
   * receives the origin (wala/ML#1134): {@code Layer.__call__} does not convert an object's
   * attributes.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicIntoCallObjectAttribute()
      throws ClassHierarchyException, CancelException, IOException {
    Set<TensorOrigin> parameter =
        getParameterOrigins(
                "tf2_test_keras_symbolic_call_named.py",
                "keras_symbolic_call_named.py.boxed_inside.do")
            .get("keras_symbolic_call_named.py.boxed_inside.do");
    assertNotNull("boxed_inside has parameters in the flow graph.", parameter);
    assertTrue(
        "boxed_inside's parameter carries the Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /** A branch on {@code tf.executing_eagerly()} picking a Keras symbolic tensor (wala/ML#1110). */
  private static final String EXECUTING_EAGERLY_FILE = "tf2_test_executing_eagerly_branch.py";

  /**
   * A branch in a module's own body on {@code tf.executing_eagerly()} takes its {@code True} arm
   * under TensorFlow 2, so a Keras symbolic tensor the {@code else} arm assigns does not reach the
   * function the merged value is passed to (wala/ML#1110).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testExecutingEagerlyModuleBranch()
      throws ClassHierarchyException, CancelException, IOException {
    Set<TensorOrigin> parameter =
        getParameterOrigins(EXECUTING_EAGERLY_FILE, "executing_eagerly_branch.py.merged.do")
            .get("executing_eagerly_branch.py.merged.do");
    assertNotNull("merged has parameters in the flow graph.", parameter);
    assertFalse(
        "merged's parameter carries no Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /**
   * A control: the same branch inside a function is kept, since the function may run under {@code
   * tf.function}, where {@code tf.executing_eagerly()} is {@code False}, so the symbolic tensor
   * reaches the function the result is passed to (wala/ML#1110).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testExecutingEagerlyFunctionBranchKept()
      throws ClassHierarchyException, CancelException, IOException {
    Set<TensorOrigin> parameter =
        getParameterOrigins(EXECUTING_EAGERLY_FILE, "executing_eagerly_branch.py.kept.do")
            .get("executing_eagerly_branch.py.kept.do");
    assertNotNull("kept has parameters in the flow graph.", parameter);
    assertTrue(
        "kept's parameter carries the Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /**
   * A module-level branch inside {@code with tf.Graph().as_default():} is kept, since that code
   * runs in graph mode, where {@code tf.executing_eagerly()} is {@code False} (wala/ML#1110).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testExecutingEagerlyGraphDefaultBranchKept()
      throws ClassHierarchyException, CancelException, IOException {
    assertGraphModeBranchKept(
        "tf2_test_executing_eagerly_graph_default.py",
        "executing_eagerly_graph_default.py.graph_merged.do");
  }

  /**
   * A module-level branch after {@code tf.compat.v1.disable_eager_execution()} is kept, since the
   * module then runs in graph mode, where {@code tf.executing_eagerly()} is {@code False}
   * (wala/ML#1110).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testExecutingEagerlyDisabledBranchKept()
      throws ClassHierarchyException, CancelException, IOException {
    assertGraphModeBranchKept(
        "tf2_test_executing_eagerly_disabled.py",
        "executing_eagerly_disabled.py.disabled_merged.do");
  }

  /**
   * Asserts that the parameter of the function receiving a graph-mode branch's result carries the
   * Keras symbolic origin of the branch's {@code False} arm.
   *
   * @param filename The fixture.
   * @param fragment The signature fragment naming the receiving function.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  private void assertGraphModeBranchKept(String filename, String fragment)
      throws ClassHierarchyException, CancelException, IOException {
    Set<TensorOrigin> parameter = getParameterOrigins(filename, fragment).get(fragment);
    assertNotNull("The receiving function has parameters in the flow graph.", parameter);
    assertTrue(
        "The receiving function's parameter carries the Keras symbolic origin: " + parameter,
        parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
  }

  /**
   * Runs the tensor analysis over the given file and collects, for each method whose signature
   * contains one of the given fragments, the origins of all of its parameters, unioned across
   * contexts. Unlike {@link #getMethodOrigins(String, String...)}, which reads only variables with
   * a nonempty tensor state, this reads every parameter in the flow graph, so a parameter that
   * carries an origin but no tensor type, such as a layer's {@code self}, is seen too.
   *
   * @param filename The Python test file to analyze.
   * @param methodFragments The signature fragments naming the methods under test.
   * @return The parameters' origins, keyed by fragment; a fragment absent from the map matched no
   *     parameter in the flow graph.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  private Map<String, Set<TensorOrigin>> getParameterOrigins(
      String filename, String... methodFragments)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine = makeEngine(emptyList(), filename);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);
    TensorTypeAnalysis analysis = engine.performAnalysis(builder);
    Map<String, Set<TensorOrigin>> ret = new HashMap<>();
    for (PointsToSetVariable variable : analysis.getProblem().getFlowGraph()) {
      if (!(variable.getPointerKey() instanceof LocalPointerKey local) || !local.isParameter())
        continue;
      TensorVariable out = analysis.getOut(variable);
      if (out == null) continue;
      String signature = local.getNode().getMethod().getSignature();
      for (String fragment : methodFragments)
        if (signature.contains(fragment))
          ret.computeIfAbsent(fragment, k -> EnumSet.noneOf(TensorOrigin.class))
              .addAll(out.getOrigins());
    }
    return ret;
  }

  /**
   * The result of applying a program-defined layer to a Keras symbolic tensor carries {@link
   * TensorOrigin#KERAS_SYMBOLIC} into the function it is passed to, whether the layer's {@code
   * call} ends in a Python operator ({@code after_scaled}) or a TensorFlow operation ({@code
   * after_relu}) (wala/ML#1109).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicLayerApplication()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> origins =
        getMethodOrigins(
            KERAS_SYMBOLIC_LAYER_CALL_FILE,
            "keras_symbolic_layer_call.py.after_scaled.do",
            "keras_symbolic_layer_call.py.after_relu.do");
    for (String function : List.of("after_scaled", "after_relu")) {
      MethodOrigins method = origins.get("keras_symbolic_layer_call.py." + function + ".do");
      assertNotNull(function + " has tensor-typed values.", method);
      Set<TensorOrigin> parameter = EnumSet.noneOf(TensorOrigin.class);
      method.parameters().values().forEach(parameter::addAll);
      assertTrue(
          function + "'s parameter carries the Keras symbolic origin: " + parameter,
          parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
    }
  }

  /**
   * Applying a program class that subclasses a built-in Keras layer to a Keras symbolic tensor
   * gives a value with {@link TensorOrigin#KERAS_SYMBOLIC}, which the functions it is passed to
   * receive (wala/ML#1108): {@code after_frozen} receives the application of a class that overrides
   * {@code call} and returns {@code super().call}, and {@code after_plain} that of a class that
   * inherits {@code call}.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasSymbolicSubclassApplication()
      throws ClassHierarchyException, CancelException, IOException {
    Map<String, MethodOrigins> origins =
        getMethodOrigins(
            "tf2_test_keras_symbolic_subclass.py",
            "keras_symbolic_subclass.py.after_frozen.do",
            "keras_symbolic_subclass.py.after_plain.do");
    for (String function : List.of("after_frozen", "after_plain")) {
      MethodOrigins method = origins.get("keras_symbolic_subclass.py." + function + ".do");
      assertNotNull(function + " has tensor-typed values.", method);
      Set<TensorOrigin> parameter = EnumSet.noneOf(TensorOrigin.class);
      method.parameters().values().forEach(parameter::addAll);
      assertTrue(
          function + "'s parameter carries the Keras symbolic origin: " + parameter,
          parameter.contains(TensorOrigin.KERAS_SYMBOLIC));
    }
  }

  /**
   * A loop-carried slice of an ndarray, {@code v = v[1:]} over a parameter {@code v} (wala/ML#979).
   * The slice's receiver is a φ of the parameter and of the slice's own result, so classifying the
   * slice through its receiver revisits the slice. The revisit contributes no origin evidence, so
   * the result reads the parameter arm's hybridization-frame origin alone (wala/ML#726). Answering
   * the revisit with the TensorFlow default instead adds {@link TensorOrigin#TENSORFLOW} to an
   * ndarray.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testLoopCarriedSliceOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_slice_origin_cycle.py", "consume_np");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.PARAMETER)),
        sinkOrigins.argumentOrigins().get("consume_np"));
  }

  /**
   * The {@code .T} attribute follows its receiver (wala/ML#980): under numpy behavior a {@code
   * tf.Tensor}'s {@code .T} returns a {@code Tensor}, so it reads {@link TensorOrigin#TENSORFLOW},
   * while an ndarray's reads {@link TensorOrigin#NUMPY}. A constant numpy answer would mislabel the
   * first, the only {@code .T} on a {@code Tensor} that runs.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testTransposeAttributeOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_tensor_transpose_attribute.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.TENSORFLOW), EnumSet.of(TensorOrigin.NUMPY)),
        sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * An {@code astype} call follows its receiver (wala/ML#983): under NumPy behavior a {@code
   * tf.Tensor}'s {@code astype} returns a {@code Tensor}, so it reads {@link
   * TensorOrigin#TENSORFLOW}, while an ndarray's reads {@link TensorOrigin#NUMPY}.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testAstypeOrigin() throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_tensor_astype_origin.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.TENSORFLOW), EnumSet.of(TensorOrigin.NUMPY)),
        sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * Without NumPy behavior a Keras model's {@code predict} output is a NumPy array, so its {@code
   * astype} result is one too (wala/ML#1533).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testAstypePredictOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_astype_predict_origin.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * A helper's {@code astype} converts a Keras model's {@code predict} output as it converts any
   * other array, so both of its results are NumPy arrays (wala/ML#1533).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testAstypePredictHelperOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_astype_predict_helper.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY), EnumSet.of(TensorOrigin.NUMPY)),
        sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * Every numpy API the summaries model produces an ndarray, so each result in {@code
   * tf2_test_numpy_origin_audit.py} reads {@link TensorOrigin#NUMPY} at its sink's call site
   * (wala/ML#724). Before wala/ML#980, {@code np.arange}, {@code np.pad} and the three transpose
   * forms ({@code np.transpose}, {@code ndarray.transpose} and {@code ndarray.T}) read {@link
   * TensorOrigin#TENSORFLOW}, the base class's default, since their generators did not override it.
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testNumpyApiOrigins() throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_numpy_origin_audit.py", "consume");
    assertEquals(
        nCopies(23, EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * A Keras model's {@code predict} returns a NumPy array, not its forward pass's tensor, so its
   * result reads {@link TensorOrigin#NUMPY} (wala/ML#1535).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasPredictOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_keras_predict_ndarray.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * A Keras model of two outputs returns, from {@code predict}, a NumPy array for each, so each
   * reads {@link TensorOrigin#NUMPY} (wala/ML#1535).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasPredictMultiOutputOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins = getSinkOrigins("tf2_test_keras_predict_multi_output.py", "consume");
    assertEquals(
        nCopies(2, EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * An element of what {@code predict} returns for a functional model built with a list of outputs
   * is the array of one output, so it reads {@link TensorOrigin#NUMPY} (wala/ML#1535).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasPredictOutputElementOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    SinkOrigins sinkOrigins =
        getSinkOrigins("tf2_test_keras_predict_functional_outputs.py", "consume");
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)), sinkOrigins.argumentOrigins().get("consume"));
  }

  /**
   * A row of the array {@code predict} returns, read by a subscript or by iteration, reads {@link
   * TensorOrigin#NUMPY} (wala/ML#1535).
   *
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  @Test
  public void testKerasPredictRowOrigin()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)),
        getSinkOrigins("tf2_test_keras_predict_subscript.py", "consume")
            .argumentOrigins()
            .get("consume"));
    assertEquals(
        List.of(EnumSet.of(TensorOrigin.NUMPY)),
        getSinkOrigins("tf2_test_keras_predict_iterate.py", "consume")
            .argumentOrigins()
            .get("consume"));
  }

  /**
   * Runs the tensor analysis on the given file and collects, for each named sink function, the
   * origins of its first parameter (value number 2, unioned across calling contexts) and of the
   * caller-side argument local at each of its call sites (in source order).
   *
   * @param filename The Python test file to analyze.
   * @param sinkFunctionNames The sink functions to observe.
   * @return The origins observed at the sinks.
   * @throws ClassHierarchyException If the class hierarchy cannot be built.
   * @throws CancelException If the analysis is canceled.
   * @throws IOException If the test file cannot be read.
   */
  private SinkOrigins getSinkOrigins(String filename, String... sinkFunctionNames)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine = makeEngine(emptyList(), filename);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();

    CallGraph CG = builder.makeCallGraph(builder.getOptions());
    assertNotNull(CG);

    TensorTypeAnalysis analysis = engine.performAnalysis(builder);

    Map<PointerKey, Set<TensorOrigin>> origins = new HashMap<>();
    Map<String, Set<TensorOrigin>> parameterOrigins = new HashMap<>();

    analysis.forEach(
        pt -> {
          origins.put(pt.fst, pt.snd.getOrigins());

          if (!(pt.fst instanceof LocalPointerKey)) return;
          LocalPointerKey localPointerKey = (LocalPointerKey) pt.fst;

          // The first explicit parameter (value number 2; value number 1 is the function object).
          if (localPointerKey.getValueNumber() != 2) return;

          String signature = localPointerKey.getNode().getMethod().getSignature();

          for (String sink : sinkFunctionNames)
            // Signatures render scope separators as dots: `script f.py.consume_np.do()LRoot;`.
            if (signature.contains("." + sink + ".do("))
              parameterOrigins
                  .computeIfAbsent(sink, k -> EnumSet.noneOf(TensorOrigin.class))
                  .addAll(pt.snd.getOrigins());
        });

    // The caller-side argument local at each sink call site, keyed by instruction index for
    // source order and unioned across the caller's calling contexts.
    Map<String, SortedMap<Integer, Set<TensorOrigin>>> argumentsBySite = new HashMap<>();

    for (CGNode node : CG) {
      IR ir = node.getIR();
      if (ir == null) continue;

      SSAInstruction[] instructions = ir.getInstructions();

      for (int i = 0; i < instructions.length; i++) {
        if (!(instructions[i] instanceof SSAAbstractInvokeInstruction)) continue;
        SSAAbstractInvokeInstruction call = (SSAAbstractInvokeInstruction) instructions[i];

        for (CGNode target : CG.getPossibleTargets(node, call.getCallSite())) {
          String signature = target.getMethod().getSignature();

          for (String sink : sinkFunctionNames)
            if (signature.contains("." + sink + ".do(")) {
              // Use 0 is the callee function object; use 1 is the first positional argument.
              PointerKey argument =
                  builder
                      .getPointerAnalysis()
                      .getHeapModel()
                      .getPointerKeyForLocal(node, call.getUse(1));
              argumentsBySite
                  .computeIfAbsent(sink, k -> new TreeMap<>())
                  .computeIfAbsent(i, k -> EnumSet.noneOf(TensorOrigin.class))
                  .addAll(origins.getOrDefault(argument, EnumSet.noneOf(TensorOrigin.class)));
            }
        }
      }
    }

    Map<String, List<Set<TensorOrigin>>> argumentOrigins = new HashMap<>();
    argumentsBySite.forEach(
        (sink, bySite) -> argumentOrigins.put(sink, new ArrayList<>(bySite.values())));

    return new SinkOrigins(parameterOrigins, argumentOrigins);
  }
}
