package com.ibm.wala.cast.python.ml.test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.analysis.TensorTypeAnalysis;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.callgraph.propagation.LocalPointerKey;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.File;
import java.io.IOException;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.FileSystem;
import java.nio.file.FileSystemAlreadyExistsException;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.StringJoiner;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.Test;

/**
 * Tests that a relative import names a module of the importer's own package, whichever directory
 * the project is checked out under and in whichever order its modules are given (<a
 * href="https://github.com/wala/ML/issues/168">wala/ML#168</a>). The fixture's {@code pkg/layers}
 * re-exports {@code Layer} by {@code from .conv.dense import Layer}, while the sibling package
 * {@code pkg/nn} holds a module of the same name, {@code conv/dense.py}, and re-exports from it the
 * same way. The relative import was resolved to its last component alone, {@code dense}, and the
 * module chosen among the in-scope scripts ending in {@code dense.py} by the iteration order of a
 * map keyed by their absolute paths, so the checkout's directory name decided which module each
 * re-export bound.
 */
public class TestRelativeImportResolution extends TestPythonMLCallGraphShape {

  private static final String FIXTURE = "relimport_proj";

  /** Directory names to check the project out under; each spells a different absolute path. */
  private static final List<String> NAMES =
      List.of(
          "a",
          "b",
          "cc",
          "dd",
          "eee",
          "ffff",
          "g7",
          "h8",
          "checkout",
          "copy-2",
          "x",
          "yy",
          "zzz",
          "project",
          "work",
          "tmp-q");

  /** What an analysis of a checkout yields, keyed so two checkouts can be compared. */
  private record Analysis(
      Map<String, Integer> nodes, Set<String> edges, Map<String, Set<TensorType>> types) {}

  /**
   * Copies the fixture under a directory of the given name.
   *
   * @param parent The directory to copy under.
   * @param name The checkout's directory name.
   * @return The copy's project root.
   */
  private static Path checkOut(Path parent, String name) throws IOException, URISyntaxException {
    return checkOut(parent, name, FIXTURE);
  }

  /**
   * Copies a fixture under a directory of the given name.
   *
   * @param parent The directory to copy under.
   * @param name The checkout's directory name.
   * @param fixture The fixture's resource name.
   * @return The copy's project root.
   */
  private static Path checkOut(Path parent, String name, String fixture)
      throws IOException, URISyntaxException {
    URL resource = TestRelativeImportResolution.class.getResource("/" + fixture);
    // Not an assertion failure, which an expected-failure test would take for the failure it
    // documents.
    if (resource == null)
      throw new IllegalStateException("The fixture " + fixture + " is not on the test class path.");
    URI uri = resource.toURI();
    Path target = parent.resolve(name).resolve(fixture);
    // The fixture is a directory when the test module's classes are, and an entry of its jar when
    // the reactor resolves the module as a packaged artifact, as a full build does.
    if ("jar".equals(uri.getScheme())) {
      FileSystem jar;
      try {
        jar = FileSystems.newFileSystem(uri, Map.of());
      } catch (FileSystemAlreadyExistsException e) {
        jar = FileSystems.getFileSystem(uri);
      }
      copyTree(jar.getPath("/" + fixture), target);
    } else copyTree(Path.of(uri), target);
    return target;
  }

  /**
   * Copies a tree's Python files, and its directories, under a target directory.
   *
   * @param source The tree's root, on any file system.
   * @param target The directory to copy it under.
   */
  private static void copyTree(Path source, Path target) throws IOException {
    try (Stream<Path> walk = Files.walk(source)) {
      for (Path p : walk.sorted().collect(Collectors.toList())) {
        Path to = target.resolve(source.relativize(p).toString());
        if (Files.isDirectory(p)) Files.createDirectories(to);
        else if (p.toString().endsWith(".py")) Files.copy(p, to);
      }
    }
  }

  /**
   * Analyzes a checkout, handing the engine its modules in the given order.
   *
   * @param root The checkout's project root, its PYTHONPATH entry.
   * @param reversed Whether to give the modules in reverse path order.
   * @return The call graph's nodes and edges and the tensor types, by method signature.
   */
  private Analysis analyze(Path root, boolean reversed)
      throws IOException, ClassHierarchyException, CancelException {
    return analyze(root, reversed, List.of(root.toFile()));
  }

  /**
   * Analyzes a checkout under the given PYTHONPATH, handing the engine its modules in the given
   * order.
   *
   * @param root The checkout's project root.
   * @param reversed Whether to give the modules in reverse path order.
   * @param pythonPath The PYTHONPATH entries, in order.
   * @return The call graph's nodes and edges and the tensor types, by method signature.
   */
  private Analysis analyze(Path root, boolean reversed, List<File> pythonPath)
      throws IOException, ClassHierarchyException, CancelException {
    List<Path> files = pythonFiles(root);
    if (reversed) Collections.reverse(files);
    // An ordered list: the harness's makeEngine collects modules into a hash set, which loses it.
    List<Module> modules = new ArrayList<>();
    for (Path f : files) modules.add(getScript(f.toString()));
    return analyze(modules, pythonPath);
  }

  /**
   * The Python files of a tree, in path order.
   *
   * @param root The tree's root.
   * @return The tree's Python files, sorted.
   */
  private static List<Path> pythonFiles(Path root) throws IOException {
    try (Stream<Path> walk = Files.walk(root)) {
      return walk.filter(p -> p.toString().endsWith(".py")).sorted().collect(Collectors.toList());
    }
  }

  /**
   * Analyzes the given modules under a PYTHONPATH, handing them to the engine in the given order.
   *
   * @param modules The modules, in order.
   * @param pythonPath The PYTHONPATH entries, in order.
   * @return The call graph's nodes and edges and the tensor types, by method signature.
   */
  private Analysis analyze(List<Module> modules, List<File> pythonPath)
      throws IOException, ClassHierarchyException, CancelException {
    PythonTensorAnalysisEngine engine =
        new PythonTensorAnalysisEngine(
            pythonPath,
            PythonTensorAnalysisEngine.TENSORFLOW,
            PythonTensorAnalysisEngine.DEFAULT_TARGETED_CFA_DEPTH);
    engine.setModuleFiles(modules);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph cg = builder.makeCallGraph(builder.getOptions());
    Map<String, Integer> nodes = new TreeMap<>();
    Set<String> edges = new TreeSet<>();
    for (CGNode n : cg) {
      String from = n.getMethod().getSignature();
      nodes.merge(from, 1, Integer::sum);
      for (CGNode s : (Iterable<CGNode>) () -> cg.getSuccNodes(n))
        edges.add(from + " -> " + s.getMethod().getSignature());
    }
    TensorTypeAnalysis analysis = engine.performAnalysis(builder);
    Map<String, Set<TensorType>> types = new TreeMap<>();
    analysis.forEach(
        p -> {
          if (p.fst instanceof LocalPointerKey key && p.snd.getTypes() != null)
            types
                .computeIfAbsent(
                    key.getNode().getMethod().getSignature() + "#" + key.getValueNumber(),
                    k -> new HashSet<>())
                .addAll(p.snd.getTypes());
        });
    return new Analysis(nodes, edges, types);
  }

  private static Set<TensorType> parameterTypes(Analysis a, String function) {
    return a.types().getOrDefault("script main.py." + function + ".do()LRoot;#2", Set.of());
  }

  /**
   * The types of a function's first parameter in whichever script defines it, for a function that
   * one script alone defines.
   *
   * @param a The analysis.
   * @param function The function's name.
   * @return The parameter's types, over every script whose function of that name it is.
   */
  private static Set<TensorType> parameterTypesInAnyScript(Analysis a, String function) {
    Set<TensorType> types = new HashSet<>();
    a.types().entrySet().stream()
        .filter(e -> e.getKey().endsWith("." + function + ".do()LRoot;#2"))
        .forEach(e -> types.addAll(e.getValue()));
    return types;
  }

  /**
   * Checks a fixture out under every directory name and analyzes each checkout under a PYTHONPATH.
   *
   * @param fixture The fixture's resource name.
   * @param pythonPath The PYTHONPATH entries, in order, given the checkout's project root.
   * @param observed What to read off each analysis.
   * @param expected What each analysis should give.
   * @return The checkouts, each with what it gave, that did not give what was expected.
   */
  private List<String> checkoutsGivingOtherThan(
      String fixture,
      Function<Path, List<File>> pythonPath,
      Function<Analysis, Set<TensorType>> observed,
      Set<TensorType> expected)
      throws Exception {
    Path parent = Files.createTempDirectory(fixture);
    try {
      List<String> wrong = new ArrayList<>();
      for (String name : NAMES) {
        Path root = checkOut(parent, name, fixture);
        Analysis a = analyze(root, false, pythonPath.apply(root));
        // As for a missing fixture, a run that analyzed none of the fixture's scripts is not the
        // failure an expected-failure test documents.
        if (a.nodes().keySet().stream().noneMatch(m -> m.startsWith("script ")))
          throw new IllegalStateException(
              "The checkout " + name + " of " + fixture + " analyzed no script.");
        Set<TensorType> got = observed.apply(a);
        if (!got.equals(expected)) wrong.add(name + " (" + got + ")");
      }
      return wrong;
    } finally {
      delete(parent);
    }
  }

  private static void delete(Path dir) throws IOException {
    try (Stream<Path> walk = Files.walk(dir)) {
      for (Path p : walk.sorted(Comparator.reverseOrder()).collect(Collectors.toList()))
        Files.delete(p);
    }
  }

  /**
   * Each relative import binds the module of its own package under every directory name: the
   * layer's constructor is a node, and the consumers read the layer's {@code (2, 3)} product
   * through a one-dot and a two-dot import ({@code from ..conv.dense import Layer} in a
   * subpackage), the sibling package's {@code (5,)} tensor through a re-export and through {@code
   * from . import dense}, and a three-level import's {@code (7,)} ({@code from .a.b.c import deep})
   * beside a same-named {@code pkg/other/a/b/c.py}'s {@code (9, 9)}.
   */
  @Test
  public void testRelativeImportBindsImportersPackage() throws Exception {
    Path parent = Files.createTempDirectory("relimport");
    try {
      List<String> wrong = new ArrayList<>();
      for (String name : NAMES) {
        String misbinding = misbinding(analyze(checkOut(parent, name), false));
        if (misbinding != null) wrong.add(name + " " + misbinding);
      }
      assertEquals("Checkouts binding a re-export to the wrong module", List.of(), wrong);
    } finally {
      delete(parent);
    }
  }

  /**
   * The relative imports of {@link #testRelativeImportBindsImportersPackage()} bind the same
   * modules when the scripts are read from a jar, as a test module's resources are when the build
   * resolves it as a packaged artifact (<a
   * href="https://github.com/wala/ML/issues/1545">wala/ML#1545</a>). The PYTHONPATH entry is the
   * path of the fixture's jar URL, as the harness gives a fixture read from the class path.
   */
  @Test
  public void testRelativeImportFromJarBindsImportersPackage() throws Exception {
    Path parent = Files.createTempDirectory("relimport-jar");
    try {
      Path root = checkOut(parent, "checkout");
      Path jar = parent.resolve("fixture.jar");
      try (FileSystem fs = FileSystems.newFileSystem(jar, Map.of("create", "true"))) {
        copyTree(root, fs.getPath("/" + FIXTURE));
      }
      String base = "jar:" + jar.toFile().toURI() + "!/" + FIXTURE;
      List<Module> modules = new ArrayList<>();
      for (Path f : pythonFiles(root)) {
        StringJoiner entry = new StringJoiner("/");
        for (Path component : root.relativize(f)) entry.add(component.toString());
        modules.add(getScript(base + "/" + entry));
      }
      List<File> pythonPath = List.of(new File(URI.create(base).toURL().getPath()));
      assertNull(
          "A re-export read from a jar binding the wrong module",
          misbinding(analyze(modules, pythonPath)));
    } finally {
      delete(parent);
    }
  }

  /**
   * How an analysis of the fixture binds a re-export to the wrong module, if it does: the layer's
   * constructor is a node, and the consumers read the types {@link
   * #testRelativeImportBindsImportersPackage()} gives.
   *
   * @param a The analysis.
   * @return What the analysis gave, or {@code null} if each re-export bound its own package's
   *     module.
   */
  private static String misbinding(Analysis a) {
    boolean layer =
        a.nodes().keySet().stream()
            .anyMatch(s -> s.contains("pkg.layers.conv.dense.py.Layer.__init__."));
    Set<TensorType> scaled = parameterTypes(a, "consume_scaled");
    Set<TensorType> dense = parameterTypes(a, "consume_dense");
    Set<TensorType> twoDot = parameterTypes(a, "consume_two_dot");
    Set<TensorType> sibling = parameterTypes(a, "consume_sibling");
    Set<TensorType> three = parameterTypes(a, "consume_three");
    Set<TensorType> otherThree = parameterTypes(a, "consume_other_three");

    if (layer
        && scaled.equals(Set.of(TensorType.of(DType.FLOAT32, 2, 3)))
        && dense.equals(Set.of(TensorType.of(DType.FLOAT32, 5)))
        && twoDot.equals(Set.of(TensorType.of(DType.FLOAT32, 2, 3)))
        && sibling.equals(Set.of(TensorType.of(DType.FLOAT32, 5)))
        && three.equals(Set.of(TensorType.of(DType.FLOAT32, 7)))
        && otherThree.equals(Set.of(TensorType.of(DType.FLOAT32, 9, 9)))) return null;

    return "(Layer.__init__ "
        + layer
        + ", scaled "
        + scaled
        + ", dense "
        + dense
        + ", two-dot "
        + twoDot
        + ", sibling "
        + sibling
        + ", three-level "
        + three
        + ", other three-level "
        + otherThree
        + ")";
  }

  /**
   * The call graph's nodes and edges and the tensor types are the same under every directory name
   * and in either module order.
   */
  @Test
  public void testDirectoryNameAndOrderInvariance() throws Exception {
    Path parent = Files.createTempDirectory("relimport");
    try {
      Analysis first = null;
      String firstLabel = null;
      for (String name : NAMES.subList(0, 6))
        for (boolean reversed : new boolean[] {false, true}) {
          Analysis a = analyze(checkOut(parent, name + (reversed ? "-r" : "")), reversed);
          String label = name + (reversed ? " reversed" : " sorted");
          if (first == null) {
            first = a;
            firstLabel = label;
            continue;
          }
          assertEquals(label + " nodes vs " + firstLabel, first.nodes(), a.nodes());
          assertEquals(label + " edges vs " + firstLabel, first.edges(), a.edges());
          assertEquals(label + " tensor types vs " + firstLabel, first.types(), a.types());
        }
    } finally {
      delete(parent);
    }
  }

  /**
   * An absolute import that two in-scope modules end with binds the one Python binds under every
   * directory name: with the PYTHONPATH {@code b} then the project root, {@code from conv.dense
   * import make} names {@code b/conv/dense.py}'s {@code (4, 4)}, which {@code b} holds at the name
   * {@code conv/dense.py}, and not {@code a/conv/dense.py}'s {@code (3,)}, which comes first in
   * sorted order.
   */
  @Test
  public void testSameSuffixModulesFollowPythonPathOrder() throws Exception {
    Path parent = Files.createTempDirectory("tiebreak");
    try {
      List<String> wrong = new ArrayList<>();
      for (String name : NAMES) {
        Path root = checkOut(parent, name, "tiebreak_proj");
        Analysis a = analyze(root, false, List.of(root.resolve("b").toFile(), root.toFile()));
        Set<TensorType> made = parameterTypes(a, "consume");
        if (!made.equals(Set.of(TensorType.of(DType.FLOAT32, 4, 4))))
          wrong.add(name + " (consume " + made + ")");
      }
      assertEquals("Checkouts binding the import to another module than Python", List.of(), wrong);
    } finally {
      delete(parent);
    }
  }

  /**
   * Under two sibling PYTHONPATH entries that hold the same relative path, {@code a} then {@code
   * b}, {@code from conv.dense import make} binds the module Python binds, {@code
   * a/conv/dense.py}'s {@code (3,)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/168; both modules are named {@code conv/dense.py},
   * and the import binds the shadowed {@code b/conv/dense.py}'s {@code (4, 4)} instead.
   */
  @Test(expected = AssertionError.class)
  public void testSiblingEntriesBindTheFirstEntrysModule() throws Exception {
    assertEquals(
        "Checkouts binding the import to another module than Python",
        List.of(),
        checkoutsGivingOtherThan(
            "sibling_path_proj",
            root -> List.of(root.resolve("a").toFile(), root.resolve("b").toFile()),
            a -> parameterTypes(a, "consume"),
            Set.of(TensorType.of(DType.FLOAT32, 3))));
  }

  /**
   * Under two sibling PYTHONPATH entries that hold the same relative path, {@code a} then {@code
   * b}, the module no import reaches, {@code b/conv/dense.py}, is still analyzed: its own call
   * gives {@code consume_shadowed} a {@code (7,)} tensor.
   */
  @Test
  public void testSiblingEntriesKeepTheShadowedModule() throws Exception {
    assertEquals(
        "Checkouts losing the shadowed module's own code",
        List.of(),
        checkoutsGivingOtherThan(
            "sibling_path_proj",
            root -> List.of(root.resolve("a").toFile(), root.resolve("b").toFile()),
            a -> parameterTypesInAnyScript(a, "consume_shadowed"),
            Set.of(TensorType.of(DType.FLOAT32, 7))));
  }

  /**
   * A regular package in a later PYTHONPATH entry outranks a namespace portion in an earlier one,
   * as Python's search ranks them: with the project root then {@code src}, where the root's {@code
   * conv} has no {@code __init__.py} and {@code src/conv} has one, {@code from conv.dense import
   * make} binds {@code src/conv/dense.py}'s {@code (4, 4)}.
   *
   * <p>TODO: https://github.com/wala/ML/issues/168; each script is named against the first entry
   * containing it, the root, so the root's module is named {@code conv/dense.py} and {@code src}'s
   * {@code src/conv/dense.py}. The import finds the root's by that name, whatever kind of package
   * holds it, and binds its {@code (3,)} instead. This test cannot yet tell ranking by package kind
   * from a name collision: a rule naming each script against the most specific entry containing it
   * names both modules {@code conv/dense.py}, and the test then passes because the collision binds
   * {@code src/conv/dense.py}.
   */
  @Test(expected = AssertionError.class)
  public void testRegularPackageOutranksEarlierNamespacePortion() throws Exception {
    assertEquals(
        "Checkouts binding the import to another module than Python",
        List.of(),
        checkoutsGivingOtherThan(
            "nsreg_path_proj",
            root -> List.of(root.toFile(), root.resolve("src").toFile()),
            a -> parameterTypes(a, "consume"),
            Set.of(TensorType.of(DType.FLOAT32, 4, 4))));
  }

  /**
   * A {@code src} layout under nested PYTHONPATH entries, the project root first and {@code src}
   * inside it: {@code import pkg.sub} reaches {@code take} through the package's initializers, so
   * {@code consume_taken} gets the {@code (4, 5)} tensor.
   *
   * <p>TODO: https://github.com/wala/ML/issues/984; each script is named against the first entry
   * containing it, the root, so the package is {@code src/pkg/...} and {@code import pkg.sub} never
   * reaches it.
   */
  @Test(expected = AssertionError.class)
  public void testNestedEntriesRootFirstReachThePackage() throws Exception {
    assertEquals(
        "Checkouts not reaching the package",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_path_proj",
            root -> List.of(root.toFile(), root.resolve("src").toFile()),
            a -> parameterTypesInAnyScript(a, "consume_taken"),
            Set.of(TensorType.of(DType.FLOAT32, 4, 5))));
  }

  /**
   * A {@code src} layout under nested PYTHONPATH entries, {@code src} first and the project root
   * after it: {@code import pkg.sub} reaches {@code take} as it does with the root first.
   */
  @Test
  public void testNestedEntriesSrcFirstReachThePackage() throws Exception {
    assertEquals(
        "Checkouts not reaching the package",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_path_proj",
            root -> List.of(root.resolve("src").toFile(), root.toFile()),
            a -> parameterTypesInAnyScript(a, "consume_taken"),
            Set.of(TensorType.of(DType.FLOAT32, 4, 5))));
  }

  /**
   * Under nested PYTHONPATH entries that each hold {@code pkg/sub/mod.py}, the project root then
   * {@code src}, {@code from pkg.sub.mod import take} binds the module Python binds, the root's,
   * with its {@code (3,)}.
   *
   * <p>On master this passes only because {@code src}'s scripts are named against the root, as
   * {@code src/pkg/...}, so the import finds the root's module by name and {@code src}'s is never a
   * candidate (see {@link #testNestedEntriesRootFirstReachThePackage()}). Under a rule naming each
   * script against the most specific entry containing it, both modules are named {@code
   * pkg/sub/mod.py} and the import binds {@code src/pkg/sub/mod.py}'s {@code (4, 4)} (<a
   * href="https://github.com/wala/ML/issues/984">wala/ML#984</a>).
   */
  @Test
  public void testNestedEntriesBindTheFirstEntrysModule() throws Exception {
    assertEquals(
        "Checkouts binding the import to another module than Python",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_collide_proj",
            root -> List.of(root.toFile(), root.resolve("src").toFile()),
            a -> parameterTypes(a, "consume"),
            Set.of(TensorType.of(DType.FLOAT32, 3))));
  }

  /**
   * Under nested PYTHONPATH entries that each hold {@code pkg/sub/mod.py}, the project root then
   * {@code src}, the module {@code import pkg.sub.mod} does not reach, {@code src/pkg/sub/mod.py},
   * is still analyzed: its own call gives {@code consume_shadowed} a {@code (7,)} tensor.
   *
   * <p>On master the two modules have different names, {@code pkg/sub/mod.py} and {@code
   * src/pkg/sub/mod.py}, so this passes without any choice between them being made.
   */
  @Test
  public void testNestedEntriesKeepTheShadowedModule() throws Exception {
    assertEquals(
        "Checkouts losing the shadowed module's own code",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_collide_proj",
            root -> List.of(root.toFile(), root.resolve("src").toFile()),
            a -> parameterTypesInAnyScript(a, "consume_shadowed"),
            Set.of(TensorType.of(DType.FLOAT32, 7))));
  }

  /**
   * Under nested PYTHONPATH entries, the project root then {@code x/src}, a plain {@code import pr}
   * binds the module the nested entry holds, {@code x/src/pr.py}, with its {@code (2, 2)}, not the
   * namespace package {@code pr/} at the root, as Python takes a module from any entry before a
   * namespace portion. The module is named {@code x/src/pr.py}, against the root, so it matches
   * {@code pr.py} only by its path's suffix (<a
   * href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  @Test
  public void testNestedEntryModuleBeforeNamespacePackage() throws Exception {
    assertEquals(
        "Checkouts binding the import to another module than Python",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_suffix_proj",
            root -> List.of(root.toFile(), root.resolve("x/src").toFile()),
            a -> parameterTypes(a, "consume_pr"),
            Set.of(TensorType.of(DType.FLOAT32, 2, 2))));
  }

  /**
   * The same for a module a summary models as a library, {@code glob}: the nested entry's {@code
   * x/src/glob.py} comes before the library, as the PYTHONPATH entries come before the standard
   * library's (<a href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  @Test
  public void testNestedEntryModuleBeforeLibrary() throws Exception {
    assertEquals(
        "Checkouts binding the import to another module than Python",
        List.of(),
        checkoutsGivingOtherThan(
            "nested_suffix_proj",
            root -> List.of(root.toFile(), root.resolve("x/src").toFile()),
            a -> parameterTypes(a, "consume_glob"),
            Set.of(TensorType.of(DType.FLOAT32, 5))));
  }
}
