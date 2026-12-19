package com.ibm.wala.cast.python.loader;

import static com.ibm.wala.cast.python.types.PythonTypes.pythonLoader;
import static com.ibm.wala.cast.python.util.Util.MODULE_INITIALIZATION_ENTITY_NAME;
import static com.ibm.wala.cast.python.util.Util.getNames;
import static com.ibm.wala.cast.python.util.Util.traceImportBinding;
import static java.util.stream.Collectors.toList;

import com.ibm.wala.cast.ir.translator.AstTranslator.AstLexicalInformation;
import com.ibm.wala.cast.ir.translator.AstTranslator.WalkContext;
import com.ibm.wala.cast.ir.translator.TranslatorToIR;
import com.ibm.wala.cast.loader.AstDynamicField;
import com.ibm.wala.cast.loader.AstMethod.DebuggingInformation;
import com.ibm.wala.cast.loader.CAstAbstractModuleLoader;
import com.ibm.wala.cast.python.ir.PythonCAstToIRTranslator;
import com.ibm.wala.cast.python.ir.PythonLanguage;
import com.ibm.wala.cast.python.parser.BaseDependencies;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.tree.CAst;
import com.ibm.wala.cast.tree.CAstEntity;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.CAstQualifier;
import com.ibm.wala.cast.tree.CAstSourcePositionMap;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.tree.CAstType;
import com.ibm.wala.cast.tree.impl.CAstImpl;
import com.ibm.wala.cast.tree.impl.CAstTypeDictionaryImpl;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.cast.util.CAstPattern;
import com.ibm.wala.cast.util.CAstPattern.Segments;
import com.ibm.wala.cfg.AbstractCFG;
import com.ibm.wala.cfg.IBasicBlock;
import com.ibm.wala.classLoader.FileModule;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IClassLoader;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.Language;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.ModuleEntry;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.impl.Util;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ipa.summaries.MethodSummary;
import com.ibm.wala.ipa.summaries.XMLMethodSummaryReader;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAInstructionFactory;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.ClassLoaderReference;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.types.annotations.Annotation;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import java.io.File;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.logging.Logger;
import java.util.stream.Collectors;

@SuppressWarnings("this-escape")
public abstract class PythonLoader extends CAstAbstractModuleLoader {

  private static final Logger LOGGER = Logger.getLogger(PythonLoader.class.getName());

  /**
   * Summary readers whose {@code <class name="..." super="...">} declarations should be
   * materialized as class shells in this loader before source translation. Set by {@link
   * PythonLoaderFactory#makeTheLoader} from the readers the engine registers.
   */
  private List<XMLMethodSummaryReader> summaryClassShellReaders = Collections.emptyList();

  /**
   * Sets the summary readers whose class shells to materialize at {@link #init} time.
   *
   * @param summaryClassShellReaders the readers whose {@code <class super="...">} declarations
   *     should become shells
   */
  public void setSummaryClassShellReaders(List<XMLMethodSummaryReader> summaryClassShellReaders) {
    this.summaryClassShellReaders = summaryClassShellReaders;
  }

  /**
   * The top-level names a library summary models an import of (<a
   * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>).
   */
  private Set<String> libraryImportRoots = Collections.emptySet();

  /**
   * Sets the top-level names a library summary models an import of.
   *
   * @param libraryImportRoots The names, e.g. {@code tensorflow}.
   */
  public void setLibraryImportRoots(Set<String> libraryImportRoots) {
    this.libraryImportRoots = libraryImportRoots;
  }

  /**
   * Returns whether a library summary models an import of the given top-level name. Python's path
   * finder takes a regular package or module found on any path entry over a directory without an
   * initialization module, so an installed library a summary models wins over a project directory
   * of the same name, and the import is the library's (<a
   * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>).
   *
   * @param name The imported top-level name, e.g. {@code tensorflow}.
   * @return {@code true} iff a summary models {@code import()} on {@code L<name>}.
   */
  public boolean modelsLibraryImport(String name) {
    return libraryImportRoots.contains(name);
  }

  /**
   * The file names of the source modules in the analysis scope, collected before translation so
   * cross-module references can be decided order-independently (<a
   * href="https://github.com/wala/ML/issues/691">wala/ML#691</a>).
   */
  private final Set<String> scriptNamesInScope = HashSetFactory.make();

  /**
   * {@inheritDoc}
   *
   * <p>Registers the summary-modeled class shells before translating source, so a source class
   * subclassing a summary-modeled type (e.g. {@code class MyLayer(tf.keras.layers.Layer)}) resolves
   * its base at definition time instead of falling back to {@code object} (wala/ML#118, via
   * wala/WALA#1957).
   */
  @Override
  public void init(List<Module> modules) {
    // Collect every source module's file name BEFORE any body is translated: the translator's
    // plain-`import` binding decision must not depend on whether the imported script happens to
    // have been translated already (wala/ML#691).
    for (Module module : modules) module.getEntries().forEachRemaining(this::collectScriptNames);

    for (XMLMethodSummaryReader summaries : summaryClassShellReaders) {
      Util.addSummaryClassShells(this, summaries);
    }
    super.init(modules);
  }

  /**
   * Collects the file names under the given module entry into {@link #scriptNamesInScope},
   * recursing into nested modules (wala/ML#691).
   *
   * @param entry The module entry to collect from.
   */
  private void collectScriptNames(ModuleEntry entry) {
    if (entry.isModuleFile())
      entry.asModule().getEntries().forEachRemaining(this::collectScriptNames);
    else {
      String name = entry.getName();
      traceImportBinding(
          LOGGER, () -> "Collected script name in scope: " + name + " (wala/ML#691).");
      scriptNamesInScope.add(name);
    }
  }

  /**
   * Returns whether a source module with the given file name is in the analysis scope, regardless
   * of whether it has been translated yet (<a
   * href="https://github.com/wala/ML/issues/691">wala/ML#691</a>). Collected entry names are
   * matched by path suffix, not exact spelling: depending on how the embedding client constructs
   * its modules, entries may carry a project-relative prefix or the absolute filesystem path of the
   * checkout, while the importer always looks up the script-relative name (<a
   * href="https://github.com/wala/ML/issues/687">wala/ML#687</a>).
   *
   * @param fileName The script file name as the importer spells it (e.g. {@code B.py}).
   * @return {@code true} iff a source module whose path ends with that file name is in scope.
   */
  public boolean definesScriptInScope(String fileName) {
    String suffix = "/" + fileName;
    boolean defines =
        scriptNamesInScope.stream().anyMatch(n -> scriptNameMatches(n, fileName, suffix));

    // On a miss, name the collected entries sharing the file name's base name, so a spelling
    // divergence in scope construction is visible from the log alone (wala/ML#687).
    if (!defines) {
      String base = baseName(fileName);

      traceImportBinding(
          LOGGER,
          () ->
              "Script: "
                  + fileName
                  + " is not in scope; near misses: "
                  + scriptNamesInScope.stream()
                      .filter(n -> baseName(n).equals(base))
                      .sorted()
                      .collect(toList())
                  + " (wala/ML#687).");
    }

    return defines;
  }

  /**
   * Returns whether the given collected in-scope entry name denotes the script the importer looks
   * up: either the spellings are identical, or the entry name ends with the looked-up name at a
   * path-component boundary (e.g. entry {@code /home/user/proj/in/B.py} matches lookup {@code B.py}
   * but not {@code AB.py}).
   *
   * @param collectedName An entry name as collected from the analysis scope.
   * @param fileName The script file name as the importer spells it.
   * @return {@code true} iff {@code collectedName} denotes {@code fileName}.
   */
  public static boolean scriptNameMatches(String collectedName, String fileName) {
    return scriptNameMatches(collectedName, fileName, "/" + fileName);
  }

  /**
   * The scan form of {@link #scriptNameMatches(String, String)}, taking the slash-prefixed lookup
   * name so a membership scan over all collected entries allocates it once rather than per entry.
   *
   * @param collectedName An entry name as collected from the analysis scope.
   * @param fileName The script file name as the importer spells it.
   * @param suffix {@code "/" + fileName}, precomputed by the caller.
   * @return {@code true} iff {@code collectedName} denotes {@code fileName}.
   */
  private static boolean scriptNameMatches(String collectedName, String fileName, String suffix) {
    return collectedName.equals(fileName) || collectedName.endsWith(suffix);
  }

  /**
   * Returns the last path component of the given name.
   *
   * @param name A possibly slash-separated name.
   * @return The substring after the last {@code /}, or {@code name} itself if it has none.
   */
  private static String baseName(String name) {
    return name.substring(name.lastIndexOf('/') + 1);
  }

  /**
   * A class shell materialized for a summary-modeled type (wala/WALA#1957, wala/ML#118).
   * Distinguished from source {@link PythonClass}es by type so that machinery serving
   * summary-modeled types (e.g. callable detection in {@code
   * PythonInstanceMethodTrampolineTargetSelector}) can engage for shells without perturbing
   * source-class dispatch, which flows through constructor-wired trampolines instead.
   */
  public static class PythonSummaryShellClass extends PythonClass {

    /**
     * Creates the shell.
     *
     * @param loader the loader to materialize the shell into
     * @param name the shell's type name
     * @param superName the shell's superclass name
     */
    public PythonSummaryShellClass(PythonLoader loader, TypeName name, TypeName superName) {
      loader.super(name, superName, loader, null, Collections.emptySet());
    }
  }

  /**
   * {@inheritDoc}
   *
   * <p>The shell is a {@link PythonSummaryShellClass} rather than the base {@link CoreClass}, so
   * machinery gated on {@link IPythonClass} (and on shell-ness specifically) engages for it, and
   * its default superclass is Python's {@code object} rather than the language root.
   */
  @Override
  public IClass defineSummaryClassShell(TypeName name, TypeName superName) {
    IClass existing = lookupClass(name);
    if (existing != null) {
      return existing;
    }
    TypeName actualSuperName = superName == null ? PythonTypes.object.getName() : superName;
    return new PythonSummaryShellClass(this, name, actualSuperName);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The shell carries the summary's own methods as {@link PythonClass} method references, using
   * the same function-class mapping that {@code PythonAnalysisEngine.addSummaryBypassLogic}'s
   * method-to-function-class transformation applies (a method {@code m} of class {@code C} becomes
   * the function class {@code C/m}, invoked through its {@code fn} selector; the {@code do}/{@code
   * import} names are the same ones that transformation leaves in place). Without them, a shell
   * sharing its {@link TypeName} with a bypass-served class starves {@code IPythonClass}-based
   * callable detection (e.g. {@code PythonInstanceMethodTrampolineTargetSelector}'s {@code
   * isCallable}), which shadows the engine-registered synthetic class and drops dispatch on the
   * summary's instances (wala/ML#106, wala/ML#662).
   */
  @Override
  public IClass defineSummaryClassShell(
      TypeName name, TypeName superName, Collection<MethodSummary> methods) {
    IClass existing = lookupClass(name);
    if (existing != null) {
      return existing;
    }
    PythonClass shell = (PythonClass) defineSummaryClassShell(name, superName);
    for (MethodSummary method : methods) {
      String methodName = method.getMethod().getName().toString();
      // `__init__` is carried like any other method: `addSummaryBypassLogic` registers its
      // function class (wala/ML#683), so a source subclass's synthesized constructor can wire and
      // dispatch the inherited summary initializer.
      if (methodName.equals(PythonTypes.DO_METHOD_NAME) || methodName.equals("import")) {
        continue;
      }
      TypeReference funClsRef =
          TypeReference.findOrCreate(getReference(), name.toString() + "/" + methodName);
      shell.methodTypes.add(MethodReference.findOrCreate(funClsRef, AstMethodReference.fnSelector));
    }
    return shell;
  }

  /**
   * A source-defined function body that mines its call-form decorators' argument names
   * (wala/ML#868, <a href="https://github.com/wala/ML/issues/886">wala/ML#886</a>). Both a
   * top-level function (constructed by {@link #makeCodeBodyType}) and a method ({@link
   * DynamicMethodBody}, a subtype) are this type, so the mining exists in one place and covers
   * every decorated function regardless of scope. Before wala/ML#886 the mining lived only on
   * {@link DynamicMethodBody}, so a decorator on a top-level function was never mined.
   */
  public class PythonCodeBody extends DynamicCodeBody {

    /**
     * The call-form decorators with their mined argument names (wala/ML#868). A parallel channel
     * beside {@link #getAnnotations()} rather than named arguments on the {@link Annotation}s
     * themselves, deliberately: {@link Annotation} equality includes its arguments, so enriching
     * the instances would silently break any consumer matching annotations by {@code
     * Annotation.make(type)} equality (e.g., name-keyed decorator detection) the moment a decorator
     * carries arguments. This channel is additive; the name-only annotations are byte-identical to
     * their pre-wala/ML#868 form.
     */
    private final List<com.ibm.wala.cast.python.util.Util.DecoratorCall> decoratorCalls;

    public PythonCodeBody(
        TypeReference codeName,
        TypeReference parent,
        IClassLoader loader,
        Position sourcePosition,
        CAstEntity entity,
        WalkContext context) {
      super(codeName, parent, loader, sourcePosition, entity, context);
      this.decoratorCalls =
          com.ibm.wala.cast.python.util.Util.getDecoratorCalls(entity.getAnnotations());
    }

    /**
     * Returns the decorators applied to this function with their mined argument names, in
     * declaration order (wala/ML#868). A bare decorator appears with an empty argument list (the
     * front end normalizes bare application to a zero-argument call in the CAst). Note that
     * decoration is not applied in IR at all (the decorator is never invoked and the raw function
     * is bound to its name), so this metadata is the only place a decorator's arguments survive to.
     *
     * @return The decorator applications, empty when there are none.
     */
    public List<com.ibm.wala.cast.python.util.Util.DecoratorCall> getDecoratorCalls() {
      return this.decoratorCalls;
    }
  }

  public class DynamicMethodBody extends PythonCodeBody {
    private final IClass container;

    private final Collection<Annotation> annotations;

    public DynamicMethodBody(
        TypeReference codeName,
        TypeReference parent,
        IClassLoader loader,
        Position sourcePosition,
        CAstEntity entity,
        WalkContext context,
        IClass container) {
      super(codeName, parent, loader, sourcePosition, entity, context);
      this.container = container;

      // fill in the decorators.
      this.annotations =
          getNames(entity.getAnnotations()).stream()
              .map(s -> "L" + s)
              .map(TypeName::findOrCreate)
              .map(tn -> TypeReference.findOrCreate(pythonLoader, tn))
              .map(Annotation::make)
              .collect(toList());
    }

    public IClass getContainer() {
      return container;
    }

    @Override
    public Collection<Annotation> getAnnotations() {
      return this.annotations;
    }
  }

  /**
   * A core class whose fields created on a lookup miss are safe to create and read from several
   * threads at once. WALA's {@code AstDynamicPropertyClass} puts such a field into a plain map, and
   * every miss on a Python class creates it on the root class, so a client looking fields up from
   * parallel threads, such as a consumer checking functions in parallel, broke another thread's
   * enumeration of them with a {@link java.util.ConcurrentModificationException}, or let a resize
   * leave out fields that existed all along. These fields are kept in a concurrent map instead, and
   * WALA's map, which nothing else writes, stays empty.
   *
   * <p>TODO: Remove when the WALA release Ariadne builds on makes {@code AstDynamicPropertyClass}
   * thread-safe (https://github.com/wala/WALA/issues/2083).
   */
  public class PythonCoreClass extends CoreClass {

    /** The fields created on a lookup miss, by name. */
    private final ConcurrentMap<Atom, IField> dynamicFields = new ConcurrentHashMap<>();

    /**
     * Creates a core class.
     *
     * @param name The class's name.
     * @param superName The superclass's name, or {@code null} for the root.
     * @param loader The loader.
     * @param sourcePosition The class's source position, or {@code null}.
     */
    public PythonCoreClass(
        TypeName name,
        TypeName superName,
        IClassLoader loader,
        CAstSourcePositionMap.Position sourcePosition) {
      super(name, superName, loader, sourcePosition);
    }

    @Override
    public IField getField(Atom name) {
      IField field = this.dynamicFields.get(name);
      if (field != null) return field;
      IClass superclass = this.getSuperclass();
      if (superclass != null && (field = superclass.getField(name)) != null) return field;
      return this.dynamicFields.computeIfAbsent(
          name,
          n ->
              new AstDynamicField(
                  this.isStaticField(n), this, n, PythonLoader.this.getLanguage().getRootType()));
    }

    @Override
    public Collection<IField> getDeclaredInstanceFields() {
      Set<IField> fields = HashSetFactory.make(super.getDeclaredInstanceFields());
      for (IField field : this.dynamicFields.values()) if (!field.isStatic()) fields.add(field);
      return fields;
    }

    @Override
    public Collection<IField> getDeclaredStaticFields() {
      Set<IField> fields = HashSetFactory.make(super.getDeclaredStaticFields());
      for (IField field : this.dynamicFields.values()) if (field.isStatic()) fields.add(field);
      return fields;
    }
  }

  public class PythonClass extends PythonCoreClass implements IPythonClass {
    /**
     * Insertion-ordered so declared fields keep declaration order for positional {@code
     * NamedTuple}/dataclass construction (<a
     * href="https://github.com/wala/ML/issues/579">wala/ML#579</a>).
     */
    Set<IField> staticFields = new java.util.LinkedHashSet<>();

    /**
     * The class-body attributes whose assigned value Python transforms when read through an
     * instance: a function, which binds to the instance as a method, or a descriptor such as a
     * property, which reads as its getter's value. The assignment alone cannot say which an
     * expression naming a value is, so any such expression counts.
     */
    private final Set<Atom> boundOnRead = HashSetFactory.make();

    /** The names of the fields the class body declares with an annotation, in declaration order. */
    private final Set<Atom> annotatedFieldNames = new LinkedHashSet<>();

    /**
     * The names of the fields the class body declares with an annotation ({@link
     * PythonLoader#ANNOTATED}), in declaration order: the names of the class's {@code
     * __annotations__}.
     *
     * @return The names.
     */
    public Collection<Atom> getAnnotatedFieldNames() {
      return Collections.unmodifiableSet(this.annotatedFieldNames);
    }

    /**
     * Whether a class-body attribute's value is transformed when read through an instance, so the
     * instance's attribute is not the class body's value.
     *
     * @param name The attribute.
     * @return {@code true} iff the class body assigns the attribute a function, a name or attribute
     *     that may be one, or a descriptor.
     */
    public boolean bindsOnRead(Atom name) {
      return this.boundOnRead.contains(name);
    }

    Set<MethodReference> methodTypes = HashSetFactory.make();
    private java.util.Set<TypeReference> innerTypes = HashSetFactory.make();
    Set<String> missingTypeNames;

    /** The bases as declared, in order; see {@link IPythonClass#getBaseTypeNames()}. */
    private final java.util.List<TypeName> baseNames;

    /** The bases that resolve to no class; see {@link IPythonClass#getUnresolvedBaseNames()}. */
    private final Set<String> unresolvedBaseNames;

    public PythonClass(
        TypeName name,
        TypeName superName,
        IClassLoader loader,
        Position sourcePosition,
        Set<CAstType> missingTypes) {
      this(
          name,
          superName,
          loader,
          sourcePosition,
          missingTypes,
          superName == null
              ? java.util.Collections.emptyList()
              : java.util.Collections.singletonList(superName),
          java.util.Collections.emptySet());
    }

    public PythonClass(
        TypeName name,
        TypeName superName,
        IClassLoader loader,
        Position sourcePosition,
        Set<CAstType> missingTypes,
        java.util.List<TypeName> baseNames,
        Set<String> unresolvedBaseNames) {
      super(name, superName, loader, sourcePosition);
      this.baseNames = java.util.List.copyOf(baseNames);
      this.unresolvedBaseNames = Set.copyOf(unresolvedBaseNames);
      missingTypeNames = missingTypes.stream().map(t -> t.getName()).collect(Collectors.toSet());
      if (name.toString().lastIndexOf('/') > 0) {
        String maybeOuterName = name.toString().substring(0, name.toString().lastIndexOf('/'));
        TypeName maybeOuter = TypeName.findOrCreate(maybeOuterName);
        if (types.containsKey(maybeOuter)) {
          IClass cls = types.get(maybeOuter);
          if (cls instanceof PythonClass) {
            ((PythonClass) cls).innerTypes.add(this.getReference());
          }
        }
      }
    }

    public Set<String> getMissingTypeNames() {
      return missingTypeNames;
    }

    @Override
    public Set<String> getUnresolvedBaseNames() {
      return unresolvedBaseNames;
    }

    @Override
    public Collection<IField> getDeclaredStaticFields() {
      return staticFields;
    }

    public Collection<MethodReference> getMethodReferences() {
      return methodTypes;
    }

    public Collection<TypeReference> getInnerReferences() {
      return innerTypes;
    }

    @Override
    public java.util.List<TypeName> getBaseTypeNames() {
      return baseNames;
    }
  }

  protected final CAstTypeDictionaryImpl<String> typeDictionary =
      new CAstTypeDictionaryImpl<String>();
  private final CAst Ast = new CAstImpl();
  protected final CAstPattern sliceAssign =
      CAstPattern.parse("<top>ASSIGN(CALL(VAR(\"slice\"),<args>**),<value>*)");

  @Override
  public ClassLoaderReference getReference() {
    return PythonTypes.pythonLoader;
  }

  @Override
  public Language getLanguage() {
    return PythonLanguage.Python;
  }

  @Override
  public SSAInstructionFactory getInstructionFactory() {
    return getLanguage().instructionFactory();
  }

  protected final CAstPattern sliceAssignOp =
      CAstPattern.parse("<top>ASSIGN_POST_OP(CALL(VAR(\"slice\"),<args>**),<value>*,<op>*)");
  final PythonCoreClass Root = new PythonCoreClass(PythonTypes.rootTypeName, null, this, null);
  final PythonCoreClass Exception =
      new PythonCoreClass(
          PythonTypes.Exception.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass BaseException =
      new PythonCoreClass(
          PythonTypes.BaseException.getName(), PythonTypes.Exception.getName(), this, null);

  protected CAstNode rewriteSubscriptAssign(Segments s) {
    int i = 0;
    CAstNode[] args = new CAstNode[s.getMultiple("args").size() + 1];
    for (CAstNode arg : s.getMultiple("args")) {
      args[i++] = arg;
    }
    args[i++] = s.getSingle("value");

    return Ast.makeNode(CAstNode.CALL, Ast.makeNode(CAstNode.VAR, Ast.makeConstant("slice")), args);
  }

  protected CAstNode rewriteSubscriptAssignOp(Segments s) {
    int i = 0;
    CAstNode[] args = new CAstNode[s.getMultiple("args").size() + 1];
    for (CAstNode arg : s.getMultiple("args")) {
      args[i++] = arg;
    }
    args[i++] = s.getSingle("value");

    return Ast.makeNode(CAstNode.CALL, Ast.makeNode(CAstNode.VAR, Ast.makeConstant("slice")), args);
  }

  /** The translator of the current {@link #init(List)}, kept for the deferred translations. */
  private TranslatorToIR translator;

  /** Each top-level entity's module entry, kept for the deferred translations. */
  private final Map<CAstEntity, ModuleEntry> entryOf = HashMapFactory.make();

  /** Each top-level entity's script name, as the parser spelled it. */
  private final Map<CAstEntity, String> scriptOf = HashMapFactory.make();

  /** The top-level entities each top-level entity takes a class base from (wala/ML#944). */
  private final Map<CAstEntity, Set<CAstEntity>> baseDependencies = HashMapFactory.make();

  /** The top-level entities translated so far. */
  private final Set<CAstEntity> translated = HashSetFactory.make();

  /** The top-level entities deferred because a base's module had not been translated yet. */
  private final List<CAstEntity> deferred = new ArrayList<>();

  /**
   * Creates the translator for this analysis. Subclasses override this rather than {@link
   * #initTranslator}, which also records the base dependencies the translation order needs.
   *
   * @return The translator.
   */
  protected TranslatorToIR makeTranslator() {
    return new PythonCAstToIRTranslator(this);
  }

  @Override
  protected final TranslatorToIR initTranslator(
      Set<Pair<CAstEntity, ModuleEntry>> topLevelEntities) {
    this.translator = makeTranslator();
    // Per-analysis state: a loader reused for a second analysis must not carry the first one's
    // translated set, or a module would translate before its base's module was.
    entryOf.clear();
    scriptOf.clear();
    baseDependencies.clear();
    translated.clear();
    deferred.clear();
    // Every module is parsed by now. Resolve each script's recorded base dependencies to the
    // top-level entities in this analysis, so translation can put a base's module before the
    // module of the class that extends it (wala/ML#944).
    Map<String, Set<String>> recorded = BaseDependencies.get(typeDictionary);
    Map<String, CAstEntity> byScript = HashMapFactory.make();
    for (Pair<CAstEntity, ModuleEntry> p : topLevelEntities) {
      entryOf.put(p.fst, p.snd);
      String script = scriptNameOf(p.snd);
      scriptOf.put(p.fst, script);
      byScript.put(script, p.fst);
    }
    Map<String, Set<String>> classes = BaseDependencies.getClasses(typeDictionary);
    for (Pair<CAstEntity, ModuleEntry> p : topLevelEntities) {
      for (String module : recorded.getOrDefault(scriptOf.get(p.fst), Collections.emptySet()))
        addModuleDependency(p.fst, module, byScript);
      // A base recorded as its class depends on the script that defines the class, followed
      // through package re-exports, rather than on the package that re-exports it: when the package
      // and the defining module import each other, ordering by the package lets the defining module
      // come after the subclass's (wala/ML#1400). A class that resolves to no script in scope falls
      // back to its module.
      for (String qualified : classes.getOrDefault(scriptOf.get(p.fst), Collections.emptySet())) {
        String defining = BaseDependencies.resolve(typeDictionary, qualified);
        CAstEntity target = defining == null ? null : byScript.get(defining);
        if (target != null) {
          if (target != p.fst)
            baseDependencies.computeIfAbsent(p.fst, k -> HashSetFactory.make()).add(target);
        } else
          addModuleDependency(p.fst, qualified.substring(0, qualified.lastIndexOf('.')), byScript);
      }
    }
    return translator;
  }

  /**
   * Records that an entity takes a class base from a module: every script in scope that is the
   * module, {@code m.py}, or the package whose initialization module holds its classes and
   * re-exports, {@code m/__init__.py} (wala/ML#1042).
   *
   * @param entity The entity whose class takes the base.
   * @param module The dotted module path.
   * @param byScript The top-level entities in scope, by script name.
   */
  private void addModuleDependency(
      CAstEntity entity, String module, Map<String, CAstEntity> byScript) {
    String path = module.replace('.', '/');
    String plain = path + ".py";
    String init = path + "/" + MODULE_INITIALIZATION_ENTITY_NAME + ".py";
    for (Map.Entry<String, CAstEntity> e : byScript.entrySet())
      if ((scriptNameMatches(e.getKey(), plain) || scriptNameMatches(e.getKey(), init))
          && e.getValue() != entity)
        baseDependencies.computeIfAbsent(entity, k -> HashSetFactory.make()).add(e.getValue());
  }

  /**
   * The script name the parser records a module entry under: a file module's class name, else its
   * name, mirroring the parser's own spelling.
   */
  private static String scriptNameOf(ModuleEntry entry) {
    if (entry instanceof FileModule) return entry.getClassName();
    return entry.getName();
  }

  /**
   * Translates an entity now only if every module one of its classes takes a base from has been
   * translated already; otherwise defers it to {@link #finishTranslation()}, which translates the
   * deferred entities once their bases' modules are done (wala/ML#944). A cycle of base
   * dependencies, which module-level Python cannot execute, falls back to the given order.
   */
  @Override
  protected boolean shouldTranslate(CAstEntity entity) {
    if (!entryOf.containsKey(entity)) return true;
    for (CAstEntity dependency : baseDependencies.getOrDefault(entity, Collections.emptySet()))
      if (!translated.contains(dependency)) {
        deferred.add(entity);
        return false;
      }
    translated.add(entity);
    return true;
  }

  @Override
  protected void finishTranslation() {
    // Translate the deferred entities as their dependencies complete. A pass that makes no progress
    // has a dependency cycle among the pending entities: the first of them, in the given order,
    // that
    // lies on a cycle is translated, which breaks it, and the rest keep their dependency order, so
    // an entity merely waiting behind a cycle is not translated before its own bases' modules
    // (wala/ML#1042).
    List<CAstEntity> pending = new ArrayList<>(deferred);
    deferred.clear();
    while (!pending.isEmpty()) {
      boolean progress = false;
      for (Iterator<CAstEntity> it = pending.iterator(); it.hasNext(); ) {
        CAstEntity entity = it.next();
        boolean ready = true;
        for (CAstEntity dependency : baseDependencies.getOrDefault(entity, Collections.emptySet()))
          if (!translated.contains(dependency) && pending.contains(dependency)) ready = false;
        if (ready) {
          translator.translate(entity, entryOf.get(entity));
          translated.add(entity);
          it.remove();
          progress = true;
        }
      }
      if (!progress) {
        CAstEntity breaker = pending.get(0);
        for (CAstEntity entity : pending)
          if (onPendingCycle(entity, pending)) {
            breaker = entity;
            break;
          }
        translator.translate(breaker, entryOf.get(breaker));
        translated.add(breaker);
        pending.remove(breaker);
      }
    }
    super.finishTranslation();
  }

  /**
   * Whether an entity lies on a cycle of base dependencies among the pending, untranslated
   * entities: some chain of its pending dependencies leads back to it.
   *
   * @param entity The entity.
   * @param pending The entities not yet translated.
   * @return {@code true} iff the entity reaches itself through pending dependencies.
   */
  private boolean onPendingCycle(CAstEntity entity, List<CAstEntity> pending) {
    Set<CAstEntity> seen = HashSetFactory.make();
    List<CAstEntity> work = new ArrayList<>();
    work.add(entity);
    while (!work.isEmpty()) {
      CAstEntity next = work.remove(work.size() - 1);
      for (CAstEntity dependency : baseDependencies.getOrDefault(next, Collections.emptySet())) {
        if (translated.contains(dependency) || !pending.contains(dependency)) continue;
        if (dependency == entity) return true;
        if (seen.add(dependency)) work.add(dependency);
      }
    }
    return false;
  }

  final PythonCoreClass CodeBody =
      new PythonCoreClass(PythonTypes.CodeBody.getName(), PythonTypes.rootTypeName, this, null);
  final PythonCoreClass lambda =
      new PythonCoreClass(PythonTypes.lambda.getName(), PythonTypes.CodeBody.getName(), this, null);
  final PythonCoreClass filter =
      new PythonCoreClass(PythonTypes.filter.getName(), PythonTypes.CodeBody.getName(), this, null);
  final PythonCoreClass comprehension =
      new PythonCoreClass(
          PythonTypes.comprehension.getName(), PythonTypes.CodeBody.getName(), this, null);
  final PythonCoreClass object =
      new PythonCoreClass(PythonTypes.object.getName(), PythonTypes.rootTypeName, this, null);
  final PythonCoreClass list =
      new PythonCoreClass(PythonTypes.list.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass set =
      new PythonCoreClass(PythonTypes.set.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass dict =
      new PythonCoreClass(PythonTypes.dict.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass tuple =
      new PythonCoreClass(PythonTypes.tuple.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass slice =
      new PythonCoreClass(PythonTypes.slice.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass string =
      new PythonCoreClass(PythonTypes.string.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass intClass =
      new PythonCoreClass(
          PythonTypes.PYTHON_INT.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass floatClass =
      new PythonCoreClass(
          PythonTypes.PYTHON_FLOAT.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass boolClass =
      new PythonCoreClass(
          PythonTypes.PYTHON_BOOL.getName(), PythonTypes.PYTHON_INT.getName(), this, null);
  final PythonCoreClass trampoline =
      new PythonCoreClass(
          PythonTypes.trampoline.getName(), PythonTypes.CodeBody.getName(), this, null);
  final PythonCoreClass superfun =
      new PythonCoreClass(
          PythonTypes.superfun.getName(), PythonTypes.CodeBody.getName(), this, null);
  final PythonCoreClass iterator =
      new PythonCoreClass(PythonTypes.iterator.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass file =
      new PythonCoreClass(PythonTypes.file.getName(), PythonTypes.object.getName(), this, null);
  final PythonCoreClass clickDefault =
      new PythonCoreClass(PythonTypes.clickDefault.getName(), PythonTypes.rootTypeName, this, null);
  final PythonCoreClass clickDefaultString =
      new PythonCoreClass(
          PythonTypes.clickDefaultString.getName(), PythonTypes.string.getName(), this, null);
  final PythonCoreClass unknownValue =
      new PythonCoreClass(PythonTypes.unknownValue.getName(), PythonTypes.rootTypeName, this, null);

  /**
   * The <a href="https://docs.python.org/3/using/cmdline.html#envvar-PYTHONPATH">PYTHONPATH</a> to
   * use in the analysis.
   *
   * @apiNote PYTHONPATH is currently only supported for Python 3.
   * @see https://docs.python.org/3/tutorial/modules.html#the-module-search-path.
   */
  protected List<File> pythonPath;

  public PythonLoader(IClassHierarchy cha, IClassLoader parent) {
    super(cha, parent);
  }

  public PythonLoader(IClassHierarchy cha, IClassLoader parent, List<File> pythonPath) {
    super(cha, parent);
    this.pythonPath = pythonPath;
  }

  public PythonLoader(IClassHierarchy cha) {
    super(cha);
  }

  public PythonLoader(IClassHierarchy cha, List<File> pythonPath) {
    super(cha);
    this.pythonPath = pythonPath;
  }

  public IClass makeMethodBodyType(
      String name,
      TypeReference P,
      CAstSourcePositionMap.Position sourcePosition,
      CAstEntity entity,
      WalkContext context,
      IClass container) {
    return new DynamicMethodBody(
        TypeReference.findOrCreate(PythonTypes.pythonLoader, TypeName.string2TypeName(name)),
        P,
        this,
        sourcePosition,
        entity,
        context,
        container);
  }

  public IClass makeCodeBodyType(
      String name,
      TypeReference P,
      CAstSourcePositionMap.Position sourcePosition,
      CAstEntity entity,
      WalkContext context) {
    return new PythonCodeBody(
        TypeReference.findOrCreate(PythonTypes.pythonLoader, TypeName.string2TypeName(name)),
        P,
        this,
        sourcePosition,
        entity,
        context);
  }

  public IClass defineFunctionType(
      String name, CAstSourcePositionMap.Position pos, CAstEntity entity, WalkContext context) {
    CAstType st = entity.getType().getSupertypes().iterator().next();
    return makeCodeBodyType(
        name,
        lookupClass(TypeName.findOrCreate("L" + st.getName())).getReference(),
        pos,
        entity,
        context);
  }

  public IClass defineMethodType(
      String name,
      CAstSourcePositionMap.Position pos,
      CAstEntity entity,
      TypeName typeName,
      WalkContext context) {
    PythonClass self = (PythonClass) types.get(typeName);

    IClass fun = makeMethodBodyType(name, PythonTypes.CodeBody, pos, entity, context, self);

    assert types.containsKey(typeName);

    // Includes static methods.
    MethodReference me =
        MethodReference.findOrCreate(
            fun.getReference(),
            Atom.findOrCreateUnicodeAtom(entity.getType().getName()),
            AstMethodReference.fnDesc);
    self.methodTypes.add(me);

    return fun;
  }

  public IMethod defineCodeBodyCode(
      String clsName,
      AbstractCFG<?, ?> cfg,
      SymbolTable symtab,
      boolean hasCatchBlock,
      Map<IBasicBlock<SSAInstruction>, Set<TypeReference>> caughtTypes,
      boolean hasMonitorOp,
      AstLexicalInformation lexicalInfo,
      DebuggingInformation debugInfo,
      int defaultArgs,
      int trailingNonDefaultableArgs,
      int varargsParameter,
      int keywordsParameter) {
    DynamicCodeBody C = (DynamicCodeBody) lookupClass(clsName, cha);
    assert C != null : clsName;
    return C.setCodeBody(
        makeCodeBodyCode(
            cfg,
            symtab,
            hasCatchBlock,
            caughtTypes,
            hasMonitorOp,
            lexicalInfo,
            debugInfo,
            C,
            defaultArgs,
            trailingNonDefaultableArgs,
            varargsParameter,
            keywordsParameter));
  }

  public DynamicMethodObject makeCodeBodyCode(
      AbstractCFG<?, ?> cfg,
      SymbolTable symtab,
      boolean hasCatchBlock,
      Map<IBasicBlock<SSAInstruction>, Set<TypeReference>> caughtTypes,
      boolean hasMonitorOp,
      AstLexicalInformation lexicalInfo,
      DebuggingInformation debugInfo,
      IClass C,
      int defaultArgs,
      int trailingNonDefaultableArgs,
      int varargsParameter,
      int keywordsParameter) {
    return new PythonCodeBodyMethod(
        C,
        cfg,
        symtab,
        hasCatchBlock,
        caughtTypes,
        hasMonitorOp,
        lexicalInfo,
        debugInfo,
        defaultArgs,
        trailingNonDefaultableArgs,
        varargsParameter,
        keywordsParameter);
  }

  /**
   * A source-defined function's method, carrying the two counts that locate its defaulted parameter
   * range: how many parameters have defaults, and how many trailing formals cannot take one. It is
   * a named class rather than an anonymous subclass because the second count is read back through
   * {@link StarFormalDeclaration}, which an anonymous subclass cannot declare. It is an inner class
   * because {@code DynamicMethodObject} is itself one (wala/ML#843).
   */
  public class PythonCodeBodyMethod extends DynamicMethodObject implements StarFormalDeclaration {

    private final int defaultArgs;

    private final int trailingNonDefaultableArgs;

    private final int varargsParameter;

    private final int keywordsParameter;

    public PythonCodeBodyMethod(
        IClass C,
        AbstractCFG<?, ?> cfg,
        SymbolTable symtab,
        boolean hasCatchBlock,
        Map<IBasicBlock<SSAInstruction>, Set<TypeReference>> caughtTypes,
        boolean hasMonitorOp,
        AstLexicalInformation lexicalInfo,
        DebuggingInformation debugInfo,
        int defaultArgs,
        int trailingNonDefaultableArgs,
        int varargsParameter,
        int keywordsParameter) {
      super(
          C,
          Collections.emptySet(),
          cfg,
          symtab,
          hasCatchBlock,
          caughtTypes,
          hasMonitorOp,
          lexicalInfo,
          debugInfo);
      this.defaultArgs = defaultArgs;
      this.trailingNonDefaultableArgs = trailingNonDefaultableArgs;
      this.varargsParameter = varargsParameter;
      this.keywordsParameter = keywordsParameter;
    }

    @Override
    public int getNumberOfDefaultParameters() {
      return this.defaultArgs;
    }

    @Override
    public int getNumberOfTrailingNonDefaultableParameters() {
      return this.trailingNonDefaultableArgs;
    }

    @Override
    public int getVarargsParameter() {
      return this.varargsParameter;
    }

    @Override
    public int getKeywordsParameter() {
      return this.keywordsParameter;
    }
  }

  public void defineType(
      TypeName cls, TypeName parent, Position sourcePosition, Set<CAstType> missingTypes) {
    types.put(cls, new PythonClass(cls, parent, this, sourcePosition, missingTypes));
  }

  /**
   * Defines a class recording every base it declares, in order, beside the one superclass the class
   * model keeps (wala/ML#1006).
   *
   * @param cls The class.
   * @param parent Its recorded superclass.
   * @param sourcePosition Its position.
   * @param missingTypes Its bases the unit does not define.
   * @param bases Its bases as declared, resolved to classes of this unit or summary shells.
   * @param unresolvedBases The names of its bases that resolve to neither (wala/ML#1255).
   */
  public void defineType(
      TypeName cls,
      TypeName parent,
      Position sourcePosition,
      Set<CAstType> missingTypes,
      java.util.List<TypeName> bases,
      Set<String> unresolvedBases) {
    types.put(
        cls,
        new PythonClass(cls, parent, this, sourcePosition, missingTypes, bases, unresolvedBases));
  }

  /** The callables whose result Python transforms on a read through an instance. */
  private static final Set<String> DESCRIPTOR_FACTORIES =
      Set.of(
          "property",
          "staticmethod",
          "classmethod",
          "cached_property",
          "partialmethod",
          "function",
          "setter",
          "getter",
          "deleter");

  /**
   * Whether a class-body attribute's assigned expression may be a value Python transforms when read
   * through an instance: a lambda; a name or an attribute, which may denote a function; or a call
   * making a descriptor, such as {@code property(...)}, {@code prop.setter(...)} or {@code
   * tf.function(f)}, whose result binds to the instance as {@code f} would. An instance of a class
   * the program defines with its own {@code __get__} is a descriptor too, which the assignment
   * cannot show, so its raw value is bound.
   *
   * @param value The assigned expression, or {@code null} for an annotation alone.
   * @return {@code true} iff the value may bind or be a descriptor.
   */
  private static boolean bindsOnRead(CAstNode value) {
    if (value == null) return false;
    switch (value.getKind()) {
      case CAstNode.FUNCTION_EXPR:
      case CAstNode.VAR:
      case CAstNode.OBJECT_REF:
        return true;
      case CAstNode.CALL:
        {
          CAstNode callee = value.getChild(0);
          CAstNode name =
              callee.getKind() == CAstNode.VAR
                  ? callee.getChild(0)
                  : callee.getKind() == CAstNode.OBJECT_REF ? callee.getChild(1) : null;
          return name != null
              && name.getValue() instanceof String n
              && DESCRIPTOR_FACTORIES.contains(n);
        }
      default:
        return false;
    }
  }

  /**
   * The qualifier of a class-body field an annotation declares, as {@code x: int} or {@code x: int
   * = 0} does (PEP 526): Python records its name in the class's {@code __annotations__}, in
   * declaration order, whether or not the declaration assigns it a value, and a class's generated
   * constructor, as a dataclass's is, takes these fields as its parameters (wala/ML#1524).
   */
  public static final CAstQualifier ANNOTATED = new CAstQualifier("annotated");

  public void defineField(TypeName cls, CAstEntity field) {
    assert types.containsKey(cls);
    if (bindsOnRead(field.getAST()))
      ((PythonClass) types.get(cls)).boundOnRead.add(Atom.findOrCreateUnicodeAtom(field.getName()));

    if (field.getQualifiers().contains(ANNOTATED))
      ((PythonClass) types.get(cls))
          .annotatedFieldNames.add(Atom.findOrCreateUnicodeAtom(field.getName()));
    ((PythonClass) types.get(cls))
        .staticFields.add(
            new IField() {
              @Override
              public String toString() {
                return "field:" + getName();
              }

              @Override
              public IClass getDeclaringClass() {
                return types.get(cls);
              }

              @Override
              public Atom getName() {
                return Atom.findOrCreateUnicodeAtom(field.getName());
              }

              @Override
              public Collection<Annotation> getAnnotations() {
                return Collections.emptySet();
              }

              @Override
              public IClassHierarchy getClassHierarchy() {
                return cha;
              }

              @Override
              public TypeReference getFieldTypeReference() {
                return PythonTypes.Root;
              }

              @Override
              public FieldReference getReference() {
                return FieldReference.findOrCreate(
                    getDeclaringClass().getReference(), getName(), getFieldTypeReference());
              }

              @Override
              public boolean isFinal() {
                return false;
              }

              @Override
              public boolean isPrivate() {
                return false;
              }

              @Override
              public boolean isProtected() {
                return false;
              }

              @Override
              public boolean isPublic() {
                return true;
              }

              @Override
              public boolean isStatic() {
                return true;
              }

              @Override
              public boolean isVolatile() {
                return false;
              }
            });
  }

  /**
   * Return this {@link PythonLoader}'s {@link IClassHierarchy}.
   *
   * @return this {@link PythonLoader}'s {@link IClassHierarchy}.
   */
  public IClassHierarchy getClassHierarchy() {
    return this.cha;
  }

  /**
   * Gets the <a
   * href="https://docs.python.org/3/using/cmdline.html#envvar-PYTHONPATH">PYTHONPATH</a> to use in
   * the analysis.
   *
   * @apiNote PYTHONPATH is currently only supported for Python 3.
   * @see https://docs.python.org/3/tutorial/modules.html#the-module-search-path.
   */
  public List<File> getPythonPath() {
    return pythonPath;
  }
}
