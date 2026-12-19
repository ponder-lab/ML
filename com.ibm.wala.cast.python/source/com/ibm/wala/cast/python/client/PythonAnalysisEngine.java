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
package com.ibm.wala.cast.python.client;

import static com.ibm.wala.cast.python.types.PythonTypes.CALLABLE_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.CALLABLE_METHOD_NAME_FOR_KERAS_MODELS;
import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.INIT_METHOD_NAME;
import static java.util.Collections.emptyList;
import static java.util.logging.Level.SEVERE;

import com.ibm.wala.cast.ipa.callgraph.AstCFAPointerKeys;
import com.ibm.wala.cast.ipa.callgraph.AstContextInsensitiveSSAContextInterpreter;
import com.ibm.wala.cast.ir.ssa.AstIRFactory;
import com.ibm.wala.cast.loader.AstDynamicField;
import com.ibm.wala.cast.python.ipa.callgraph.BareDecoratorTargetSelector;
import com.ibm.wala.cast.python.ipa.callgraph.ForwardingCallStringSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonClassMethodTrampolineTargetSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonConstructorTargetSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonInstanceKeys;
import com.ibm.wala.cast.python.ipa.callgraph.PythonInstanceMethodTrampolineTargetSelector;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ipa.callgraph.PythonScopeMappingInstanceKeys;
import com.ibm.wala.cast.python.ipa.callgraph.TrampolineReceiverContextSelector;
import com.ibm.wala.cast.python.ipa.summaries.BuiltinFunctions;
import com.ibm.wala.cast.python.ipa.summaries.PythonBypassMethodTargetSelector;
import com.ibm.wala.cast.python.ipa.summaries.PythonComprehensionTrampolines;
import com.ibm.wala.cast.python.ipa.summaries.PythonInstanceMethodTrampoline;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummarizedFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummary;
import com.ibm.wala.cast.python.ipa.summaries.PythonSuper;
import com.ibm.wala.cast.python.ipa.summaries.SummaryExactPositions;
import com.ibm.wala.cast.python.ipa.summaries.SummaryKeywordCalls;
import com.ibm.wala.cast.python.ir.PythonLanguage;
import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.loader.PythonLoaderFactory;
import com.ibm.wala.cast.python.loader.ScriptOutsidePythonPathException;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.cast.util.Util;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IClassLoader;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.classLoader.SyntheticClass;
import com.ibm.wala.client.AbstractAnalysisEngine;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.AnalysisCacheImpl;
import com.ibm.wala.ipa.callgraph.AnalysisOptions;
import com.ibm.wala.ipa.callgraph.AnalysisScope;
import com.ibm.wala.ipa.callgraph.ClassTargetSelector;
import com.ibm.wala.ipa.callgraph.Entrypoint;
import com.ibm.wala.ipa.callgraph.IAnalysisCacheView;
import com.ibm.wala.ipa.callgraph.MethodTargetSelector;
import com.ibm.wala.ipa.callgraph.impl.ClassHierarchyClassTargetSelector;
import com.ibm.wala.ipa.callgraph.impl.ClassHierarchyMethodTargetSelector;
import com.ibm.wala.ipa.callgraph.impl.ContextInsensitiveSelector;
import com.ibm.wala.ipa.callgraph.impl.DefaultEntrypoint;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ipa.callgraph.propagation.cfa.ZeroXInstanceKeys;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ipa.cha.SeqClassHierarchyFactory;
import com.ibm.wala.ipa.summaries.BypassClassTargetSelector;
import com.ibm.wala.ipa.summaries.BypassSyntheticClassLoader;
import com.ibm.wala.ipa.summaries.MethodSummary;
import com.ibm.wala.ipa.summaries.XMLMethodSummaryReader;
import com.ibm.wala.shrike.shrikeBT.Constants;
import com.ibm.wala.ssa.IRFactory;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAInstructionFactory;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAOptions;
import com.ibm.wala.ssa.SSAOptions.DefaultValues;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.ClassLoaderReference;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.Selector;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.CancelException;
import com.ibm.wala.util.WalaException;
import com.ibm.wala.util.WalaRuntimeException;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Level;
import java.util.logging.Logger;

public abstract class PythonAnalysisEngine<T>
    extends AbstractAnalysisEngine<InstanceKey, PythonSSAPropagationCallGraphBuilder, T> {

  private static final Logger logger = Logger.getLogger(PythonAnalysisEngine.class.getName());

  /** Library summaries to load. */
  private static final String[] LIBRARIES =
      new String[] {
        "flask.xml",
        "pandas.xml",
        "functools.xml",
        "pytest.xml",
        "click.xml",
        "abseil.xml",
        "fire.xml",
        "copy.xml",
        "collections.xml",
        "tqdm.xml",
        "time.xml",
        "random.xml",
        "cv2.xml",
        "glob.xml"
      };

  protected PythonSSAPropagationCallGraphBuilder builder;

  static {
    try {
      @SuppressWarnings("unchecked")
      Class<PythonLoaderFactory> j4 =
          (Class<PythonLoaderFactory>)
              Class.forName("com.ibm.wala.cast.python.loader.JepPythonLoaderFactory");
      PythonAnalysisEngine.setLoaderFactory(j4);
    } catch (UnsatisfiedLinkError | ClassNotFoundException e2) {
      try {
        @SuppressWarnings("unchecked")
        Class<? extends PythonLoaderFactory> j3 =
            (Class<? extends PythonLoaderFactory>)
                Class.forName("com.ibm.wala.cast.python.loader.Python3LoaderFactory");
        PythonAnalysisEngine.setLoaderFactory(j3);
      } catch (ClassNotFoundException e) {
        try {
          @SuppressWarnings("unchecked")
          Class<? extends PythonLoaderFactory> j2 =
              (Class<? extends PythonLoaderFactory>)
                  Class.forName("com.ibm.wala.cast.python.loader.Python2LoaderFactory");
          PythonAnalysisEngine.setLoaderFactory(j2);
        } catch (ClassNotFoundException e1) {
          assert false : e.getMessage() + ", then " + e1.getMessage();
        }
      }
    }
  }

  private static Class<? extends PythonLoaderFactory> loaders;

  public static void setLoaderFactory(Class<? extends PythonLoaderFactory> lf) {
    assert loaders == null;
    loaders = lf;
  }

  protected PythonLoaderFactory loader;

  private final IRFactory<IMethod> irs = AstIRFactory.makeDefaultFactory();

  public PythonAnalysisEngine(List<File> pythonPath) {
    PythonLoaderFactory f;
    try {
      f = loaders.getConstructor(java.util.List.class).newInstance(pythonPath);
    } catch (InstantiationException
        | IllegalAccessException
        | InvocationTargetException
        | NoSuchMethodException e) {
      f = null;
      assert false : e.getMessage();
    }
    loader = f;
  }

  public PythonAnalysisEngine() {
    this(emptyList());
  }

  @Override
  public void buildAnalysisScope() throws IOException {
    scope =
        new AnalysisScope(Collections.singleton(PythonLanguage.Python)) {
          {
            loadersByName.put(PythonTypes.pythonLoaderName, PythonTypes.pythonLoader);
            loadersByName.put(
                SYNTHETIC,
                new ClassLoaderReference(
                    SYNTHETIC, PythonLanguage.Python.getName(), PythonTypes.pythonLoader));
          }
        };

    for (Module o : moduleFiles) {
      scope.addToScope(PythonTypes.pythonLoader, o);
    }
  }

  /**
   * The summary XMLs whose {@code <class name="..." super="...">} declarations should be
   * materialized as class shells in the Python loader before source translation, so a source class
   * subclassing a summary-modeled type resolves its base at definition time instead of falling back
   * to {@code object} (wala/ML#118). Subclasses override this to name the summaries they ship that
   * declare shells (e.g. {@code tensorflow.xml}); the default is empty.
   *
   * @return the summary XML resource names declaring class shells
   */
  protected Collection<String> getSummaryClassShellSummaries() {
    return Collections.emptyList();
  }

  /**
   * The type names of the packages of the layer libraries, whose summaries declare the layer bases
   * and the layers' {@code __call__} and {@code call} methods (see {@link
   * PythonSSAPropagationCallGraphBuilder#setLayerLibraries}). Subclasses that model such a library
   * name its package; the default is empty.
   *
   * @return The type names of the packages.
   */
  protected Set<String> getLayerLibraries() {
    return Collections.emptySet();
  }

  /**
   * The library summary XMLs this engine loads in {@link #addBypassLogic}, read before source
   * translation for the top-level names they model an import of, so a project directory of such a
   * name without an initialization module is not bound as a namespace package in the library's
   * place (<a href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>). Subclasses that load
   * summaries of their own add them.
   *
   * @return the summary XML resource names
   */
  protected Collection<String> getLibrarySummaries() {
    return Arrays.asList(LIBRARIES);
  }

  @Override
  public IClassHierarchy buildClassHierarchy() {
    for (String summary : getSummaryClassShellSummaries()) {
      loader.addSummaryClassShells(new XMLMethodSummaryReader(openSummaryStream(summary), scope));
    }

    for (String summary : getLibrarySummaries())
      for (MethodReference method :
          new XMLMethodSummaryReader(openSummaryStream(summary), scope).getSummaries().keySet())
        if (method.getName().toString().equals("import"))
          loader.addLibraryImportRoot(method.getDeclaringClass().getName().toString().substring(1));

    IClassHierarchy cha = null;
    try {
      cha = SeqClassHierarchyFactory.make(scope, loader);
    } catch (ClassHierarchyException e) {
      // A script outside every PYTHONPATH entry is the project's configuration to fix, so the
      // failure propagates as itself, with the script and the path as fields, rather than as the
      // cause of a cause; the whole chain is searched and the same instance rethrown, so the stack
      // trace still points at the translator site (wala/ML#977).
      for (Throwable cause = e; cause != null; cause = cause.getCause())
        if (cause instanceof ScriptOutsidePythonPathException outside) {
          // Not logged as a failure: the client decides how to deal with it, and a client that
          // recovers should not be left with a severe line and a trace in its log.
          logger.log(Level.FINE, outside::getMessage);
          throw outside;
        }
      final String msg = "Failed to build class hierarchy.";
      logger.log(SEVERE, msg, e);
      throw new WalaRuntimeException(msg, e);
    }

    try {
      Util.checkForFrontEndErrors(cha);
    } catch (WalaException e) {
      logger.log(Level.WARNING, e, () -> "Encountered WALA exception: " + e.getLocalizedMessage());
    }

    setClassHierarchy(cha);
    return cha;
  }

  private abstract class AbstractPythonSyntheticClass extends SyntheticClass
      implements IPythonClass {
    public AbstractPythonSyntheticClass(TypeReference T, IClassHierarchy cha) {
      super(T, cha);
    }
  }

  /**
   * Opens a summary XML as a classpath resource stream.
   *
   * <p>Two distinct loader sources need to find summary XMLs, and they pull from opposite
   * directions under OSGi/module isolation:
   *
   * <ol>
   *   <li><em>Subclass-shipped summaries</em> (numpy.xml, tensorflow.xml, etc.) live in the
   *       subclass's module (e.g., {@code com.ibm.wala.cast.python.ml}'s {@code
   *       PythonTensorAnalysisEngine}). Only the subclass's classloader sees them; the base
   *       engine's classloader can't.
   *   <li><em>Base-shipped summaries</em> (the LIBRARIES array — {@code pytest.xml}, {@code
   *       flask.xml}, etc.) live in the base module ({@code com.ibm.wala.cast.python}'s {@code
   *       PythonAnalysisEngine}). When a cross-module subclass like {@code PytestAnalysisEngine}
   *       (in {@code com.ibm.wala.cast.python.jython3}) calls this inherited helper, the subclass's
   *       classloader doesn't see them; only the base's does.
   * </ol>
   *
   * <p>Try {@code getClass()} first, then fall back to {@code PythonAnalysisEngine.class} if the
   * resource wasn't found through the runtime class's loader. The fallback handles case (2) without
   * breaking case (1). The broader {@code Class.getResourceAsStream}-vs-{@code getClassLoader()}
   * choice is for OSGi reliability per wala/ML#419: the former uses the class's own classloader,
   * while {@code getClassLoader()} can return a parent classloader that doesn't see the bundle's
   * resources. Leading {@code /} makes the lookup absolute — matches where the summary XMLs live in
   * the JAR (classpath root). CodeQL's "Unsafe use of getResource" rule fires on the first lookup
   * below; that alert is dismissed as a false positive — the rule's mental model assumes a single
   * resource source, but the API design intentionally has two.
   *
   * @param summary the summary XML resource name (e.g. {@code tensorflow.xml})
   * @return the opened resource stream
   * @throws IllegalStateException if the resource is not found through either classloader; without
   *     this check, the downstream {@link XMLMethodSummaryReader} constructor throws an {@code
   *     IllegalArgumentException: null xmlFile} that doesn't name the missing resource — exactly
   *     the unhelpful diagnostic that motivated wala/ML#419
   */
  protected InputStream openSummaryStream(String summary) {
    String resourcePath = "/" + summary;
    InputStream xmlStream = getClass().getResourceAsStream(resourcePath);
    if (xmlStream == null) {
      xmlStream = PythonAnalysisEngine.class.getResourceAsStream(resourcePath);
    }
    if (xmlStream == null) {
      // The message is intentionally generic — this helper is reused for caller-supplied
      // summaries (e.g., test fixtures resolving via a subclass), so the diagnostic should help
      // contributors identify whether the resource is one of Ariadne's bundled XMLs (which need
      // to be on either the subclass's or the base engine's classpath) or a caller-supplied one
      // (which depends on the consumer's own resource layout). Both loaders consulted in the
      // fallback chain are named so the failure points at the right module.
      throw new IllegalStateException(
          "Could not load summary XML resource '"
              + resourcePath
              + "' via "
              + getClass().getName()
              + "'s classloader or "
              + PythonAnalysisEngine.class.getName()
              + "'s classloader. If this is one of Ariadne's bundled summaries (e.g., `tensorflow"
              + ".xml`, `numpy.xml`, `pytest.xml`), check the JAR packaging (shading, OSGi bundle"
              + " layout). If this is a caller-supplied summary, verify it is on the consumer's"
              + " classpath at the expected absolute path.");
    }
    return xmlStream;
  }

  /**
   * The allocations the loaded summaries mark as having exact run-time positions (wala/ML#1265),
   * gathered as each summary is loaded and passed to the builder.
   */
  private final Set<SummaryExactPositions.Allocation> exactPositionAllocations = new HashSet<>();

  protected void addSummaryBypassLogic(AnalysisOptions options, String summary) {
    IClassHierarchy cha = getClassHierarchy();
    XMLMethodSummaryReader xml = new XMLMethodSummaryReader(openSummaryStream(summary), scope);

    Map<MethodReference, MethodSummary> summaries = new HashMap<>(xml.getSummaries());
    SummaryKeywordCalls.rewrite(openSummaryStream(summary), summaries);
    exactPositionAllocations.addAll(SummaryExactPositions.read(openSummaryStream(summary)));
    BypassSyntheticClassLoader ldr =
        (BypassSyntheticClassLoader) cha.getLoader(scope.getSyntheticLoader());

    Map<TypeReference, List<MethodReference>> classToFunDoRefs = new HashMap<>();

    // Pass 1: Transform methods to function classes
    // The file's declaration order, which orders the stores pass 2 injects into each constructor,
    // with each summary as rewritten for its keyword calls (wala/ML#1248).
    Map<MethodReference, MethodSummary> rewritten = new HashMap<>(summaries);
    for (MethodSummary declared : xml.getSummaries().values()) {
      MethodSummary s = rewritten.get(declared.getMethod());
      MethodReference mr = s.getMethod();
      String methodName = mr.getName().toString();
      // `__init__` is transformed like any other method so a summary initializer is dispatchable
      // through the class-shell machinery (a source subclass's synthesized constructor reads the
      // `__init__` instance field and invokes it; wala/ML#683) — but its ORIGINAL summary is also
      // retained, because intra-XML `<call name="__init__" .../>` statements (e.g. the mnist
      // import) resolve the untransformed method reference.
      boolean isInit = methodName.equals(INIT_METHOD_NAME);
      if (!methodName.equals(DO_METHOD_NAME) && !methodName.equals("import")) {
        TypeReference t = mr.getDeclaringClass();
        TypeReference funClsRef =
            TypeReference.findOrCreate(
                t.getClassLoader(), t.getName().toString() + "/" + methodName);
        MethodReference funDoRef =
            MethodReference.findOrCreate(funClsRef, AstMethodReference.fnSelector);

        List<MethodReference> funDoRefs =
            classToFunDoRefs.computeIfAbsent(t, _ -> new ArrayList<>());
        funDoRefs.add(funDoRef);

        PythonSummary funSummary = new PythonSummary(funDoRef, s.getNumberOfParameters());
        for (SSAInstruction inst : s.getStatements())
          if (inst != null) funSummary.addStatement(inst);
        funSummary.setValueNames(s.getValueNames());
        // A method's constants are its body's too, as a `do` method's are (wala/ML#1248).
        if (s.getConstants() != null) s.getConstants().forEach(funSummary::addConstant);
        summaries.put(funDoRef, funSummary);
        if (!isInit) summaries.remove(mr);

        ldr.registerClass(
            funClsRef.getName(),
            new SyntheticClass(funClsRef, cha) {
              @Override
              public IClassLoader getClassLoader() {
                return ldr;
              }

              @Override
              public boolean isPublic() {
                return true;
              }

              @Override
              public int getModifiers() {
                return Constants.ACC_PUBLIC;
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
                return selector.equals(AstMethodReference.fnSelector)
                    ? new PythonSummarizedFunction(funDoRef, funSummary, this)
                    : null;
              }

              @Override
              public IField getField(Atom name) {
                return null;
              }

              @Override
              public IMethod getClassInitializer() {
                return null;
              }

              @Override
              public Collection<? extends IMethod> getDeclaredMethods() {
                return Collections.singleton(getMethod(AstMethodReference.fnSelector));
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
                return getDeclaredMethods();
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
              public boolean isReferenceType() {
                return true;
              }

              @Override
              public boolean isPrivate() {
                return false;
              }
            });
      }
    }

    // Pass 2: Identify and rewrite constructors to inject trampolines
    for (MethodReference mr : new ArrayList<>(summaries.keySet())) {
      if (mr.getName().toString().equals(DO_METHOD_NAME)) {
        MethodSummary s = summaries.get(mr);
        boolean hasMethods =
            classToFunDoRefs.containsKey(mr.getDeclaringClass())
                && !classToFunDoRefs.get(mr.getDeclaringClass()).isEmpty();

        // Check if this method itself is auto-generated (just allocates its own class)
        boolean isAutoGenerated = false;
        if (hasMethods && s.getNumberOfParameters() <= 1) {
          int stmtCount = 0;
          TypeReference allocatedType = null;
          for (SSAInstruction inst : s.getStatements()) {
            if (inst != null) {
              stmtCount++;
              if (inst instanceof SSANewInstruction) {
                allocatedType = ((SSANewInstruction) inst).getNewSite().getDeclaredType();
              }
            }
          }
          if (stmtCount <= 2
              && allocatedType != null
              && allocatedType.equals(mr.getDeclaringClass())) {
            isAutoGenerated = true;
          }
        }

        if (isAutoGenerated) {
          summaries.remove(mr);
          continue;
        }

        // Rewrite summary to inject trampolines for ALL allocations of classes with methods
        PythonSummary newSummary = new PythonSummary(s.getMethod(), s.getNumberOfParameters());
        newSummary.setValueNames(s.getValueNames());
        boolean modified = false;
        int v = 2000;
        SSAInstructionFactory insts = PythonLanguage.Python.instructionFactory();

        SSAReturnInstruction returnInst = null;
        int returnedVn = -1;

        for (SSAInstruction inst : s.getStatements()) {
          if (inst == null) continue;
          if (inst instanceof SSAReturnInstruction) {
            returnInst = (SSAReturnInstruction) inst;
            if (returnInst.getNumberOfUses() > 0) {
              returnedVn = returnInst.getUse(0);
            }
            continue;
          }
          newSummary.addStatement(inst);
        }

        TypeReference returnedType = null;
        int allocVn = -1;

        // Find the allocation instruction that created the returned value.
        // If the method returns a parameter, or we can't find the allocation, this will remain
        // null.
        for (SSAInstruction inst : s.getStatements()) {
          if (inst == null) continue;
          int def = -1;
          TypeReference instanceType = null;

          if (inst instanceof SSANewInstruction) {
            def = ((SSANewInstruction) inst).getDef();
            instanceType = ((SSANewInstruction) inst).getNewSite().getDeclaredType();
          } else if (inst.toString().contains(" = new <")) {
            try {
              Method m = inst.getClass().getMethod("getDef");
              def = (Integer) m.invoke(inst);
              m = inst.getClass().getMethod("getNewSite");
              NewSiteReference site = (NewSiteReference) m.invoke(inst);
              instanceType = site.getDeclaredType();
            } catch (Exception e) {
            }
          }

          if (def == returnedVn && instanceType != null) {
            returnedType = instanceType;
            allocVn = def;
            break;
          }
        }

        // Fallback for methods that don't directly return the newly allocated object.
        // We look for the last allocation that matches the declaring class.
        if (returnedType == null) {
          for (SSAInstruction inst : s.getStatements()) {
            if (inst == null) continue;
            int def = -1;
            TypeReference instanceType = null;

            if (inst instanceof SSANewInstruction) {
              def = ((SSANewInstruction) inst).getDef();
              instanceType = ((SSANewInstruction) inst).getNewSite().getDeclaredType();
            } else if (inst.toString().contains(" = new <")) {
              try {
                Method m = inst.getClass().getMethod("getDef");
                def = (Integer) m.invoke(inst);
                m = inst.getClass().getMethod("getNewSite");
                NewSiteReference site = (NewSiteReference) m.invoke(inst);
                instanceType = site.getDeclaredType();
              } catch (Exception e) {
              }
            }

            if (instanceType != null && instanceType.equals(mr.getDeclaringClass())) {
              returnedType = instanceType;
              allocVn = def;
            }
          }
        }

        if (returnedType != null
            && classToFunDoRefs.containsKey(returnedType)
            && !classToFunDoRefs.get(returnedType).isEmpty()) {
          modified = true;
          for (MethodReference funDoRef : classToFunDoRefs.get(returnedType)) {
            TypeReference funClsRef = funDoRef.getDeclaringClass();
            int funObjVn = v++, trampVn = v++;
            int pc = newSummary.getNumberOfStatements();
            newSummary.addStatement(
                insts.NewInstruction(pc, funObjVn, NewSiteReference.make(pc, funClsRef)));
            pc = newSummary.getNumberOfStatements();
            newSummary.addStatement(
                insts.NewInstruction(
                    pc,
                    trampVn,
                    NewSiteReference.make(
                        pc, PythonInstanceMethodTrampoline.findOrCreate(funClsRef, cha))));
            newSummary.addStatement(
                insts.PutInstruction(
                    pc++,
                    trampVn,
                    allocVn,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom("$self"),
                        PythonTypes.Root)));
            newSummary.addStatement(
                insts.PutInstruction(
                    pc++,
                    trampVn,
                    funObjVn,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom("$function"),
                        PythonTypes.Root)));

            String fieldName =
                funClsRef
                    .getName()
                    .toString()
                    .substring(funClsRef.getName().toString().lastIndexOf('/') + 1);
            newSummary.addStatement(
                insts.PutInstruction(
                    pc++,
                    allocVn,
                    trampVn,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom(fieldName),
                        PythonTypes.Root)));

            if (fieldName.equals(CALLABLE_METHOD_NAME)
                || fieldName.equals(CALLABLE_METHOD_NAME_FOR_KERAS_MODELS)
                || fieldName.equals(DO_METHOD_NAME)) {
              newSummary.addStatement(
                  insts.PutInstruction(
                      pc++,
                      allocVn,
                      trampVn,
                      FieldReference.findOrCreate(
                          PythonTypes.Root,
                          Atom.findOrCreateUnicodeAtom(DO_METHOD_NAME),
                          PythonTypes.Root)));
            }
          }
        }

        if (returnInst != null) {
          int pc = newSummary.getNumberOfStatements();
          if (returnInst.getNumberOfUses() > 0) {
            newSummary.addStatement(insts.ReturnInstruction(pc, returnInst.getUse(0), false));
          } else {
            newSummary.addStatement(insts.ReturnInstruction(pc));
          }
        }

        if (modified) {
          summaries.put(s.getMethod(), newSummary);
        }
      }
    }
    // Pass 3: Register classes. Use AbstractPythonSyntheticClass only for classes with methods
    // (requiring trampolines)
    for (TypeReference t : xml.getAllocatableClasses()) {
      if (classToFunDoRefs.containsKey(t) && !classToFunDoRefs.get(t).isEmpty()) {
        ldr.registerClass(
            t.getName(),
            new AbstractPythonSyntheticClass(t, cha) {
              private final Map<Atom, IField> fields = HashMapFactory.make();

              @Override
              public IClassLoader getClassLoader() {
                return ldr;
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
              public int getModifiers() {
                return Constants.ACC_PUBLIC;
              }

              @Override
              public IClass getSuperclass() {
                return cha.lookupClass(PythonTypes.object);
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
                for (IMethod m : getDeclaredMethods())
                  if (m.getSelector().equals(selector)) return m;
                return null;
              }

              @Override
              public IField getField(Atom name) {
                if (!fields.containsKey(name))
                  fields.put(
                      name,
                      new AstDynamicField(
                          false, cha.lookupClass(PythonTypes.Root), name, PythonTypes.Root));
                return fields.get(name);
              }

              @Override
              public IMethod getClassInitializer() {
                return null;
              }

              @Override
              public Collection<? extends IMethod> getDeclaredMethods() {
                Set<IMethod> methods = new HashSet<>();
                for (MethodSummary s : summaries.values())
                  if (s.getMethod().getDeclaringClass().equals(getReference()))
                    methods.add(new PythonSummarizedFunction(s.getMethod(), s, this));
                return methods;
              }

              @Override
              public Collection<IField> getAllInstanceFields() {
                return fields.values();
              }

              @Override
              public Collection<IField> getAllStaticFields() {
                return Collections.emptySet();
              }

              @Override
              public Collection<IField> getAllFields() {
                return fields.values();
              }

              @Override
              public Collection<? extends IMethod> getAllMethods() {
                return getDeclaredMethods();
              }

              @Override
              public Collection<IField> getDeclaredInstanceFields() {
                return fields.values();
              }

              @Override
              public Collection<IField> getDeclaredStaticFields() {
                return Collections.emptySet();
              }

              @Override
              public boolean isReferenceType() {
                return true;
              }

              @Override
              public Collection<MethodReference> getMethodReferences() {
                return classToFunDoRefs.getOrDefault(getReference(), Collections.emptyList());
              }

              @Override
              public Collection<TypeReference> getInnerReferences() {
                return Collections.emptySet();
              }
            });
      } else {
        ldr.registerClass(
            t.getName(),
            new SyntheticClass(t, cha) {
              private final Map<Atom, IField> fields = HashMapFactory.make();

              @Override
              public IClassLoader getClassLoader() {
                return ldr;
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
              public int getModifiers() {
                return Constants.ACC_PUBLIC;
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
                return null;
              }

              @Override
              public IField getField(Atom name) {
                if (!fields.containsKey(name))
                  fields.put(
                      name,
                      new AstDynamicField(
                          false, cha.lookupClass(PythonTypes.Root), name, PythonTypes.Root));
                return fields.get(name);
              }

              @Override
              public IMethod getClassInitializer() {
                return null;
              }

              @Override
              public Collection<? extends IMethod> getDeclaredMethods() {
                return null;
              }

              @Override
              public Collection<IField> getAllInstanceFields() {
                return fields.values();
              }

              @Override
              public Collection<IField> getAllStaticFields() {
                return Collections.emptySet();
              }

              @Override
              public Collection<IField> getAllFields() {
                return fields.values();
              }

              @Override
              public Collection<? extends IMethod> getAllMethods() {
                return null;
              }

              @Override
              public Collection<IField> getDeclaredInstanceFields() {
                return fields.values();
              }

              @Override
              public Collection<IField> getDeclaredStaticFields() {
                return Collections.emptySet();
              }

              @Override
              public boolean isReferenceType() {
                return true;
              }
            });
      }
    }

    MethodTargetSelector targetSelector = options.getMethodTargetSelector();
    targetSelector =
        new PythonBypassMethodTargetSelector(
            targetSelector, summaries, xml.getIgnoredPackages(), cha);
    options.setSelector(targetSelector);

    ClassTargetSelector cs =
        new BypassClassTargetSelector(
            options.getClassTargetSelector(), xml.getAllocatableClasses(), cha, ldr);
    options.setSelector(cs);
  }

  /**
   * The classes whose constructor a library generates to store their fields converted, and the
   * functions whose results stand for the conversions (wala/ML#1524). There are none here. An
   * engine that models such a library supplies them.
   *
   * @return The classes and the functions.
   */
  protected PythonConstructorTargetSelector.FieldConversion getFieldConversion() {
    return PythonConstructorTargetSelector.FieldConversion.NONE;
  }

  protected void addBypassLogic(IClassHierarchy cha, AnalysisOptions options) {
    options.setSelector(
        new PythonInstanceMethodTrampolineTargetSelector<T>(
            new PythonClassMethodTrampolineTargetSelector<T>(
                new PythonConstructorTargetSelector(
                    new PythonComprehensionTrampolines(options.getMethodTargetSelector()),
                    this.getFieldConversion())),
            this));

    BuiltinFunctions builtins = new BuiltinFunctions(cha);
    options.setSelector(builtins.builtinClassTargetSelector(options.getClassTargetSelector()));
    options.setSelector(builtins.builtinMethodTargetSelector(options.getMethodTargetSelector()));

    // load the library summaries.
    Arrays.stream(LIBRARIES).forEach(l -> addSummaryBypassLogic(options, l));
  }

  @Override
  public IClassHierarchy getClassHierarchy() {
    return super.getClassHierarchy();
  }

  protected Iterable<Entrypoint> makeDefaultEntrypoints(IClassHierarchy cha) {
    Set<Entrypoint> result = HashSetFactory.make();
    cha.forEach(
        entry -> {
          if (entry.getName().toString().endsWith(".py")) {
            MethodReference er =
                MethodReference.findOrCreate(entry.getReference(), AstMethodReference.fnSelector);
            result.add(new DefaultEntrypoint(er, cha));
          }
        });
    return result;
  }

  public PythonSSAPropagationCallGraphBuilder getCachedCallGraphBuilder() {
    return this.builder;
  }

  @Override
  protected PythonSSAPropagationCallGraphBuilder getCallGraphBuilder(
      IClassHierarchy cha, AnalysisOptions options, IAnalysisCacheView cache2) {
    IAnalysisCacheView cache = new AnalysisCacheImpl(irs, options.getSSAOptions());

    options.setSelector(new ClassHierarchyClassTargetSelector(cha));
    options.setSelector(new ClassHierarchyMethodTargetSelector(cha));

    addBypassLogic(cha, options);

    // Outermost, so that it sees every summary decorator, including those a subclass's bypass
    // logic loads (wala/ML#188).
    options.setSelector(new BareDecoratorTargetSelector(options.getMethodTargetSelector()));

    options.setUseConstantSpecificKeys(true);

    SSAOptions ssaOptions = options.getSSAOptions();
    ssaOptions.setDefaultValues(
        new DefaultValues() {
          @Override
          public int getDefaultValue(SymbolTable symtab, int valueNumber) {
            return symtab.getNullConstant();
          }
        });
    options.setSSAOptions(ssaOptions);

    PythonSSAPropagationCallGraphBuilder builder = makeBuilder(cha, options, cache);
    builder.setExactPositionAllocations(exactPositionAllocations);

    AstContextInsensitiveSSAContextInterpreter interpreter =
        new AstContextInsensitiveSSAContextInterpreter(options, cache);
    builder.setContextInterpreter(interpreter);

    builder.setContextSelector(
        new TrampolineReceiverContextSelector(
            new ForwardingCallStringSelector(new ContextInsensitiveSelector())));

    builder.setInstanceKeys(
        new PythonScopeMappingInstanceKeys(
            builder,
            new PythonInstanceKeys(options, cha, interpreter, ZeroXInstanceKeys.ALLOCATIONS)));

    Set<String> layerLibraries = getLayerLibraries();
    builder.setLayerLibraries(layerLibraries);
    new PythonSuper(cha, layerLibraries).handleSuperCalls(builder, options);

    return this.builder = builder;
  }

  protected PythonSSAPropagationCallGraphBuilder makeBuilder(
      IClassHierarchy cha, AnalysisOptions options, IAnalysisCacheView cache) {
    return new PythonSSAPropagationCallGraphBuilder(cha, options, cache, new AstCFAPointerKeys());
  }

  public abstract T performAnalysis(PropagationCallGraphBuilder builder) throws CancelException;
}
