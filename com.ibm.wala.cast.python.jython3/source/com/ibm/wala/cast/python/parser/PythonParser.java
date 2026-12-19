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
package com.ibm.wala.cast.python.parser;

import static com.ibm.wala.cast.python.util.Util.CLASS_METHOD_ANNOTATION_NAME;
import static com.ibm.wala.cast.python.util.Util.DYNAMIC_ANNOTATION_KEY;
import static com.ibm.wala.cast.python.util.Util.MODULE_INITIALIZATION_ENTITY_NAME;
import static com.ibm.wala.cast.python.util.Util.STATIC_METHOD_ANNOTATION_NAME;
import static com.ibm.wala.cast.python.util.Util.getNames;
import static com.ibm.wala.cast.python.util.Util.removeFileProtocolFromPath;
import static java.util.logging.Logger.getLogger;

import com.ibm.wala.cast.ir.translator.AbstractClassEntity;
import com.ibm.wala.cast.ir.translator.AbstractCodeEntity;
import com.ibm.wala.cast.ir.translator.AbstractFieldEntity;
import com.ibm.wala.cast.ir.translator.AbstractScriptEntity;
import com.ibm.wala.cast.ir.translator.TranslatorToCAst;
import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ir.PythonCAstOperator;
import com.ibm.wala.cast.python.ir.PythonCAstToIRTranslator;
import com.ibm.wala.cast.python.loader.DynamicAnnotatableEntity;
import com.ibm.wala.cast.python.loader.PythonLoader;
import com.ibm.wala.cast.python.loader.StarFormalDeclaration;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.tree.CAst;
import com.ibm.wala.cast.tree.CAstAnnotation;
import com.ibm.wala.cast.tree.CAstEntity;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.CAstQualifier;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.tree.CAstType;
import com.ibm.wala.cast.tree.impl.AbstractSourcePosition;
import com.ibm.wala.cast.tree.impl.CAstControlFlowRecorder;
import com.ibm.wala.cast.tree.impl.CAstImpl;
import com.ibm.wala.cast.tree.impl.CAstNodeTypeMapRecorder;
import com.ibm.wala.cast.tree.impl.CAstOperator;
import com.ibm.wala.cast.tree.impl.CAstSourcePositionRecorder;
import com.ibm.wala.cast.tree.impl.CAstSymbolImpl;
import com.ibm.wala.cast.tree.impl.CAstTypeDictionaryImpl;
import com.ibm.wala.cast.tree.rewrite.CAstRewriter.CopyKey;
import com.ibm.wala.cast.tree.rewrite.CAstRewriter.RewriteContext;
import com.ibm.wala.cast.tree.rewrite.CAstRewriterFactory;
import com.ibm.wala.core.util.warnings.Warning;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.ReverseIterator;
import java.io.File;
import java.io.IOException;
import java.io.Reader;
import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedList;
import java.util.Map;
import java.util.Objects;
import java.util.function.Supplier;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Collectors;
import org.antlr.runtime.ANTLRStringStream;
import org.antlr.runtime.CommonToken;
import org.antlr.runtime.Token;
import org.python.antlr.PythonLexer;
import org.python.antlr.PythonTree;
import org.python.antlr.ast.AnnAssign;
import org.python.antlr.ast.Assert;
import org.python.antlr.ast.Assign;
import org.python.antlr.ast.AsyncFor;
import org.python.antlr.ast.AsyncFunctionDef;
import org.python.antlr.ast.AsyncWith;
import org.python.antlr.ast.Attribute;
import org.python.antlr.ast.AugAssign;
import org.python.antlr.ast.Await;
import org.python.antlr.ast.BinOp;
import org.python.antlr.ast.BoolOp;
import org.python.antlr.ast.Break;
import org.python.antlr.ast.Bytes;
import org.python.antlr.ast.Call;
import org.python.antlr.ast.ClassDef;
import org.python.antlr.ast.Compare;
import org.python.antlr.ast.Constant;
import org.python.antlr.ast.Continue;
import org.python.antlr.ast.Delete;
import org.python.antlr.ast.Dict;
import org.python.antlr.ast.DictComp;
import org.python.antlr.ast.Ellipsis;
import org.python.antlr.ast.ExceptHandler;
import org.python.antlr.ast.Expr;
import org.python.antlr.ast.Expression;
import org.python.antlr.ast.ExtSlice;
import org.python.antlr.ast.For;
import org.python.antlr.ast.FormattedValue;
import org.python.antlr.ast.FunctionDef;
import org.python.antlr.ast.GeneratorExp;
import org.python.antlr.ast.Global;
import org.python.antlr.ast.If;
import org.python.antlr.ast.IfExp;
import org.python.antlr.ast.Import;
import org.python.antlr.ast.ImportFrom;
import org.python.antlr.ast.Index;
import org.python.antlr.ast.Interactive;
import org.python.antlr.ast.JoinedStr;
import org.python.antlr.ast.Lambda;
import org.python.antlr.ast.List;
import org.python.antlr.ast.ListComp;
import org.python.antlr.ast.Module;
import org.python.antlr.ast.Name;
import org.python.antlr.ast.NameConstant;
import org.python.antlr.ast.Nonlocal;
import org.python.antlr.ast.Num;
import org.python.antlr.ast.Pass;
import org.python.antlr.ast.Raise;
import org.python.antlr.ast.Return;
import org.python.antlr.ast.Set;
import org.python.antlr.ast.SetComp;
import org.python.antlr.ast.Slice;
import org.python.antlr.ast.Starred;
import org.python.antlr.ast.Str;
import org.python.antlr.ast.Subscript;
import org.python.antlr.ast.Suite;
import org.python.antlr.ast.TryExcept;
import org.python.antlr.ast.TryFinally;
import org.python.antlr.ast.Tuple;
import org.python.antlr.ast.UnaryOp;
import org.python.antlr.ast.VisitorIF;
import org.python.antlr.ast.While;
import org.python.antlr.ast.With;
import org.python.antlr.ast.Yield;
import org.python.antlr.ast.YieldFrom;
import org.python.antlr.ast.alias;
import org.python.antlr.ast.arg;
import org.python.antlr.ast.arguments;
import org.python.antlr.ast.cmpopType;
import org.python.antlr.ast.comprehension;
import org.python.antlr.ast.expr_contextType;
import org.python.antlr.ast.keyword;
import org.python.antlr.ast.operatorType;
import org.python.antlr.ast.unaryopType;
import org.python.antlr.ast.withitem;
import org.python.antlr.base.expr;
import org.python.antlr.base.slice;
import org.python.antlr.base.stmt;
import org.python.core.PyObject;
import org.python.core.stringlib.Encoding;

public abstract class PythonParser<T> extends AbstractParser implements TranslatorToCAst {

  private static CAst Ast = new CAstImpl();

  private static final Logger LOGGER = getLogger(PythonParser.class.getName());

  private static boolean COMPREHENSION_IR = true;

  /**
   * The index of the last variable temporary named in this file, shared by all of its visitors so
   * that no two temporaries share a name (wala/ML#1106).
   *
   * @see CAstVisitor#temporary(String)
   */
  private int temporaryIndex = 0;

  private CAstType codeBody =
      new CAstType() {

        @Override
        public String getName() {
          return "CodeBody";
        }

        @Override
        public Collection<CAstType> getSupertypes() {
          return Collections.emptySet();
        }
      };

  public interface WalkContext extends TranslatorToCAst.WalkContext<WalkContext, PythonTree> {

    default void addDefinedName(String name) {
      getParent().addDefinedName(name);
    }

    default WalkContext root() {
      return getParent().root();
    }

    WalkContext getParent();

    /**
     * The handlers of the {@code try} statement this context is for, if it is for one.
     *
     * @return The handlers, in the order the program writes them; none for any other context.
     */
    default Collection<CAstNode> handlers() {
      return Collections.emptyList();
    }

    default CAstEntity entity() {
      return getParent().entity();
    }

    default void addGlobal(String n) {
      getParent().addGlobal(n);
    }

    /**
     * Marks the nearest enclosing function context as a generator. Called when a {@code yield} (or
     * {@code yield from}) is translated; delegates up the context chain, since the yield may be
     * nested in loop or try contexts whose visitors are distinct from the function body's.
     */
    default void markGenerator() {
      getParent().markGenerator();
    }

    /**
     * Returns whether the nearest enclosing function context has been marked as a generator.
     *
     * @return True iff a {@code yield} (or {@code yield from}) has been translated in the nearest
     *     enclosing function context.
     */
    default boolean isGenerator() {
      return getParent().isGenerator();
    }
  }

  private static class RootContext extends TranslatorToCAst.RootContext<WalkContext, PythonTree>
      implements WalkContext {
    private final Module ast;

    private final java.util.Set<String> downwardGlobals = HashSetFactory.make();

    private RootContext(Module ast) {
      this.ast = ast;
    }

    @Override
    public PythonTree top() {
      return ast;
    }

    @Override
    public WalkContext getParent() {
      assert false;
      return null;
    }

    public void addGlobal(String g) {
      downwardGlobals.add(g);
    }

    private java.util.Set<String> downwardGlobals() {
      return downwardGlobals;
    }

    public WalkContext root() {
      return this;
    }

    public void addDefinedName(String name) {
      assert false;
    }

    @Override
    public CAstNode getCatchTarget() {
      return null;
    }

    @Override
    public CAstNode getCatchTarget(String s) {
      return null;
    }

    /** A module-level {@code yield} is a syntax error in Python; ignore it rather than crash. */
    @Override
    public void markGenerator() {}

    @Override
    public boolean isGenerator() {
      return false;
    }
  }

  private static class FunctionContext
      extends TranslatorToCAst.FunctionContext<WalkContext, PythonTree> implements WalkContext {
    private final AbstractCodeEntity fun;
    private final java.util.Set<String> downwardGlobals;
    private final java.util.Set<String> definedNames = HashSetFactory.make();

    /**
     * Whether this function is a generator, i.e., a {@code yield} (or {@code yield from}) has been
     * translated in its body (possibly by a nested loop or try visitor delegating up the context
     * chain).
     */
    private boolean generator;

    public WalkContext getParent() {
      return parent;
    }

    private FunctionContext(
        WalkContext parent,
        AbstractCodeEntity fun,
        java.util.Set<String> downwardGlobals,
        PythonTree s) {
      super(parent, s);
      this.fun = fun;
      this.downwardGlobals = downwardGlobals;
    }

    public void addDefinedName(String name) {
      definedNames.add(name);
    }

    /**
     * An exception raised in a function propagates to the function's caller, never to a {@code try}
     * that lexically encloses the function's definition, so a function's body has no catch target
     * beyond the {@code try} statements inside it, whose own contexts supply their handlers (<a
     * href="https://github.com/wala/ML/issues/1004">wala/ML#1004</a>). Delegating to the enclosing
     * context recorded an exception edge from the function's body to a handler of the enclosing
     * entity, which the function entity's control flow cannot hold, and the module failed to
     * translate.
     */
    @Override
    public CAstNode getCatchTarget() {
      return null;
    }

    /** As {@link #getCatchTarget()}, for an exception of the given type. */
    @Override
    public CAstNode getCatchTarget(String s) {
      return null;
    }

    public void addGlobal(String g) {
      downwardGlobals.add(g);
    }

    @Override
    public CAstEntity entity() {
      return fun;
    }

    @Override
    public CAstNodeTypeMapRecorder getNodeTypeMap() {
      return fun.getNodeTypeMap();
    }

    @Override
    public CAstSourcePositionRecorder pos() {
      return fun.getSourceMap();
    }

    @Override
    public CAstControlFlowRecorder cfg() {
      return fun.getControlFlow();
    }

    @Override
    public void addScopedEntity(CAstNode construct, CAstEntity e) {
      fun.addScopedEntity(construct, e);
    }

    @Override
    public Map<CAstNode, Collection<CAstEntity>> getScopedEntities() {
      return fun.getAllScopedEntities();
    }

    @Override
    public void markGenerator() {
      this.generator = true;
    }

    @Override
    public boolean isGenerator() {
      return this.generator;
    }
  }

  /**
   * Maps an in-scope import binding to the fully qualified dotted module path it imports. Populated
   * by {@link CAstVisitor#visitImport} ({@code import tensorflow as tf} maps {@code tf} to {@code
   * tensorflow}) and {@link CAstVisitor#visitImportFrom} ({@code from tensorflow.keras.layers
   * import Layer} maps {@code Layer} to {@code tensorflow.keras.layers.Layer}). Held on the parser
   * rather than the visitor so that class definitions in nested scopes (visited by child {@link
   * CAstVisitor}s) see the file's top-level imports.
   */
  private final Map<String, String> importedNames = HashMapFactory.make();

  /**
   * Records an import binding made on the module parser's in-scope path, which returns before the
   * base visitor's {@code visitImportFrom} runs and so never reaches {@link #importedNames} on its
   * own. Every binding the parser publishes must be written from both paths, or base-class
   * resolution sees a module's imports only when they are not in scope (wala/ML#946).
   *
   * @param name The name bound in this module.
   * @param qualified The dotted module path and member the name is bound to.
   */
  protected void noteImportedName(String name, String qualified) {
    importedNames.put(name, qualified);
  }

  /** The classes this module defines, by simple name, for base-class resolution (wala/ML#946). */
  private final Map<String, CAstType> localClassTypes = HashMapFactory.make();

  /**
   * The classes every module of one analysis defines, by script name and simple name, keyed by the
   * type dictionary the analysis's module parsers share, so a base written as an imported name
   * resolves to the class the import names rather than to whichever same-named class was parsed
   * last (wala/ML#946). Published at parse time and read at translation time, after every module
   * has been parsed.
   */
  private static final Map<CAstTypeDictionaryImpl<String>, Map<String, Map<String, CAstType>>>
      CLASS_REGISTRY = Collections.synchronizedMap(new java.util.WeakHashMap<>());

  /**
   * Records, for the loader's translation order, which modules this class's bases come from
   * (wala/ML#944): the module an explicit import binding names for a base written through it, or
   * every wildcard source of this module for a bare base no explicit binding covers. Recorded at
   * parse time, before any module is translated, so the loader can translate a base's module before
   * the module of the class that extends it.
   *
   * @param baseNames The class's bases as written, possibly dotted.
   */
  private void noteBaseDependencies(java.util.List<String> baseNames) {
    for (String baseName : baseNames) {
      if (baseName.indexOf('.') < 0 && localClassTypes.containsKey(baseName)) continue;
      int dot = baseName.indexOf('.');
      String root = dot < 0 ? baseName : baseName.substring(0, dot);
      String bound = importedNames.get(root);
      if (bound != null) {
        String qualified = dot < 0 ? bound : bound + baseName.substring(dot);
        // Recorded as the class, which the loader follows through re-exports to the module that
        // defines it once every module is parsed (wala/ML#1400).
        if (qualified.lastIndexOf('.') > 0)
          BaseDependencies.noteClass(types, scriptName(), qualified);
      } else if (dot < 0) {
        for (String source : wildcardSources) BaseDependencies.note(types, scriptName(), source);
      }
    }
  }

  /**
   * Records, for the loader's translation order, that this package's initialization module takes
   * names from the given in-scope module (wala/ML#1042). A package re-exports classes its modules
   * define, and a class whose base is written through the package depends on the package's module
   * for its translation order (wala/ML#944); the package's module then waits for the module it
   * imports from, so the base's own module is translated before the class that extends it. Only an
   * initialization module records these, as the re-exporting kind; every module doing so would
   * order the whole translation by imports. A module outside the analysed sources is recorded too
   * and orders nothing, since the loader matches a dependency only against the scripts in scope.
   *
   * @param module The dotted path of the module imported from.
   */
  protected void noteReexportSource(String module) {
    String script = scriptName();
    String init = MODULE_INITIALIZATION_ENTITY_NAME + ".py";
    if (script.equals(init) || script.endsWith("/" + init))
      BaseDependencies.note(types, script, module);
  }

  /**
   * Resolves a base-class name by this module's scope rather than by a global table of simple names
   * (wala/ML#946): a class defined in this module first, else the class the module's import binding
   * names in the script it names, else {@code null} so the caller records a missing type and the
   * summary-shell fallback can engage. The type dictionary shared across modules maps a simple name
   * to whichever class was parsed last, which made a colliding class in an unrelated module the
   * superclass whenever the bare-name idiom {@code from pkg import Name; class X(Name)} met a
   * same-named class elsewhere.
   *
   * @param baseName The base as written, possibly dotted.
   * @return The resolved class type, or {@code null} if this module's scope does not resolve it.
   */
  private CAstType resolveBaseType(String baseName) {
    if (baseName.indexOf('.') < 0) {
      CAstType local = localClassTypes.get(baseName);
      if (local != null) return local;
    }
    // A root no import binds names no module. A bound root can expand to itself: `import pkg` binds
    // `pkg` to `pkg`, and `class C(pkg.Base)` then names the package's `Base` (wala/ML#1042).
    int dot = baseName.indexOf('.');
    String root = dot < 0 ? baseName : baseName.substring(0, dot);
    if (!importedNames.containsKey(root) && wildcardBoundRoot(root) == null) return null;
    return resolveQualifiedClass(expandImportedName(baseName), 0);
  }

  /**
   * The most re-export hops {@link #resolveQualifiedClass} follows, a bound on a chain of modules
   * each importing the name from the next, which also ends an import cycle.
   */
  private static final int MAX_REEXPORT_HOPS = 8;

  /**
   * Resolves a fully qualified class name, {@code module.Name}, as Python does: to the one module
   * the path names, then to the class that module defines, else to the class the module imports
   * under that name. A package's initialization module re-exports the classes of its modules
   * ({@code from pkg.mod import Base} in {@code pkg/__init__.py}) and defines none of them, so
   * {@code pkg.Base} is followed to {@code pkg.mod.Base} (wala/ML#1042). The module is a script,
   * {@code module.py}, or a package, {@code module/__init__.py}, matched as the importer matches a
   * script name, by whole name or path-component suffix. Several scripts can match, as two packages
   * of one project each holding a module of that path do; the module is then chosen by {@link
   * #moduleRank}, not by the order a map yields its scripts.
   *
   * @param qualified The dotted module path and class name.
   * @param hops The re-export hops followed so far.
   * @return The resolved class type, or {@code null} if no module of that path defines or imports a
   *     class under the name.
   */
  private CAstType resolveQualifiedClass(String qualified, int hops) {
    DefinedClass d = resolveDefinedClass(types, qualified, hops);
    return d == null ? null : d.type();
  }

  static {
    BaseDependencies.setResolver(PythonParser::definingScript);
  }

  /**
   * Finds the script that defines a qualified class in an analysis, the loader's view of {@link
   * #resolveDefinedClass} (wala/ML#1400).
   *
   * @param key The analysis's shared type dictionary.
   * @param qualified The dotted module path and class name.
   * @return The defining script, or {@code null} if no module in scope defines or imports it.
   */
  @SuppressWarnings("unchecked")
  private static String definingScript(Object key, String qualified) {
    if (!(key instanceof CAstTypeDictionaryImpl)) return null;
    DefinedClass d = resolveDefinedClass((CAstTypeDictionaryImpl<String>) key, qualified, 0);
    return d == null ? null : d.script();
  }

  /**
   * A class a qualified name resolves to, with the script that defines it.
   *
   * @param script The defining script, as the parser spells it.
   * @param type The class.
   */
  private record DefinedClass(String script, CAstType type) {}

  /**
   * Resolves a fully qualified class name as {@link #resolveQualifiedClass} does, in the given
   * analysis, keeping the script that defines the class, which the loader orders translation by
   * (wala/ML#1400).
   *
   * @param types The analysis's shared type dictionary.
   * @param qualified The dotted module path and class name.
   * @param hops The re-export hops followed so far.
   * @return The class and its defining script, or {@code null} if no module of that path defines or
   *     imports a class under the name.
   */
  private static DefinedClass resolveDefinedClass(
      CAstTypeDictionaryImpl<String> types, String qualified, int hops) {
    int dot = qualified.lastIndexOf('.');
    if (dot <= 0) return null;
    String module = qualified.substring(0, dot).replace('.', '/');
    String name = qualified.substring(dot + 1);
    // Every parsed module publishes its bindings, so the binding registry's scripts are the
    // modules in scope.
    Map<String, Map<String, String>> bindings = IMPORT_BINDINGS.get(types);
    if (bindings == null) return null;
    String chosen;
    synchronized (bindings) {
      chosen = chooseModule(bindings.keySet(), module);
    }
    if (chosen == null) return null;
    Map<String, Map<String, CAstType>> byScript = CLASS_REGISTRY.get(types);
    if (byScript != null) {
      Map<String, CAstType> classes;
      synchronized (byScript) {
        classes = byScript.get(chosen);
      }
      CAstType t = classes == null ? null : classes.get(name);
      if (t != null) return new DefinedClass(chosen, t);
    }
    if (hops >= MAX_REEXPORT_HOPS) return null;
    String reexported;
    synchronized (bindings) {
      Map<String, String> own = bindings.get(chosen);
      reexported = own == null ? null : own.get(name);
    }
    if (reexported == null || reexported.equals(qualified)) return null;
    return resolveDefinedClass(types, reexported, hops + 1);
  }

  /**
   * Chooses the script a module path names among the scripts in scope: those that are the module,
   * {@code module.py}, or the package, {@code module/__init__.py}, by whole name or path-component
   * suffix, the first by {@link #moduleRank} (wala/ML#1042).
   *
   * @param scripts The script names in scope.
   * @param module The module path, slash-separated, e.g. {@code pkg/sub}.
   * @return The chosen script, or {@code null} if none matches.
   */
  static String chooseModule(Collection<String> scripts, String module) {
    String chosen = null;
    String chosenRank = null;
    for (String script : scripts)
      for (String file :
          java.util.List.of(
              module + ".py", module + "/" + MODULE_INITIALIZATION_ENTITY_NAME + ".py")) {
        if (!namesModule(script, file)) continue;
        String rank = moduleRank(script, file);
        if (chosenRank == null || rank.compareTo(chosenRank) < 0) {
          chosen = script;
          chosenRank = rank;
        }
      }
    return chosen;
  }

  /**
   * The prefix of the globals holding the defaults of a function defined in the given context: the
   * names of the enclosing entities, outermost first, each followed by {@code /}. The script
   * contributes its signature, which names its path, so same-named functions of two scripts, of two
   * classes or of two enclosing functions get globals of their own (wala/ML#1337). A script under
   * no entry of the PYTHONPATH has no signature and contributes its name instead.
   *
   * @param context The context the function is defined in.
   * @return The prefix; empty when no entity encloses the context.
   */
  private static String defaultsPrefix(WalkContext context) {
    LinkedList<String> names = new LinkedList<>();
    CAstEntity previous = null;
    for (WalkContext c = context; c != null && !(c instanceof RootContext); c = c.getParent()) {
      CAstEntity entity = c.entity();
      if (entity == null || entity == previous) continue;
      previous = entity;
      names.addFirst(
          entity.getKind() == CAstEntity.SCRIPT_ENTITY
              ? Objects.requireNonNullElse(entity.getSignature(), entity.getName())
              : entity.getName());
    }
    StringBuilder prefix = new StringBuilder();
    for (String name : names) prefix.append(name).append('/');
    return prefix.toString();
  }

  /**
   * The order in which scripts matching a module path are preferred: the one with the fewest path
   * components ahead of the match, which is the one nearest the root the path is written from (a
   * script named exactly by the path has none), then a package over a module of the same path in
   * the same directory, as Python's import system takes the package, then by name, so the choice
   * does not depend on map order (wala/ML#1042, as https://github.com/wala/ML/issues/168 did for
   * imports).
   *
   * @param script The matching script name.
   * @param file The module file it matched, {@code m.py} or {@code m/__init__.py}.
   * @return A comparable rank; smaller is preferred.
   */
  private static String moduleRank(String script, String file) {
    long ahead =
        script.chars().filter(c -> c == '/').count() - file.chars().filter(c -> c == '/').count();
    boolean isPackage = file.endsWith("/" + MODULE_INITIALIZATION_ENTITY_NAME + ".py");
    return String.format("%06d %d %s", ahead, isPackage ? 0 : 1, script);
  }

  /**
   * Whether a script name is the given module file, matched as the importer matches it: the whole
   * name, or a suffix starting at a path component.
   */
  private static boolean namesModule(String script, String file) {
    return script.equals(file) || script.endsWith("/" + file);
  }

  /**
   * The dotted names of the modules this file wildcard-imports ({@code from m import *}), most
   * recent first, so a name this file does not bind itself can be expanded through the source
   * module's own import bindings (wala/ML#938). A wildcard import exports the source module's
   * public names, the modules it imported included: with {@code import tensorflow as tf} in the
   * source, the importer's {@code tf.keras.layers.Layer} names the same class. Global reads through
   * such a binding already resolve in the call-graph builder (wala/ML#665); a base class is
   * resolved here, at class-definition time, and that path had never followed the binding, so a
   * class written that way inherited nothing and its {@code add_weight} had no target.
   */
  private final java.util.List<String> wildcardSources = new ArrayList<>();

  /**
   * The import bindings of every module parsed for one analysis, keyed by the type dictionary the
   * loader shares among that analysis's module parsers (one dictionary per analysis, so the
   * registry is per analysis and collectable with it), then by script name. Every module is parsed
   * before any is translated to IR, and a missing base's qualified name is computed at translation
   * time, so a wildcard-importing module finds its source's bindings whatever the parse order.
   */
  private static final Map<CAstTypeDictionaryImpl<String>, Map<String, Map<String, String>>>
      IMPORT_BINDINGS = Collections.synchronizedMap(new java.util.WeakHashMap<>());

  /**
   * Expands the root identifier of a dotted name through {@link #importedNames} to the fully
   * qualified module path it is bound to (e.g. {@code tf.keras.layers.Layer} to {@code
   * tensorflow.keras.layers.Layer} under {@code import tensorflow as tf}).
   *
   * @param dotted a dotted source-level name whose root may be an import binding
   * @return the expanded dotted name, or {@code dotted} unchanged if the root is not an import
   *     binding
   */
  private String expandImportedName(String dotted) {
    int dot = dotted.indexOf('.');
    String root = dot < 0 ? dotted : dotted.substring(0, dot);
    String qualifiedRoot = importedNames.get(root);
    if (qualifiedRoot == null) qualifiedRoot = wildcardBoundRoot(root);
    if (qualifiedRoot == null) {
      return dotted;
    }
    return dot < 0 ? qualifiedRoot : qualifiedRoot + dotted.substring(dot);
  }

  /**
   * Records a module this file wildcard-imports, most recent first (wala/ML#938). Called from both
   * from-import paths: the base visitor's, for modules outside the analysed sources, and the module
   * parser's, which handles an in-scope module itself and never reaches the base visitor.
   *
   * @param module the imported module's dotted name
   */
  protected void noteWildcardSource(String module) {
    wildcardSources.add(0, module);
  }

  /**
   * Resolves a root identifier this file does not bind through the import bindings of the modules
   * it wildcard-imports, most recent import first, as a later wildcard import binds over an earlier
   * one (wala/ML#938). One level only: a source module's own wildcard imports are its bindings to
   * resolve, not this file's. A local definition never reaches here, since the base lookup consults
   * this file's own classes before it asks for a missing type.
   *
   * <p>A source is matched against the registered scripts by path suffix and the first match that
   * binds the root wins, so when two scripts in one analysis end with the same relative path (two
   * source roots, or a vendored copy beside the original), which one's bindings are used depends on
   * the registry's iteration order (wala/ML#941). That is an order the parse-order witness for this
   * method cannot vary; the ambiguity is stated here rather than resolved.
   *
   * @param root the root identifier of a dotted name
   * @return the module path the root is bound to in a wildcard source, or {@code null}
   */
  private String wildcardBoundRoot(String root) {
    Map<String, Map<String, String>> byScript = IMPORT_BINDINGS.get(types);
    if (byScript == null) return null;
    for (String source : wildcardSources) {
      String plain = source.replace('.', '/') + ".py";
      String suffix = "/" + plain;
      synchronized (byScript) {
        for (Map.Entry<String, Map<String, String>> entry : byScript.entrySet()) {
          String script = entry.getKey();
          if (!script.equals(plain) && !script.endsWith(suffix)) continue;
          String bound = entry.getValue().get(root);
          if (bound != null) return bound;
        }
      }
    }
    return null;
  }

  /**
   * Whether a string literal token is an f-string: its prefix includes {@code f}.
   *
   * @param token The token.
   * @return {@code true} iff the token's prefix includes {@code f} or {@code F}.
   */
  private static boolean isFormatted(Token token) {
    String literal = token.getText();
    for (int i = 0; i < literal.length() && Character.isLetter(literal.charAt(i)); i++)
      if (Character.toLowerCase(literal.charAt(i)) == 'f') return true;
    return false;
  }

  /**
   * Whether a {@code =} in a replacement field's expression, outside any brackets, is the
   * self-documenting {@code =} specifier rather than part of an operator such as {@code ==} or
   * {@code <=}: nothing but space separates it from the field's end, its conversion or its format
   * specification.
   *
   * @param text The source text.
   * @param at The index of the {@code =}.
   * @param to The index just past the f-string's body.
   * @return {@code true} iff the {@code =} is the specifier.
   */
  private static boolean isSelfDocumenting(String text, int at, int to) {
    if ("=!<>".indexOf(text.charAt(at - 1)) >= 0 || at + 1 < to && text.charAt(at + 1) == '=')
      return false;
    int i = at + 1;
    while (i < to && Character.isWhitespace(text.charAt(i))) i++;
    return i < to && "}!:".indexOf(text.charAt(i)) >= 0;
  }

  /**
   * The value of a string literal's text, its escapes decoded unless it is raw, as the parser
   * decodes a string literal's.
   *
   * @param literal The text.
   * @param raw Whether the literal is raw.
   * @return The value.
   */
  private static String decode(String literal, boolean raw) {
    return raw
        ? literal
        : Encoding.decode_UnicodeEscape(literal, 0, literal.length(), "strict", true);
  }

  public class CAstVisitor extends AbstractParser.CAstVisitor implements VisitorIF<CAstNode> {
    private final PythonParser.WalkContext context;
    private final WalaPythonParser parser;

    private CAstNode fail(PyObject tree) {
      // pretend it is a no-op for now.
      //			assert false : tree;
      return Ast.makeNode(CAstNode.EMPTY);
    }

    protected CAstVisitor(PythonParser.WalkContext context, WalaPythonParser parser) {
      this.context = context;
      this.parser = parser;
    }

    private Position makePosition(PythonTree p) {
      String s = parser.getText(p.getCharStartIndex(), p.getCharStopIndex());
      String[] lines = s.split("\n");
      int last_col;
      int last_line = p.getLine() + lines.length - 1;
      if ("".equals(s) || lines.length <= 1) {
        last_col = p.getCharPositionInLine() + (p.getCharStopIndex() - p.getCharStartIndex());
      } else {
        assert (lines.length > 1);
        last_col = lines[lines.length - 1].length();
      }

      return new AbstractSourcePosition() {

        @Override
        public URL getURL() {
          try {
            return getParsedURL();
          } catch (IOException e) {
            assert false : e;
            return null;
          }
        }

        @Override
        public Reader getReader() throws IOException {
          return PythonParser.this.getReader();
        }

        @Override
        public int getFirstLine() {
          return p.getLine();
        }

        @Override
        public int getFirstCol() {
          return p.getCharPositionInLine();
        }

        @Override
        public int getLastLine() {
          return last_line;
        }

        @Override
        public int getLastCol() {
          return last_col;
        }

        @Override
        public int getFirstOffset() {
          return p.getCharStartIndex();
        }

        @Override
        public int getLastOffset() {
          return p.getCharStopIndex();
        }
      };
    }

    private CAstNode notePosition(CAstNode n, PythonTree... p) {
      return notePosition(n, 0, p);
    }

    private CAstNode notePosition(CAstNode n, int pad, PythonTree... p) {
      Position pos = makePosition(p[0]);
      if (p.length > 1) {
        Position start = pos;
        Position end = makePosition(p[p.length - 1]);
        pos =
            new AbstractSourcePosition() {

              @Override
              public int getFirstLine() {
                return start.getFirstLine();
              }

              @Override
              public int getLastLine() {
                return end.getLastLine();
              }

              @Override
              public int getFirstCol() {
                return start.getFirstCol();
              }

              @Override
              public int getLastCol() {
                return end.getLastCol() + pad;
              }

              @Override
              public int getFirstOffset() {
                return start.getFirstOffset();
              }

              @Override
              public int getLastOffset() {
                return end.getLastOffset() + pad;
              }

              @Override
              public URL getURL() {
                return start.getURL();
              }

              @Override
              public Reader getReader() throws IOException {
                return start.getReader();
              }
            };
      }
      pushSourcePosition(context, n, pos);
      return n;
    }

    public CAstNode notePosition(CAstNode n, Position pos) {
      pushSourcePosition(context, n, pos);
      return n;
    }

    @Override
    public CAstNode visitAssert(Assert arg0) throws Exception {
      return notePosition(Ast.makeNode(CAstNode.ASSERT, arg0.getInternalTest().accept(this)), arg0);
    }

    private int assign = 0;

    /**
     * Translates a PEP-526 annotated assignment {@code target: annotation [= value]}. In a class
     * body this declares a field (the {@code NamedTuple}/dataclass case, <a
     * href="https://github.com/wala/ML/issues/579">wala/ML#579</a>); the field name and its
     * declaration order are what downstream needs, so emit a field entity mirroring {@code
     * visitAssign}. The annotation expression itself is not modeled. When a value is present it is
     * the field's AST; an annotation-only declaration uses an {@link CAstNode#EMPTY} AST so {@code
     * leaveTypeEntity} records the field but emits no member {@code put} for it.
     *
     * @param arg0 the {@code AnnAssign} AST node to translate.
     * @return the translated {@link CAstNode}.
     * @throws Exception if translating the value or target subtree fails.
     */
    @Override
    public CAstNode visitAnnAssign(AnnAssign arg0) throws Exception {
      expr target = arg0.getInternalTarget();
      expr value = arg0.getInternalValue();
      final CAstNode v =
          value != null
              ? notePosition(value.accept(this), value)
              : Ast.makeNode(CAstNode.VAR, Ast.makeConstant("None"));

      if (context.entity().getKind() == CAstEntity.TYPE_ENTITY) {
        // Only `target: T = value` assigns the class attribute; a bare `target: T` annotation
        // declares the field (name and order) without creating the attribute, matching Python,
        // where it populates `__annotations__` only. Give the annotation-only case an EMPTY AST so
        // leaveTypeEntity records the field but emits no member `put` (wala/ML#579).
        final CAstNode fieldAst = value != null ? v : Ast.makeNode(CAstNode.EMPTY);
        context.addScopedEntity(
            null,
            new AbstractFieldEntity(
                target.getText(),
                PythonCAstToIRTranslator.Any,
                // So the loader can tell an annotated field from an assigned one (wala/ML#1524).
                Collections.singleton(PythonLoader.ANNOTATED),
                false,
                context.entity(),
                makePosition(target),
                makePosition(target)) {
              @Override
              public CAstNode getAST() {
                return fieldAst;
              }

              @Override
              public Position getPosition(int arg) {
                return null;
              }

              @Override
              public Position getNamePosition() {
                return makePosition(target);
              }
            });
        return Ast.makeNode(CAstNode.EMPTY);
      } else if (value != null) {
        /*
         * `target: annotation = value` outside a class body is an ordinary assignment. Mirror
         * `visitAssign`: a simple-name target must be declared (wrapped in a DECL_STMT and
         * registered via addDefinedName), otherwise it is left undeclared and trips leaveVar's
         * symbol assertion.
         */
        CAstNode assign =
            notePosition(
                Ast.makeNode(CAstNode.ASSIGN, notePosition(target.accept(this), target), v),
                target);
        CAstNode targetNode = assign.getChild(0);
        if (targetNode.getKind() == CAstNode.VAR
            && targetNode.getChild(0).getValue() instanceof String) {
          String name = (String) targetNode.getChild(0).getValue();
          context.addDefinedName(name);
          return Ast.makeNode(
              CAstNode.BLOCK_STMT,
              Ast.makeNode(
                  CAstNode.DECL_STMT, Ast.makeConstant(new CAstSymbolImpl(name, CAstType.DYNAMIC))),
              assign);
        }
        return assign;
      } else {
        // An annotation-only declaration outside a class body has no effect on variable binding or
        // dataflow (it records the annotation in `__annotations__`, which is not modeled).
        return Ast.makeNode(CAstNode.EMPTY);
      }
    }

    @Override
    public CAstNode visitAssign(Assign arg0) throws Exception {
      String rvalName = "rval" + assign++;
      CAstNode v = notePosition(arg0.getInternalValue().accept(this), arg0.getInternalValue());

      if (context.entity().getKind() == CAstEntity.TYPE_ENTITY) {
        for (expr lhs : arg0.getInternalTargets()) {
          context.addScopedEntity(
              null,
              new AbstractFieldEntity(
                  lhs.getText(),
                  PythonCAstToIRTranslator.Any,
                  Collections.emptySet(),
                  false,
                  context.entity(),
                  makePosition(lhs),
                  makePosition(lhs)) {
                @Override
                public CAstNode getAST() {
                  return v;
                }

                @Override
                public Position getPosition(int arg) {
                  return null;
                }

                @Override
                public Position getNamePosition() {
                  return makePosition(lhs);
                }
              });
        }
        return Ast.makeNode(CAstNode.EMPTY);
      } else {
        java.util.List<CAstNode> nodes = new ArrayList<CAstNode>();
        if (arg0.getInternalTargets().size() > 1) {
          CAstNode rval =
              Ast.makeNode(
                  CAstNode.DECL_STMT,
                  Ast.makeConstant(new CAstSymbolImpl(rvalName, PythonCAstToIRTranslator.Any)),
                  v);
          nodes.add(rval);
          for (expr lhs : arg0.getInternalTargets()) {
            nodes.add(
                notePosition(
                    Ast.makeNode(
                        CAstNode.ASSIGN,
                        notePosition(lhs.accept(this), lhs),
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(rvalName))),
                    lhs));
          }
        } else {
          for (expr lhs : arg0.getInternalTargets()) {
            nodes.add(
                notePosition(
                    Ast.makeNode(CAstNode.ASSIGN, notePosition(lhs.accept(this), lhs), v), lhs));
          }
        }

        for (int i = 0; i < nodes.size(); i++) {
          CAstNode assign = nodes.get(i);
          if (assign.getChild(0).getKind() == CAstNode.VAR) {
            CAstNode nm = assign.getChild(0).getChild(0);
            if (nm.getValue() instanceof String) {
              context.addDefinedName((String) nm.getValue());
              nodes.set(
                  i,
                  Ast.makeNode(
                      CAstNode.BLOCK_STMT,
                      Ast.makeNode(
                          CAstNode.DECL_STMT,
                          Ast.makeConstant(
                              new CAstSymbolImpl((String) nm.getValue(), CAstType.DYNAMIC))),
                      assign));
            }
          }
        }

        return Ast.makeNode(CAstNode.BLOCK_EXPR, nodes.toArray(new CAstNode[nodes.size()]));
      }
    }

    @Override
    public CAstNode visitAttribute(Attribute arg0) throws Exception {
      return notePosition(
          Ast.makeNode(
              CAstNode.OBJECT_REF,
              notePosition(arg0.getInternalValue().accept(this), arg0.getInternalValue()),
              Ast.makeConstant(arg0.getInternalAttr())),
          arg0,
          arg0.getInternalAttrName());
    }

    @Override
    public CAstNode visitAugAssign(AugAssign arg0) throws Exception {
      if (arg0.getInternalTarget() instanceof Subscript subscript
          && loweredToSliceCall(subscript.getInternalSlice()))
        return this.augmentedSliceStore(arg0, subscript);
      return notePosition(
          Ast.makeNode(
              CAstNode.ASSIGN_POST_OP,
              arg0.getInternalTarget().accept(this),
              arg0.getInternalValue().accept(this),
              translateOperator(arg0.getInternalOp())),
          arg0);
    }

    /**
     * An augmented store into a subscript whose read is a call of the slice builtin, {@code x[i:j]
     * += v} (wala/ML#1130). Python evaluates the subscripted object and each part of the subscript
     * once, reads the subscript by calling {@code __getitem__}, applies the operator, and stores
     * the result by calling {@code __setitem__} with the same key. The object and each part that is
     * no constant or name are held in temporaries; the read is the slice builtin call a read of the
     * subscript lowers to, so both reads of {@code x[i:j]} agree; and the store is the one {@link
     * #sliceStoreTarget} gives.
     *
     * @param assignment The augmented assignment.
     * @param subscript Its target.
     * @return The lowered assignment.
     * @throws Exception if a part of the assignment cannot be translated.
     */
    private CAstNode augmentedSliceStore(AugAssign assignment, Subscript subscript)
        throws Exception {
      java.util.List<CAstNode> block = new ArrayList<>();
      String object = this.bind(subscript.getInternalValue(), block);
      slice s = subscript.getInternalSlice();
      java.util.List<PythonTree> parts = new ArrayList<>();
      for (PythonTree dim : dimensions(s))
        if (dim instanceof Slice bounds) {
          parts.add(bounds.getInternalLower());
          parts.add(bounds.getInternalUpper());
          parts.add(bounds.getInternalStep());
        } else parts.add(dim);
      for (PythonTree part : parts)
        if (part != null && !isEvaluatedWithoutEffect(part))
          boundTemporaries.put(part, this.bind(part, block));
      try {
        CAstNode result =
            Ast.makeNode(
                CAstNode.BINARY_EXPR,
                translateOperator(assignment.getInternalOp()),
                this.sliceRead(subscript, s, Ast.makeNode(CAstNode.VAR, Ast.makeConstant(object))),
                assignment.getInternalValue().accept(this));
        block.add(
            Ast.makeNode(
                CAstNode.ASSIGN,
                this.sliceStoreTarget(
                    subscript, s, Ast.makeNode(CAstNode.VAR, Ast.makeConstant(object))),
                result));
      } finally {
        for (PythonTree part : parts) if (part != null) boundTemporaries.remove(part);
      }
      return notePosition(
          Ast.makeNode(CAstNode.BLOCK_EXPR, block.toArray(new CAstNode[0])), assignment);
    }

    /**
     * Evaluates an expression into a new temporary.
     *
     * @param expression The expression.
     * @param block The statements the temporary's declaration is added to.
     * @return The temporary's name.
     * @throws Exception if the expression cannot be translated.
     */
    private String bind(PythonTree expression, java.util.List<CAstNode> block) throws Exception {
      String name = temporary("temp ");
      block.add(
          Ast.makeNode(
              CAstNode.DECL_STMT,
              Ast.makeConstant(new CAstSymbolImpl(name, PythonCAstToIRTranslator.Any)),
              acceptOrNull(expression)));
      return name;
    }

    /**
     * The dimensions of a subscript that lowers to a call of the slice builtin: the slice itself,
     * each dimension of an {@link ExtSlice}, or each element of a list literal.
     *
     * @param s The subscript's slice, one {@link #loweredToSliceCall} accepts.
     * @return The dimensions.
     */
    private static java.util.List<? extends PythonTree> dimensions(slice s) {
      if (s instanceof Slice) return java.util.List.of(s);
      if (s instanceof ExtSlice) return ((ExtSlice) s).getInternalDims();
      return ((List) s.getChild(0)).getChildren();
    }

    /**
     * Whether evaluating an expression again gives the same value and has no effect: a literal, or
     * a name.
     *
     * @param expression The expression.
     * @return {@code true} iff it may be evaluated twice.
     */
    private static boolean isEvaluatedWithoutEffect(PythonTree expression) {
      PythonTree e =
          expression instanceof Index ? ((Index) expression).getInternalValue() : expression;
      return e instanceof Num || e instanceof Str || e instanceof Name || e instanceof NameConstant;
    }

    @Override
    public CAstNode visitBinOp(BinOp arg0) throws Exception {
      CAstNode l = notePosition(arg0.getInternalLeft().accept(this), arg0.getInternalLeft());
      CAstNode r = notePosition(arg0.getInternalRight().accept(this), arg0.getInternalRight());
      CAstOperator op = translateOperator(arg0.getInternalOp());
      return notePosition(Ast.makeNode(CAstNode.BINARY_EXPR, op, l, r), arg0);
    }

    private CAstOperator translateOperator(operatorType internalOp) {
      switch (internalOp) {
        case Add:
          return CAstOperator.OP_ADD;
        case BitAnd:
          return CAstOperator.OP_BIT_AND;
        case BitOr:
          return CAstOperator.OP_BIT_OR;
        case BitXor:
          return CAstOperator.OP_BIT_XOR;
        case Div:
          return CAstOperator.OP_DIV;
        case FloorDiv:
          return CAstOperator.OP_DIV; // FIXME: need 'quotient'
        case LShift:
          return CAstOperator.OP_LSH;
        case Mod:
          return CAstOperator.OP_MOD;
        case MatMult:
          return PythonCAstOperator.OP_MATMUL;
        case Mult:
          return CAstOperator.OP_MUL;
        case Pow:
          return CAstOperator.OP_POW;
        case RShift:
          return CAstOperator.OP_RSH;
        case Sub:
          return CAstOperator.OP_SUB;
        case UNDEFINED:
        default:
          assert false : internalOp;
          return null;
      }
    }

    @Override
    public CAstNode visitBoolOp(BoolOp arg0) throws Exception {
      Iterator<expr> vs = ReverseIterator.reverse(arg0.getInternalValues().iterator());
      CAstNode v = vs.next().accept(this);
      boolean and;
      switch (arg0.getInternalOp()) {
        case And:
          and = true;
          break;
        case Or:
          and = false;
          break;
        case UNDEFINED:
        default:
          assert false;
          return null;
      }
      // `a and b` and `a or b` evaluate to one of their operands, never to a bool of their own: `a
      // and b` is `a` when `a` is falsy and `b` otherwise, and `a or b` is `a` when `a` is truthy
      // and
      // `b` otherwise. The left operand is evaluated once, into a temporary that is both the test
      // and the selected value; `b` is evaluated only on the branch that needs it.
      while (vs.hasNext()) {
        CAstNode n = vs.next().accept(this);
        String name = "boolop temp " + boolOpTempIndex++;
        CAstNode test = Ast.makeNode(CAstNode.VAR, Ast.makeConstant(name));
        CAstNode left = Ast.makeNode(CAstNode.VAR, Ast.makeConstant(name));
        v =
            notePosition(
                Ast.makeNode(
                    CAstNode.BLOCK_EXPR,
                    Ast.makeNode(
                        CAstNode.DECL_STMT,
                        Ast.makeConstant(new CAstSymbolImpl(name, PythonCAstToIRTranslator.Any)),
                        n),
                    and
                        ? Ast.makeNode(CAstNode.IF_EXPR, test, v, left)
                        : Ast.makeNode(CAstNode.IF_EXPR, test, left, v)),
                arg0);
      }
      return v;
    }

    @Override
    public CAstNode visitBreak(Break arg0) throws Exception {
      PythonTree target = context.getBreakFor(null);
      CAstNode gt = notePosition(Ast.makeNode(CAstNode.GOTO), arg0);

      context.cfg().map(arg0, gt);
      context.cfg().add(arg0, target, null);

      return gt;
    }

    @Override
    public CAstNode visitCall(Call arg0) throws Exception {
      CAstNode attributeRead = constantGetattr(arg0);
      if (attributeRead != null) return attributeRead;

      int i = 0;
      CAstNode args[] =
          new CAstNode[arg0.getInternalArgs().size() + arg0.getInternalKeywords().size() + 1];
      args[i++] = Ast.makeNode(CAstNode.EMPTY);
      for (expr e : arg0.getInternalArgs()) {
        CAstNode argNode = notePosition(e.accept(this), e);
        if (e instanceof Starred) {
          // Wrap a starred (unpacked) positional argument (`*rest`) so the CAst-to-IR translator
          // can tell it apart from an ordinary positional and degrade positional-to-parameter
          // alignment past it. Without this the star is erased (visitStarred returns the inner
          // value unchanged), leaving the unpack indistinguishable from one ordinary argument. The
          // wrapper mirrors the keyword ARRAY_LITERAL form but carries the starred marker in place
          // of a keyword name. See wala/ML#751.
          argNode =
              notePosition(
                  Ast.makeNode(
                      CAstNode.ARRAY_LITERAL,
                      Ast.makeConstant(PythonCAstToIRTranslator.STARRED_ARGUMENT_MARKER),
                      argNode),
                  e);
        }
        args[i++] = argNode;
      }
      for (keyword k : arg0.getInternalKeywords()) {
        args[i++] =
            notePosition(
                Ast.makeNode(
                    CAstNode.ARRAY_LITERAL,
                    Ast.makeConstant(k.getInternalArg()),
                    notePosition(k.getInternalValue().accept(this), k.getInternalValue())),
                k);
      }

      CAstNode f = notePosition(arg0.getInternalFunc().accept(this), arg0.getInternalFunc());

      CAstNode call = notePosition(Ast.makeNode(CAstNode.CALL, f, args), arg0);
      this.addExceptionEdges(arg0, call);
      return call;
    }

    /**
     * {@code getattr(obj, "name")} with a constant name, read as the attribute read {@code
     * obj.name} it denotes, and {@code getattr(obj, "name", default)} as that read where it holds a
     * value and the default otherwise (wala/ML#993). The builtin itself is not modeled, so the call
     * read as a call resolved to nothing. The rewrite is limited to an object that is a name or an
     * attribute chain, which the two arms may evaluate twice without effect; a {@code getattr} with
     * a computed name, keywords, or another object stays a call. The match is by name, so a module
     * that binds its own {@code getattr} is rewritten as well.
     *
     * @param call The call expression.
     * @return The attribute read, or {@code null} when {@code call} is not such a {@code getattr}.
     */
    private CAstNode constantGetattr(Call call) throws Exception {
      if (!(call.getInternalFunc() instanceof Name)
          || !"getattr".equals(((Name) call.getInternalFunc()).getInternalId())
          || !call.getInternalKeywords().isEmpty()) return null;
      java.util.List<expr> args = call.getInternalArgs();
      if (args.size() != 2 && args.size() != 3) return null;
      expr object = args.get(0);
      if (!(object instanceof Name) && !(object instanceof Attribute)) return null;
      if (!(args.get(1) instanceof Str)) return null;
      String name = ((Str) args.get(1)).getInternalS().toString();
      if (args.size() == 2) return attributeRead(object, name, call);
      return notePosition(
          Ast.makeNode(
              CAstNode.IF_EXPR,
              attributeRead(object, name, call),
              attributeRead(object, name, call),
              notePosition(args.get(2).accept(this), args.get(2))),
          call);
    }

    private CAstNode attributeRead(expr object, String name, Call call) throws Exception {
      return notePosition(
          Ast.makeNode(
              CAstNode.OBJECT_REF,
              notePosition(object.accept(this), object),
              Ast.makeConstant(name)),
          call);
    }

    private final Map<String, CAstType> missingTypes = HashMapFactory.make();

    protected CAstType getMissingType(String name) {
      if (!missingTypes.containsKey(name)) {
        missingTypes.put(
            name,
            new MissingType() {

              @Override
              public String getName() {
                return name;
              }

              @Override
              public String qualifiedName() {
                return expandImportedName(name);
              }

              @Override
              public Collection<CAstType> getSupertypes() {
                return Collections.emptySet();
              }
            });
      }

      return missingTypes.get(name);
    }

    /**
     * Reconstructs the dotted source name of a base-class expression (e.g. {@code
     * tf.keras.layers.Layer} for an {@code Attribute} chain) so that a non-local base carries its
     * full path rather than collapsing to the root identifier that {@link expr#getText()} yields
     * for an attribute access (e.g. just {@code tf}). The full path is what a later pass needs to
     * resolve the base against an imported / summary-modeled class. Falls back to {@code getText()}
     * for forms that aren't a {@code Name}/{@code Attribute} chain (e.g. a subscripted generic
     * base). See <a href="https://github.com/wala/ML/issues/571">wala/ML#571</a>.
     *
     * @param e The base-class expression.
     * @return The dotted name of {@code e}.
     */
    private static String dottedName(expr e) {
      if (e instanceof Attribute) {
        Attribute attr = (Attribute) e;
        return dottedName(attr.getInternalValue()) + "." + attr.getInternalAttr();
      }
      return e.getText();
    }

    @Override
    public CAstNode visitClassDef(ClassDef arg0) throws Exception {
      WalkContext parent = this.context;

      CAstType.Class cls =
          new CAstType.Class() {
            @Override
            public Collection<CAstType> getSupertypes() {
              Collection<CAstType> supertypes = HashSetFactory.make();
              for (expr e : arg0.getInternalBases()) {
                try {
                  String baseName = dottedName(e);
                  CAstType type = resolveBaseType(baseName);
                  if (type != null) {
                    supertypes.add(type);
                  } else {
                    supertypes.add(getMissingType(baseName));
                  }
                } catch (Exception e1) {
                  assert false : e1;
                }
              }
              return supertypes;
            }

            @Override
            public String getName() {
              return arg0.getInternalName();
            }

            @Override
            public boolean isInterface() {
              return false;
            }

            @Override
            public Collection<CAstQualifier> getQualifiers() {
              return Collections.emptySet();
            }
          };
      types.map(arg0.getInternalName(), cls);
      localClassTypes.put(arg0.getInternalName(), cls);
      java.util.List<String> baseNames = new ArrayList<>();
      for (expr e : arg0.getInternalBases()) baseNames.add(dottedName(e));
      noteBaseDependencies(baseNames);
      CLASS_REGISTRY
          .computeIfAbsent(types, k -> Collections.synchronizedMap(HashMapFactory.make()))
          .computeIfAbsent(scriptName(), k -> Collections.synchronizedMap(HashMapFactory.make()))
          .putIfAbsent(arg0.getInternalName(), cls);

      // Insertion-ordered so a class's members (notably annotated fields) keep declaration order,
      // which positional NamedTuple/dataclass construction relies on (wala/ML#579).
      Collection<CAstEntity> members = new java.util.LinkedHashSet<>();

      CAstEntity clse =
          new AbstractClassEntity(cls) {

            @Override
            public int getKind() {
              return CAstEntity.TYPE_ENTITY;
            }

            @Override
            public String getName() {
              return cls.getName();
            }

            @Override
            public CAstType getType() {
              return cls;
            }

            @Override
            public Map<CAstNode, Collection<CAstEntity>> getAllScopedEntities() {
              return Collections.singletonMap(null, members);
            }

            @Override
            public Position getPosition(int arg) {
              return null;
            }

            @Override
            public Position getPosition() {
              return makePosition(arg0);
            }

            @Override
            public Position getNamePosition() {
              return makePosition(arg0.getInternalNameNode());
            }
          };

      WalkContext child =
          new WalkContext() {
            private final CAstSourcePositionRecorder pos = new CAstSourcePositionRecorder();

            @Override
            public Map<CAstNode, Collection<CAstEntity>> getScopedEntities() {
              return Collections.singletonMap(null, members);
            }

            @Override
            public PythonTree top() {
              return arg0;
            }

            @Override
            public void addScopedEntity(CAstNode newNode, CAstEntity visit) {
              members.add(visit);
            }

            private WalkContext codeParent() {
              WalkContext p = parent;
              while (p.entity().getKind() == CAstEntity.TYPE_ENTITY) {
                p = p.getParent();
              }
              return p;
            }

            @Override
            public CAstControlFlowRecorder cfg() {
              return (CAstControlFlowRecorder) codeParent().entity().getControlFlow();
            }

            @Override
            public CAstSourcePositionRecorder pos() {
              return pos;
            }

            @Override
            public CAstNodeTypeMapRecorder getNodeTypeMap() {
              return codeParent().getNodeTypeMap();
            }

            @Override
            public PythonTree getContinueFor(String label) {
              assert false;
              return null;
            }

            @Override
            public PythonTree getBreakFor(String label) {
              assert false;
              return null;
            }

            @Override
            public CAstEntity entity() {
              return clse;
            }

            @Override
            public WalkContext getParent() {
              return parent;
            }
          };

      CAstVisitor v = new CAstVisitor(child, parser);
      // A method definition's visit returns its parameter-default initialization block (the
      // assignments to the `<scope>/<method>_default_<k>` globals) when the method has defaults.
      // Those must execute in the scope that executes the class definition, matching Python's
      // def-time default evaluation; discarding them left every method-default global empty
      // (wala/ML#743). Only function-definition returns are collected: other members' returned
      // nodes are class-body forms this statement never executed in the enclosing scope.
      java.util.List<CAstNode> methodDefaultInits = new ArrayList<>();
      for (stmt e : arg0.getInternalBody()) {
        if (!(e instanceof Pass)) {
          CAstNode r = e.accept(v);
          if (r != null && (e instanceof FunctionDef || e instanceof AsyncFunctionDef)) {
            methodDefaultInits.add(r);
          }
        }
      }

      CAstNode x = Ast.makeNode(CAstNode.CLASS_STMT, Ast.makeConstant(clse));
      context.addScopedEntity(x, clse);
      CAstNode result;
      if (methodDefaultInits.isEmpty()) {
        result = x;
      } else {
        methodDefaultInits.add(x);
        result = Ast.makeNode(CAstNode.BLOCK_EXPR, methodDefaultInits.toArray(new CAstNode[0]));
      }
      // A class statement inside a function binds its name in that function's scope, as a nested
      // `def` does. Without the declaration the later read of the name resolved lexically to the
      // script scope, which the definition never wrote, so an instance of the nested class
      // dispatched no inherited method (wala/ML#945).
      if (parent.entity().getKind() == CAstEntity.FUNCTION_ENTITY) {
        parent.addDefinedName(arg0.getInternalName());
        result =
            Ast.makeNode(
                CAstNode.BLOCK_STMT,
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(arg0.getInternalName(), CAstType.DYNAMIC))),
                result);
      }
      return result;
    }

    private int compareTmp = 0;

    private CAstNode compare(CAstNode lhs, Iterator<cmpopType> ops, Iterator<expr> rhss)
        throws Exception {
      if (ops.hasNext()) {
        String cmpTemp = "cmp" + compareTmp++;

        CAstOperator op = translateOperator(ops.next());
        CAstNode val = rhss.next().accept(this);

        CAstNode compareExpr;
        compareExpr =
            op == CAstOperator.OP_IN
                ? Ast.makeNode(
                    CAstNode.IS_DEFINED_EXPR,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant(cmpTemp)),
                    lhs)
                : op == CAstOperator.OP_NOT_IN
                    ? Ast.makeNode(
                        CAstNode.UNARY_EXPR,
                        CAstOperator.OP_NOT,
                        Ast.makeNode(
                            CAstNode.IS_DEFINED_EXPR,
                            Ast.makeNode(CAstNode.VAR, Ast.makeConstant(cmpTemp)),
                            lhs))
                    : Ast.makeNode(
                        CAstNode.BINARY_EXPR,
                        op,
                        lhs,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(cmpTemp)));

        return Ast.makeNode(
            CAstNode.LOCAL_SCOPE,
            Ast.makeNode(
                CAstNode.BLOCK_EXPR,
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(cmpTemp, PythonCAstToIRTranslator.Any)),
                    val),
                ops.hasNext()
                    ? Ast.makeNode(
                        CAstNode.IF_EXPR,
                        compareExpr,
                        Ast.makeConstant(true),
                        compare(Ast.makeNode(CAstNode.VAR, Ast.makeConstant(cmpTemp)), ops, rhss))
                    : compareExpr));

      } else {
        return Ast.makeConstant(false);
      }
    }

    private CAstOperator translateOperator(cmpopType next) {
      switch (next) {
        // An identity test is no equality test (wala/ML#1078): `==` may be overloaded, as a
        // tensor's elementwise comparison, and compares values, while `is` compares objects.
        // The strict operators keep the two apart in the IR.
        case Is:
          return CAstOperator.OP_STRICT_EQ;
        case Eq:
          return CAstOperator.OP_EQ;
        case Gt:
          return CAstOperator.OP_GT;
        case GtE:
          return CAstOperator.OP_GE;
        case Lt:
          return CAstOperator.OP_LT;
        case LtE:
          return CAstOperator.OP_LE;
        case IsNot:
          return CAstOperator.OP_STRICT_NE;
        case NotEq:
          return CAstOperator.OP_NE;
        case In:
          return CAstOperator.OP_IN;
        case NotIn:
          return CAstOperator.OP_NOT_IN;
        case UNDEFINED:
        default:
          assert false : next;
          return null;
      }
    }

    @Override
    public CAstNode visitCompare(Compare arg0) throws Exception {
      return notePosition(
          compare(
              arg0.getInternalLeft().accept(this),
              arg0.getInternalOps().iterator(),
              arg0.getInternalComparators().iterator()),
          arg0);
    }

    @Override
    public CAstNode visitContinue(Continue arg0) throws Exception {
      PyObject target = context.getContinueFor(null);
      context.cfg().add(arg0, target, null);
      CAstNode gt = notePosition(Ast.makeNode(CAstNode.GOTO), arg0);
      context.cfg().map(arg0, gt);
      return gt;
    }

    @Override
    public CAstNode visitDelete(Delete arg0) throws Exception {
      int i = 0;
      CAstNode[] dels = new CAstNode[arg0.getInternalTargets().size()];
      for (expr e : arg0.getInternalTargets()) {
        // A subscript target passes its container and its key, `None` for a slice's, and an
        // attribute target its object and the attribute's name, rather than the value it reads, so
        // a reader can tell what the statement deletes from (wala/ML#1239).
        CAstNode owner = null, key = null;
        if (e instanceof Subscript subscript) {
          owner = acceptOrNull(subscript.getInternalValue());
          slice index = subscript.getInternalSlice();
          key = index instanceof Index ? acceptOrNull(index) : Ast.makeConstant(null);
        } else if (e instanceof Attribute attribute) {
          owner = acceptOrNull(attribute.getInternalValue());
          key = Ast.makeConstant(attribute.getInternalAttr());
        }
        if (owner != null) {
          dels[i++] =
              notePosition(
                  Ast.makeNode(
                      CAstNode.CALL,
                      Ast.makeNode(CAstNode.VAR, Ast.makeConstant("__delete__")),
                      Ast.makeNode(CAstNode.EMPTY),
                      owner,
                      key),
                  e);
          continue;
        }
        dels[i++] =
            notePosition(
                Ast.makeNode(
                    CAstNode.CALL,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant("__delete__")),
                    e.accept(this)),
                e);
      }

      return Ast.makeNode(CAstNode.BLOCK_EXPR, dels);
    }

    @Override
    public CAstNode visitDict(Dict arg0) throws Exception {
      int i = 0;
      CAstNode args[] = new CAstNode[arg0.getInternalKeys().size() * 2 + 1];
      Iterator<expr> keys = arg0.getInternalKeys().iterator();
      Iterator<expr> vals = arg0.getInternalValues().iterator();
      args[i++] = Ast.makeNode(CAstNode.NEW, Ast.makeConstant("dict"));
      while (keys.hasNext()) {
        args[i++] = keys.next().accept(this);
        args[i++] = vals.next().accept(this);
      }
      return notePosition(Ast.makeNode(CAstNode.OBJECT_LITERAL, args), arg0);
    }

    @Override
    public CAstNode visitDictComp(DictComp arg0) throws Exception {
      String dictName = temporary("temp ");
      CAstNode body =
          Ast.makeNode(
              CAstNode.ASSIGN,
              Ast.makeNode(
                  CAstNode.OBJECT_REF,
                  Ast.makeNode(CAstNode.VAR, Ast.makeConstant(dictName)),
                  arg0.getInternalKey().accept(this)),
              arg0.getInternalValue().accept(this));

      return Ast.makeNode(
          CAstNode.BLOCK_EXPR,
          Ast.makeNode(
              CAstNode.DECL_STMT,
              Ast.makeConstant(new CAstSymbolImpl(dictName, PythonCAstToIRTranslator.Any)),
              Ast.makeNode(CAstNode.NEW, Ast.makeConstant("dict"))),
          doGenerators(
              arg0.getInternalGenerators(),
              body,
              PythonCAstToIRTranslator.COMPREHENSION_ITERATION_PROTOCOL_MARKER),
          Ast.makeNode(CAstNode.VAR, Ast.makeConstant(dictName)));
    }

    @Override
    public CAstNode visitEllipsis(Ellipsis arg0) throws Exception {
      // Emit a distinct constant node for `...` so downstream analyses (e.g., ndarray subscript
      // shape inference) can tell ellipsis apart from `None`, which `visitNameConstant` currently
      // translates to Java `null`. Prior behavior returned `CAstNode.EMPTY` via `fail(arg0)`,
      // which collapsed ellipsis and `None` into indistinguishable IR. See wala/ML#356.
      return notePosition(Ast.makeConstant(PythonTypes.ELLIPSIS), arg0);
    }

    @Override
    public CAstNode visitExceptHandler(ExceptHandler arg0) throws Exception {
      return fail(arg0);
    }

    @Override
    public CAstNode visitExpr(Expr arg0) throws Exception {
      return notePosition(arg0.getInternalValue().accept(this), arg0);
    }

    @Override
    public CAstNode visitExpression(Expression arg0) throws Exception {
      return notePosition(arg0.getInternalBody().accept(this), arg0);
    }

    @Override
    public CAstNode visitExtSlice(ExtSlice arg0) throws Exception {
      int i = 0;
      CAstNode children[] = new CAstNode[arg0.getInternalDims().size()];
      for (slice x : arg0.getInternalDims()) {
        children[i++] = x.accept(this);
      }
      return notePosition(Ast.makeNode(CAstNode.ARRAY_REF, children), arg0);
    }

    @Override
    public CAstNode visitFor(For arg0) throws Exception {
      PyObject target = arg0.getTarget();
      PyObject iter = arg0.getIter();
      java.util.List<stmt> internalBody = arg0.getInternalBody();

      return handleFor(target, iter, internalBody);
    }

    private CAstNode handleFor(PyObject target, PyObject iter, java.util.List<stmt> internalBody)
        throws Exception {
      Pass b = new Pass();
      Pass c = new Pass();
      LoopContext x = new LoopContext(context, b, c);
      CAstVisitor child = new CAstVisitor(x, parser);

      CAstNode breakStmt = b.accept(this);
      context.cfg().map(b, breakStmt);

      CAstNode continueStmt = c.accept(this);
      context.cfg().map(c, continueStmt);

      int i = 0;
      CAstNode[] body = new CAstNode[internalBody.size()];
      for (stmt s : internalBody) {
        body[i++] = s.accept(child);
      }

      comprehension g = new comprehension();
      g.setIter(iter);
      g.setTarget(target);

      return Ast.makeNode(
          CAstNode.BLOCK_EXPR,
          doGenerators(
              Collections.singletonList(g),
              Ast.makeNode(
                  CAstNode.BLOCK_EXPR, Ast.makeNode(CAstNode.BLOCK_EXPR, body), continueStmt),
              PythonCAstToIRTranslator.ITERATION_PROTOCOL_MARKER),
          breakStmt);
    }

    @Override
    public CAstNode visitFunctionDef(FunctionDef arg0) throws Exception {
      arguments aa = arg0.getInternalArgs();
      java.util.List<arg> args = aa.getInternalArgs();
      // Everything appended below is a formal parameter, but none of them can receive one of the
      // positional defaults, which apply to the last parameters of the plain positional list.
      // Anything locating the defaulted range by counting back from the end of the combined array
      // must discount them or it binds every default one slot to the right (wala/ML#843).
      int trailingNonDefaultable = 0;
      // `*args` precedes `**kwargs`, as in the declaration: the formal right after the plain
      // positionals is the one an extra positional argument binds to, and with `**kwargs` there
      // a wrapper's forwarded argument landed in `kwargs` and its `args` stayed empty
      // (wala/ML#188).
      if (aa.getInternalVararg() != null) {
        args = new LinkedList<>(args);
        args.add(aa.getInternalVararg());
        trailingNonDefaultable++;
      }
      if (aa.getInternalKwarg() != null) {
        args = new LinkedList<>(args);
        args.add(aa.getInternalKwarg());
        trailingNonDefaultable++;
      }
      // Keyword-only parameters (declared after a bare `*` or `*args`) are formal parameters too;
      // include them so downstream analyses can bind call-site keyword arguments to them
      // (wala/ML#596). Without this they have no value number and cannot be tensor-typed.
      if (aa.getInternalKwonlyargs() != null && !aa.getInternalKwonlyargs().isEmpty()) {
        args = new LinkedList<>(args);
        args.addAll(aa.getInternalKwonlyargs());
        trailingNonDefaultable += aa.getInternalKwonlyargs().size();
      }
      java.util.List<CAstNode> x = decorators(arg0.getInternalDecorator_list());
      return defineFunction(
          arg0.getInternalName(),
          args,
          arg0.getInternalBody(),
          arg0,
          makePosition(arg0.getInternalNameNode()),
          codeBody,
          aa.getInternalDefaults(),
          x,
          trailingNonDefaultable);
    }

    /**
     * Bare decorators ({@code @d}) mapped from the zero-argument {@link CAstNode#CALL} their
     * annotation carries to the callee expression the decorator applies (wala/ML#188). The grammar
     * builds a bare decorator as a call with no arguments, which the annotation keeps so that the
     * name and argument miners in {@link Util} see one shape for {@code @d} and {@code @d()}; the
     * application, however, must be {@code d(f)}, not {@code d()(f)}.
     */
    private final Map<CAstNode, CAstNode> bareDecoratorCallees = new IdentityHashMap<>();

    /**
     * The decorator expressions of a function definition, in source order, as the annotations
     * record them. A bare decorator is recorded as a zero-argument call over its callee, and its
     * callee is noted in {@link #bareDecoratorCallees}.
     *
     * @param decoratorList The definition's decorator expressions; {@code null} when there are
     *     none.
     * @return The decorator nodes, in source order.
     */
    private java.util.List<CAstNode> decorators(java.util.List<expr> decoratorList)
        throws Exception {
      java.util.List<CAstNode> ret = new ArrayList<>();
      if (decoratorList == null) return ret;
      for (expr f : decoratorList) {
        // The grammar gives a bare decorator's call no token: only `@d(...)` has a parenthesis.
        if (f instanceof Call && ((Call) f).getToken() == null) {
          Call bare = (Call) f;
          CAstNode callee =
              notePosition(bare.getInternalFunc().accept(this), bare.getInternalFunc());
          CAstNode call =
              notePosition(Ast.makeNode(CAstNode.CALL, callee, Ast.makeNode(CAstNode.EMPTY)), f);
          bareDecoratorCallees.put(call, callee);
          ret.add(call);
        } else ret.add(f.accept(this));
      }
      return ret;
    }

    /**
     * The decorator expressions to apply to a function, in application order: Python applies the
     * decorator nearest the {@code def} first, so this is the reverse of source order, and a bare
     * decorator applies its callee (see {@link #bareDecoratorCallees}).
     *
     * @param dynamicAnnotations The decorator nodes, in source order.
     * @return The expressions whose values the function is passed to, in turn.
     */
    private java.util.List<CAstNode> appliedDecorators(Iterable<CAstNode> dynamicAnnotations) {
      java.util.List<CAstNode> ret = new ArrayList<>();
      for (CAstNode node : dynamicAnnotations)
        ret.add(0, bareDecoratorCallees.getOrDefault(node, node));
      return ret;
    }

    private <R extends PythonTree, S extends PythonTree> CAstNode defineFunction(
        String functionName,
        java.util.List<R> arguments,
        java.util.List<S> body,
        PythonTree function,
        Position namePos,
        CAstType superType,
        java.util.List<expr> defaults,
        Iterable<CAstNode> dynamicAnnotations)
        throws Exception {
      return defineFunction(
          functionName,
          arguments,
          body,
          function,
          namePos,
          superType,
          defaults,
          dynamicAnnotations,
          0);
    }

    /**
     * @param trailingNonDefaultable How many of the trailing formals cannot receive a positional
     *     default: the {@code *args} and {@code **kwargs} formals and any keyword-only parameters.
     *     See {@link com.ibm.wala.cast.python.loader.StarFormalDeclaration} (wala/ML#843).
     */
    private <R extends PythonTree, S extends PythonTree> CAstNode defineFunction(
        String functionName,
        java.util.List<R> arguments,
        java.util.List<S> body,
        PythonTree function,
        Position namePos,
        CAstType superType,
        java.util.List<expr> defaults,
        Iterable<CAstNode> dynamicAnnotations,
        int trailingNonDefaultable)
        throws Exception {

      if (defaults != null) {
        defaults = new ArrayList<>(defaults);
        while (defaults.remove(null))
          ;
      }

      int i = 0;
      CAstNode[] nodes = new CAstNode[body.size()];

      CAstNode[] defaultVars;
      CAstNode[] defaultCode;
      if (defaults != null && defaults.size() > 0) {
        int arg = 0;
        defaultVars = new CAstNode[defaults.size()];
        defaultCode = new CAstNode[defaults.size()];
        // A function's default globals carry the scope that defines it: every Keras layer defines
        // `call` (wala/ML#743), and every script of a project may define `main` (wala/ML#1337), so
        // an unqualified `main_default_<k>` would union all their defaults into one global.
        String defaultsPrefix = defaultsPrefix(context);
        for (expr dflt : defaults) {
          String name = defaultsPrefix + functionName + "_default_" + arg;
          context.root().addGlobal(name);
          defaultCode[arg] =
              Ast.makeNode(
                  CAstNode.ASSIGN,
                  Ast.makeNode(CAstNode.VAR, Ast.makeConstant(name)),
                  dflt.accept(this));
          defaultVars[arg++] = Ast.makeNode(CAstNode.VAR, Ast.makeConstant(name));
        }
      } else {
        defaultVars = defaultCode = new CAstNode[0];
      }

      class PythonCodeType implements CAstType {

        @Override
        public Collection<CAstType> getSupertypes() {
          return Collections.singleton(superType);
        }

        @Override
        public String getName() {
          return functionName;
        }

        public CAstType getReturnType() {
          return CAstType.DYNAMIC;
        }

        public Collection<CAstType> getExceptionTypes() {
          return Collections.singleton(CAstType.DYNAMIC);
        }

        public java.util.List<CAstType> getArgumentTypes() {
          java.util.List<CAstType> types = new ArrayList<CAstType>();
          for (int i = 0; i < getArgumentCount() + 1; i++) {
            types.add(CAstType.DYNAMIC);
          }
          return types;
        }

        public int getArgumentCount() {
          int sz = 1;
          for (Object e : arguments) {
            sz += (e instanceof Tuple) ? ((Tuple) e).getInternalElts().size() : 1;
          }
          return sz + 1;
        }

        @Override
        public String toString() {
          return getName();
        }
      }
      ;

      java.util.List<CAstNode> appliedDecorators = appliedDecorators(dynamicAnnotations);

      Collection<CAstAnnotation> annotations = new ArrayList<>();

      for (CAstNode node : dynamicAnnotations) {
        CAstAnnotation cAstAnnotation =
            new CAstAnnotation() {
              @Override
              public CAstType getType() {
                return PythonTypes.CAST_DYNAMIC_ANNOTATION;
              }

              @Override
              public Map<String, Object> getArguments() {
                Map<String, Object> map = new HashMap<>();
                map.put(DYNAMIC_ANNOTATION_KEY, node);
                return map;
              }

              @Override
              public String toString() {
                return this.getArguments().getOrDefault(DYNAMIC_ANNOTATION_KEY, this).toString();
              }
            };

        annotations.add(cAstAnnotation);

        if (LOGGER.isLoggable(Level.INFO))
          Util.getName(cAstAnnotation).ifPresent(n -> LOGGER.info("Found decorator: " + n));
      }

      boolean staticMethod =
          getNames(annotations).stream().anyMatch(s -> s.equals(STATIC_METHOD_ANNOTATION_NAME));

      CAstType functionType;
      // A comprehension's filter is a synthetic function like its element lambda, also when the
      // comprehension is built in a class's own scope (a method's default value); it is told apart
      // by its supertype rather than by a name prefix, so a user method named `filter_...` is
      // untouched (wala/ML#917).
      boolean isMethod =
          context.entity().getKind() == CAstEntity.TYPE_ENTITY
              && arguments.size() > 0
              && !functionName.startsWith("lambda")
              && !functionName.startsWith("comprehension")
              && superType != filter;
      if (isMethod) {
        class PythonMethod extends PythonCodeType implements CAstType.Method {
          @Override
          public CAstType getDeclaringType() {
            return context.entity().getType();
          }

          @Override
          public boolean isStatic() {
            return staticMethod;
          }
        }
        ;

        functionType = new PythonMethod();
      } else {
        class PythonFunction extends PythonCodeType implements CAstType.Function {}
        ;

        functionType = new PythonFunction();
      }

      int x = 0;
      int sz = countArguments(arguments);
      String[] argumentNames = new String[sz];
      int[] argumentMap = new int[sz];
      int argIndex = 0;
      argumentNames[x++] = "the function";
      argumentMap[argIndex++] = 0;
      for (Object a : arguments) {
        x = handleFunctionArguments(x, argumentNames, argumentMap, argIndex, a);
        argIndex++;
      }

      // The `*args` and `**kwargs` formals follow the plain positionals, in that order, after the
      // function object at index 0 (wala/ML#991).
      int varargsParameter = -1;
      int keywordsParameter = -1;
      if (function instanceof FunctionDef) {
        arguments declared = ((FunctionDef) function).getInternalArgs();
        int next = 1 + declared.getInternalArgs().size();
        if (declared.getInternalVararg() != null) varargsParameter = next++;
        if (declared.getInternalKwarg() != null) keywordsParameter = next;
      }
      int varargs = varargsParameter;
      int keywords = keywordsParameter;

      class PythonCodeEntity extends AbstractCodeEntity
          implements PythonGlobalsEntity, DynamicAnnotatableEntity, StarFormalDeclaration {

        @Override
        public int getNumberOfTrailingNonDefaultableParameters() {
          return trailingNonDefaultable;
        }

        @Override
        public int getVarargsParameter() {
          return varargs;
        }

        @Override
        public int getKeywordsParameter() {
          return keywords;
        }

        private final java.util.Set<String> downwardGlobals;

        private final Collection<CAstAnnotation> annotations;

        /**
         * Whether this function is a generator, i.e., its body contains a {@code yield} (or {@code
         * yield from}). Known only after the body has been visited, hence mutable.
         */
        private boolean generator;

        @Override
        public Iterable<CAstNode> dynamicAnnotations() {
          return appliedDecorators;
        }

        protected PythonCodeEntity(
            CAstType type,
            java.util.Set<String> downwardGlobals,
            Collection<CAstAnnotation> annotations) {
          super(type);
          this.downwardGlobals = downwardGlobals;
          this.annotations = annotations;
        }

        @Override
        public Collection<CAstAnnotation> getAnnotations() {
          return this.annotations;
        }

        @Override
        public int getKind() {
          return CAstEntity.FUNCTION_ENTITY;
        }

        /**
         * Marks this function as a generator, adding a {@code return} of the function object to its
         * AST so that calling it evaluates to the object accumulating its yields.
         *
         * @param generator Whether the function's body contains a {@code yield} (or {@code yield
         *     from}).
         */
        protected void setGenerator(boolean generator) {
          this.generator = generator;
        }

        /**
         * Prepends a conditional {@code return} of the enclosing function object to the given body
         * when this function is a generator, so that calling it evaluates to the object carrying
         * the yields written to {@value PythonTypes#GENERATOR_CONTENT_FIELD_NAME} (wala/ML#696).
         *
         * <p>The {@code return} is guarded by a test on the (non-constant) function object rather
         * than appended after the body: a generator body commonly ends in {@code while True:},
         * which the translator emits as an unconditional back edge, leaving any trailing statement
         * unreachable and dropped from the IR. Both branches of a non-constant test survive
         * translation, so the {@code return} stays reachable while the body is still analyzed on
         * the fall-through path.
         *
         * @param body The function body {@link CAstNode} to extend.
         * @return The given body, with the guarded {@code return} prepended when this function is a
         *     generator.
         */
        private CAstNode prependGeneratorReturn(CAstNode body) {
          if (!generator) return body;
          CAst Ast = PythonParser.Ast;
          return Ast.makeNode(
              CAstNode.BLOCK_STMT,
              Ast.makeNode(
                  CAstNode.IF_STMT,
                  Ast.makeNode(CAstNode.VAR, Ast.makeConstant("the function")),
                  Ast.makeNode(
                      CAstNode.RETURN,
                      Ast.makeNode(CAstNode.VAR, Ast.makeConstant("the function")))),
              body);
        }

        @Override
        public CAstNode getAST() {
          if (function instanceof FunctionDef) {

            boolean classMethod =
                getNames(annotations).stream()
                    .anyMatch(s -> s.equals(CLASS_METHOD_ANNOTATION_NAME));

            // Only add object metadata for non-static and non-class methods.
            if (isMethod && !staticMethod && !classMethod) {
              CAst Ast = PythonParser.Ast;

              CAstNode[] newNodes = new CAstNode[nodes.length + 2];
              System.arraycopy(nodes, 0, newNodes, 2, nodes.length);

              newNodes[0] =
                  Ast.makeNode(
                      CAstNode.DECL_STMT,
                      Ast.makeConstant(new CAstSymbolImpl("super", PythonCAstToIRTranslator.Any)),
                      Ast.makeNode(CAstNode.NEW, Ast.makeConstant("superfun")));
              newNodes[1] =
                  Ast.makeNode(
                      CAstNode.BLOCK_STMT,
                      Ast.makeNode(
                          CAstNode.ASSIGN,
                          Ast.makeNode(
                              CAstNode.OBJECT_REF,
                              Ast.makeNode(CAstNode.VAR, Ast.makeConstant("super")),
                              Ast.makeConstant("$class")),
                          Ast.makeNode(
                              CAstNode.VAR,
                              Ast.makeConstant(context.entity().getType().getName()))),
                      Ast.makeNode(
                          CAstNode.ASSIGN,
                          Ast.makeNode(
                              CAstNode.OBJECT_REF,
                              Ast.makeNode(CAstNode.VAR, Ast.makeConstant("super")),
                              Ast.makeConstant("$self")),
                          Ast.makeNode(CAstNode.VAR, Ast.makeConstant(getArgumentNames()[1]))));

              return prependGeneratorReturn(
                  PythonParser.Ast.makeNode(CAstNode.BLOCK_STMT, newNodes));
            } else {
              return prependGeneratorReturn(PythonParser.Ast.makeNode(CAstNode.BLOCK_STMT, nodes));
            }
          } else {
            return PythonParser.Ast.makeNode(
                CAstNode.RETURN, PythonParser.Ast.makeNode(CAstNode.BLOCK_EXPR, nodes));
          }
        }

        @Override
        public String getName() {
          return functionName;
        }

        @Override
        public String[] getArgumentNames() {
          return argumentNames;
        }

        @Override
        public CAstNode[] getArgumentDefaults() {
          return defaultVars;
        }

        @Override
        public int getArgumentCount() {
          return argumentNames.length;
        }

        @Override
        public Collection<CAstQualifier> getQualifiers() {
          return Collections.emptySet();
        }

        @Override
        public Position getPosition() {
          return makePosition(function);
        }

        @Override
        public Position getPosition(int arg) {
          return makePosition(arguments.get(argumentMap[arg]));
        }

        @Override
        public Position getNamePosition() {
          return namePos;
        }

        @Override
        public java.util.Set<String> downwardGlobals() {
          return downwardGlobals;
        }
      }
      ;

      java.util.Set<String> downwardGlobals = HashSetFactory.make();

      PythonCodeEntity fun = new PythonCodeEntity(functionType, downwardGlobals, annotations);

      PythonParser.FunctionContext child =
          new PythonParser.FunctionContext(context, fun, downwardGlobals, function);
      CAstVisitor cv = new CAstVisitor(child, parser);
      for (S s : body) {
        nodes[i++] = s.accept(cv);
      }

      fun.setGenerator(child.isGenerator());

      if (isMethod) {
        context.addScopedEntity(null, fun);
        if (defaultCode.length == 0) {
          return null;
        } else {
          return Ast.makeNode(CAstNode.BLOCK_EXPR, defaultCode);
        }

      } else {
        CAstNode stmt = Ast.makeNode(CAstNode.FUNCTION_EXPR, Ast.makeConstant(fun));
        context.addScopedEntity(stmt, fun);
        CAstNode val =
            !(function instanceof FunctionDef)
                ? stmt
                : Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(
                        new CAstSymbolImpl(fun.getName(), PythonCAstToIRTranslator.Any)),
                    stmt);

        if (defaultCode.length == 0) {
          return val;
        } else {
          return Ast.makeNode(
              CAstNode.BLOCK_EXPR, Ast.makeNode(CAstNode.BLOCK_EXPR, defaultCode), val);
        }
      }
    }

    private <R extends PythonTree> int countArguments(java.util.List<R> arguments) {
      int sz = 1;
      for (Object e : arguments) {
        sz += (e instanceof Tuple) ? countArguments(((Tuple) e).getInternalElts()) : 1;
      }
      return sz;
    }

    private int handleFunctionArguments(
        int x, String[] argumentNames, int[] argumentMap, int ai, Object a) throws Exception {
      if (a instanceof Tuple) {
        Tuple t = (Tuple) a;
        for (expr e : t.getInternalElts()) {
          x = handleFunctionArguments(x, argumentNames, argumentMap, ai, e);
        }
      } else if (a instanceof arg) {
        String name = ((arg) a).getInternalArg();
        argumentMap[x] = ai;
        argumentNames[x++] = name;
      } else if (a instanceof Name) {
        String name = ((Name) a).getText();
        argumentMap[x] = ai;
        argumentNames[x++] = name;
      } else {
        assert false : "unexpected " + a;
      }
      return x;
    }

    @Override
    public CAstNode visitGeneratorExp(GeneratorExp arg0) throws Exception {
      // A generator expression lowers like a list comprehension (wala/ML#701): the analysis is
      // flow-insensitive, so eagerly materializing the lazily-yielded elements into a list is a
      // sound over-approximation, and iteration reaches the yielded values through the same
      // comprehension machinery.
      return visitComp(arg0.getInternalElt(), arg0.getInternalGenerators(), PythonTypes.list);
    }

    @Override
    public CAstNode visitGlobal(Global arg0) throws Exception {
      java.util.List<Name> internalNames = arg0.getInternalNameNodes();

      internalNames.forEach(n -> context.addGlobal(n.getText()));

      CAstNode[] x = new CAstNode[arg0.getInternalNameNodes().size()];
      for (int i = 0; i < x.length; i++) x[i] = internalNames.get(i).accept(this);
      return Ast.makeNode(CAstNode.GLOBAL_DECL, x);
    }

    private CAstNode block(java.util.List<stmt> block) throws Exception {
      java.util.List<CAstNode> x = new LinkedList<>();
      for (int i = 0; i < block.size(); i++) {
        CAstNode y = block.get(i).accept(this);
        if (y != null) {
          x.add(y);
        }
      }
      return Ast.makeNode(CAstNode.BLOCK_STMT, x.toArray(new CAstNode[x.size()]));
    }

    @Override
    public CAstNode visitIf(If arg0) throws Exception {
      return notePosition(
          Ast.makeNode(
              CAstNode.IF_STMT,
              arg0.getInternalTest().accept(this),
              block(arg0.getInternalBody()),
              block(arg0.getInternalOrelse())),
          arg0);
    }

    @Override
    public CAstNode visitIfExp(IfExp arg0) throws Exception {
      return notePosition(
          Ast.makeNode(
              CAstNode.IF_EXPR,
              arg0.getInternalTest().accept(this),
              arg0.getInternalBody().accept(this),
              arg0.getInternalOrelse().accept(this)),
          arg0);
    }

    private String name(alias n) {
      String s = n.getInternalAsname() == null ? n.getInternalName() : n.getInternalAsname();
      if (s.contains(".")) {
        s = s.substring(s.lastIndexOf('.') + 1);
      }
      return s;
    }

    @Override
    public CAstNode visitImport(Import arg0) throws Exception {
      int i = 0;
      CAstNode[] elts = new CAstNode[arg0.getInternalNames().size()];
      for (alias n : arg0.getInternalNames()) {
        importedNames.put(name(n), n.getInternalName());
        CAstNode obj = importAst(arg0, n.getInternalNameNodes());
        elts[i++] =
            notePosition(
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(name(n), PythonCAstToIRTranslator.Any)),
                    obj != null
                        ? obj
                        : Ast.makeNode(
                            CAstNode.PRIMITIVE,
                            Ast.makeConstant("import"),
                            Ast.makeConstant(n.getInternalName()))),
                n);
      }
      return Ast.makeNode(CAstNode.BLOCK_STMT, elts);
    }

    @Override
    public CAstNode visitImportFrom(ImportFrom arg0) throws Exception {
      String tree = "importTree" + (++tmpIndex);
      CAstNode[] elts = new CAstNode[arg0.getInternalNames().size() + 1];

      elts[0] =
          notePosition(
              Ast.makeNode(
                  CAstNode.DECL_STMT,
                  Ast.makeConstant(new CAstSymbolImpl(tree, PythonCAstToIRTranslator.Any)),
                  importAst(arg0, arg0.getInternalModuleNames())),
              arg0);

      int i = 1;
      String moduleName =
          arg0.getInternalModuleNames().stream()
              .map(Name::getInternalId)
              .collect(Collectors.joining("."));
      for (alias n : arg0.getInternalNames()) {
        java.util.List<Name> nn = n.getInternalNameNodes();
        if ("*".equals(n.getInternalName())) noteWildcardSource(moduleName);
        if (nn == null) {
          assert n.getInternalName().equals("*");
        } else {
          importedNames.put(name(n), moduleName + "." + n.getInternalName());
        }
        elts[i++] =
            notePosition(
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(name(n), PythonCAstToIRTranslator.Any)),
                    Ast.makeNode(
                        CAstNode.OBJECT_REF,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tree)),
                        Ast.makeConstant(n.getInternalName()))),
                nn == null ? n : nn.get(nn.size() - 1));
      }

      return Ast.makeNode(CAstNode.BLOCK_STMT, elts);
    }

    private final boolean wholeStatement = true;

    private <T1 extends stmt> CAstNode importAst(T1 importNode, java.util.List<Name> names) {
      CAstNode importAst =
          notePosition(
              Ast.makeNode(
                  CAstNode.PRIMITIVE,
                  Ast.makeConstant("import"),
                  Ast.makeConstant(names.get(0).getInternalId())),
              wholeStatement ? importNode : names.get(0));
      for (int i = 1; i < names.size(); i++) {
        importAst =
            notePosition(
                Ast.makeNode(
                    CAstNode.OBJECT_REF, importAst, Ast.makeConstant(names.get(i).getInternalId())),
                names.get(i));
      }
      return importAst;
    }

    @Override
    public CAstNode visitIndex(Index arg0) throws Exception {
      return arg0.getInternalValue().accept(this);
    }

    @Override
    public CAstNode visitInteractive(Interactive arg0) throws Exception {
      return fail(arg0);
    }

    private CAstType lambda =
        new CAstType() {

          @Override
          public String getName() {
            return "lambda";
          }

          @Override
          public Collection<CAstType> getSupertypes() {
            return Collections.singleton(codeBody);
          }
        };

    @Override
    public CAstNode visitLambda(Lambda arg0) throws Exception {
      arguments lambdaArgs = arg0.getInternalArgs();
      expr lambdaBody = arg0.getInternalBody();
      return defineFunction(
          "lambda" + (++tmpIndex),
          lambdaArgs.getInternalArgs(),
          Collections.singletonList(lambdaBody),
          arg0,
          makePosition(arg0.getChildren().get(0)),
          lambda,
          lambdaArgs.getInternalDefaults(),
          Collections.emptyList());
    }

    private CAstNode collectObjects(java.util.List<expr> eltList, String type) throws Exception {
      int i = 0, j = 0;
      CAstNode[] elts = new CAstNode[2 * eltList.size() + 1];
      elts[i++] = Ast.makeNode(CAstNode.NEW, Ast.makeConstant(type));
      // A starred element (`(a, *rest)`) unpacks an iterable of statically unknown length, so no
      // element of such a literal has a known index and its length is unknown (wala/ML#989). Every
      // element is then written where a list operation's result keeps its elements, the
      // order-free operation-contents property, and a starred one under the starred marker, whose
      // write the call-graph builder reads as "every element of this iterable".
      boolean starred = false;
      for (expr e : eltList) if (e instanceof Starred) starred = true;
      for (expr e : eltList) {
        if (!starred) {
          elts[i++] = Ast.makeConstant(j++);
          elts[i++] = acceptOrNull(e);
        } else if (e instanceof Starred) {
          elts[i++] = Ast.makeConstant(PythonCAstToIRTranslator.STARRED_ARGUMENT_MARKER);
          elts[i++] = acceptOrNull(((Starred) e).getInternalValue());
        } else {
          elts[i++] =
              Ast.makeConstant(PythonSSAPropagationCallGraphBuilder.LIST_OPERATION_CONTENTS_FIELD);
          elts[i++] = acceptOrNull(e);
        }
      }
      return Ast.makeNode(CAstNode.OBJECT_LITERAL, elts);
    }

    @Override
    public CAstNode visitList(List arg0) throws Exception {
      return collectObjects(arg0.getInternalElts(), "list");
    }

    @Override
    public CAstNode visitListComp(ListComp arg0) throws Exception {
      return visitComp(arg0.getInternalElt(), arg0.getInternalGenerators(), PythonTypes.list);
    }

    private CAstType comprehension =
        new CAstType() {

          @Override
          public String getName() {
            return "comprehension";
          }

          @Override
          public Collection<CAstType> getSupertypes() {
            return Collections.singleton(codeBody);
          }
        };

    /**
     * Numbers the formals synthesized for destructuring comprehension targets, kept apart from
     * {@code tmpIndex} so that no existing synthetic function name shifts (wala/ML#955).
     */
    private int comprehensionTargetIndex = 0;

    private CAstNode comprehensionLambda(expr value, java.util.List<comprehension> gen)
        throws Exception {
      String name = "comprehension" + (++tmpIndex);

      java.util.List<expr> arguments = new LinkedList<>();
      java.util.List<PythonTree> body = new LinkedList<>();
      addComprehensionParameters(gen, arguments, body);
      body.add(value);

      return defineFunction(
          name, arguments, body, value, null, comprehension, null, Collections.emptyList());
    }

    /**
     * Adds one formal per generator to a comprehension's element or filter function, and, for a
     * generator whose target destructures (`for i, w in enumerate(xs)`), a statement assigning the
     * target from that formal ahead of the function's body (wala/ML#955). The comprehension
     * trampoline calls the function with ONE value per iterable, the element itself, so a
     * destructuring target flattened into several formals left every formal but the first unbound:
     * the first received the whole tuple and the rest nothing, and every value computed from them
     * was lost. A simple-name target stays its own formal, so those functions are unchanged.
     *
     * @param gen The comprehension's generators, in source order.
     * @param arguments Receives the formals, one per generator.
     * @param body Receives the destructuring assignments, one per destructuring generator.
     */
    private void addComprehensionParameters(
        java.util.List<comprehension> gen,
        java.util.List<expr> arguments,
        java.util.List<PythonTree> body) {
      for (comprehension g : gen) {
        expr target = g.getInternalTarget();
        if (target instanceof Name) {
          arguments.add(target);
          continue;
        }
        String formal = "comprehension target " + (++comprehensionTargetIndex);
        arguments.add(syntheticName(target, formal, expr_contextType.Param));
        body.add(
            new Assign(
                target,
                Collections.singletonList(target),
                syntheticName(target, formal, expr_contextType.Load)));
      }
    }

    /**
     * A name the parser synthesizes, positioned at the given node. {@link Name#getText()} of a
     * constructed node reads the source token, not the identifier, so it is answered from the
     * identifier here, which is what every consumer of a {@link Name} reads.
     *
     * @param at The node whose position the name takes.
     * @param id The identifier.
     * @param ctx The name's context.
     * @return The name.
     */
    private static Name syntheticName(PythonTree at, String id, expr_contextType ctx) {
      return new Name(at, id, ctx) {
        @Override
        public String getText() {
          return id;
        }
      };
    }

    private CAstType filter =
        new CAstType() {

          @Override
          public String getName() {
            return "filter";
          }

          @Override
          public Collection<CAstType> getSupertypes() {
            return Collections.singleton(codeBody);
          }
        };

    private CAstNode[] comprehensionFilters(java.util.List<comprehension> gen) throws Exception {
      // Each filter takes a name of its own (the first keeps the index this method has always
      // consumed, so no existing function name shifts). The filters of one generator share its
      // source position, and the translator tells same-named siblings apart only by source line
      // (wala/ML#719), so two filters under one name would compose one type and the later body
      // would replace the earlier (wala/ML#917).
      int index = ++tmpIndex;

      java.util.List<CAstNode> filters = new LinkedList<>();
      for (comprehension g : gen) {
        for (expr test : g.getInternalIfs()) {
          String name = "filter" + (filters.isEmpty() ? index : ++tmpIndex);
          // Each filter takes the same one-formal-per-generator shape as the element function,
          // since the trampoline calls both with the same arguments (wala/ML#955).
          java.util.List<expr> arguments = new LinkedList<>();
          java.util.List<PythonTree> body = new LinkedList<>();
          addComprehensionParameters(gen, arguments, body);
          body.add(test);
          CAstNode filter_f =
              defineFunction(name, arguments, body, g, null, filter, null, Collections.emptyList());
          if (filter_f != null) {
            filters.add(filter_f);
          }
        }
      }

      return filters.toArray(new CAstNode[filters.size()]);
    }

    private CAstNode visitComp(expr value, java.util.List<comprehension> gen, TypeReference type)
        throws Exception {
      if (COMPREHENSION_IR) {
        java.util.List<CAstNode> arguments = new LinkedList<>();
        for (comprehension x : gen) {
          arguments.add(x.getInternalIter().accept(this));
        }

        CAstNode lambda = comprehensionLambda(value, gen);
        assert lambda != null;
        CAstNode[] filters = comprehensionFilters(gen);

        return Ast.makeNode(
            CAstNode.COMPREHENSION_EXPR,
            Ast.makeNode(CAstNode.NEW, Ast.makeConstant(type.getName().toString().substring(1))),
            lambda,
            Ast.makeNode(CAstNode.EXPR_LIST, arguments.toArray(new CAstNode[arguments.size()])),
            Ast.makeNode(CAstNode.EXPR_LIST, filters));

      } else {
        String listName = temporary("temp ");
        String indexName = temporary("temp ");
        CAstNode body =
            Ast.makeNode(
                CAstNode.BLOCK_EXPR,
                Ast.makeNode(
                    CAstNode.ASSIGN,
                    Ast.makeNode(
                        CAstNode.ARRAY_REF,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(listName)),
                        Ast.makeConstant(PythonTypes.Root),
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(indexName))),
                    value.accept(this)),
                Ast.makeNode(
                    CAstNode.ASSIGN,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant(indexName)),
                    Ast.makeNode(
                        CAstNode.BINARY_EXPR,
                        CAstOperator.OP_ADD,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(indexName)),
                        Ast.makeConstant(1))));

        return Ast.makeNode(
            CAstNode.BLOCK_EXPR,
            Ast.makeNode(
                CAstNode.DECL_STMT,
                Ast.makeConstant(new CAstSymbolImpl(listName, PythonCAstToIRTranslator.Any)),
                Ast.makeNode(CAstNode.NEW, Ast.makeConstant(type))),
            Ast.makeNode(
                CAstNode.DECL_STMT,
                Ast.makeConstant(new CAstSymbolImpl(indexName, PythonCAstToIRTranslator.Any)),
                Ast.makeConstant(0)),
            doGenerators(
                gen, body, PythonCAstToIRTranslator.COMPREHENSION_ITERATION_PROTOCOL_MARKER),
            Ast.makeNode(CAstNode.VAR, Ast.makeConstant(listName)));
      }
    }

    /**
     * Lowers generators to loops over the iteration protocol.
     *
     * @param generators The generators, in source order.
     * @param body The innermost loop's body.
     * @param protocolMarker The marker the {@code iter} and {@code next} calls carry, which records
     *     whether the source wrote a {@code for} statement or a comprehension (wala/ML#1133).
     * @return The loops.
     * @throws Exception if a generator's part cannot be translated.
     */
    private CAstNode doGenerators(
        java.util.List<comprehension> generators, CAstNode body, String protocolMarker)
        throws Exception {
      CAstNode result = body;

      for (comprehension c : generators) {
        if (c.getInternalIfs() != null) {
          int j = c.getInternalIfs().size();
          if (j > 0) {
            for (expr test : c.getInternalIfs()) {
              CAstNode v = test.accept(this);
              result = Ast.makeNode(CAstNode.IF_EXPR, v, body);
            }
          }
        }

        String tempName = temporary("temp ");

        // The iteration key must survive to drive the element-value read (`temp[key]`) and the
        // next-key step (`EACH_ELEMENT_GET(temp, key)`). A simple-name target serves as its own
        // key variable, but a destructuring target (`for x, y in ...`) would tear the key apart
        // before the value read, so the read's reconstructed composite key can never match and
        // every destructured element starves (wala/ML#618, surfaced by `zip`). Route the key
        // through a dedicated scalar temporary instead; the target is then assigned (and
        // destructured) from the element VALUE.
        boolean scalarTarget = c.getInternalTarget() instanceof Name;
        String keyName = scalarTarget ? null : temporary("temp key ");

        // The element is what `next` returns from the iterator `iter` makes over the iterable, as
        // Python's iteration protocol does (wala/ML#1010): `next` yields a sequence's elements, and
        // an object whose class declares `__iter__`/`__next__` yields through them. The key loop
        // over the iterable only decides when the loop ends.
        // Both calls carry the marker in their otherwise empty second child, so the invokes record
        // that they come from this lowering and not from an `iter(x)` or `next(it)` in the source
        // (wala/ML#1131), and whether a `for` statement or a comprehension wrote it (wala/ML#1133).
        String iteratorName = temporary("temp iterator ");
        CAstNode nextElement =
            Ast.makeNode(
                CAstNode.CALL,
                Ast.makeNode(CAstNode.VAR, Ast.makeConstant("next")),
                Ast.makeConstant(protocolMarker),
                Ast.makeNode(CAstNode.VAR, Ast.makeConstant(iteratorName)));
        CAstNode iteratorDecl =
            Ast.makeNode(
                CAstNode.DECL_STMT,
                Ast.makeConstant(new CAstSymbolImpl(iteratorName, PythonCAstToIRTranslator.Any)),
                Ast.makeNode(
                    CAstNode.CALL,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant("iter")),
                    Ast.makeConstant(protocolMarker),
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tempName))));

        CAstNode test;
        CAstNode firstKeyAssign;
        CAstNode bodyValueAssign;
        {
          if (scalarTarget) {
            test =
                Ast.makeNode(
                    CAstNode.BINARY_EXPR,
                    CAstOperator.OP_NE,
                    Ast.makeConstant(null),
                    Ast.makeNode(
                        CAstNode.BLOCK_EXPR,
                        Ast.makeNode(
                            CAstNode.ASSIGN,
                            c.getInternalTarget().accept(this),
                            Ast.makeNode(
                                CAstNode.EACH_ELEMENT_GET,
                                Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tempName)),
                                c.getInternalTarget().accept(this)))));
            firstKeyAssign =
                Ast.makeNode(
                    CAstNode.ASSIGN,
                    c.getInternalTarget().accept(this),
                    Ast.makeNode(
                        CAstNode.EACH_ELEMENT_GET,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tempName)),
                        Ast.makeConstant(null)));
            bodyValueAssign =
                Ast.makeNode(CAstNode.ASSIGN, c.getInternalTarget().accept(this), nextElement);
          } else {
            test =
                Ast.makeNode(
                    CAstNode.BINARY_EXPR,
                    CAstOperator.OP_NE,
                    Ast.makeConstant(null),
                    Ast.makeNode(
                        CAstNode.BLOCK_EXPR,
                        Ast.makeNode(
                            CAstNode.ASSIGN,
                            Ast.makeNode(CAstNode.VAR, Ast.makeConstant(keyName)),
                            Ast.makeNode(
                                CAstNode.EACH_ELEMENT_GET,
                                Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tempName)),
                                Ast.makeNode(CAstNode.VAR, Ast.makeConstant(keyName))))));
            firstKeyAssign =
                Ast.makeNode(
                    CAstNode.ASSIGN,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant(keyName)),
                    Ast.makeNode(
                        CAstNode.EACH_ELEMENT_GET,
                        Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tempName)),
                        Ast.makeConstant(null)));
            bodyValueAssign =
                Ast.makeNode(CAstNode.ASSIGN, c.getInternalTarget().accept(this), nextElement);
          }
        }

        CAstNode decls =
            scalarTarget
                ? Ast.makeNode(
                    CAstNode.BLOCK_EXPR,
                    Ast.makeNode(
                        CAstNode.DECL_STMT,
                        Ast.makeConstant(
                            new CAstSymbolImpl(tempName, PythonCAstToIRTranslator.Any)),
                        c.getInternalIter().accept(this)),
                    iteratorDecl)
                : Ast.makeNode(
                    CAstNode.BLOCK_EXPR,
                    Ast.makeNode(
                        CAstNode.DECL_STMT,
                        Ast.makeConstant(
                            new CAstSymbolImpl(tempName, PythonCAstToIRTranslator.Any)),
                        c.getInternalIter().accept(this)),
                    iteratorDecl,
                    Ast.makeNode(
                        CAstNode.DECL_STMT,
                        Ast.makeConstant(new CAstSymbolImpl(keyName, PythonCAstToIRTranslator.Any)),
                        Ast.makeConstant(null)));

        result =
            notePosition(
                Ast.makeNode(
                    CAstNode.BLOCK_EXPR,
                    decls,
                    firstKeyAssign,
                    Ast.makeNode(
                        CAstNode.LOOP,
                        test,
                        Ast.makeNode(CAstNode.BLOCK_EXPR, bodyValueAssign, result))),
                c);
      }

      return result;
    }

    @Override
    public CAstNode visitModule(Module arg0) throws Exception {
      if (arg0.getChildren() != null) {
        java.util.List<CAstNode> elts = new ArrayList<CAstNode>(arg0.getChildCount());
        defaultImports(elts);
        for (PythonTree c : arg0.getChildren()) {
          elts.add(c.accept(this));
        }
        return Ast.makeNode(CAstNode.BLOCK_STMT, elts.toArray(new CAstNode[elts.size()]));
      } else {
        return Ast.makeNode(CAstNode.EMPTY);
      }
    }

    @Override
    public CAstNode visitName(Name arg0) throws Exception {
      String name = arg0.getText();
      if (name.equals("True")) return Ast.makeConstant(true);
      else if (name.equals("False")) return Ast.makeConstant(false);
      else if (name.equals("None")) return Ast.makeConstant(null);

      return notePosition(Ast.makeNode(CAstNode.VAR, Ast.makeConstant(name)), arg0);
    }

    @Override
    public CAstNode visitNum(Num arg0) throws Exception {
      String numStr = arg0.getInternalN().toString();

      if (numStr.contains("l") | numStr.contains("L"))
        return Ast.makeConstant(Long.parseLong(numStr.substring(0, numStr.length() - 1)));
      else {
        try {
          return Ast.makeConstant(Long.parseLong(numStr));
        } catch (NumberFormatException e) {
          try {
            return Ast.makeConstant(Double.parseDouble(numStr));
          } catch (NumberFormatException ee) {
            return Ast.makeConstant(arg0.getInternalN());
          }
        }
      }
    }

    @Override
    public CAstNode visitPass(Pass arg0) throws Exception {
      String label = "temp " + ++tmpIndex;
      CAstNode nothing =
          Ast.makeNode(CAstNode.LABEL_STMT, Ast.makeConstant(label), Ast.makeNode(CAstNode.EMPTY));
      context.cfg().map(arg0, nothing);
      return nothing;
    }

    @Override
    public CAstNode visitRaise(Raise arg0) throws Exception {
      CAstNode raise =
          arg0.getInternalExc() == null
              ? Ast.makeNode(
                  CAstNode.THROW, Ast.makeNode(CAstNode.VAR, Ast.makeConstant("$currentException")))
              : Ast.makeNode(CAstNode.THROW, arg0.getInternalExc().accept(this));
      this.addExceptionEdges(arg0, raise);
      return raise;
    }

    /**
     * Adds an exceptional edge from what may raise to each handler that may catch it: every handler
     * of every {@code try} statement enclosing it in its function, innermost first (<a
     * href="https://github.com/wala/ML/issues/1005">wala/ML#1005</a>). The type an exception has is
     * not known here, so a handler naming a type, or a tuple of them, may catch it as a bare one
     * may, and one that does not catch it passes it to the enclosing {@code try}. The walk stops at
     * the function, since an exception leaves a function to its caller, never to a {@code try}
     * around the function's definition (wala/ML#1004).
     *
     * @param tree The node that may raise.
     * @param raise Its translation.
     */
    private void addExceptionEdges(PythonTree tree, CAstNode raise) {
      java.util.List<CAstNode> handlers = new ArrayList<>();
      for (WalkContext c = context;
          c != null && !(c instanceof FunctionContext) && !(c instanceof RootContext);
          c = c.getParent()) handlers.addAll(c.handlers());
      if (handlers.isEmpty()) return;
      context.cfg().map(tree, raise);
      // Each edge needs a label of its own, since the control-flow map keys an edge by its source
      // and its label.
      for (int i = 0; i < handlers.size(); i++)
        context.cfg().add(tree, handlers.get(i), "handler " + i);
    }

    @Override
    public CAstNode visitReturn(Return arg0) throws Exception {
      if (arg0.getInternalValue() == null)
        return notePosition(
            Ast.makeNode(CAstNode.RETURN, Ast.makeNode(CAstNode.VAR, Ast.makeConstant("None"))),
            arg0);
      else
        return notePosition(
            Ast.makeNode(CAstNode.RETURN, arg0.getInternalValue().accept(this)), arg0);
    }

    @Override
    public CAstNode visitSet(Set arg0) throws Exception {
      return collectObjects(arg0.getInternalElts(), "set");
    }

    @Override
    public CAstNode visitSetComp(SetComp arg0) throws Exception {
      return visitComp(arg0.getInternalElt(), arg0.getInternalGenerators(), PythonTypes.set);
    }

    private CAstNode acceptOrNull(PythonTree x) throws Exception {
      if (x != null && boundTemporaries.containsKey(x))
        return Ast.makeNode(CAstNode.VAR, Ast.makeConstant(boundTemporaries.get(x)));
      return (x == null) ? Ast.makeNode(CAstNode.EMPTY) : notePosition(x.accept(this), x);
    }

    /**
     * The temporaries holding the parts of an augmented store's subscript, by the part, while the
     * store is lowered ({@link #augmentedSliceStore}), so its read and its store read each part
     * Python evaluates once from one temporary.
     */
    private final Map<PythonTree, String> boundTemporaries = new IdentityHashMap<>();

    @Override
    public CAstNode visitSlice(Slice arg0) throws Exception {
      // Lower a slice dimension (a `:`-style element of a multi-dim subscript) to a `slice(lower,
      // upper, step)` object construction rather than a bare `ARRAY_LITERAL`. The prior
      // `ARRAY_LITERAL` representation collided with the keyword-argument convention in
      // `PythonCAstToIRTranslator.doCall` (which folds an `ARRAY_LITERAL` call argument into a
      // keyword named after `lower`, discarding `step` and the dimension order), the lossy
      // multi-dim-subscript encoding tracked by wala/ML#406. As a positional `slice(...)` value the
      // dimension survives faithfully — grouped, ordered, and distinguishable from an integer
      // index.
      return notePosition(
          Ast.makeNode(
              CAstNode.CALL,
              Ast.makeNode(CAstNode.VAR, Ast.makeConstant("slice")),
              Ast.makeNode(CAstNode.EMPTY),
              acceptOrNull(arg0.getInternalLower()),
              acceptOrNull(arg0.getInternalUpper()),
              acceptOrNull(arg0.getInternalStep())),
          arg0);
    }

    @Override
    public CAstNode visitStr(Str arg0) throws Exception {
      if (!literalPieces.contains(arg0)) {
        CAstNode formatted = this.translateFormattedString(arg0);
        if (formatted != null) return formatted;
      }
      return notePosition(Ast.makeConstant(arg0.getInternalS().toString()), arg0);
    }

    /**
     * The strings {@link #translateFormattedString} makes for an f-string's literal text, which
     * {@link #visitStr} reads as the constants they are.
     */
    private final java.util.Set<Str> literalPieces =
        Collections.newSetFromMap(new IdentityHashMap<>());

    /**
     * Translates a string that is, or is joined from, f-strings (wala/ML#1231). The parser reads an
     * f-string as a plain string whose value is its own source text, opening quote included, and
     * evaluates none of its replacement fields: its grammar accepts the {@code f} prefix but never
     * strips it, and it makes no {@link JoinedStr}. The string's tokens are therefore read here
     * from the source text, together with the tokens of the string literals the parser joins to it.
     *
     * <p>A string with a replacement field is one the program computes. It is translated as a call
     * of the builtin {@code str} on the concatenation of its literal text and of {@code str} of
     * each field's value, so that it is a string of unknown content and every expression in its
     * fields, a format specification's included, is evaluated where the string is, in order. The
     * exact text, which a conversion or a format specification would change, is not modeled. A
     * string with no field is the constant it denotes.
     *
     * <p>An f-string whose source text does not read as one, such as one with a field the
     * expression parser rejects, is a string of unknown content too, {@code str()}, with none of
     * its fields evaluated: its text is not known, and the parser's constant is not it.
     *
     * <p>TODO: The name {@code str} is resolved where the string is, so a program binding {@code
     * str} to something else there calls that instead.
     *
     * @param string The string the parser made.
     * @return The translation, or {@code null} if no token of the string is an f-string, in which
     *     case the string is the parser's constant.
     */
    private CAstNode translateFormattedString(Str string) throws Exception {
      java.util.List<CommonToken> run = parser.getStringRun(string.getCharStartIndex());
      // A string in a replacement field's expression was parsed from a copy of that expression,
      // whose tokens the parser does not hold; its own token is the whole string.
      if (run.isEmpty()
          && string.getToken() instanceof CommonToken token
          && token.getType() == PythonLexer.STRING) run = java.util.List.of(token);
      if (run.stream().noneMatch(PythonParser::isFormatted)) return null;
      String text = parser.getOriginalText();
      java.util.List<Object> parts = new ArrayList<>();
      for (CommonToken token : run)
        if (!this.addParts(token, text, parts)) {
          LOGGER.fine(
              () ->
                  "Reading the f-string at "
                      + string.getLine()
                      + ":"
                      + string.getCharPositionInLine()
                      + " as a string of unknown content with no field evaluated, since its source"
                      + " text does not read as one (wala/ML#1231).");
          return stringOf(string, null).accept(this);
        }
      if (parts.stream().allMatch(String.class::isInstance)) {
        StringBuilder value = new StringBuilder();
        parts.forEach(value::append);
        return notePosition(Ast.makeConstant(value.toString()), string);
      }
      expr joined = null;
      for (Object part : parts) {
        expr piece;
        if (part instanceof String literal) {
          Str str = new Str(string, literal);
          literalPieces.add(str);
          piece = str;
        } else piece = stringOf(string, (expr) part);
        joined = joined == null ? piece : new BinOp(string, joined, operatorType.Add, piece);
      }
      return stringOf(string, joined).accept(this);
    }

    /**
     * A call of the builtin {@code str} on a value, at a string's position.
     *
     * @param at The string whose position the call takes.
     * @param value The value, or {@code null} for a call with no argument.
     * @return The call.
     */
    private expr stringOf(Str at, expr value) {
      java.util.List<expr> arguments = new ArrayList<>();
      if (value != null) arguments.add(value);
      // A name is read from its token's text, so the name gets a copy of the string's token, with
      // the string's position and the name's text.
      CommonToken name = new CommonToken(at.getToken());
      name.setText("str");
      return new Call(
          at, new Name(name, "str", expr_contextType.Load), arguments, new ArrayList<keyword>());
    }

    /**
     * Adds what a string literal token contributes to its string: its text, or for an f-string the
     * text between its replacement fields and the value of each field, in order.
     *
     * @param token The token.
     * @param text The source text, which the token's character indices index.
     * @param parts The parts so far: a {@link String} for literal text, an {@link expr} for a
     *     value.
     * @return {@code false} if the token does not read as a string literal, or as an f-string.
     */
    private boolean addParts(CommonToken token, String text, java.util.List<Object> parts) {
      String literal = token.getText();
      int prefixLength = 0;
      while (prefixLength < literal.length() && Character.isLetter(literal.charAt(prefixLength)))
        prefixLength++;
      String prefix = literal.substring(0, prefixLength).toLowerCase();
      // A bytes literal is no part of a string.
      if (prefix.contains("b")) return false;
      int quoteLength =
          literal.startsWith("\"\"\"", prefixLength) || literal.startsWith("'''", prefixLength)
              ? 3
              : 1;
      int start = token.getStartIndex() + prefixLength + quoteLength;
      int end = token.getStopIndex() + 1 - quoteLength;
      if (start > end
          || end > text.length()
          || !text.regionMatches(start, literal, prefixLength + quoteLength, end - start))
        return false;
      boolean raw = prefix.contains("r");
      if (!prefix.contains("f")) {
        parts.add(decode(text.substring(start, end), raw));
        return true;
      }
      return this.addFormattedParts(text, start, end, raw, parts, true) == end;
    }

    /**
     * Adds the parts of an f-string's body, or of a replacement field's format specification, which
     * ends at the brace closing its field.
     *
     * @param text The source text.
     * @param from The index of the body's first character.
     * @param to The index just past the body's last character.
     * @param raw Whether the f-string is raw, so that a backslash is no escape.
     * @param parts The parts so far.
     * @param body Whether this is the f-string's body, whose literal text is part of the string,
     *     rather than a format specification, whose text is not.
     * @return The index the body or the specification ends at, or -1 if it does not read as one.
     */
    private int addFormattedParts(
        String text, int from, int to, boolean raw, java.util.List<Object> parts, boolean body) {
      StringBuilder literal = new StringBuilder();
      int i = from;
      while (i < to) {
        char c = text.charAt(i);
        if (c == '{') {
          if (body && i + 1 < to && text.charAt(i + 1) == '{') {
            literal.append('{');
            i += 2;
            continue;
          }
          if (body && literal.length() > 0) parts.add(decode(literal.toString(), raw));
          literal.setLength(0);
          i = this.addField(text, i + 1, to, raw, parts, body);
          if (i < 0) return -1;
        } else if (c == '}') {
          if (!body) break;
          if (i + 1 < to && text.charAt(i + 1) == '}') {
            literal.append('}');
            i += 2;
          } else return -1;
        } else if (c == '\\' && !raw && i + 1 < to) {
          char next = text.charAt(i + 1);
          if (next == 'N' && i + 2 < to && text.charAt(i + 2) == '{') {
            // A named Unicode escape, whose braces open no field.
            int close = text.indexOf('}', i + 3);
            if (close < 0 || close >= to) return -1;
            literal.append(text, i, close + 1);
            i = close + 1;
          } else if (next == '{' || next == '}') {
            // A backslash escapes no brace: it is itself, and the brace is read as one.
            literal.append(c);
            i++;
          } else {
            literal.append(c).append(next);
            i += 2;
          }
        } else {
          literal.append(c);
          i++;
        }
      }
      if (body && literal.length() > 0) parts.add(decode(literal.toString(), raw));
      return i;
    }

    /**
     * Adds the parts of a replacement field: its expression's value, the text a {@code =} specifier
     * adds before it, and the values of the fields in its format specification.
     *
     * @param text The source text.
     * @param from The index just past the field's opening brace.
     * @param to The index just past the f-string's body.
     * @param raw Whether the f-string is raw.
     * @param parts The parts so far.
     * @param body Whether the field is in the f-string's body, rather than in a format
     *     specification, whose text is not part of the string.
     * @return The index just past the field's closing brace, or -1 if it does not read as a field.
     */
    private int addField(
        String text, int from, int to, boolean raw, java.util.List<Object> parts, boolean body) {
      int i = from;
      int depth = 0;
      for (; i < to; i++) {
        char c = text.charAt(i);
        if (c == '\'' || c == '"') {
          String quote =
              text.startsWith(String.valueOf(c).repeat(3), i)
                  ? String.valueOf(c).repeat(3)
                  : String.valueOf(c);
          int close = text.indexOf(quote, i + quote.length());
          if (close < 0 || close >= to) return -1;
          i = close + quote.length() - 1;
        } else if (c == '(' || c == '[' || c == '{') depth++;
        else if (depth > 0 && (c == ')' || c == ']' || c == '}')) depth--;
        else if (depth == 0
            && (c == '}'
                || c == ':'
                || c == '!' && (i + 1 >= to || text.charAt(i + 1) != '=')
                || c == '=' && isSelfDocumenting(text, i, to))) break;
      }
      if (i >= to) return -1;
      expr value = this.parseExpression(text, from, i);
      if (value == null) return -1;
      if (text.charAt(i) == '=') {
        // A `=` specifier: the expression's text, the sign and the space after it come first.
        i++;
        while (i < to && Character.isWhitespace(text.charAt(i))) i++;
        if (body) parts.add(text.substring(from, i));
      }
      parts.add(value);
      if (i < to && text.charAt(i) == '!') i += 2;
      if (i < to && text.charAt(i) == ':') {
        i = this.addFormattedParts(text, i + 1, to, raw, parts, false);
        if (i < 0) return -1;
      }
      if (i >= to || text.charAt(i) != '}') return -1;
      return i + 1;
    }

    /**
     * Parses a replacement field's expression. The expression is parsed from a copy of the source
     * text in which every character before it, line breaks aside, is blanked and the first one
     * opens a parenthesis, so that its nodes have the positions they have in the source text and
     * any line break in it is inside brackets.
     *
     * @param text The source text.
     * @param from The index of the expression's first character.
     * @param to The index just past its last character.
     * @return The expression, or {@code null} if it does not parse as one.
     */
    private expr parseExpression(String text, int from, int to) {
      int open = 0;
      while (open < from && (text.charAt(open) == '\n' || text.charAt(open) == '\r')) open++;
      StringBuilder copy = new StringBuilder(to + 3);
      for (int k = 0; k < from; k++) {
        char c = text.charAt(k);
        copy.append(k == open ? '(' : c == '\n' || c == '\r' ? c : ' ');
      }
      copy.append(text, from, to).append("\n)\n");
      try {
        WalaPythonParser expressionParser =
            new WalaPythonParser(new ANTLRStringStream(copy.toString()), "<f-string>", "UTF-8");
        if (expressionParser.parseModule() instanceof Module module
            && expressionParser.getErrors().isEmpty()
            && module.getInternalBody().size() == 1
            && module.getInternalBody().get(0) instanceof Expr statement)
          return statement.getInternalValue();
      } catch (RuntimeException e) {
        LOGGER.log(Level.FINE, e, () -> "Can't parse an f-string field (wala/ML#1231).");
      }
      return null;
    }

    @Override
    public CAstNode visitSubscript(Subscript arg0) throws Exception {
      slice s = arg0.getInternalSlice();
      if (loweredToSliceCall(s)) {
        CAstNode receiver = acceptOrNull(arg0.getInternalValue());
        return isStore(arg0.getInternalCtx())
            ? this.sliceStoreTarget(arg0, s, receiver)
            : this.sliceRead(arg0, s, receiver);
      }
      if (s instanceof Index)
        // The third child marks the reference as a subscript, which an attribute's otherwise
        // identical reference lacks (wala/ML#1100).
        return notePosition(
            Ast.makeNode(
                CAstNode.OBJECT_REF,
                acceptOrNull(arg0.getInternalValue()),
                acceptOrNull(s),
                Ast.makeConstant(PythonCAstToIRTranslator.SUBSCRIPT_MARKER)),
            1,
            arg0,
            s);
      return acceptOrNull(arg0.getInternalValue());
    }

    /**
     * The read of a subscript that lowers to a call of the slice builtin, {@code slice(x, ...)}: a
     * slice, {@code x[i:j:k]}, passes its three bounds; a subscript by a list literal, {@code x[[i,
     * j]]}, passes the list's elements; and a subscript of several dimensions, {@code x[i, j:k]},
     * passes each dimension, a {@code :} one as a {@code slice(i, j, k)} object.
     *
     * @param subscript The subscript.
     * @param s Its slice, one {@link #loweredToSliceCall} accepts.
     * @param receiver The subscripted object.
     * @return The call.
     * @throws Exception if a part of the subscript cannot be translated.
     */
    private CAstNode sliceRead(Subscript subscript, slice s, CAstNode receiver) throws Exception {
      if (s instanceof Slice) {
        Slice S = (Slice) s;
        return notePosition(
            Ast.makeNode(
                CAstNode.CALL,
                Ast.makeNode(CAstNode.VAR, Ast.makeConstant("slice")),
                Ast.makeNode(CAstNode.EMPTY),
                receiver,
                acceptOrNull(S.getInternalLower()),
                acceptOrNull(S.getInternalUpper()),
                acceptOrNull(S.getInternalStep())),
            subscript);
      }
      // A list literal's elements, or, for `ExtSlice`, each dimension: a tuple-valued subscript
      // matching the list case, so downstream analyses (e.g., `NdarraySubscriptOperation`'s
      // ellipsis/newaxis classification) see `x[d0, d1, ...]` as a single `slice(value, d0, d1,
      // ...)` CALL whose member-ref allocation is a tuple. The previous chained-OBJECT_REF emission
      // flattened `x[..., tf.newaxis]` into two sequential attribute accesses, hiding the tuple
      // structure and breaking tuple-shape detection for any subscript routed through this branch.
      // Python's AST uses `ExtSlice` for multi-element subscripts where at least one element isn't
      // a pure-constant list literal (e.g., an attribute access like `tf.newaxis`); semantically
      // it's still a tuple subscript and this restores that representation.
      java.util.List<? extends PythonTree> dims =
          s instanceof ExtSlice
              ? ((ExtSlice) s).getInternalDims()
              : ((List) s.getChild(0)).getChildren();
      CAstNode[] cs = new CAstNode[dims.size() + 3];
      cs[0] = Ast.makeNode(CAstNode.VAR, Ast.makeConstant("slice"));
      cs[1] = Ast.makeNode(CAstNode.EMPTY);
      cs[2] = receiver;
      for (int i = 0; i < dims.size(); i++) cs[i + 3] = acceptOrNull(dims.get(i));
      return notePosition(Ast.makeNode(CAstNode.CALL, cs), subscript);
    }

    /**
     * Whether a subscript is stored into, by an assignment or an augmented one.
     *
     * @param ctx The subscript's context.
     * @return {@code true} iff the subscript is a store target.
     */
    private static boolean isStore(expr_contextType ctx) {
      return ctx == expr_contextType.Store || ctx == expr_contextType.AugStore;
    }

    /**
     * Whether a subscript's read lowers to a call of the slice builtin: a slice, {@code x[i:j]}, a
     * subscript with several dimensions one of which is not a constant, {@code x[i, j:k]}, or one
     * by a list literal, {@code x[[i, j]]}.
     *
     * @param s The subscript's slice.
     * @return {@code true} iff its read is a call of the slice builtin.
     */
    private static boolean loweredToSliceCall(slice s) {
      return s instanceof Slice
          || s instanceof ExtSlice
          || (s instanceof Index && s.getChildren().size() == 1 && s.getChild(0) instanceof List);
    }

    /**
     * The target of a store into a subscript whose read is a call of the slice builtin, such as
     * {@code x[i:j] = v} or {@code x[i, j:k] = v}: a subscript of the object by the key Python
     * passes to its {@code __setitem__}, the slice object {@code slice(i, j, None)}, a tuple of the
     * dimensions, or the list, so the store lowers to a property write marked as a subscript, as a
     * store by an index does (wala/ML#1130). The store used to lower to the read's call with the
     * value as one more argument, which wrote nothing. An augmented store is lowered by {@link
     * #visitAugAssign}.
     *
     * @param subscript The subscript.
     * @param s Its slice, one {@link #loweredToSliceCall} accepts.
     * @param receiver The subscripted object.
     * @return The target.
     * @throws Exception if a part of the subscript cannot be translated.
     */
    private CAstNode sliceStoreTarget(Subscript subscript, slice s, CAstNode receiver)
        throws Exception {
      CAstNode key;
      if (s instanceof Slice) key = this.sliceObject((Slice) s);
      else if (s instanceof Index) key = s.getChild(0).accept(this);
      else {
        java.util.List<slice> dims = ((ExtSlice) s).getInternalDims();
        CAstNode[] elts = new CAstNode[2 * dims.size() + 1];
        int i = 0;
        elts[i++] = Ast.makeNode(CAstNode.NEW, Ast.makeConstant("tuple"));
        for (int j = 0; j < dims.size(); j++) {
          slice dim = dims.get(j);
          elts[i++] = Ast.makeConstant(j);
          elts[i++] = dim instanceof Slice ? this.sliceObject((Slice) dim) : acceptOrNull(dim);
        }
        key = Ast.makeNode(CAstNode.OBJECT_LITERAL, elts);
      }
      return notePosition(
          Ast.makeNode(
              CAstNode.OBJECT_REF,
              receiver,
              key,
              Ast.makeConstant(PythonCAstToIRTranslator.SUBSCRIPT_MARKER)),
          1,
          subscript,
          s);
    }

    /**
     * The slice object a store's key is, {@code slice(start, stop, step)}: an allocation of
     * Python's {@code slice} class holding its bounds as its {@code start}, {@code stop} and {@code
     * step} attributes, an absent one as {@code None}. It is no call of the slice builtin, which a
     * slice read lowers to and whose first argument is the sliced object, so a reader of slice
     * reads does not take a bound for the sliced object (wala/ML#1130).
     *
     * @param s The slice.
     * @return The slice object.
     * @throws Exception if a bound cannot be translated.
     */
    private CAstNode sliceObject(Slice s) throws Exception {
      return notePosition(
          Ast.makeNode(
              CAstNode.OBJECT_LITERAL,
              Ast.makeNode(CAstNode.NEW, Ast.makeConstant("slice")),
              Ast.makeConstant("start"),
              this.boundOrNone(s.getInternalLower()),
              Ast.makeConstant("stop"),
              this.boundOrNone(s.getInternalUpper()),
              Ast.makeConstant("step"),
              this.boundOrNone(s.getInternalStep())),
          s);
    }

    /**
     * A slice's bound, or {@code None} when it is absent.
     *
     * @param bound The bound, or {@code null}.
     * @return The bound's translation.
     * @throws Exception if the bound cannot be translated.
     */
    private CAstNode boundOrNone(PythonTree bound) throws Exception {
      return bound == null ? Ast.makeConstant(null) : acceptOrNull(bound);
    }

    @Override
    public CAstNode visitSuite(Suite arg0) throws Exception {
      return block(arg0.getInternalBody());
    }

    private class TryCatchContext extends TranslatorToCAst.TryCatchContext<WalkContext, PythonTree>
        implements WalkContext {

      /** The {@code try} statement's handlers, in the order the program writes them. */
      private final Collection<CAstNode> handlers;

      TryCatchContext(WalkContext parent, Map<String, CAstNode> catchNode) {
        super(parent, catchNode);
        this.handlers = java.util.List.copyOf(catchNode.values());
      }

      @Override
      public Collection<CAstNode> handlers() {
        return this.handlers;
      }

      @Override
      public WalkContext getParent() {
        return (WalkContext) super.getParent();
      }
    }

    @Override
    public CAstNode visitTryExcept(TryExcept arg0) throws Exception {
      // In the order the program writes them, each under its own key, so that two handlers whose
      // types read the same both stay in the translation (wala/ML#1005).
      Map<String, CAstNode> handlers = new java.util.LinkedHashMap<>();
      for (PyObject x : arg0.getChildren()) {
        if (x instanceof ExceptHandler) {
          CAstNode n1, n2;
          ExceptHandler h = (ExceptHandler) x;
          String name = h.getInternalName() == null ? "x" : h.getInternalName();
          CAstNode type =
              h.getInternalType() == null
                  ? Ast.makeConstant("Exception")
                  : h.getInternalType().accept(this);
          CAstNode body = block(h.getInternalBody());
          CAstNode handler =
              Ast.makeNode(
                  CAstNode.CATCH,
                  n1 = Ast.makeConstant(name),
                  Ast.makeNode(
                      CAstNode.BLOCK_STMT,
                      Ast.makeNode(
                          CAstNode.ASSIGN,
                          Ast.makeNode(CAstNode.VAR, Ast.makeConstant("$currentException")),
                          Ast.makeNode(CAstNode.VAR, n2 = Ast.makeConstant(name))),
                      body));
          while (type.getValue() == null) {
            type = type.getChild(0);
          }
          String typeStr = type.getValue().toString();
          String key = typeStr;
          for (int i = 1; handlers.containsKey(key); i++) key = typeStr + "#" + i;
          handlers.put(key, handler);

          context.cfg().map(handler, handler);

          if (h.getInternalType() != null) {
            context.getNodeTypeMap().add(n1, types.getCAstTypeFor(h.getInternalType()));
            context.getNodeTypeMap().add(n2, types.getCAstTypeFor(h.getInternalType()));
          }
        }
      }

      TryCatchContext catches = new TryCatchContext(context, handlers);
      CAstVisitor child = new CAstVisitor(catches, parser);
      CAstNode block = child.block(arg0.getInternalBody());

      System.err.println("catches: " + handlers);

      return Ast.makeNode(
          CAstNode.TRY,
          Ast.makeNode(CAstNode.BLOCK_EXPR, block, block(arg0.getInternalOrelse())),
          handlers.values().toArray(new CAstNode[handlers.size()]));
    }

    @Override
    public CAstNode visitTryFinally(TryFinally arg0) throws Exception {
      return Ast.makeNode(
          CAstNode.UNWIND, block(arg0.getInternalBody()), block(arg0.getInternalFinalbody()));
    }

    @Override
    public CAstNode visitTuple(Tuple arg0) throws Exception {
      return collectObjects(arg0.getInternalElts(), "tuple");
      /*
      			int i = 0;
      			CAstNode[] elts = new CAstNode[ arg0.getInternalElts().size()+1 ];

      			elts[i++] = Ast.makeNode(CAstNode.NEW, Ast.makeConstant("tuple"));
      			for(expr e : arg0.getInternalElts()) {
      				elts[i++] = e.accept(this);
      			}
      			return Ast.makeNode(CAstNode.ARRAY_LITERAL, elts);
      */
    }

    @Override
    public CAstNode visitUnaryOp(UnaryOp arg0) throws Exception {
      CAstOperator op = translateOperator(arg0.getInternalOp());
      return Ast.makeNode(CAstNode.UNARY_EXPR, op, arg0.getInternalOperand().accept(this));
    }

    private CAstOperator translateOperator(unaryopType internalOp) {
      switch (internalOp) {
        case Invert:
          return CAstOperator.OP_BITNOT;
        case Not:
          return CAstOperator.OP_NOT;
        case UAdd:
          return CAstOperator.OP_ADD;
        case USub:
          return CAstOperator.OP_SUB;
        case UNDEFINED:
        default:
          assert false : internalOp;
          return null;
      }
    }

    private class LoopContext extends TranslatorToCAst.LoopContext<WalkContext, PythonTree>
        implements WalkContext {

      LoopContext(WalkContext parent, PythonTree breakTo, PythonTree continueTo) {
        super(parent, breakTo, continueTo, null);
      }

      @Override
      public WalkContext getParent() {
        return (WalkContext) super.getParent();
      }
    }

    @Override
    public CAstNode visitWhile(While arg0) throws Exception {
      Pass b = new Pass();
      Pass c = new Pass();
      LoopContext x = new LoopContext(context, b, c);
      CAstVisitor child = new CAstVisitor(x, parser);

      if (arg0.getInternalOrelse() == null || arg0.getInternalOrelse().size() == 0) {
        return Ast.makeNode(
            CAstNode.BLOCK_EXPR,
            Ast.makeNode(
                CAstNode.LOOP,
                arg0.getInternalTest().accept(child),
                Ast.makeNode(
                    CAstNode.BLOCK_EXPR, child.block(arg0.getInternalBody()), c.accept(child))),
            b.accept(child));
      } else {
        return Ast.makeNode(
            CAstNode.BLOCK_EXPR,
            Ast.makeNode(
                CAstNode.LOOP,
                Ast.makeNode(
                    CAstNode.ASSIGN,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant("test tmp")),
                    arg0.getInternalTest().accept(child)),
                Ast.makeNode(
                    CAstNode.BLOCK_EXPR, child.block(arg0.getInternalBody()), c.accept(child))),
            Ast.makeNode(
                CAstNode.IF_STMT,
                Ast.makeNode(
                    CAstNode.UNARY_EXPR,
                    CAstOperator.OP_NOT,
                    Ast.makeNode(CAstNode.VAR, Ast.makeConstant("test tmp"))),
                child.block(arg0.getInternalOrelse())),
            b.accept(child));
      }
    }

    private int tmpIndex = 0;

    /**
     * A name for a variable temporary, unique in the file (wala/ML#1106). {@link #tmpIndex} counts
     * per visitor, and each loop, {@code with} and handler body is visited by a visitor of its own,
     * so a name numbered from it alone can repeat in one scope: a loop nested in another loop's
     * body got the outer loop's iterable and iterator names, and overwrote the outer loop's
     * temporaries, whose header then read the inner loop's iterator. The name still advances {@link
     * #tmpIndex}, as it did, so no comprehension, lambda or filter name shifts.
     *
     * <p>A boolean operator's {@code boolop temp} ({@link #boolOpTempIndex}) is also numbered per
     * visitor and can repeat across nested bodies, but each is declared and read within its own
     * expression and is never live across a loop header, so a repeat overwrites nothing that is
     * read later. A {@code pass} label is not a variable.
     *
     * @param prefix The temporary's name up to its number.
     * @return The name.
     */
    private String temporary(String prefix) {
      ++tmpIndex;
      return prefix + ++temporaryIndex;
    }

    /**
     * The index of the next temporary that holds a boolean operator's left operand. It is kept
     * apart from {@link #tmpIndex}, which also numbers comprehensions and lambdas, so introducing
     * these temporaries renames no function.
     */
    private int boolOpTempIndex = 0;

    private CAstNode handleWith(java.util.List<stmt> bodyItems, java.util.List<withitem> itemsList)
        throws Exception {
      int i = 0;
      CAstNode[] blk = new CAstNode[bodyItems.size()];
      for (stmt s : bodyItems) {
        blk[i++] = s.accept(this);
      }

      CAstNode body = Ast.makeNode(CAstNode.BLOCK_EXPR, blk);

      for (withitem wi : itemsList) {
        String tmpName = temporary("tmp_");

        Supplier<CAstNode> v =
            () -> {
              try {
                return notePosition(
                    wi.getInternalOptional_vars() == null
                        ? Ast.makeNode(CAstNode.VAR, Ast.makeConstant(tmpName))
                        : wi.getInternalOptional_vars().accept(this),
                    wi);
              } catch (Exception e) {
                assert false : e.toString();
                return null;
              }
            };

        CAstNode vg = v.get();
        body =
            Ast.makeNode(
                CAstNode.BLOCK_EXPR,
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(tmpName, PythonCAstToIRTranslator.Any))),
                notePosition(
                    vg.getKind() == CAstNode.VAR
                        ? Ast.makeNode(
                            CAstNode.DECL_STMT,
                            Ast.makeConstant(
                                new CAstSymbolImpl(
                                    v.get().getChild(0).getValue().toString(),
                                    PythonCAstToIRTranslator.Any)),
                            wi.getInternalContext_expr().accept(this))
                        : Ast.makeNode(
                            CAstNode.ASSIGN, vg, wi.getInternalContext_expr().accept(this)),
                    wi.getInternalContext_expr()),
                Ast.makeNode(
                    CAstNode.UNWIND,
                    Ast.makeNode(
                        CAstNode.BLOCK_EXPR,
                        notePosition(
                            Ast.makeNode(
                                CAstNode.CALL,
                                Ast.makeNode(
                                    CAstNode.OBJECT_REF, v.get(), Ast.makeConstant("__begin__")),
                                Ast.makeNode(CAstNode.EMPTY)),
                            wi),
                        body),
                    notePosition(
                        Ast.makeNode(
                            CAstNode.CALL,
                            Ast.makeNode(CAstNode.OBJECT_REF, v.get(), Ast.makeConstant("__end__")),
                            Ast.makeNode(CAstNode.EMPTY)),
                        wi)));
      }

      return body;
    }

    @Override
    public CAstNode visitWith(With arg0) throws Exception {
      return handleWith(arg0.getInternalBody(), arg0.getInternalItems());
    }

    /**
     * Makes an access to the synthetic field of the enclosing function object that accumulates the
     * values the enclosing generator yields.
     *
     * @return A {@link CAstNode} referencing {@value PythonTypes#GENERATOR_CONTENT_FIELD_NAME} on
     *     the enclosing function object.
     */
    private CAstNode makeGeneratorContentRef() {
      return Ast.makeNode(
          CAstNode.OBJECT_REF,
          Ast.makeNode(CAstNode.VAR, Ast.makeConstant("the function")),
          Ast.makeConstant(PythonTypes.GENERATOR_CONTENT_FIELD_NAME));
    }

    @Override
    public CAstNode visitYield(Yield arg0) throws Exception {
      context.markGenerator();

      if (arg0.getInternalValue() != null) {
        // Accumulate the yielded value in the enclosing function object's synthetic content
        // field, where `next()` and `for`-loop value iteration read it back out (wala/ML#696).
        return Ast.makeNode(
            CAstNode.ASSIGN, makeGeneratorContentRef(), arg0.getInternalValue().accept(this));
      } else {
        return Ast.makeNode(CAstNode.RETURN_WITHOUT_BRANCH);
      }
    }

    @Override
    public CAstNode visitAsyncFor(AsyncFor arg0) throws Exception {
      PyObject target = arg0.getTarget();
      PyObject iter = arg0.getIter();
      java.util.List<stmt> internalBody = arg0.getInternalBody();

      return handleFor(target, iter, internalBody);
    }

    @Override
    public CAstNode visitAsyncFunctionDef(AsyncFunctionDef arg0) throws Exception {
      java.util.List<CAstNode> x = decorators(arg0.getInternalDecorator_list());
      return defineFunction(
          arg0.getInternalName(),
          arg0.getInternalArgs().getInternalArgs(),
          arg0.getInternalBody(),
          arg0,
          makePosition(arg0.getInternalNameNode()),
          codeBody,
          arg0.getInternalArgs().getInternalDefaults(),
          x);
    }

    @Override
    public CAstNode visitAsyncWith(AsyncWith arg0) throws Exception {
      return handleWith(arg0.getInternalBody(), arg0.getInternalItems());
    }

    @Override
    public CAstNode visitAwait(Await arg0) throws Exception {
      return arg0.getInternalValue().accept(this);
    }

    @Override
    public CAstNode visitBytes(Bytes arg0) throws Exception {
      return notePosition(Ast.makeConstant(arg0.getInternalS()), arg0);
    }

    @Override
    public CAstNode visitConstant(Constant arg0) throws Exception {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public CAstNode visitFormattedValue(FormattedValue arg0) throws Exception {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public CAstNode visitJoinedStr(JoinedStr arg0) throws Exception {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public CAstNode visitNameConstant(NameConstant arg0) throws Exception {
      // TODO Auto-generated method stub
      return null;
    }

    @Override
    public CAstNode visitNonlocal(Nonlocal arg0) throws Exception {
      return Ast.makeNode(CAstNode.EMPTY);
    }

    @Override
    public CAstNode visitStarred(Starred arg0) throws Exception {
      // FIXME
      return arg0.getInternalValue().accept(this);
    }

    @Override
    public CAstNode visitYieldFrom(YieldFrom arg0) throws Exception {
      context.markGenerator();

      // Forward the delegate generator's accumulated yields into the enclosing function object's
      // synthetic content field (wala/ML#696).
      return Ast.makeNode(
          CAstNode.ASSIGN,
          makeGeneratorContentRef(),
          Ast.makeNode(
              CAstNode.OBJECT_REF,
              arg0.getInternalValue().accept(this),
              Ast.makeConstant(PythonTypes.GENERATOR_CONTENT_FIELD_NAME)));
    }
  }

  protected abstract WalaPythonParser makeParser() throws IOException;

  protected abstract Reader getReader() throws IOException;

  protected abstract String scriptName();

  protected abstract URL getParsedURL() throws IOException;

  private final CAstTypeDictionaryImpl<String> types;

  /**
   * The <a href="https://docs.python.org/3/using/cmdline.html#envvar-PYTHONPATH">PYTHONPATH</a> to
   * use in the analysis.
   *
   * @apiNote PYTHONPATH is currently only supported for Python 3.
   * @see https://docs.python.org/3/tutorial/modules.html#the-module-search-path.
   */
  protected java.util.List<File> pythonPath;

  protected PythonParser(CAstTypeDictionaryImpl<String> types, java.util.List<File> pythonPath) {
    this.types = types;
    this.pythonPath = pythonPath;
  }

  @Override
  public <C extends RewriteContext<K>, K extends CopyKey<K>> void addRewriter(
      CAstRewriterFactory<C, K> factory, boolean prepend) {
    // TODO Auto-generated method stub

  }

  protected CAstVisitor makeVisitor(PythonParser.WalkContext context, WalaPythonParser parser) {
    return new CAstVisitor(context, parser);
  }

  @Override
  public CAstEntity translateToCAst() throws Error, IOException {
    // Publish this file's bindings before the visit fills them: the map is shared by reference,
    // and lookups happen at translation time, after every module has been parsed (wala/ML#938).
    IMPORT_BINDINGS
        .computeIfAbsent(types, k -> Collections.synchronizedMap(HashMapFactory.make()))
        .put(scriptName(), importedNames);
    WalaPythonParser parser = makeParser();
    Module pythonAst = (Module) parser.parseModule();

    if (!parser.getErrors().isEmpty()) {
      java.util.Set<Warning> warnings = HashSetFactory.make();
      parser
          .getErrors()
          .forEach(
              (e) -> {
                warnings.add(
                    new Warning() {

                      @Override
                      public byte getLevel() {
                        return Warning.SEVERE;
                      }

                      @Override
                      public String getMsg() {
                        return e.toString();
                      }
                    });
              });

      // Log the parsing errors (best-effort).
      warnings.forEach(w -> LOGGER.warning(() -> "Encountered parsing problem: " + w));
    }

    try {
      CAstType scriptType =
          new CAstType() {
            @Override
            public String getName() {
              return scriptName();
            }

            @Override
            public Collection<CAstType> getSupertypes() {
              return Collections.singleton(codeBody);
            }
          };

      RootContext root = new PythonParser.RootContext(pythonAst);

      class PythonScriptEntity extends AbstractScriptEntity implements PythonGlobalsEntity {
        private PythonScriptEntity(String file, CAstType type) throws Exception {
          super(file, type);
          context = new PythonParser.FunctionContext(root, this, root.downwardGlobals(), pythonAst);
          visitor = makeVisitor(context, parser);
          cast = pythonAst.accept(visitor);
        }

        @Override
        public String getSignature() {
          java.util.List<File> pythonPath = getPythonPath();

          // If the PYTHONPATH isn't specified.
          if (pythonPath.isEmpty())
            // Revert to just the name.
            return this.getName();

          File file = this.getFile();

          for (File pathEntry : pythonPath) {
            String pathEntryAbsolutePath = pathEntry.getAbsoluteFile().getPath();
            // Remove protocol.
            pathEntryAbsolutePath = removeFileProtocolFromPath(pathEntryAbsolutePath);

            String fileAbsolutePath = file.getAbsolutePath();

            if (fileAbsolutePath.startsWith(pathEntryAbsolutePath)) {
              // Found it.
              Path filePath = Paths.get(fileAbsolutePath);
              Path pathEntryPath = Paths.get(pathEntryAbsolutePath);

              Path scriptRelativePath = pathEntryPath.relativize(filePath);
              return "script " + scriptRelativePath.toString();
            }
          }
          return null; // Not found.
        }

        private final WalkContext context;
        private final CAstVisitor visitor;
        private final CAstNode cast;

        @Override
        public CAstNode getAST() {
          return cast;
        }

        @Override
        public Position getPosition() {
          return visitor.makePosition(pythonAst);
        }

        @Override
        public Position getPosition(int arg) {
          return null;
        }

        @Override
        public Position getNamePosition() {
          return null;
        }

        @Override
        public java.util.Set<String> downwardGlobals() {
          return root.downwardGlobals();
        }
      }
      ;

      return new PythonScriptEntity(scriptName(), scriptType);
    } catch (Exception e) {
      throw new Error(
          Collections.singleton(
              new Warning(Warning.SEVERE) {
                @Override
                public String getMsg() {
                  return e.toString() + Arrays.toString(e.getStackTrace());
                }
              }));
    }
  }

  public void print(PyObject ast) {
    System.err.println(ast.getClass());
  }

  /**
   * Gets the <a
   * href="https://docs.python.org/3/using/cmdline.html#envvar-PYTHONPATH">PYTHONPATH</a> to use in
   * the analysis.
   *
   * @apiNote PYTHONPATH is currently only supported for Python 3.
   * @see https://docs.python.org/3/tutorial/modules.html#the-module-search-path.
   */
  public java.util.List<File> getPythonPath() {
    return pythonPath;
  }
}
