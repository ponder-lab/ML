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
package com.ibm.wala.cast.python.ir;

import static com.google.common.io.Files.getNameWithoutExtension;
import static com.ibm.wala.cast.python.ir.PythonLanguage.Python;
import static com.ibm.wala.cast.python.types.PythonTypes.pythonLoader;
import static com.ibm.wala.cast.python.util.Util.IMPORT_WILDCARD_CHARACTER;
import static com.ibm.wala.cast.python.util.Util.MODULE_INITIALIZATION_FILENAME;
import static com.ibm.wala.cast.python.util.Util.traceImportBinding;

import com.ibm.wala.cast.ir.ssa.AssignInstruction;
import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstInstructionFactory;
import com.ibm.wala.cast.ir.translator.AstTranslator;
import com.ibm.wala.cast.loader.AstMethod.DebuggingInformation;
import com.ibm.wala.cast.loader.DynamicCallSiteReference;
import com.ibm.wala.cast.python.ipa.callgraph.BareDecoratorCallSiteReference;
import com.ibm.wala.cast.python.loader.DynamicAnnotatableEntity;
import com.ibm.wala.cast.python.loader.PythonLoader;
import com.ibm.wala.cast.python.loader.PythonLoader.PythonClass;
import com.ibm.wala.cast.python.loader.ScriptOutsidePythonPathException;
import com.ibm.wala.cast.python.loader.StarFormalDeclaration;
import com.ibm.wala.cast.python.parser.AbstractParser.MissingType;
import com.ibm.wala.cast.python.parser.AbstractParser.PythonGlobalsEntity;
import com.ibm.wala.cast.python.ssa.ForElementGetInstruction;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction.IterationSource;
import com.ibm.wala.cast.python.ssa.PythonPropertyRead;
import com.ibm.wala.cast.python.ssa.PythonPropertyWrite;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.tree.CAstAnnotation;
import com.ibm.wala.cast.tree.CAstControlFlowMap;
import com.ibm.wala.cast.tree.CAstEntity;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.CAstSourcePositionMap;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.tree.CAstSymbol;
import com.ibm.wala.cast.tree.CAstType;
import com.ibm.wala.cast.tree.impl.CAstControlFlowRecorder;
import com.ibm.wala.cast.tree.impl.CAstOperator;
import com.ibm.wala.cast.tree.impl.CAstSymbolImpl;
import com.ibm.wala.cast.tree.visit.CAstVisitor;
import com.ibm.wala.cast.util.CAstPrinter;
import com.ibm.wala.cfg.AbstractCFG;
import com.ibm.wala.cfg.IBasicBlock;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IClassLoader;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.ModuleEntry;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.classLoader.SourceModule;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.AnalysisScope;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction;
import com.ibm.wala.shrike.shrikeBT.IBinaryOpInstruction.IOperator;
import com.ibm.wala.shrike.shrikeBT.IInvokeInstruction.Dispatch;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAOptions;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.HashSetFactory;
import com.ibm.wala.util.collections.Pair;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.SortedSet;
import java.util.Stack;
import java.util.StringJoiner;
import java.util.TreeSet;
import java.util.function.Consumer;
import java.util.logging.Logger;
import java.util.stream.Collectors;

public class PythonCAstToIRTranslator extends AstTranslator {

  private static final Logger LOGGER = Logger.getLogger(PythonCAstToIRTranslator.class.getName());

  /**
   * Marker stored as the name of the {@code ARRAY_LITERAL} wrapper the parser emits for a starred
   * (unpacked) positional call argument (e.g. {@code *rest} in {@code f(a, *rest, b)}). A starred
   * argument reuses the same {@code ARRAY_LITERAL} form as a keyword argument but carries this
   * marker in place of a keyword name, so {@link #doCall} can route it to a positional slot rather
   * than a keyword and record the slot as starred. The value is not a valid Python identifier, so
   * it cannot collide with a real keyword name. See <a
   * href="https://github.com/wala/ML/issues/751">wala/ML#751</a>.
   */
  public static final String STARRED_ARGUMENT_MARKER = "*starred*";

  /**
   * The value of the constant the parser gives as the second child of a {@link CAstNode#CALL} it
   * makes while lowering a {@code for} statement to the iteration protocol: the {@code iter} call
   * over the iterable and the {@code next} call on its iterator (wala/ML#1131). A call's second
   * child is never visited, and the Python parser otherwise leaves it empty, so the marker produces
   * no instructions; it only lets {@link #doCall} record the call's origin on the invoke.
   */
  public static final String ITERATION_PROTOCOL_MARKER = "wala:iteration-protocol";

  /**
   * The marker in place of {@link #ITERATION_PROTOCOL_MARKER} on the {@code iter} and {@code next}
   * calls of a comprehension's generator that the parser lowers to a loop, as it does a dict
   * comprehension's, so the invokes record that the source wrote a comprehension (wala/ML#1133).
   */
  public static final String COMPREHENSION_ITERATION_PROTOCOL_MARKER =
      "wala:iteration-protocol:comprehension";

  /**
   * The source construct whose iteration-protocol lowering a call's marker names.
   *
   * @param name The call's second child.
   * @return The construct, or {@code null} when the call is not the lowering's.
   */
  private static IterationSource iterationSource(CAstNode name) {
    if (name == null || name.getKind() != CAstNode.CONSTANT) return null;
    if (ITERATION_PROTOCOL_MARKER.equals(name.getValue())) return IterationSource.FOR_STATEMENT;
    if (COMPREHENSION_ITERATION_PROTOCOL_MARKER.equals(name.getValue()))
      return IterationSource.COMPREHENSION;
    return null;
  }

  private final Map<CAstType, TypeName> walaTypeNames = HashMapFactory.make();

  /**
   * For each class's WALA {@link TypeName}, the user-source names of the members emitted as {@code
   * putfield}s on that class's class object during {@link #leaveTypeEntity}. The list accumulates
   * both own and inherited members as propagation runs, so a subclass's entry contains everything
   * descendants need to inherit. Used to propagate inherited members onto subclass class objects
   * (<a href="https://github.com/wala/ML/issues/107">wala/ML#107</a>): a property read like {@code
   * c.func} on an instance of {@code class C(D)} where {@code func} is declared on {@code D} would
   * otherwise miss because {@code C}'s class-object catalog has no {@code func} entry.
   */
  private final Map<TypeName, List<String>> classEmittedMemberNames = HashMapFactory.make();

  private final Set<Pair<Scope, String>> globalDeclSet = new HashSet<>();
  private static boolean singleFileAnalysis = true;

  /**
   * A translator for the given loader, with WALA's default {@link SSAOptions}.
   *
   * @param loader The loader whose code is translated.
   */
  public PythonCAstToIRTranslator(IClassLoader loader) {
    this(loader, SSAOptions.defaultOptions());
  }

  /**
   * A translator for the given loader, with the given {@link SSAOptions}.
   *
   * @param loader The loader whose code is translated.
   * @param ssaOptions The options for the IR this translator builds.
   */
  public PythonCAstToIRTranslator(IClassLoader loader, SSAOptions ssaOptions) {
    super(loader, ssaOptions);
  }

  public static boolean isSingleFileAnalysis() {
    return singleFileAnalysis;
  }

  public static void setSingleFileAnalysis(boolean singleFile) {
    PythonCAstToIRTranslator.singleFileAnalysis = singleFile;
  }

  @Override
  protected boolean liftDeclarationsForLexicalScoping() {
    return true;
  }

  @Override
  protected boolean hasImplicitGlobals() {
    return true;
  }

  @Override
  protected boolean useDefaultInitValues() {
    return true;
  }

  @Override
  protected boolean treatGlobalsAsLexicallyScoped() {
    return false;
  }

  @Override
  protected TypeReference defaultCatchType() {
    return PythonTypes.Exception;
  }

  @Override
  protected TypeReference makeType(CAstType type) {
    return TypeReference.findOrCreate(
        PythonTypes.pythonLoader, TypeName.string2TypeName(type.getName()));
  }

  @Override
  protected boolean defineType(CAstEntity type, WalkContext wc) {
    CAstType cls = type.getType();
    scriptScope(wc.currentScope()).declare(new CAstSymbolImpl(cls.getName(), cls));

    String typeNameStr = composeEntityName(wc, type);
    TypeName typeName = TypeName.findOrCreate("L" + typeNameStr);
    walaTypeNames.put(cls, typeName);

    // In declaration order: the parser keeps the bases in the order the class statement names
    // them, and a hash set of them would not, which made the superclass of a class with several
    // resolvable bases vary from run to run (wala/ML#1014).
    List<CAstType> present =
        cls.getSupertypes().stream().filter(t -> !(t instanceof MissingType)).toList();

    // The superclass is the first non-missing supertype, in declaration order, that resolves to a
    // class in this unit, the first entry of Python's method resolution order after the class. A
    // supertype's `walaTypeNames` entry is null when its base-class name mis-resolves to a
    // same-named class in another module (e.g. a user `class Model` colliding with `from
    // tensorflow.keras import Model; class X(Model)`): it is non-missing but was never registered
    // here. Skipping the unresolved supertypes rather than taking an arbitrary first (which drops
    // the class to a null superclass, leaving it unlinked in the hierarchy and breaking callable
    // dispatch on its instances, wala/ML#657) keeps a locally resolvable base under multiple
    // inheritance. When none resolve, prefer a summary-modeled class shell matching a missing
    // supertype (wala/ML#118) before falling back to `object`, the lattice point the missing and
    // no-base cases share.
    TypeName superName =
        present.stream()
            .map(walaTypeNames::get)
            .filter(name -> name != null)
            .findFirst()
            .orElseGet(() -> summaryShellSuperName(cls).orElse(PythonTypes.object.getName()));

    // Every base, in declaration order: a base the unit defines by its registered name, a missing
    // base by the summary class shell it matches, so the constructor can bind the methods of all
    // of them in method resolution order rather than along the one superclass (wala/ML#1006).
    // A base that resolves to neither is recorded by name, since the analysis has none of its
    // methods, its initializer among them (wala/ML#1255).
    List<TypeName> bases = new ArrayList<>();
    Set<String> unresolved = new HashSet<>();
    for (CAstType t : cls.getSupertypes()) {
      TypeName base;
      if (t instanceof MissingType) {
        TypeName shell =
            TypeName.findOrCreate("L" + ((MissingType) t).qualifiedName().replace('.', '/'));
        base = loader.lookupClass(shell) != null ? shell : null;
      } else base = walaTypeNames.get(t);
      if (base == null) unresolved.add(t.getName());
      else if (!bases.contains(base)) bases.add(base);
    }
    ((PythonLoader) loader)
        .defineType(
            typeName,
            superName,
            type.getPosition(),
            cls.getSupertypes().stream()
                .filter(t -> t instanceof MissingType)
                .collect(Collectors.toSet()),
            bases,
            unresolved);

    return true;
  }

  /**
   * Resolves a missing (imported) supertype of {@code cls} against the summary-modeled class shells
   * registered in the loader (see {@code PythonLoader.defineSummaryClassShell}, wala/ML#118). A
   * missing supertype's fully qualified dotted name (e.g. {@code tensorflow.keras.layers.Layer})
   * canonicalizes to the shell's {@link TypeName} (e.g. {@code Ltensorflow/keras/layers/Layer}) by
   * slashing the dots, so a shell registered under the summary's canonical name is found exactly,
   * with no fuzzy matching.
   *
   * @param cls the class type whose missing supertypes to resolve
   * @return the first missing supertype's shell {@link TypeName}, or empty if no missing supertype
   *     matches a registered shell
   */
  private Optional<TypeName> summaryShellSuperName(CAstType cls) {
    return cls.getSupertypes().stream()
        .filter(t -> t instanceof MissingType)
        .map(t -> ((MissingType) t).qualifiedName())
        .map(name -> TypeName.findOrCreate("L" + name.replace('.', '/')))
        .filter(name -> loader.lookupClass(name) != null)
        .findFirst();
  }

  @Override
  protected IOperator translateBinaryOpcode(CAstNode op) {
    if (CAstOperator.OP_IN == op || CAstOperator.OP_NOT_IN == op || CAstOperator.OP_POW == op) {
      return IBinaryOpInstruction.Operator.ADD;
    } else if (PythonCAstOperator.OP_MATMUL == op) {
      return PythonBinaryOp.MATMUL;
    } else {
      return super.translateBinaryOpcode(op);
    }
  }

  private Scope scriptScope(Scope s) {
    if (s.getEntity().getKind() == CAstEntity.SCRIPT_ENTITY) {
      return s;
    } else {
      return scriptScope(s.getParent());
    }
  }

  @Override
  protected void declareFunction(CAstEntity N, WalkContext context) {
    for (String s : N.getArgumentNames()) {
      context.currentScope().declare(new CAstSymbolImpl(s, Any));
    }

    String fnName = composeEntityName(context, N);
    if (N.getType() instanceof CAstType.Method) {
      ((PythonLoader) loader)
          .defineMethodType(
              "L" + fnName,
              N.getPosition(),
              N,
              walaTypeNames.get(((CAstType.Method) N.getType()).getDeclaringType()),
              context);
    } else {
      ((PythonLoader) loader).defineFunctionType("L" + fnName, N.getPosition(), N, context);
    }
  }

  @Override
  protected void defineFunction(
      CAstEntity N,
      WalkContext definingContext,
      AbstractCFG<SSAInstruction, ? extends IBasicBlock<SSAInstruction>> cfg,
      SymbolTable symtab,
      boolean hasCatchBlock,
      Map<IBasicBlock<SSAInstruction>, Set<TypeReference>> catchTypes,
      boolean hasMonitorOp,
      AstLexicalInformation lexicalInfo,
      DebuggingInformation debugInfo) {
    String fnName = composeEntityName(definingContext, N);
    ((PythonLoader) loader)
        .defineCodeBodyCode(
            "L" + fnName,
            cfg,
            symtab,
            hasCatchBlock,
            catchTypes,
            hasMonitorOp,
            lexicalInfo,
            debugInfo,
            N.getArgumentDefaults().length + materializableClickDefaults(N).size(),
            numberOfTrailingNonDefaultableParameters(N),
            starFormals(N) == null ? -1 : starFormals(N).getVarargsParameter(),
            starFormals(N) == null ? -1 : starFormals(N).getKeywordsParameter());
  }

  @Override
  protected void defineField(CAstEntity topEntity, WalkContext context, CAstEntity fieldEntity) {
    ((PythonLoader) loader).defineField(walaTypeNames.get(topEntity.getType()), fieldEntity);
  }

  /*
  	@Override
  	protected String composeEntityName(WalkContext parent, CAstEntity f) {
  		if (f.getType() instanceof CAstType.Method) {
  			return ((CAstType.Method)f.getType()).getDeclaringType().getName() + "/" + f.getName();
  		} else {
  			return f.getName();
  		}
  	}
  */

  /**
   * The source line owning each composed name, so a same-named sibling definition (a different
   * source position) composes a distinct name instead of collapsing onto the first, while re-walks
   * of the same definition (fresh {@link CAstEntity} instances at the same position) keep composing
   * the same name (wala/ML#719).
   */
  private final Map<String, Integer> composedNameOwnerLines = HashMapFactory.make();

  @Override
  protected String composeEntityName(WalkContext parent, CAstEntity f) {
    // Use the entity signature here to resolve entities in files under different directories.
    if (f.getKind() == CAstEntity.SCRIPT_ENTITY) return f.getSignature();
    else {
      String name = parent.getName() + "/" + f.getName();

      // Entities without positions (synthetic) cannot be distinguished by definition site; they
      // keep the historical name-keyed behavior.
      Position position = f.getPosition();
      if (position == null) return name;

      // A definition at a different source position already owns this name (e.g. the same
      // top-level function name defined twice); key this definition by its line so both bodies
      // survive rather than the later definition replacing the earlier in the loader
      // (wala/ML#719). The suffix character cannot appear in a Python identifier, so user names
      // cannot collide with it. The binding write keeps the plain name (see
      // doMaterializeFunction) so a redefinition still rebinds.
      int line = position.getFirstLine();
      Integer ownerLine = composedNameOwnerLines.putIfAbsent(name, line);
      if (ownerLine == null || ownerLine == line) return name;
      return name + "$" + line;
    }
  }

  @Override
  protected void doPrologue(WalkContext context) {
    if (context.currentScope().getEntity().getKind() == CAstEntity.SCRIPT_ENTITY) {
      context
          .cfg()
          .unknownInstructions(
              () -> {
                doGlobalWrite(
                    context,
                    context.currentScope().getEntity().getSignature(),
                    PythonTypes.Root,
                    1);
              });
    }

    super.doPrologue(context);
  }

  @Override
  protected void doThrow(WalkContext context, int exception) {
    context
        .cfg()
        .addInstruction(
            Python.instructionFactory()
                .ThrowInstruction(context.cfg().getCurrentInstruction(), exception));
  }

  /**
   * The value of the third child the parser gives an {@link CAstNode#OBJECT_REF} that came from
   * subscript syntax, {@code y[k]}, and not from attribute syntax, {@code y.k}, which both lower to
   * one (wala/ML#1100). The translator visits only an object reference's first two children, so the
   * marker produces no instructions; it only lets {@link #isSubscript} tell the two apart.
   */
  public static final String SUBSCRIPT_MARKER = "wala:subscript";

  /**
   * Whether an object reference came from subscript syntax rather than attribute syntax
   * (wala/ML#1100); see {@link #SUBSCRIPT_MARKER}.
   *
   * @param objectRef The {@link CAstNode#OBJECT_REF}.
   * @return {@code true} iff the parser marked it as a subscript.
   */
  public static boolean isSubscript(CAstNode objectRef) {
    return objectRef != null
        && objectRef.getKind() == CAstNode.OBJECT_REF
        && objectRef.getChildCount() > 2
        && objectRef.getChild(2).getKind() == CAstNode.CONSTANT
        && SUBSCRIPT_MARKER.equals(objectRef.getChild(2).getValue());
  }

  @Override
  public void doArrayRead(
      WalkContext context, int result, int arrayValue, CAstNode arrayRef, int[] dimValues) {
    if (dimValues.length == 1) {
      int currentInstruction = context.cfg().getCurrentInstruction();
      context
          .cfg()
          .addInstruction(
              new PythonPropertyRead(currentInstruction, result, arrayValue, dimValues[0], true));
      context.cfg().noteOperands(currentInstruction, context.getSourceMap().getPosition(arrayRef));
    }
  }

  @Override
  public void doArrayWrite(
      WalkContext context,
      int arrayValue,
      CAstNode arrayRef,
      CAstNode rvalNode,
      int[] dimValues,
      int rval) {
    assert dimValues.length == 1;
    context
        .cfg()
        .addInstruction(
            new PythonPropertyWrite(
                context.cfg().getCurrentInstruction(), arrayValue, dimValues[0], rval, true));
  }

  @Override
  protected void doFieldRead(
      WalkContext context, int result, int receiver, CAstNode elt, CAstNode parent) {
    int currentInstruction = context.cfg().getCurrentInstruction();
    //		if (elt.getKind() == CAstNode.CONSTANT && elt.getValue() instanceof String) {
    //			FieldReference f = FieldReference.findOrCreate(PythonTypes.Root,
    // Atom.findOrCreateUnicodeAtom((String)elt.getValue()), PythonTypes.Root);
    //			context.cfg().addInstruction(Python.instructionFactory().GetInstruction(currentInstruction,
    // result, receiver, f));
    //		} else {
    visit(elt, context, this);
    assert context.getValue(elt) != -1;
    context
        .cfg()
        .addInstruction(
            new PythonPropertyRead(
                currentInstruction, result, receiver, context.getValue(elt), isSubscript(parent)));
    //		}
    context
        .cfg()
        .noteOperands(
            currentInstruction,
            context.getSourceMap().getPosition(parent.getChild(0)),
            context.getSourceMap().getPosition(elt));
  }

  @Override
  protected void doFieldWrite(
      WalkContext context,
      int receiver,
      CAstNode elt,
      CAstNode parent,
      CAstNode rvalNode,
      int rval) {
    //	    if (elt.getKind() == CAstNode.CONSTANT && elt.getValue() instanceof String) {
    //			FieldReference f = FieldReference.findOrCreate(PythonTypes.Root,
    // Atom.findOrCreateUnicodeAtom((String)elt.getValue()), PythonTypes.Root);
    //
    //	context.cfg().addInstruction(Python.instructionFactory().PutInstruction(context.cfg().getCurrentInstruction(), receiver, rval, f));
    //		} else {
    visit(elt, context, this);
    assert context.getValue(elt) != -1;
    context
        .cfg()
        .addInstruction(
            new PythonPropertyWrite(
                context.cfg().getCurrentInstruction(),
                receiver,
                context.getValue(elt),
                rval,
                isSubscript(parent)));
    //		}
  }

  @Override
  protected void doMaterializeFunction(
      CAstNode node, WalkContext context, int result, int exception, CAstEntity fn) {

    String fnName = composeEntityName(context, fn);
    IClass cls = loader.lookupClass(TypeName.findOrCreate("L" + fnName));
    TypeReference type = cls.getReference();
    int idx = context.cfg().getCurrentInstruction();

    context
        .cfg()
        .unknownInstructions(
            () -> {
              context
                  .cfg()
                  .addInstruction(
                      Python.instructionFactory()
                          .NewInstruction(idx, result, NewSiteReference.make(idx, type)));
            });

    if (fn instanceof DynamicAnnotatableEntity) {
      if (((DynamicAnnotatableEntity) fn).dynamicAnnotations().iterator().hasNext()) {
        ((DynamicAnnotatableEntity) fn)
            .dynamicAnnotations()
            .forEach(
                a -> {
                  visit(a, context, this);
                  int pos = context.cfg().getCurrentInstruction();
                  // The parser hands a bare decorator (`@d`) over as its callee expression and a
                  // parenthesized one as its call; only the bare one applies its own value
                  // (wala/ML#188).
                  CallSiteReference site =
                      a.getKind() == CAstNode.CALL
                          ? new DynamicCallSiteReference(PythonTypes.CodeBody, pos)
                          : new BareDecoratorCallSiteReference(PythonTypes.CodeBody, pos);
                  @SuppressWarnings({"unchecked", "rawtypes"})
                  Pair<String, Integer>[] keywordParams = new Pair[0];
                  context
                      .cfg()
                      .addInstruction(
                          new PythonInvokeInstruction(
                              context.cfg().getCurrentInstruction(),
                              result,
                              context.currentScope().allocateTempValue(),
                              site,
                              new int[] {context.getValue(a), result},
                              keywordParams));
                });
      }
    }

    context
        .cfg()
        .unknownInstructions(
            () -> {
              // The binding uses the plain composed name, not the position-disambiguated one, so
              // a redefinition of the same name rebinds the same variable (wala/ML#719); the
              // disambiguated name applies to the function's type and code body only.
              doGlobalWrite(
                  context, context.getName() + "/" + fn.getName(), PythonTypes.Root, result);
              FieldReference fnField =
                  FieldReference.findOrCreate(
                      PythonTypes.Root,
                      Atom.findOrCreateUnicodeAtom(fn.getName()),
                      PythonTypes.Root);
              context
                  .cfg()
                  .addInstruction(
                      Python.instructionFactory()
                          .PutInstruction(
                              context.cfg().getCurrentInstruction(), 1, result, fnField));
            });
  }

  @Override
  protected void leaveFunctionEntity(
      CAstEntity n,
      WalkContext context,
      WalkContext codeContext,
      CAstVisitor<WalkContext> visitor) {
    super.leaveFunctionEntity(n, context, codeContext, visitor);

    String fnName = composeEntityName(context, n) + "_defaults";
    if (n.getArgumentDefaults() != null) {
      // The defaulted parameters are the last of the PLAIN POSITIONAL formals, but `*args`,
      // `**kwargs`, and keyword-only parameters are appended to the same argument array. Counting
      // back from its end therefore overshoots by exactly those, storing every default under the
      // index of the parameter after the one it belongs to and leaving the first defaulted
      // parameter with none (wala/ML#843). The reader in `PythonSSAPropagationCallGraphBuilder`
      // discounts them the same way.
      int trailing = numberOfTrailingNonDefaultableParameters(n);
      int last = n.getArgumentCount() - trailing;
      int first = last - n.getArgumentDefaults().length;
      for (int i = first; i < last; i++) {
        CAstNode dflt = n.getArgumentDefaults()[i - first];
        WalkContext cc = context.codeContext();
        visitor.visit(dflt, cc, visitor);
        doGlobalWrite(cc, "L" + fnName + "_" + i, PythonTypes.Root, cc.getValue(dflt));
      }
    }

    // Materialize the @click.option defaults as parameter defaults at the parameter indices they
    // bind (wala/ML#875, wala/ML#886). The count passed to defineCodeBodyCode admits exactly
    // these, so the reader's trailing range covers them; non-contiguous options have already
    // declined to an empty map. They go through globals of their OWN, `<fn>_click_defaults_<i>`
    // beside the Python defaults' `<fn>_defaults_<i>`, because the reader in
    // `PythonSSAPropagationCallGraphBuilder` binds a click default under a constant key of its own
    // class (wala/ML#971): a Python default is the only binding of a parameter no call passes, so
    // a guard over it may fold, but a click default is the value of one invocation among the ones
    // the command line admits, and a guard over it must not.
    String clickFnName = composeEntityName(context, n) + "_click_defaults";
    for (Map.Entry<Integer, CAstNode> click : materializableClickDefaults(n).entrySet()) {
      WalkContext cc = context.codeContext();
      visitor.visit(click.getValue(), cc, visitor);
      doGlobalWrite(
          cc,
          "L" + clickFnName + "_" + click.getKey(),
          PythonTypes.Root,
          cc.getValue(click.getValue()));
    }
  }

  /**
   * How many of the entity's trailing formals cannot receive a positional default: the {@code
   * *args} and {@code **kwargs} formals and any keyword-only parameters (wala/ML#843).
   *
   * @param n The entity.
   * @return The count, zero for an entity that does not report one, which is the correct reading
   *     for a function whose formals are all plain positionals.
   */
  static int numberOfTrailingNonDefaultableParameters(CAstEntity n) {
    StarFormalDeclaration declaration = starFormals(n);
    return declaration == null ? 0 : declaration.getNumberOfTrailingNonDefaultableParameters();
  }

  /**
   * The parser's own entity behind the given one, as the {@link StarFormalDeclaration} it is. The
   * entity reaching this translator is normally a {@code CAstRewriter} wrapper around the parser's
   * entity, and the wrapper implements only {@code CAstEntity}; testing the wrapper alone always
   * reports nothing, so follow the {@code getOriginal} chain the same way the globals handling
   * does.
   *
   * @param n The entity.
   * @return The declaration, or {@code null} when no entity on the chain is one.
   */
  static StarFormalDeclaration starFormals(CAstEntity n) {
    for (CAstEntity e = n; e != null; e = e.getOriginal()) {
      if (e instanceof StarFormalDeclaration declaration) return declaration;
      if (e.getOriginal() == e) break;
    }
    return null;
  }

  /**
   * The {@code @click.option} defaults that can be materialized as parameter defaults for the given
   * entity (<a href="https://github.com/wala/ML/issues/875">wala/ML#875</a>, <a
   * href="https://github.com/wala/ML/issues/886">wala/ML#886</a>), keyed by the receiving
   * parameter's index, each mapping to the default's CAst node.
   *
   * <p>A {@code @click.command} supplies each unpassed option's default at its call, so from the
   * analysis's view the option's default IS the parameter's default. It is materialized through the
   * same {@code <fn>_defaults_<i>} globals the Python-default machinery uses (<a
   * href="https://github.com/wala/ML/issues/743">wala/ML#743</a>), which are read back positionally
   * as the trailing default parameters. That positional read is the constraint: the materialized
   * defaults must be a CONTIGUOUS trailing block of parameters, immediately below any Python
   * defaults. When the mined options do not form such a block -- a {@code @click.argument}, which
   * has no default, sits among them and breaks contiguity -- the whole function DECLINES (returns
   * empty) rather than materialize, because a positional read against a non-contiguous set would
   * bind a default to the WRONG parameter, and a wrong integer is indistinguishable from a right
   * one downstream. Each option is matched to its parameter by NAME, click's rule (the long {@code
   * --like-this} spelling, dashes to underscores), never by position: decorators apply bottom-up,
   * so their source order is the reverse of the parameter order.
   *
   * @param n The function entity.
   * @return The materializable click defaults keyed by parameter index, contiguous and trailing;
   *     empty when there are none or when the mined options are non-contiguous (a decline).
   */
  private static Map<Integer, CAstNode> materializableClickDefaults(CAstEntity n) {
    Collection<CAstAnnotation> annotations = n.getAnnotations();
    if (annotations == null || annotations.isEmpty()) return Collections.emptyMap();

    String[] argumentNames = n.getArgumentNames();
    Map<Integer, CAstNode> byIndex = new LinkedHashMap<>();
    for (CAstAnnotation annotation : annotations) {
      Optional<String> decorator = Util.getName(annotation);
      if (decorator.isEmpty() || !isClickOptionDecorator(decorator.get())) continue;

      CAstNode call = (CAstNode) annotation.getArguments().get(Util.DYNAMIC_ANNOTATION_KEY);
      if (call == null || call.getKind() != CAstNode.CALL) continue;

      // The CALL node's children are the callee, the empty receiver slot, then the arguments; a
      // keyword argument arrives as an ARRAY_LITERAL of its name constant and its value expression.
      List<String> optionSpellings = new ArrayList<>();
      CAstNode defaultValue = null;
      for (int i = 2; i < call.getChildCount(); i++) {
        CAstNode argument = call.getChild(i);
        if (argument.getKind() == CAstNode.ARRAY_LITERAL) {
          if ("default".equals(argument.getChild(0).getValue()))
            defaultValue = argument.getChild(1);
        } else if (argument.getKind() == CAstNode.CONSTANT
            && argument.getValue() instanceof String) {
          optionSpellings.add((String) argument.getValue());
        }
      }
      if (defaultValue == null) continue;

      String parameter = clickOptionParameterName(optionSpellings);
      int index = parameter == null ? -1 : indexOf(argumentNames, parameter);
      if (index >= 0) byIndex.put(index, defaultValue);
    }
    if (byIndex.isEmpty()) return Collections.emptyMap();

    int last = n.getArgumentCount() - numberOfTrailingNonDefaultableParameters(n);
    int pythonDefaults = n.getArgumentDefaults() == null ? 0 : n.getArgumentDefaults().length;
    Map<Integer, CAstNode> block = contiguousTrailingBlock(byIndex, last, pythonDefaults);
    if (block.isEmpty())
      LOGGER.fine(
          "Declining to materialize non-contiguous @click.option defaults for "
              + n.getName()
              + "; a @click.argument likely breaks the trailing block.");
    return block;
  }

  /**
   * The subset of {@code byIndex} that forms a contiguous block of parameter indices ending just
   * below the {@code pythonDefaults} innermost defaults (that is, immediately below index {@code
   * last - pythonDefaults}), or an empty map when the keys do not all fall in such a block.
   *
   * <p>This is the wala/ML#743 contiguity constraint isolated from the mining, so it can be tested
   * without an entity: the default globals are read back positionally as the trailing default
   * parameters, so a set of indices that is not a contiguous trailing block cannot be materialized
   * without binding a default to the wrong parameter, and the whole set is declined (empty) rather
   * than partially materialized.
   *
   * @param <T> The value type (the default nodes, irrelevant to the decision).
   * @param byIndex The candidate defaults keyed by parameter index.
   * @param last One past the last positionally-defaultable parameter (the argument count less the
   *     trailing non-defaultable formals).
   * @param pythonDefaults The count of Python defaults already occupying the innermost trailing
   *     positions, below which this block must sit.
   * @return {@code byIndex} when its keys form the contiguous trailing block, else an empty map.
   */
  static <T> Map<Integer, T> contiguousTrailingBlock(
      Map<Integer, T> byIndex, int last, int pythonDefaults) {
    if (byIndex.isEmpty()) return Collections.emptyMap();
    int top = last - pythonDefaults;
    int floor = top;
    while (floor - 1 >= 0 && byIndex.containsKey(floor - 1)) floor--;
    for (int index : byIndex.keySet())
      if (index < floor || index >= top) return Collections.emptyMap();
    return byIndex;
  }

  /**
   * Whether the given (possibly dotted) decorator name is a {@code click.option} application, under
   * any import spelling ({@code @option}, {@code @click.option}, an aliased module).
   *
   * @param decorator The decorator's mined name.
   * @return {@code true} when its last segment is {@code option}.
   */
  private static boolean isClickOptionDecorator(String decorator) {
    return decorator.equals("option") || decorator.endsWith(".option");
  }

  /**
   * The parameter name a {@code @click.option} binds, by click's rule: the first long ({@code
   * --like-this}) spelling with its leading dashes stripped and inner dashes turned to underscores,
   * falling back to the first short ({@code -x}) spelling. Matching is by name, never by position.
   *
   * <p>This covers the common spellings, not all of click's rule. Two forms it does not follow: the
   * explicit-name form {@code @click.option("-v", "--verbose", "verbosity")}, where click takes the
   * trailing non-dashed argument as the parameter name and this returns {@code verbose}; and the
   * longest-of-several-longs rule, where click picks the longest long spelling and this picks the
   * first. Both degrade to a miss rather than a mismatch: the derived name simply does not match a
   * parameter, so the caller's {@code indexOf} returns {@code -1} and the option contributes no
   * default. That either leaves a gap, which the contiguity check declines the whole function on,
   * or it sits outside the block and the remaining options still bind at their correct indices. The
   * failure direction is therefore under-approximation or decline, never a default bound to the
   * wrong parameter, so extend this only with that invariant in mind.
   *
   * @param spellings The option's positional string spellings, in source order.
   * @return The parameter name, or {@code null} when no spelling looks like an option flag.
   */
  static String clickOptionParameterName(List<String> spellings) {
    for (String spelling : spellings)
      if (spelling.startsWith("--")) return spelling.substring(2).replace('-', '_');
    for (String spelling : spellings)
      if (spelling.startsWith("-") && spelling.length() > 1)
        return spelling.substring(1).replace('-', '_');
    return null;
  }

  /**
   * The index of the given name in the array, or {@code -1} when absent.
   *
   * @param names The names to search.
   * @param name The name to find.
   * @return Its index, or {@code -1}.
   */
  private static int indexOf(String[] names, String name) {
    for (int i = 0; i < names.length; i++) if (name.equals(names[i])) return i;
    return -1;
  }

  private final Stack<PythonGlobalsEntity> globalsStack = new Stack<>();

  @Override
  protected boolean enterEntity(
      CAstEntity n, WalkContext context, CAstVisitor<WalkContext> visitor) {
    if (n.getOriginal() instanceof PythonGlobalsEntity) {
      globalsStack.push((PythonGlobalsEntity) n.getOriginal());
    }
    return super.enterEntity(n, context, visitor);
  }

  @Override
  protected void postProcessEntity(
      CAstEntity n, WalkContext context, CAstVisitor<WalkContext> visitor) {
    if (n.getOriginal() instanceof PythonGlobalsEntity) {
      globalsStack.pop();
    }
    super.postProcessEntity(n, context, visitor);
  }

  private boolean isGlobalVar(String name) {
    for (PythonGlobalsEntity e : globalsStack) {
      if (e.downwardGlobals().contains(name)) {
        return true;
      }
    }

    return false;
  }

  @Override
  protected boolean visitScriptEntity(
      CAstEntity n,
      WalkContext context,
      WalkContext codeContext,
      CAstVisitor<WalkContext> visitor) {
    boolean ret = super.visitScriptEntity(n, context, codeContext, visitor);

    ModuleEntry module = context.getModule();
    String scriptName = module.getName();

    // if the module is the special initialization module.
    if (scriptName.endsWith("/" + MODULE_INITIALIZATION_FILENAME)) {
      // we've hit a module. Get the other scripts in the module.
      PythonLoader loader = (PythonLoader) this.loader;
      IClassHierarchy classHierarchy = loader.getClassHierarchy();
      AnalysisScope scope = classHierarchy.getScope();
      List<Module> allModules = scope.getModules(pythonLoader);

      // collect the all local modules.
      Set<SourceModule> localModules = getLocalModules(allModules);

      String moduleName = Path.of(scriptName).getParent().getFileName().toString();
      LOGGER.fine("Initializing module: " + moduleName + ".");

      localModules.stream()
          .filter(
              m -> {
                LOGGER.finer("Examining: " + m + " for filteration.");

                Path path = Path.of(m.getURL().getFile());
                Path parent = path.getParent();
                String parentFileName = parent.getFileName().toString();
                String grandparentFileName = parent.getParent().getFileName().toString();

                // Return whether the script is in the module or whether we are looking at a direct
                // subpackage.
                boolean include =
                    parentFileName.equals(moduleName)
                        || (grandparentFileName.equals(moduleName)
                            && path.getFileName()
                                .toString()
                                .equals(MODULE_INITIALIZATION_FILENAME));

                LOGGER.finer(
                    (include ? "Including" : "Not including")
                        + " script: "
                        + path.getFileName()
                        + " in module: "
                        + moduleName
                        + " initialization.");

                return include;
              })
          .map(
              m -> {
                // For each module in the package, add a field referring to the script representing
                // the module.
                LOGGER.finer("Mapping: " + m + " to instructions.");

                List<File> pythonPath = loader.getPythonPath();
                LOGGER.finest("PYTHONPATH is: " + pythonPath);

                Path path = Path.of(m.getURL().getFile());
                LOGGER.finer("Found module path: " + path + ".");

                // The most specific entry containing the module names it (wala/ML#984).
                Optional<Path> namingEntry =
                    Util.getNamingPathEntry(
                        pythonPath.stream().map(File::toPath).collect(Collectors.toList()), path);
                if (namingEntry.isPresent()) {
                  Path pathEntryPath = namingEntry.get();
                  LOGGER.finest("Path entry is:" + pathEntryPath);
                  Path scriptRelativePath = pathEntryPath.relativize(path);
                  LOGGER.finer("Relativized path is: " + scriptRelativePath + ".");

                  // Get the package name.
                  Path packagePath = scriptRelativePath.getParent();
                  List<SSAInstruction> instructions = new ArrayList<SSAInstruction>(2);

                  if (packagePath == null) {
                    // it must be a top-level module. I don't think we need the extra instructions
                    // in this case.
                    LOGGER.finer("Found top-level module; no extra instructions needed.");
                    return instructions;
                  }

                  LOGGER.fine("Package path is: " + packagePath + ".");
                  LOGGER.finer("Mapping fields for package: " + packagePath + ".");

                  int res = 0;

                  // Don't add a redundant global read for `__init__.py` for `moduleName`.
                  boolean moduleInitializationFile = isModuleInitializationFile(path);

                  if (!moduleInitializationFile || !packagePath.toString().equals(moduleName)) {
                    FieldReference global =
                        makeGlobalRef("script " + packagePath + "/" + path.getFileName());

                    LOGGER.finer("Creating global field reference: " + global + ".");

                    int idx = codeContext.cfg().getCurrentInstruction();
                    res = codeContext.currentScope().allocateTempValue();

                    AstGlobalRead globalRead = new AstGlobalRead(idx, res, global);
                    instructions.add(globalRead);
                    LOGGER.finer("Adding global read: " + globalRead + ".");
                  }

                  FieldReference moduleField =
                      FieldReference.findOrCreate(
                          PythonTypes.Root,
                          // If it's the package, use the package name. Otherwise, use the
                          // filename.
                          Atom.findOrCreateUnicodeAtom(
                              getNameWithoutExtension(
                                  (moduleInitializationFile ? path.getParent() : path).toString())),
                          PythonTypes.Root);

                  LOGGER.finer("Creating module field reference: " + moduleField + ".");

                  // If we are looking at the package for `moduleName`.
                  if (moduleInitializationFile && packagePath.toString().equals(moduleName))
                    // use the existing global read for the script.
                    res = 1;

                  SSAPutInstruction putInstruction =
                      Python.instructionFactory()
                          .PutInstruction(
                              codeContext.cfg().getCurrentInstruction(), 1, res, moduleField);

                  instructions.add(putInstruction);
                  LOGGER.finer("Adding field write: " + putInstruction + ".");

                  return instructions;
                }
                //  Not found (wala/ML#977).
                throw new ScriptOutsidePythonPathException(
                    m.getName(),
                    pythonPath,
                    "the module initialization script " + scriptName + " lists it as a member.");
              })
          .flatMap(List::stream)
          .forEachOrdered(i -> codeContext.cfg().addInstruction(i));
    }

    return ret;
  }

  /**
   * Returns true iff the given {@link Path} represents the Python modularization file
   * (`__init__.py`).
   *
   * @param path The {@link Path} in question.
   * @return true iff the given {@link Path} represents the Python modularization file
   *     (`__init__.py`).
   */
  private static boolean isModuleInitializationFile(Path path) {
    return path.getFileName().toString().equals(MODULE_INITIALIZATION_FILENAME);
  }

  /**
   * Returns local modules {@link Module}s from the given {@link List} of {@link Module}s.
   *
   * @param allModules A {@link List} of {@link Module}s in question.
   * @return A {@link Set} of local {@link Module}s.
   */
  private static Set<SourceModule> getLocalModules(List<Module> allModules) {
    Set<SourceModule> ret = HashSetFactory.make();

    allModules.stream()
        .map(Module::getEntries)
        .forEach(
            it ->
                it.forEachRemaining(
                    new Consumer<ModuleEntry>() {
                      @Override
                      public void accept(ModuleEntry f) {
                        if (f.isModuleFile())
                          f.asModule().getEntries().forEachRemaining(sm -> accept(sm));
                        else ret.add((SourceModule) f);
                      }
                    }));

    return ret;
  }

  @Override
  protected void leaveVar(CAstNode n, WalkContext c, CAstVisitor<WalkContext> visitor) {
    WalkContext context = c;
    String nm = (String) n.getChild(0).getValue();
    assert nm != null : "cannot find var for " + CAstPrinter.print(n, context.getSourceMap());

    if ("0".equals(nm)) {
      System.err.println("got here");
    }

    if (isGlobalVar(nm)) {
      c.setValue(n, doGlobalRead(n, context, nm, PythonTypes.Root));
    } else {
      Symbol s = context.currentScope().lookup(nm);
      assert s != null
          : "cannot find symbol for " + nm + " at " + CAstPrinter.print(n, context.getSourceMap());
      assert s.type() != null
          : "no type for " + nm + " at " + CAstPrinter.print(n, context.getSourceMap());
      TypeReference type = makeType(s.type());
      if (context.currentScope().isGlobal(s) || isGlobal(context, nm)) {
        c.setValue(n, doGlobalRead(n, context, nm, type));
      } else if (context.currentScope().isLexicallyScoped(s)) {
        c.setValue(n, doLexicallyScopedRead(n, context, nm, type));
      } else {
        c.setValue(n, doLocalRead(context, nm, type));
      }
    }
  }

  /**
   * Writes a binding a module makes at its top level as a field of the module object as well, so a
   * name another module imports from it ({@code from m import tf}) reads what it holds, as a
   * function the module defines already does (wala/ML#1456). A function that rebinds the name under
   * a {@code global} declaration writes the same field, on the module object it reads, so a reader
   * in another module sees that binding too. A temporary the front end introduces is named with a
   * space, which no Python name has, and is not the module's to export.
   *
   * @param context The context of the binding.
   * @param nm The bound name.
   * @param rval The value number of the bound value.
   */
  private void doModuleFieldWrite(WalkContext context, String nm, int rval) {
    if (rval < 0 || nm.indexOf(' ') >= 0) return;
    int module;
    if (context.currentScope().getEntity().getKind() == CAstEntity.SCRIPT_ENTITY) module = 1;
    else if (isGlobalVar(nm)
        || this.globalDeclSet.contains(Pair.make(context.currentScope(), nm))) {
      Scope script = context.currentScope();
      while (script != null && script.getEntity().getKind() != CAstEntity.SCRIPT_ENTITY)
        script = script.getParent();
      if (script == null) return;
      module = context.currentScope().allocateTempValue();
      context
          .cfg()
          .addInstruction(
              new AstGlobalRead(
                  context.cfg().getCurrentInstruction(),
                  module,
                  makeGlobalRef(script.getEntity().getSignature())));
    } else return;
    FieldReference field =
        FieldReference.findOrCreate(
            PythonTypes.Root, Atom.findOrCreateUnicodeAtom(nm), PythonTypes.Root);
    context
        .cfg()
        .addInstruction(
            Python.instructionFactory()
                .PutInstruction(context.cfg().getCurrentInstruction(), module, rval, field));
  }

  /**
   * {@inheritDoc}
   *
   * <p>A module's top-level declaration with a value, such as an import, is also a field of the
   * module object (wala/ML#1456). The builtins every script declares first are not the module's
   * own, so they are not. They are recognized by their position: the parser's default imports are
   * the only declarations it marks {@link CAstSourcePositionMap#NO_INFORMATION}, and {@code
   * TestModules.testModuleFieldsOmitBuiltins} fails if a builtin becomes a field.
   */
  @Override
  protected void leaveDeclStmt(CAstNode n, WalkContext c, CAstVisitor<WalkContext> visitor) {
    super.leaveDeclStmt(n, c, visitor);
    if (n.getChildCount() != 2) return;
    // A rewritten `from m import name` declaration has no position at all (null), so only the
    // builtins' explicit marker, not a missing position, says a declaration is not the module's
    // own.
    if (c.getSourceMap().getPosition(n) == CAstSourcePositionMap.NO_INFORMATION) return;
    doModuleFieldWrite(
        c, ((CAstSymbol) n.getChild(0).getValue()).name(), c.getValue(n.getChild(1)));
  }

  @Override
  protected void assignValue(CAstNode n, WalkContext context, Symbol ls, String nm, int rval) {
    doModuleFieldWrite(context, nm, rval);
    if (isGlobalVar(nm)) {
      doGlobalWrite(context, nm, PythonTypes.Root, rval);
    } else if (context.currentScope().isGlobal(ls) || isGlobal(context, nm))
      doGlobalWrite(context, nm, makeType(ls.type()), rval);
    else if (context.currentScope().isLexicallyScoped(ls)) {
      doLexicallyScopedWrite(context, nm, makeType(ls.type()), rval);
    } else {
      assert rval != -1 : CAstPrinter.print(n, context.top().getSourceMap());
      doLocalWrite(context, nm, makeType(ls.type()), rval);
    }
  }

  @Override
  protected void leaveVarAssignOp(
      CAstNode n,
      CAstNode v,
      CAstNode a,
      boolean pre,
      WalkContext c,
      CAstVisitor<WalkContext> visitor) {
    WalkContext context = c;
    String nm = (String) n.getChild(0).getValue();
    Symbol ls = context.currentScope().lookup(nm);
    TypeReference type = makeType(ls.type());
    int temp;

    if (context.currentScope().isGlobal(ls) || isGlobal(context, nm))
      temp = doGlobalRead(n, context, nm, type);
    else if (context.currentScope().isLexicallyScoped(ls)) {
      temp = doLexicallyScopedRead(n, context, nm, type);
    } else {
      temp = doLocalRead(context, nm, type);
    }

    if (!pre) {
      int ret = context.currentScope().allocateTempValue();
      int currentInstruction = context.cfg().getCurrentInstruction();
      context.cfg().addInstruction(new AssignInstruction(currentInstruction, ret, temp));
      context
          .cfg()
          .noteOperands(currentInstruction, context.getSourceMap().getPosition(n.getChild(0)));
      c.setValue(n, ret);
    }

    int rval = processAssignOp(v, a, temp, c);

    if (pre) {
      c.setValue(n, rval);
    }

    doModuleFieldWrite(context, nm, rval);
    if (context.currentScope().isGlobal(ls) || isGlobal(context, nm)) {
      doGlobalWrite(context, nm, type, rval);
    } else if (context.currentScope().isLexicallyScoped(ls)) {
      doLexicallyScopedWrite(context, nm, type, rval);
    } else {
      doLocalWrite(context, nm, type, rval);
    }
  }

  @Override
  protected void leaveTypeEntity(
      CAstEntity n,
      WalkContext context,
      WalkContext typeContext,
      CAstVisitor<WalkContext> visitor) {
    super.leaveTypeEntity(n, context, typeContext, visitor);

    WalkContext code = context.codeContext();

    int v = code.currentScope().allocateTempValue();

    int idx = code.cfg().getCurrentInstruction();
    String fnName = composeEntityName(context, n);
    IClass cls = loader.lookupClass(TypeName.findOrCreate("L" + fnName));
    TypeReference type = cls.getReference();
    code.cfg()
        .addInstruction(
            Python.instructionFactory().NewInstruction(idx, v, NewSiteReference.make(idx, type)));

    doLocalWrite(code, n.getType().getName(), type, v);
    doGlobalWrite(code, fnName, PythonTypes.Root, v);

    if (!this.entity2ExposedNames.containsKey(context.top())) {
      this.entity2ExposedNames.put(context.top(), HashSetFactory.make());
    }
    this.entity2ExposedNames.get(context.top()).add(fnName);

    List<String> emittedMemberNames = new ArrayList<>();
    for (CAstEntity field : n.getAllScopedEntities().get(null)) {
      FieldReference fr =
          FieldReference.findOrCreate(
              type, Atom.findOrCreateUnicodeAtom(field.getName()), PythonTypes.Root);
      int val;
      if (field.getKind() == CAstEntity.FIELD_ENTITY) {
        CAstNode fieldAst = field.getAST();
        if (fieldAst == null || fieldAst.getKind() == CAstNode.EMPTY) {
          // Annotation-only field declaration (PEP-526 `x: T` in a class body): the loader already
          // recorded the field name and order via defineField, so emit no member put. This matches
          // Python, where a bare annotation populates `__annotations__` only and does not
          // create/overwrite the class attribute (wala/ML#579).
          continue;
        }
        this.visit(fieldAst, code, this);
        val = code.getValue(fieldAst);
      } else if (field.getKind() == CAstEntity.TYPE_ENTITY) {
        String className = composeEntityName(typeContext, field);
        val = doGlobalRead(null, code, className, PythonTypes.Root);
      } else {
        assert (field.getKind() == CAstEntity.FUNCTION_ENTITY);
        val = code.currentScope().allocateTempValue();
        String methodName = composeEntityName(typeContext, field);
        IClass methodCls = loader.lookupClass(TypeName.findOrCreate("L" + methodName));
        TypeReference methodType = methodCls.getReference();
        int codeIdx = code.cfg().getCurrentInstruction();
        code.cfg()
            .addInstruction(
                Python.instructionFactory()
                    .NewInstruction(codeIdx, val, NewSiteReference.make(codeIdx, methodType)));
      }
      code.cfg()
          .addInstruction(
              Python.instructionFactory()
                  .PutInstruction(code.cfg().getCurrentInstruction(), v, val, fr));
      emittedMemberNames.add(field.getName());
    }
    classEmittedMemberNames.put(cls.getName(), emittedMemberNames);

    // Propagate members from non-missing supertypes onto this class's class object so that
    // property reads (e.g., `c.func` where `class C(D)` and `D` declares `func`) find inherited
    // members via the catalog. Without this pass, the IR for `class C(D): pass` emits `new C`
    // with no `putfield` statements, and any read of an inherited attribute on a `C` instance
    // yields an empty PTS — silently dropping the call-graph edge for `c.func(...)`. Each
    // inherited member is emitted as a `getfield <super>.<name>` followed by a
    // `putfield <this>.<name>`, so the runtime shape mirrors the per-class loop above. Members
    // already defined on this class take precedence (Python override semantics); the seen-set
    // also dedupes when multiple supertypes contribute the same name (left-first wins, matching
    // Python's MRO). See https://github.com/wala/ML/issues/107.
    Set<String> propagated = new HashSet<>(emittedMemberNames);
    for (CAstType superType : n.getType().getSupertypes()) {
      if (superType instanceof MissingType) continue;
      TypeName superTypeName = walaTypeNames.get(superType);
      if (superTypeName == null) continue;
      IClass superClass = loader.lookupClass(superTypeName);
      if (superClass == null) continue;
      List<String> superMembers = classEmittedMemberNames.get(superTypeName);
      if (superMembers == null || superMembers.isEmpty()) continue;

      // Read the base's class object by the composed global name every class is written under
      // when it is defined, not by a local read of the bare base name: inside a function body the
      // bare name is a synthesized lexical read of a script-level binding the script never exposed,
      // so it resolved to nothing and no member was inherited (wala/ML#945).
      int superClassObject =
          doGlobalRead(null, code, superTypeName.toString().substring(1), PythonTypes.Root);

      for (String memberName : superMembers) {
        if (!propagated.add(memberName)) continue;
        int inheritedVal = code.currentScope().allocateTempValue();
        FieldReference superFr =
            FieldReference.findOrCreate(
                superClass.getReference(),
                Atom.findOrCreateUnicodeAtom(memberName),
                PythonTypes.Root);
        code.cfg()
            .addInstruction(
                Python.instructionFactory()
                    .GetInstruction(
                        code.cfg().getCurrentInstruction(),
                        inheritedVal,
                        superClassObject,
                        superFr));
        FieldReference thisFr =
            FieldReference.findOrCreate(
                type, Atom.findOrCreateUnicodeAtom(memberName), PythonTypes.Root);
        code.cfg()
            .addInstruction(
                Python.instructionFactory()
                    .PutInstruction(code.cfg().getCurrentInstruction(), v, inheritedVal, thisFr));
        emittedMemberNames.add(memberName);
      }
    }

    if (cls instanceof PythonClass) {
      ((PythonClass) cls)
          .getMissingTypeNames()
          .forEach(
              tn -> {
                // `tn` may now be a dotted base path (e.g. `tf.keras.layers.Layer`, wala/ML#571).
                // The dummy field keys on the root identifier (`tf`), which is the actual in-scope
                // variable, so its name and bound value are byte-for-byte unchanged from when only
                // the root was captured; the full path is preserved in getMissingTypeNames() for
                // base-class resolution.
                String rootName = tn.contains(".") ? tn.substring(0, tn.indexOf('.')) : tn;
                int val = doLocalRead(code, rootName, PythonTypes.Root);
                FieldReference fr =
                    FieldReference.findOrCreate(
                        cls.getReference(),
                        Atom.findOrCreateUnicodeAtom("missing_" + rootName),
                        PythonTypes.Root);
                code.cfg()
                    .addInstruction(
                        Python.instructionFactory()
                            .PutInstruction(code.cfg().getCurrentInstruction(), v, val, fr));
              });
    }

    code.cfg()
        .unknownInstructions(
            () -> {
              FieldReference fnField =
                  FieldReference.findOrCreate(
                      PythonTypes.Root,
                      Atom.findOrCreateUnicodeAtom(n.getName()),
                      PythonTypes.Root);
              code.cfg()
                  .addInstruction(
                      Python.instructionFactory()
                          .PutInstruction(code.cfg().getCurrentInstruction(), 1, v, fnField));
            });
  }

  @Override
  protected void doNewObject(
      WalkContext context, CAstNode newNode, int result, Object type, int[] arguments) {
    context
        .cfg()
        .addInstruction(
            insts.NewInstruction(
                context.cfg().getCurrentInstruction(),
                result,
                NewSiteReference.make(
                    context.cfg().getCurrentInstruction(),
                    TypeReference.findOrCreate(PythonTypes.pythonLoader, "L" + type))));
  }

  @SuppressWarnings({"unchecked", "rawtypes"})
  @Override
  protected void doCall(
      WalkContext context,
      CAstNode call,
      int result,
      int exception,
      CAstNode name,
      int receiver,
      int[] arguments) {
    List<Position> pospos = new ArrayList<Position>();
    List<Position> keypos = new ArrayList<Position>();
    List<Integer> posp = new ArrayList<Integer>();
    List<Pair<String, Integer>> keyp = new ArrayList<Pair<String, Integer>>();
    List<Integer> starred = new ArrayList<Integer>();
    posp.add(receiver);
    pospos.add(context.getSourceMap().getPosition(call.getChild(0)));
    for (int i = 2; i < call.getChildCount(); i++) {
      CAstNode cl = call.getChild(i);
      if (cl.getKind() == CAstNode.ARRAY_LITERAL) {
        String tag = String.valueOf(cl.getChild(0).getValue());
        if (STARRED_ARGUMENT_MARKER.equals(tag)) {
          // A starred (unpacked) positional argument, `*rest`. The parser wraps it in the same
          // ARRAY_LITERAL form as a keyword but tags it with the marker; route it to a positional
          // slot and record that slot so downstream positional-to-parameter alignment can degrade
          // past an unpack of statically-unknown length (wala/ML#751).
          starred.add(posp.size());
          posp.add(context.getValue(cl.getChild(1)));
          pospos.add(context.getSourceMap().getPosition(cl));
        } else {
          keyp.add(Pair.make(tag, context.getValue(cl.getChild(1))));
          keypos.add(context.getSourceMap().getPosition(cl));
        }
      } else {
        posp.add(context.getValue(cl));
        pospos.add(context.getSourceMap().getPosition(cl));
      }
    }

    int params[] = new int[arguments.length + 1];
    params[0] = receiver;
    System.arraycopy(arguments, 0, params, 1, arguments.length);

    int[] hack = new int[posp.size()];
    for (int i = 0; i < hack.length; i++) {
      hack[i] = posp.get(i);
    }

    int[] starredArr = new int[starred.size()];
    for (int i = 0; i < starredArr.length; i++) {
      starredArr[i] = starred.get(i);
    }

    int pos = context.cfg().getCurrentInstruction();
    CallSiteReference site = new DynamicCallSiteReference(PythonTypes.CodeBody, pos);

    context
        .cfg()
        .addInstruction(
            new PythonInvokeInstruction(
                pos,
                result,
                exception,
                site,
                hack,
                keyp.toArray(new Pair[keyp.size()]),
                starredArr,
                iterationSource(name) != null,
                iterationSource(name)));

    pospos.addAll(keypos);
    context.cfg().noteOperands(pos, pospos.toArray(new Position[pospos.size()]));
    context.cfg().addPreNode(call, context.getUnwindState());

    // this new block is for the normal termination case
    context.cfg().newBlock(true);

    // exceptional case: flow to target given in CAst, or if null, the exit node
    CAstControlFlowMap cfg = context.getControlFlow();
    ((CAstControlFlowRecorder) cfg).map(call, call);

    if (cfg.getTargetLabels(call).isEmpty()) {
      LOGGER.finer(() -> "no exceptions for " + CAstPrinter.print(call));
      context.cfg().addPreEdgeToExit(call, true);
    } else {
      cfg.getTargetLabels(call)
          .forEach(
              nm -> {
                if (cfg.getTarget(call, nm) != null) {
                  context.cfg().addPreEdge(call, cfg.getTarget(call, nm), true);
                }
              });
    }
  }

  public static final CAstType Any =
      new CAstType() {

        @Override
        public String getName() {
          return "Any";
        }

        @Override
        public Collection<CAstType> getSupertypes() {
          return Collections.emptySet();
        }
      };

  @Override
  protected CAstType topType() {
    return Any;
  }

  public static final CAstType Object =
      new CAstType() {

        @Override
        public String getName() {
          return "object";
        }

        @Override
        public Collection<CAstType> getSupertypes() {
          return Collections.singleton(Any);
        }
      };

  public static final CAstType Exception =
      new CAstType() {

        @Override
        public String getName() {
          return "Exception";
        }

        @Override
        public Collection<CAstType> getSupertypes() {
          return Collections.singleton(Object);
        }
      };

  {
    walaTypeNames.put(Exception, TypeName.findOrCreate("LException"));
  }

  @Override
  protected CAstType exceptionType() {
    return Exception;
  }

  /**
   * The in-scope scripts' file names relative to the PYTHONPATH entry each lies under, e.g. {@code
   * pkg/mod.py}, computed on first use (<a
   * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>).
   */
  private SortedSet<String> scriptsUnderPythonPath;

  /**
   * Returns the in-scope scripts' file names relative to the PYTHONPATH entry each lies under, as
   * the scripts are named, e.g. {@code pkg/mod.py}. A script under no entry is left out.
   *
   * @return The relative file names, sorted.
   */
  private SortedSet<String> getScriptsUnderPythonPath() {
    if (scriptsUnderPythonPath == null) {
      scriptsUnderPythonPath = new TreeSet<>();
      scriptNamesByPath = new LinkedHashMap<>();

      if (loader instanceof PythonLoader pythonLoader) {
        List<Module> allModules =
            pythonLoader.getClassHierarchy().getScope().getModules(PythonTypes.pythonLoader);

        for (SourceModule m : getLocalModules(allModules)) {
          Path path = Path.of(m.getURL().getFile());

          for (File pathEntry : pythonLoader.getPythonPath())
            if (path.startsWith(pathEntry.toPath())) {
              StringJoiner relative = new StringJoiner("/");
              for (Path component : pathEntry.toPath().relativize(path))
                relative.add(component.toString());
              scriptsUnderPythonPath.add(relative.toString());
              scriptNamesByPath.put(path.toAbsolutePath().normalize(), relative.toString());
              break;
            }
        }
      }
    }

    return scriptsUnderPythonPath;
  }

  /**
   * The in-scope scripts under a PYTHONPATH entry, each mapped from its absolute path to its name,
   * which is relative to the first entry it lies under; filled with {@link #scriptsUnderPythonPath}
   * (<a href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  private Map<Path, String> scriptNamesByPath;

  /**
   * The name of the script Python finds for the given file names, searching the PYTHONPATH entries
   * in order as Python's path finder does: in the first entry holding a script at one of those
   * paths relative to it, the first such (<a
   * href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>). Under nested entries, the
   * script's name is relative to the first entry it lies under, which need not be the entry it was
   * found in.
   *
   * @param fileNames The file names relative to an entry, in the order an entry is searched, e.g.
   *     {@code mod.py} and then {@code mod/__init__.py}.
   * @return The script's name, or {@code null} where no entry holds one at those paths.
   */
  private String scriptOnPythonPath(String... fileNames) {
    getScriptsUnderPythonPath();
    if (!(loader instanceof PythonLoader pythonLoader)) return null;
    for (File pathEntry : pythonLoader.getPythonPath())
      for (String fileName : fileNames) {
        String name =
            scriptNamesByPath.get(
                pathEntry.toPath().resolve(fileName).toAbsolutePath().normalize());
        if (name != null) return name;
      }
    return null;
  }

  /**
   * Returns whether a library summary models an import of the given top-level name (<a
   * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>).
   *
   * @param name The imported top-level name.
   * @return {@code true} iff the loader knows a summary modeling {@code import()} on it.
   */
  private boolean modelsLibraryImport(String name) {
    return loader instanceof PythonLoader pythonLoader && pythonLoader.modelsLibraryImport(name);
  }

  /**
   * Binds the given value to the implicit namespace package at the given path, a directory under a
   * PYTHONPATH entry that holds scripts but no {@code __init__.py} (<a
   * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>). Python 3 imports such a
   * directory as a package, so {@code from pkg import mod} and {@code import pkg.mod} load {@code
   * pkg/mod.py}. With no initialization script to hold the package's members, the value is a fresh
   * object with a field per member, as a regular package's initialization script has: a module is
   * its script, a regular subpackage is its initialization script, and a directory without one is a
   * namespace package in turn.
   *
   * @param context The context of the importing code.
   * @param result The value to bind.
   * @param packagePath The directory's path relative to its PYTHONPATH entry, e.g. {@code pkg}.
   * @return {@code true} iff some in-scope script lies under the directory, so the value is bound.
   */
  private boolean bindNamespacePackage(WalkContext context, int result, String packagePath) {
    String prefix = packagePath + "/";
    SortedSet<String> scripts =
        getScriptsUnderPythonPath().subSet(prefix, prefix + Character.MAX_VALUE);
    if (scripts.isEmpty()) return false;

    // A module, `mod.py`, or a directory, `sub/`, directly under the package.
    SortedSet<String> members = new TreeSet<>();
    for (String script : scripts) {
      String rest = script.substring(prefix.length());
      int slash = rest.indexOf('/');
      members.add(slash < 0 ? rest : rest.substring(0, slash + 1));
    }

    traceImportBinding(
        LOGGER,
        () ->
            "Binding import of: "
                + packagePath
                + " to a namespace package with members: "
                + members
                + " (wala/ML#1177).");

    int idx = context.cfg().getCurrentInstruction();
    context
        .cfg()
        .addInstruction(
            Python.instructionFactory()
                .NewInstruction(idx, result, NewSiteReference.make(idx, PythonTypes.object)));

    for (String member : members) {
      int value = context.currentScope().allocateTempValue();
      String name;

      if (member.endsWith("/")) {
        name = member.substring(0, member.length() - 1);
        String initialization = prefix + name + "/" + MODULE_INITIALIZATION_FILENAME;

        if (getScriptsUnderPythonPath().contains(initialization))
          context
              .cfg()
              .addInstruction(
                  new AstGlobalRead(
                      context.cfg().getCurrentInstruction(),
                      value,
                      makeGlobalRef("script " + initialization)));
        else bindNamespacePackage(context, value, prefix + name);
      } else {
        name = getNameWithoutExtension(member);
        context
            .cfg()
            .addInstruction(
                new AstGlobalRead(
                    context.cfg().getCurrentInstruction(),
                    value,
                    makeGlobalRef("script " + prefix + member)));
      }

      FieldReference field =
          FieldReference.findOrCreate(
              PythonTypes.Root, Atom.findOrCreateUnicodeAtom(name), PythonTypes.Root);
      context
          .cfg()
          .addInstruction(
              Python.instructionFactory()
                  .PutInstruction(context.cfg().getCurrentInstruction(), result, value, field));
    }

    return true;
  }

  /**
   * Whether the analysis defines the script of the given file name, translated or in scope.
   *
   * @param fileName The script's file name relative to its PYTHONPATH entry, e.g. {@code
   *     pkg/__init__.py}.
   * @return {@code true} iff the script is translated already or is in the analysis scope.
   */
  private boolean definesScript(String fileName) {
    return loader.lookupClass(TypeName.findOrCreate("Lscript " + fileName)) != null
        || (loader instanceof PythonLoader pythonLoader
            && pythonLoader.definesScriptInScope(fileName));
  }

  @Override
  protected void doPrimitive(int resultVal, WalkContext context, CAstNode primitiveCall) {
    if (primitiveCall.getChildCount() == 2
        && "import".equals(primitiveCall.getChild(0).getValue())) {
      String name = (String) primitiveCall.getChild(1).getValue();
      int idx = context.cfg().getCurrentInstruction();

      Position save = currentPosition;
      currentPosition = context.getSourceMap().getPosition(primitiveCall);
      // System.err.println("&&&&& switched to " + currentPosition);

      // The binding decision must be order-independent: `lookupClass` succeeds only for scripts
      // already translated, so an importer translated before its importee silently fell through
      // to the (nonexistent) library-import path and the module never bound (wala/ML#691). The
      // scope-name check decides by what the analysis scope CONTAINS, not by translation order.
      // A package is the script its initialization file defines, so `import pkg` binds
      // `pkg/__init__.py` when no module `pkg.py` is in scope; its preamble holds the package's
      // submodules and subpackages as fields, which an attribute chain then reads (wala/ML#210).
      // Python imports the module, or else the regular package, that the first PYTHONPATH entry
      // holding one has under the imported name, so that script is bound, by its own name, which is
      // relative to the first entry it lies under and so differs from the imported name under
      // nested entries (wala/ML#1386).
      String module = name + ".py";
      String initialization = name + "/" + MODULE_INITIALIZATION_FILENAME;
      SortedSet<String> underPythonPath = getScriptsUnderPythonPath();
      String onPythonPath = scriptOnPythonPath(module, initialization);
      String script = onPythonPath;
      if (script == null) {
        script = module;
        if (!definesScript(module) && definesScript(initialization)) script = initialization;
      }
      String bound = script;
      boolean alreadyTranslated =
          loader.lookupClass(TypeName.findOrCreate("Lscript " + bound)) != null;
      boolean inScope =
          loader instanceof PythonLoader pythonLoader && pythonLoader.definesScriptInScope(bound);
      // A script in scope only by the suffix of its path, such as `pkg/name.py` for `name`, names a
      // global no script defines, as scripts are named relative to their PYTHONPATH entry, and no
      // entry holds it under the imported name. Python imports a library of that name, or else the
      // namespace package a directory of that name under a PYTHONPATH entry is, so those are bound
      // instead where they exist (wala/ML#1386). Without PYTHONPATH entries, scripts are not named
      // relative to any, so the suffix match stands, as wala/ML#687 needs.
      boolean suffixOnly =
          onPythonPath == null && !alreadyTranslated && inScope && !underPythonPath.isEmpty();
      boolean bindsElsewhere =
          suffixOnly
              && (modelsLibraryImport(name)
                  || !underPythonPath
                      .subSet(name + "/", name + "/" + Character.MAX_VALUE)
                      .isEmpty());
      if (bindsElsewhere)
        traceImportBinding(
            LOGGER,
            () ->
                "Import of: "
                    + name
                    + " matches the script "
                    + bound
                    + " only by its path's suffix; binding the library or namespace package of"
                    + " that name instead (wala/ML#1386).");

      if ((alreadyTranslated || inScope) && !bindsElsewhere) {
        traceImportBinding(
            LOGGER,
            () ->
                "Binding import of: "
                    + name
                    + " to script: "
                    + bound
                    + " (already translated: "
                    + alreadyTranslated
                    + ", in scope: "
                    + inScope
                    + ") (wala/ML#687).");
        FieldReference global = makeGlobalRef("script " + bound);
        context.cfg().addInstruction(new AstGlobalRead(idx, resultVal, global));
        // A directory of scripts with no initialization script is a namespace package, unless a
        // summary models a library of that name, which Python's path finder takes over the
        // directory (wala/ML#1177); any other name is a library import.
      } else if (modelsLibraryImport(name) || !bindNamespacePackage(context, resultVal, name)) {
        traceImportBinding(
            LOGGER,
            () ->
                "Import of: "
                    + name
                    + " matches no script in scope; treating it as a library import"
                    + " (wala/ML#687).");
        TypeReference imprt = TypeReference.findOrCreate(PythonTypes.pythonLoader, "L" + name);
        MethodReference call =
            MethodReference.findOrCreate(
                imprt, "import", "()L" + primitiveCall.getChild(1).getValue());
        context
            .cfg()
            .addInstruction(
                Python.instructionFactory()
                    .InvokeInstruction(
                        idx,
                        resultVal,
                        new int[0],
                        context.currentScope().allocateTempValue(),
                        CallSiteReference.make(idx, call, Dispatch.STATIC),
                        null));
      }

      currentPosition = save;
    } else if (primitiveCall.getChildCount() == 3
        && "import".equals(primitiveCall.getChild(0).getValue())) {
      String scriptName = (String) primitiveCall.getChild(1).getValue();
      String eltName = (String) primitiveCall.getChild(2).getValue();

      int idx = context.cfg().getCurrentInstruction();
      FieldReference global = makeGlobalRef("script " + scriptName + ".py");
      context.cfg().addInstruction(new AstGlobalRead(idx, resultVal, global));

      idx = context.cfg().getCurrentInstruction();
      context
          .cfg()
          .addInstruction(
              ((AstInstructionFactory) insts)
                  .PropertyRead(
                      idx, resultVal, resultVal, context.currentScope().getConstantValue(eltName)));

      // A script outside every PYTHONPATH entry has no signature (the parser finds no entry to
      // relativize it against), so its context has no name. The script is the project's
      // misconfiguration, and its import cannot be bound to a module; fail naming the script and
      // the path, as visitScriptEntity does for a module it cannot find, instead of dereferencing
      // the missing name (wala/ML#977).
      String contextName = context.getName();
      if (contextName == null)
        throw new ScriptOutsidePythonPathException(
            context.getModule().getName(),
            ((PythonLoader) loader).getPythonPath(),
            "the script contains an import, and an import can be bound only for a script under a"
                + " PYTHONPATH entry.");

      // if the module is the special initialization module and it's not a wildcard import.
      if (contextName.endsWith("/" + MODULE_INITIALIZATION_FILENAME)
          && !Objects.equals(eltName, IMPORT_WILDCARD_CHARACTER)) {
        // add the imported name to the module so that other files can use it.
        FieldReference eltField =
            FieldReference.findOrCreate(
                PythonTypes.Root, Atom.findOrCreateUnicodeAtom(eltName), PythonTypes.Root);

        LOGGER.info("Adding write of field: " + eltField + " to initialization script.");

        // The script should be in v1.
        idx = context.cfg().getCurrentInstruction();
        context
            .cfg()
            .addInstruction(
                ((AstInstructionFactory) insts).PutInstruction(idx, 1, resultVal, eltField));
      }
    } else if ("forElementGet".equals(primitiveCall.getChild(0).getValue())) {
      int obj = context.getValue(primitiveCall.getChild(1));
      int elt = context.getValue(primitiveCall.getChild(2));

      context
          .cfg()
          .addInstruction(
              new ForElementGetInstruction(
                  context.cfg().getCurrentInstruction(), resultVal, obj, elt));
    }
  }

  @Override
  protected boolean visitVarAssign(
      CAstNode n, CAstNode v, CAstNode a, WalkContext c, CAstVisitor<WalkContext> visitor) {
    String name = n.getChild(0).getValue().toString();
    if (!c.currentScope().contains(name)) {
      c.currentScope().declare(new CAstSymbolImpl(name, PythonCAstToIRTranslator.Any));
    }

    return false;
  }

  @Override
  protected boolean visitVarAssignOp(
      CAstNode n,
      CAstNode v,
      CAstNode a,
      boolean pre,
      WalkContext c,
      CAstVisitor<WalkContext> visitor) {
    return visitVarAssign(n, v, a, c, visitor);
  }

  /**
   * Writes nothing for an element of an array literal (<a
   * href="https://github.com/wala/ML/issues/1151">wala/ML#1151</a>). The front end builds an array
   * literal only as a wrapper the call translation reads apart: a keyword argument's name and
   * value, a starred argument's marker and value, and, in the Python 2 front end, a slice's bounds.
   * Python's list and tuple displays are object literals. WALA's translation makes the wrapper's
   * first child the array and writes each further child into it, so a keyword's value was stored in
   * a field of the string constant naming the keyword, and every call passing a keyword of that
   * name shared the field.
   */
  @Override
  protected void leaveArrayLiteralInitElement(
      CAstNode n, int i, WalkContext context, CAstVisitor<WalkContext> visitor) {}

  @Override
  protected void leaveArrayLiteralAssign(
      CAstNode n, CAstNode v, CAstNode a, WalkContext c, CAstVisitor<WalkContext> visitor) {
    int rval = c.getValue(v);
    for (int i = 1; i < n.getChildCount(); i++) {
      CAstNode var = n.getChild(i);
      if (var.getKind() == CAstNode.VAR) {
        String name = (String) var.getChild(0).getValue();
        c.currentScope().declare(new CAstSymbolImpl(name, topType()));
        Symbol ls = c.currentScope().lookup(name);

        int rvi = c.currentScope().allocateTempValue();
        int idx = c.currentScope().getConstantValue(i - 1);
        // A destructuring read, which a client tells from a subscript (wala/ML#1117).
        c.cfg()
            .addInstruction(
                PythonPropertyRead.unpacking(c.cfg().getCurrentInstruction(), rvi, rval, idx));

        c.setValue(n, rvi);
        assignValue(n, c, ls, name, rvi);
      }
    }
  }

  @Override
  protected void leaveObjectLiteralAssign(
      CAstNode n, CAstNode v, CAstNode a, WalkContext c, CAstVisitor<WalkContext> visitor) {
    int rval = c.getValue(v);
    handleObjectLiteralAssign(n, n, rval, c, visitor);
  }

  private void handleObjectLiteralAssign(
      CAstNode n, CAstNode lvalAst, int rval, WalkContext c, CAstVisitor<WalkContext> visitor) {
    // Capture the right-hand side before any target is bound. Python evaluates it once and then
    // binds, so `a, b = a` must read both fields out of the incoming tuple. Reading the symbol
    // instead lets a target that rebinds the source name re-point the reads that follow it at its
    // own definition: field 1 was read out of field 0's result rather than out of the tuple, which
    // silently dropped every field but the first. A copy no symbol names cannot be re-pointed.
    // See wala/ML#819.
    int source = c.currentScope().allocateTempValue();
    c.cfg().addInstruction(new AssignInstruction(c.cfg().getCurrentInstruction(), source, rval));
    rval = source;

    for (int i = 1; i < lvalAst.getChildCount(); i += 2) {
      int idx = c.getValue(lvalAst.getChild(i));
      if (idx == -1) {
        visitor.visit(lvalAst.getChild(i), c, visitor);
        idx = c.getValue(lvalAst.getChild(i));
      }
      CAstNode var = lvalAst.getChild(i + 1);
      if (var.getKind() == CAstNode.VAR) {
        String name = (String) var.getChild(0).getValue();
        c.currentScope().declare(new CAstSymbolImpl(name, topType()));
        Symbol ls = c.currentScope().lookup(name);

        Position save = currentPosition;
        currentPosition = c.getSourceMap().getPosition(var);

        int rvi = c.currentScope().allocateTempValue();
        // A destructuring read, which a client tells from an attribute read (wala/ML#1117).
        c.cfg()
            .addInstruction(
                PythonPropertyRead.unpacking(c.cfg().getCurrentInstruction(), rvi, rval, idx));

        currentPosition = save;

        // c.setValue(n, rvi);
        assignValue(n, c, ls, name, rvi);
      } else if (var.getKind() == CAstNode.OBJECT_LITERAL) {
        int rvi = c.currentScope().allocateTempValue();
        c.cfg()
            .addInstruction(
                PythonPropertyRead.unpacking(c.cfg().getCurrentInstruction(), rvi, rval, idx));
        handleObjectLiteralAssign(n, var, rvi, c, visitor);
      }
    }
  }

  boolean isGlobal(WalkContext context, String varName) {
    if (singleFileAnalysis) return false;
    else {
      if (context.currentScope().getEntity().getKind() == CAstEntity.SCRIPT_ENTITY) return true;
      else {
        Pair<Scope, String> pair = Pair.make(context.currentScope(), varName);
        if (globalDeclSet.contains(pair)) return true;
        else return false;
      }
    }
  }

  void addGlobal(Scope scope, String varName) {
    Pair<Scope, String> pair = Pair.make(scope, varName);
    globalDeclSet.add(pair);
  }

  /**
   * The keyword under which a comprehension invoke carries its {@code i}-th {@code if} filter
   * function, {@code filter0}, {@code filter1}, ... in source order (wala/ML#917). A comprehension
   * invoke carries no other keyword, so a keyword on one means a filter.
   */
  public static final String COMPREHENSION_FILTER_KEYWORD_PREFIX = "filter";

  /**
   * {@inheritDoc}
   *
   * @implNote As the base translation, with the Python exposed-names pass, which also finds the
   *     names a comprehension reads from its enclosing function (<a
   *     href="https://github.com/wala/ML/issues/1066">wala/ML#1066</a>).
   */
  @Override
  public void translate(CAstEntity N, WalkContext context) {
    PythonExposedNamesCollector collector = new PythonExposedNamesCollector();
    collector.run(N);
    if (this.liftDeclarationsForLexicalScoping()) collector.run(N);
    this.entity2ExposedNames = collector.getEntity2ExposedNames();
    this.entity2WrittenNames = collector.getEntity2WrittenNames();
    this.walkEntities(N, context);
  }

  @Override
  protected boolean doVisit(CAstNode n, WalkContext context, CAstVisitor<WalkContext> visitor) {
    if (n.getKind() == CAstNode.COMPREHENSION_EXPR) {
      int[] args = new int[n.getChild(2).getChildCount() + 2];

      visitor.visit(n.getChild(0), context, visitor);
      int obj = context.getValue(n.getChild(0));

      visitor.visit(n.getChild(1), context, visitor);
      int lambda = context.getValue(n.getChild(1));

      args[0] = lambda;
      args[1] = obj;
      for (int i = 0; i < args.length - 2; i++) {
        visitor.visit(n.getChild(2).getChild(i), context, visitor);
        args[i + 2] = context.getValue(n.getChild(2).getChild(i));
      }

      // The comprehension's `if` filters, the functions the parser builds into the fourth child
      // (always present, empty when the comprehension has no `if`), ride as keyword parameters,
      // one per filter in source order, so the positional layout the comprehension trampoline
      // reads stays the lambda, the fresh collection and the iterables (wala/ML#917).
      int filterCount = n.getChild(3).getChildCount();
      @SuppressWarnings({"unchecked", "rawtypes"})
      Pair<String, Integer>[] keywordParams = new Pair[filterCount];
      for (int i = 0; i < filterCount; i++) {
        CAstNode filter = n.getChild(3).getChild(i);
        visitor.visit(filter, context, visitor);
        keywordParams[i] =
            Pair.make(COMPREHENSION_FILTER_KEYWORD_PREFIX + i, context.getValue(filter));
      }

      int pos = context.cfg().getCurrentInstruction();
      CallSiteReference site = new DynamicCallSiteReference(PythonTypes.CodeBody, pos);
      int result = context.currentScope().allocateTempValue();
      int exception = context.currentScope().allocateTempValue();
      // The invoke records that it iterates as a comprehension, so a consumer can find the
      // iteration and its iterables without knowing this layout (wala/ML#1133).
      context
          .cfg()
          .addInstruction(
              new PythonInvokeInstruction(
                  pos,
                  result,
                  exception,
                  site,
                  args,
                  keywordParams,
                  new int[0],
                  false,
                  IterationSource.COMPREHENSION));

      context.setValue(n, result);
      return true;

    } else if (n.getKind() == CAstNode.GLOBAL_DECL) {
      int numOfChildren = n.getChildCount();
      for (int i = 0; i < numOfChildren; i++) {
        String val = (String) n.getChild(i).getChild(0).getValue();
        System.out.println("Hey " + val);
        addGlobal(context.currentScope(), val);
      }
      return true;

    } else {
      return super.doVisit(n, context, visitor);
    }
  }

  @Override
  protected boolean doVisitAssignNodes(
      CAstNode n, WalkContext context, CAstNode v, CAstNode a, CAstVisitor<WalkContext> visitor) {
    return super.doVisitAssignNodes(n, context, v, a, visitor);
  }

  @Override
  protected Position[] getParameterPositions(CAstEntity e) {
    Position[] ps = new Position[e.getArgumentCount()];
    for (int i = 1; i < e.getArgumentCount(); i++) {
      ps[i] = e.getPosition(i - 1);
    }
    return ps;
  }

  @Override
  protected void leaveBlockStmt(CAstNode n, WalkContext c, CAstVisitor<WalkContext> visitor) {
    // TODO Auto-generated method stub
    super.leaveBlockStmt(n, c, visitor);
  }
}
