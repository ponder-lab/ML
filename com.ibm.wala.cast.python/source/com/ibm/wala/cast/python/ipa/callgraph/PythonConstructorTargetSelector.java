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

import static com.ibm.wala.cast.python.types.PythonTypes.DO_METHOD_NAME;
import static com.ibm.wala.cast.python.types.PythonTypes.INIT_METHOD_NAME;
import static com.ibm.wala.cast.python.types.Util.getGlobalName;
import static com.ibm.wala.cast.python.types.Util.makeGlobalRef;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.loader.AstMethod;
import com.ibm.wala.cast.loader.DynamicCallSiteReference;
import com.ibm.wala.cast.python.ipa.summaries.PythonConstructorFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonInstanceMethodTrampoline;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummarizedFunction;
import com.ibm.wala.cast.python.ipa.summaries.PythonSummary;
import com.ibm.wala.cast.python.ir.PythonLanguage;
import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.loader.PythonLoader;
import com.ibm.wala.cast.python.loader.PythonLoader.PythonSummaryShellClass;
import com.ibm.wala.cast.python.loader.StarFormalDeclaration;
import com.ibm.wala.cast.python.ssa.PythonInvokeInstruction;
import com.ibm.wala.cast.python.types.PythonTypes;
import com.ibm.wala.cast.types.AstMethodReference;
import com.ibm.wala.classLoader.CallSiteReference;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.classLoader.IField;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.classLoader.NewSiteReference;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.MethodTargetSelector;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.ipa.summaries.MethodSummary;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAInstructionFactory;
import com.ibm.wala.ssa.SSANewInstruction;
import com.ibm.wala.ssa.SSAReturnInstruction;
import com.ibm.wala.types.FieldReference;
import com.ibm.wala.types.MethodReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.types.annotations.Annotation;
import com.ibm.wala.util.collections.HashMapFactory;
import com.ibm.wala.util.collections.Pair;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

public class PythonConstructorTargetSelector implements MethodTargetSelector {

  private static final Logger LOGGER =
      Logger.getLogger(PythonConstructorTargetSelector.class.getName());

  private final Map<IClass, IMethod> ctors = HashMapFactory.make();

  private final MethodTargetSelector base;

  /** The classes whose fields a constructor the library generates stores converted. */
  private final FieldConversion fieldConversion;

  /**
   * The classes whose constructor a library generates to store each argument under the field its
   * position or keyword names, converting what each field holds, and the functions whose results
   * stand for the conversions (wala/ML#1524). A conversion may depend on what the class declares of
   * a field, such as its type, which the analysis does not read, so a field holds what it was given
   * as well as what each function returns for it. The engine that models the library supplies them.
   *
   * @param bases The names of the bases whose subclasses get such a constructor.
   * @param functions The classes of the function objects whose calls return, for a value, what a
   *     field given the value may hold besides the value itself.
   */
  public record FieldConversion(Set<TypeName> bases, List<TypeReference> functions) {

    /** No such classes. */
    public static final FieldConversion NONE = new FieldConversion(Set.of(), List.of());

    /**
     * Whether a class gets such a constructor: whether its declared bases, walked through their own
     * declared bases, or through the superclass of a class that declares none, reach one of {@link
     * #bases()}.
     *
     * @param receiver The class.
     * @return {@code true} iff it does.
     */
    boolean appliesTo(IClass receiver) {
      if (this.bases.isEmpty()) return false;
      IClassHierarchy cha = receiver.getClassHierarchy();
      Set<IClass> seen = new HashSet<>();
      Deque<IClass> work = new ArrayDeque<>(List.of(receiver));
      while (!work.isEmpty()) {
        IClass cls = work.pop();

        if (!seen.add(cls)) continue;

        if (cls instanceof IPythonClass python)
          for (TypeName name : python.getBaseTypeNames()) {
            if (this.bases.contains(name)) return true;
            IClass next =
                cha.lookupClass(
                    TypeReference.findOrCreate(cls.getClassLoader().getReference(), name));

            if (next != null) work.push(next);
          }
        else if (cls.getSuperclass() != null) {
          if (this.bases.contains(cls.getSuperclass().getName())) return true;
          work.push(cls.getSuperclass());
        }
      }
      return false;
    }
  }

  public PythonConstructorTargetSelector(MethodTargetSelector base) {
    this(base, FieldConversion.NONE);
  }

  /**
   * A selector whose constructors also store the fields of the classes a library generates a
   * constructor for.
   *
   * @param base The selector for the calls of anything but a class.
   * @param fieldConversion The classes whose generated constructor stores its fields converted.
   */
  public PythonConstructorTargetSelector(
      MethodTargetSelector base, FieldConversion fieldConversion) {
    this.base = base;
    this.fieldConversion = fieldConversion;
  }

  @Override
  public IMethod getCalleeTarget(CGNode caller, CallSiteReference site, IClass receiver) {
    if (receiver != null) {
      LOGGER.finer("Getting callee target for receiver: " + receiver);
      LOGGER.finer("Calling method name is: " + caller.getMethod().getName());

      IClassHierarchy cha = receiver.getClassHierarchy();
      if (cha.isSubclassOf(receiver, cha.lookupClass(PythonTypes.object))
          && (receiver instanceof IPythonClass)) {
        if (!ctors.containsKey(receiver)) {
          TypeReference ctorRef =
              TypeReference.findOrCreate(
                  receiver.getClassLoader().getReference(),
                  receiver.getName() + "/" + INIT_METHOD_NAME);
          IClass ctorCls = cha.lookupClass(ctorRef);
          IMethod init = ctorCls == null ? null : ctorCls.getMethod(AstMethodReference.fnSelector);
          // A class without its own `__init__` runs the nearest one in its method resolution order
          // (wala/ML#1048). Looking only for the class's own left such a class with a constructor
          // that called nothing and dropped its arguments. The walk stops at a summary class that
          // declares an initializer: that one is the nearest, and it runs below as an inherited
          // summary initializer, not as a program one.
          TypeReference inheritedInitRef = null;
          if (init == null)
            for (IClass parent : inheritedBases(receiver)) {
              if (parent instanceof PythonSummaryShellClass) {
                if (declaresShellInit(parent)) break;
                continue;
              }
              TypeReference parentInitRef =
                  TypeReference.findOrCreate(
                      receiver.getClassLoader().getReference(),
                      parent.getName() + "/" + INIT_METHOD_NAME);
              IClass parentInitCls = cha.lookupClass(parentInitRef);
              IMethod parentInit =
                  parentInitCls == null
                      ? null
                      : parentInitCls.getMethod(AstMethodReference.fnSelector);
              if (parentInit != null) {
                init = parentInit;
                inheritedInitRef = parentInitRef;
                break;
              }
            }
          /*
           * https://github.com/wala/ML/issues/579: a NamedTuple with no explicit __init__ maps
           * positional constructor arguments to its declared fields in declaration order. Collect
           * those fields so the synthesized constructor can populate them on the new instance below.
           *
           * https://github.com/wala/ML/issues/1524: a class whose base gets a constructor the
           * library generates stores each field converted. With no `__init__`, the fields are the
           * generated constructor's arguments, by position or by the field's name; with one, they
           * are what it stores, converted after it runs.
           */
          boolean convertsFields = this.fieldConversion.appliesTo(receiver);
          List<Atom> convertedFields =
              convertsFields ? annotatedFields(receiver) : Collections.emptyList();
          List<Atom> tupleFields =
              init != null
                  ? Collections.emptyList()
                  : convertsFields
                      ? convertedFields
                      : isPositionalFieldClass(receiver)
                          ? receiver.getDeclaredStaticFields().stream()
                              .map(IField::getName)
                              .toList()
                          : Collections.emptyList();
          int params =
              init != null
                  ? init.getNumberOfParameters()
                  : (tupleFields.isEmpty() ? 1 : 1 + tupleFields.size());
          int v = params + 2;
          int pc = 0;
          int inst = v++;
          MethodReference ref =
              MethodReference.findOrCreate(
                  receiver.getReference(), site.getDeclaredTarget().getSelector());
          PythonSummary ctor = new PythonSummary(ref, params);
          SSAInstructionFactory insts = PythonLanguage.Python.instructionFactory();

          // Copy metadata from the original do() method if it exists.
          // This is useful for summarized methods like Dense.do() that carry extra parameters.
          MethodReference originalDoRef =
              MethodReference.findOrCreate(receiver.getReference(), DO_METHOD_NAME, "()LRoot;");
          IClass ctorContainer = cha.lookupClass(originalDoRef.getDeclaringClass());
          IMethod originalDo =
              ctorContainer == null ? null : ctorContainer.getMethod(originalDoRef.getSelector());
          if (originalDo instanceof PythonSummarizedFunction) {
            MethodSummary originalSummary = null;
            try {
              java.lang.reflect.Method getSummary = originalDo.getClass().getMethod("getSummary");
              originalSummary = (MethodSummary) getSummary.invoke(originalDo);
            } catch (Exception e) {
              try {
                java.lang.reflect.Field f =
                    com.ibm.wala.ipa.summaries.SummarizedMethod.class.getDeclaredField("summary");
                f.setAccessible(true);
                originalSummary = (MethodSummary) f.get(originalDo);
              } catch (Exception e2) {
              }
            }

            if (originalSummary != null) {
              // Copy statements, but map parameter uses.
              // Parameters in original do() are 1, 2, ...
              // Parameters in our new ctor are also 1, 2, ...
              // However, we need to ensure the number of parameters matches.
              for (SSAInstruction instOrig : originalSummary.getStatements()) {
                if (instOrig != null
                    && !(instOrig instanceof SSANewInstruction)
                    && !(instOrig instanceof SSAReturnInstruction)) {
                  ctor.addStatement(instOrig);
                  pc++;
                }
              }
              if (originalSummary.getValueNames() != null) {
                ctor.setValueNames(originalSummary.getValueNames());
              }
            }
          }

          ctor.addStatement(
              insts.NewInstruction(pc, inst, NewSiteReference.make(pc, PythonTypes.object)));
          pc++;

          /*
           * https://github.com/wala/ML/issues/579: store each positional constructor argument into
           * the corresponding declared field, in declaration order. Param 1 is the callable; the
           * positional arguments are value numbers 2, 3, ... So field[i] is populated from argument
           * value number 2 + i.
           */
          List<Integer> converters = new ArrayList<>();
          for (TypeReference function :
              convertsFields ? this.fieldConversion.functions() : List.<TypeReference>of()) {
            int converter = v++;
            ctor.addStatement(
                insts.NewInstruction(pc, converter, NewSiteReference.make(pc, function)));
            pc++;
            converters.add(converter);
          }
          // The sites of the conversions, each of which calls a node of its own (see
          // `PythonConstructorFunction.converts`).
          Set<Integer> conversionSites = new HashSet<>();
          Map<Integer, Atom> fieldNames = HashMapFactory.make();
          for (int i = 0; i < tupleFields.size(); i++) {
            FieldReference field =
                FieldReference.findOrCreate(PythonTypes.Root, tupleFields.get(i), PythonTypes.Root);
            ctor.addStatement(insts.PutInstruction(pc++, inst, 2 + i, field));

            if (convertsFields) {
              fieldNames.put(2 + i, tupleFields.get(i));
              for (int converter : converters) {
                int converted = v++;
                conversionSites.add(pc);
                ctor.addStatement(
                    convert(pc, converted, v++, converter, 2 + i, site.getDeclaredTarget()));
                pc++;
                ctor.addStatement(insts.PutInstruction(pc++, inst, converted, field));
              }
            }
          }
          // A field's name is the keyword the generated constructor takes it by.
          if (!fieldNames.isEmpty()) {
            fieldNames.put(1, Atom.findOrCreateUnicodeAtom("self"));
            ctor.setValueNames(fieldNames);
          }

          Collection<TypeReference> innerReferences = Collections.emptyList();
          Collection<MethodReference> methodReferences = new ArrayList<>();

          // Methods inherited from a summary class shell (wala/ML#118) have no function object on
          // the source class object to read; their function classes are bypass-registered and are
          // allocated directly below, mirroring the engine's summary-constructor rewriting.
          Set<MethodReference> summaryDeclaredMethods = new HashSet<>();
          MethodReference inheritedSummaryInit = null;
          Set<MethodReference> ownMethods = new HashSet<>();

          if (receiver instanceof IPythonClass) {
            IPythonClass x = (IPythonClass) receiver;
            innerReferences = x.getInnerReferences();
            // Collect own methods first; they take precedence over inherited methods of the same
            // name (Python override semantics).
            Set<Atom> seenMethodNames = new HashSet<>();
            ownMethods.addAll(x.getMethodReferences());
            for (MethodReference m : x.getMethodReferences()) {
              methodReferences.add(m);
              seenMethodNames.add(m.getName());
            }
            // Also stamp methods inherited from supertypes onto the instance, so a call like
            // `c.func(...)` where `class C(D)` and `D` declares `func` resolves through the
            // constructor's per-method trampoline instead of silently dropping the edge
            // (wala/ML#107). The walk covers every base the class declares, in Python's method
            // resolution order (the C3 linearization): the class model records one superclass,
            // but it also records the bases as declared, and a method of a base other than the
            // first was otherwise never bound on the instance, so it resolved only through the
            // class object's copied field and dispatched or not with the site (wala/ML#1006).
            // The `seenMethodNames` set keeps own methods and earlier bases winning on a name
            // collision, which with one trampoline per name is what decides which method the
            // instance runs, so the order has to be Python's.
            for (IClass parent : inheritedBases(receiver)) {
              boolean shell = parent instanceof PythonSummaryShellClass;
              for (MethodReference m : ((IPythonClass) parent).getMethodReferences()) {
                Atom pythonLevelName = instanceFieldName(m, shell);
                // An inherited summary initializer is captured independently of the override
                // dedup below: the subclass's own `__init__` overrides it as a method, but its
                // framework effects still apply through the mandatory `super().__init__()`
                // (wala/ML#683).
                if (shell
                    && inheritedSummaryInit == null
                    && pythonLevelName.toString().equals(INIT_METHOD_NAME))
                  inheritedSummaryInit = m;
                // Dedup by the Python-level method name. Shell references are all named by the
                // generic function selector, so using `m.getName()` here would let the first
                // shell method shadow every other one. See wala/ML#667.
                if (!seenMethodNames.add(pythonLevelName)) continue;
                methodReferences.add(m);
                if (shell) summaryDeclaredMethods.add(m);
              }
            }
          } else {
            for (IMethod m : receiver.getDeclaredMethods()) {
              if (!m.isInit() && !m.isClinit()) {
                methodReferences.add(m.getReference());
              }
            }
          }

          for (TypeReference r : innerReferences) {
            int orig_t = v++;
            String typeName = r.getName().toString();
            typeName = typeName.substring(typeName.lastIndexOf('/') + 1);
            FieldReference inner =
                FieldReference.findOrCreate(
                    PythonTypes.Root, Atom.findOrCreateUnicodeAtom(typeName), PythonTypes.Root);

            ctor.addStatement(insts.GetInstruction(pc, orig_t, 1, inner));
            pc++;

            ctor.addStatement(insts.PutInstruction(pc, inst, orig_t, inner));
            pc++;
          }

          // An instance reads an attribute its class body assigns, or a base class body does, when
          // it has none of its own: Python looks the name up on the instance, then on its class and
          // the bases in method resolution order. Store each such attribute on the instance from
          // its class object, the first class in that order that assigns the name winning, as for
          // methods; the receiver's class object is the callable, and a base's is read off its
          // global. Methods and inner classes are bound above and below; an instance write of the
          // same name stores beside this one, as the heap is not ordered. A name assigned to the
          // class only outside its body, as `Cls.x = ...` elsewhere, is not among its declared
          // fields, so it is not bound here.
          if (receiver instanceof IPythonClass) {
            Set<Atom> excluded = new HashSet<>();
            for (MethodReference r : methodReferences)
              excluded.add(instanceFieldName(r, summaryDeclaredMethods.contains(r)));
            for (TypeReference r : innerReferences) {
              String typeName = r.getName().toString();
              excluded.add(
                  Atom.findOrCreateUnicodeAtom(typeName.substring(typeName.lastIndexOf('/') + 1)));
            }
            List<IClass> classes = new ArrayList<>();
            classes.add(receiver);
            for (IClass base : inheritedBases(receiver))
              if (!(base instanceof PythonSummaryShellClass)) classes.add(base);
            for (IClass c : classes) {
              int classObject = 1;
              for (IField field : c.getDeclaredStaticFields()) {
                Atom name = field.getName();
                if (!excluded.add(name)) continue;
                // A value Python binds or reads through a descriptor is not the instance's value;
                // its name still shadows a base's.
                if (c instanceof PythonLoader.PythonClass pythonClass
                    && pythonClass.bindsOnRead(name)) continue;
                if (classObject == 1 && c != receiver) {
                  classObject = v++;
                  ctor.addStatement(
                      new AstGlobalRead(
                          pc++,
                          classObject,
                          makeGlobalRef(
                              c.getClassLoader(),
                              c.getReference().getName().toString().substring(1))));
                }
                FieldReference attribute =
                    FieldReference.findOrCreate(PythonTypes.Root, name, PythonTypes.Root);
                int value = v++;
                ctor.addStatement(insts.GetInstruction(pc++, value, classObject, attribute));
                ctor.addStatement(insts.PutInstruction(pc++, inst, value, attribute));
              }
            }
          }

          for (MethodReference r : methodReferences) {
            // A method declared with `@property` is a getter: the instance's attribute of that
            // name is the getter's VALUE, `inst.name = name(inst)`, not a bound method
            // (wala/ML#993). Evaluating it here, at construction, is exact for a flow-insensitive
            // heap: the body's reads of `self` resolve to whatever the initializer ever stores.
            // Only instances built through this synthesized constructor get the value; a read on
            // the class itself, or on an instance made another way, keeps the previous behavior.
            // A property's setter or deleter (`@name.setter`) is not an attribute of the instance:
            // a write to the attribute reaches the field directly, and binding the accessor under
            // the property's name would make a call through the attribute dispatch it beside the
            // getter's value (wala/ML#993). The analysis never invokes the accessor (measured: its
            // body is absent from the call graph unless called directly); the written value
            // reaches the attribute as written.
            if (!summaryDeclaredMethods.contains(r)
                && isPropertyAccessor(r, receiver.getClassHierarchy())) continue;
            if (!summaryDeclaredMethods.contains(r)
                && isProperty(r, receiver.getClassHierarchy())) {
              // The getter is read off the class attribute of its name, where the class body
              // bound it, so its lexical reads of module names resolve through that creator (a
              // fresh allocation here would have no module scope: measured, a getter calling a
              // module function or a library API read as nothing). A setter's definition rebinds
              // that attribute to both functions, so the read is filtered to the getter's own
              // function class; reading it unfiltered ran the setter with the instance as its
              // value (measured).
              int attribute = v++;
              ctor.addStatement(
                  insts.GetInstruction(
                      pc++,
                      attribute,
                      1,
                      FieldReference.findOrCreate(
                          PythonTypes.Root, r.getName(), PythonTypes.Root)));
              int getter = v++;
              ctor.addStatement(
                  insts.CheckCastInstruction(pc++, getter, attribute, r.getDeclaringClass(), true));
              int value = v++;
              int valueException = v++;
              @SuppressWarnings({"unchecked", "rawtypes"})
              Pair<String, Integer>[] noKeywords = new Pair[0];
              ctor.addStatement(
                  new PythonInvokeInstruction(
                      pc,
                      value,
                      valueException,
                      new DynamicCallSiteReference(site.getDeclaredTarget(), pc),
                      new int[] {getter, inst},
                      noKeywords));
              pc++;
              ctor.addStatement(
                  insts.PutInstruction(
                      pc++,
                      inst,
                      value,
                      FieldReference.findOrCreate(
                          PythonTypes.Root, instanceFieldName(r, false), PythonTypes.Root)));
              continue;
            }

            int f = v++;
            ctor.addStatement(
                insts.NewInstruction(
                    pc,
                    f,
                    NewSiteReference.make(
                        pc,
                        PythonInstanceMethodTrampoline.findOrCreate(
                            r.getDeclaringClass(), receiver.getClassHierarchy()))));
            pc++;

            ctor.addStatement(
                insts.PutInstruction(
                    pc,
                    f,
                    inst,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom("$self"),
                        PythonTypes.Root)));
            pc++;

            int orig_f = v++;
            if (summaryDeclaredMethods.contains(r)) {
              // The function object of a shell-inherited summary method is not a field of the
              // source class object; allocate its bypass-registered function class directly.
              ctor.addStatement(
                  insts.NewInstruction(
                      pc, orig_f, NewSiteReference.make(pc, r.getDeclaringClass())));
            } else if (ownMethods.contains(r)) {
              ctor.addStatement(
                  insts.GetInstruction(
                      pc,
                      orig_f,
                      1,
                      FieldReference.findOrCreate(
                          PythonTypes.Root, r.getName(), PythonTypes.Root)));
            } else {
              // An inherited method's function object is read off its DECLARING class's global,
              // not off the constructed class object: the translator copies the bases' members
              // onto that object depth first and left first, so under several bases the copied
              // field can hold another base's function of the same name, which the per-method
              // trampoline's cast then rejects and the instance binds nothing (wala/ML#1006).
              int declaringClassObject = v++;
              ctor.addStatement(
                  new AstGlobalRead(
                      pc++,
                      declaringClassObject,
                      makeGlobalRef(receiver.getClassLoader(), getGlobalName(r))));
              ctor.addStatement(
                  insts.GetInstruction(
                      pc,
                      orig_f,
                      declaringClassObject,
                      FieldReference.findOrCreate(
                          PythonTypes.Root, r.getName(), PythonTypes.Root)));
            }
            pc++;

            ctor.addStatement(
                insts.PutInstruction(
                    pc,
                    f,
                    orig_f,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom("$function"),
                        PythonTypes.Root)));
            pc++;

            // Add a metadata variable that refers to the class the instance is constructed from,
            // which for an inherited method is the derived class, not the declaring one. Per
            // https://docs.python.org/3/library/functions.html#classmethod, "[i]f a class method is
            // called for a derived class, the derived class object is passed as the implied first
            // argument": an inherited `from_config` whose body returns `cls(...)` constructs the
            // derived class, so the rebuilt model runs the derived class's own `call`
            // (wala/ML#997).
            int classVar = v++;
            // The class global is named by the class's own type name, as the method helper names a
            // method's declaring class by its package.
            String globalName = receiver.getReference().getName().toString().substring(1);
            FieldReference globalRef = makeGlobalRef(receiver.getClassLoader(), globalName);

            ctor.addStatement(new AstGlobalRead(pc++, classVar, globalRef));

            ctor.addStatement(
                insts.PutInstruction(
                    pc++,
                    f,
                    classVar,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom("$class"),
                        PythonTypes.Root)));

            ctor.addStatement(
                insts.PutInstruction(
                    pc,
                    inst,
                    f,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        instanceFieldName(r, summaryDeclaredMethods.contains(r)),
                        PythonTypes.Root)));
            pc++;
          }

          // The Keras `Model.__init__` contract requires every subclass initializer to invoke
          // `super().__init__()`, which assigns framework state such as
          // `_distribution_strategy` (wala/ML#683). The `super()` machinery cannot dispatch
          // summary-declared initializers (its synthesized `$self` never binds; wala/ML#995), so
          // the synthesized constructor invokes an inherited summary `__init__` on the new
          // instance directly. Over-approximates only for subclasses that unlawfully skip
          // `super().__init__()`.
          if (inheritedSummaryInit != null) {
            int sf = v++;
            ctor.addStatement(
                insts.NewInstruction(
                    pc, sf, NewSiteReference.make(pc, inheritedSummaryInit.getDeclaringClass())));
            pc++;

            int sres = v++;
            int sexc = v++;
            CallSiteReference sref = new DynamicCallSiteReference(site.getDeclaredTarget(), pc);
            @SuppressWarnings({"unchecked", "rawtypes"})
            Pair<String, Integer>[] noKeywords = new Pair[0];
            ctor.addStatement(
                new PythonInvokeInstruction(2, sres, sexc, sref, new int[] {sf, inst}, noKeywords));
            pc++;
          }

          if (init != null) {
            // An inherited initializer is read off its declaring class's global, as an inherited
            // method is: the constructed class object's copied `__init__` field can hold another
            // base's (wala/ML#1006, wala/ML#1048).
            int initHolder = 1;
            if (inheritedInitRef != null) {
              initHolder = v++;
              ctor.addStatement(
                  new AstGlobalRead(
                      pc++,
                      initHolder,
                      makeGlobalRef(receiver.getClassLoader(), getGlobalName(inheritedInitRef))));
            }
            int fv = v++;
            ctor.addStatement(
                insts.GetInstruction(
                    pc,
                    fv,
                    initHolder,
                    FieldReference.findOrCreate(
                        PythonTypes.Root,
                        Atom.findOrCreateUnicodeAtom(INIT_METHOD_NAME),
                        PythonTypes.Root)));
            pc++;

            int numberOfParameters = init.getNumberOfParameters();
            // The constructor's formals mirror `__init__`'s shifted by one, and its star formals,
            // declared below on the constructor function, receive what a class call packs: the
            // positional extras as a tuple and the keywords naming no formal as a dict. Forward the
            // two as a starred slot and a `**` keyword, so the unpack at `__init__` binds them as a
            // caller's `Cls(*args, **kwargs)` would; forwarded by position they were nested, or,
            // before the constructor declared them, never packed at all, so a keyword naming no
            // formal of a class never reached `__init__`'s `**kwargs` and a positional argument
            // past
            // `__init__`'s formals never reached its `*args` (wala/ML#188, wala/ML#997).
            int initVarargs =
                init instanceof StarFormalDeclaration d ? d.getVarargsParameter() : -1;
            int initKeywords =
                init instanceof StarFormalDeclaration d ? d.getKeywordsParameter() : -1;
            // The IR orders `__init__`'s formals as the plain positionals, then `*args`, then
            // `**kwargs`, then the keyword-only formals. The positional forward covers the plain
            // positionals and the `*args` slot; every other formal past the first star is forwarded
            // by `__init__`'s own name, since a positional argument after the starred slot would be
            // read into the pack and one after the keywords slot has no position at all. A formal
            // without a name is left unbound, as it was before the constructor forwarded anything.
            String[][] initNames =
                init instanceof AstMethod astInit
                    ? astInit.debugInfo().getSourceNamesForValues()
                    : null;
            int positionalEnd = numberOfParameters;
            if (initVarargs >= 2) positionalEnd = initVarargs + 1;
            else if (initKeywords >= 2) positionalEnd = initKeywords;
            java.util.List<Pair<String, Integer>> keywords = new java.util.ArrayList<>();
            for (int k = positionalEnd; k < numberOfParameters; k++) {
              if (k == initVarargs || k == initKeywords) continue;
              int initVn = k + 1;
              if (initNames != null
                  && initVn < initNames.length
                  && initNames[initVn] != null
                  && initNames[initVn].length > 0) keywords.add(Pair.make(initNames[initVn][0], k));
            }
            int[] cps = new int[positionalEnd > 1 ? positionalEnd : 2];
            cps[0] = fv;
            cps[1] = inst;
            for (int j = 2; j < positionalEnd; j++) {
              cps[j] = j;
            }
            int[] starred =
                initVarargs >= 2 && initVarargs < positionalEnd
                    ? new int[] {initVarargs}
                    : new int[0];
            if (initKeywords >= 0) keywords.add(Pair.make("null", initKeywords));
            @SuppressWarnings({"unchecked", "rawtypes"})
            Pair<String, Integer>[] keywordParams = keywords.toArray(new Pair[0]);

            int result = v++;
            int except = v++;
            CallSiteReference cref = new DynamicCallSiteReference(site.getDeclaredTarget(), pc);
            ctor.addStatement(
                new PythonInvokeInstruction(2, result, except, cref, cps, keywordParams, starred));
            pc++;

            // What `__init__` stores in a field is converted after it runs.
            for (Atom name : convertedFields) {
              FieldReference field =
                  FieldReference.findOrCreate(PythonTypes.Root, name, PythonTypes.Root);
              int stored = v++;
              ctor.addStatement(insts.GetInstruction(pc++, stored, inst, field));
              for (int converter : converters) {
                int converted = v++;
                conversionSites.add(pc);
                ctor.addStatement(
                    convert(pc, converted, v++, converter, stored, site.getDeclaredTarget()));
                pc++;
                ctor.addStatement(insts.PutInstruction(pc++, inst, converted, field));
              }
            }

            // Declare `__init__`'s parameter names on the constructor's own formals, so a caller's
            // keyword arguments map onto them (the keyword resolver matches callee local names) and
            // flow through the positional forwarding above. Without this, keyword arguments to any
            // source-class constructor were silently dropped: `GCN(units=16)` never reached
            // `__init__`'s `units`, so `self._units`-style fields stayed empty (wala/ML#664).
            // Constructor formal `j` feeds `__init__`'s formal `j + 1` via `cps` (`__init__` has
            // the extra function-object formal in front).
            if ((ctor.getValueNames() == null || ctor.getValueNames().isEmpty())
                && init instanceof AstMethod astInit) {
              Map<Integer, Atom> ctorValueNames = HashMapFactory.make();
              ctorValueNames.put(1, Atom.findOrCreateUnicodeAtom("self"));
              for (int j = 2; j < numberOfParameters; j++) {
                int initVn = j + 1;
                if (initNames != null
                    && initVn < initNames.length
                    && initNames[initVn] != null
                    && initNames[initVn].length > 0) {
                  ctorValueNames.put(j, Atom.findOrCreateUnicodeAtom(initNames[initVn][0]));
                }
              }
              ctor.setValueNames(ctorValueNames);
            }
          }

          ctor.addStatement(insts.ReturnInstruction(pc++, inst, false));

          if (ctor.getValueNames() == null || ctor.getValueNames().isEmpty()) {
            ctor.setValueNames(Collections.singletonMap(1, Atom.findOrCreateUnicodeAtom("self")));
          }

          ctors.put(
              receiver,
              new PythonConstructorFunction(
                  ref,
                  ctor,
                  receiver,
                  // The defaults are written under the running initializer's name, the inherited
                  // one's for a class that defines none (wala/ML#1496).
                  (inheritedInitRef != null ? inheritedInitRef : ctorRef).getName(),
                  init == null ? 0 : init.getNumberOfDefaultParameters(),
                  init instanceof StarFormalDeclaration
                      ? ((StarFormalDeclaration) init).getNumberOfTrailingNonDefaultableParameters()
                      : 0,
                  // Constructor argument j is `__init__` argument j + 1 (`__init__` has `self` in
                  // front), so its star formals are `__init__`'s shifted by one.
                  init instanceof StarFormalDeclaration d && d.getVarargsParameter() >= 0
                      ? d.getVarargsParameter() - 1
                      : -1,
                  init instanceof StarFormalDeclaration d && d.getKeywordsParameter() >= 0
                      ? d.getKeywordsParameter() - 1
                      : -1,
                  conversionSites));
        }

        return ctors.get(receiver);
      }
    }
    return base.getCalleeTarget(caller, site, receiver);
  }

  /**
   * Whether a summary class declares an initializer of its own (wala/ML#1048).
   *
   * @param shell The summary class.
   * @return {@code true} when one of its methods is named {@code __init__} at the Python level.
   */
  private static boolean declaresShellInit(IClass shell) {
    for (MethodReference m : ((IPythonClass) shell).getMethodReferences())
      if (instanceFieldName(m, true).toString().equals(INIT_METHOD_NAME)) return true;
    return false;
  }

  /**
   * The bases a class inherits methods from, in Python's method resolution order, the receiver
   * itself excluded (wala/ML#1006): the C3 linearization over the bases the class model recorded,
   * each resolved in the hierarchy, restricted to classes the Python class model knows. A class
   * whose bases were not recorded contributes its single superclass, as the chain walk did. When
   * the bases admit no consistent linearization, which Python rejects at class creation, the
   * remaining classes follow in declaration order.
   *
   * @param receiver The class being constructed.
   * @return Its bases in resolution order.
   */
  private static List<IClass> inheritedBases(IClass receiver) {
    List<IClass> order = linearize(receiver, new java.util.HashMap<>());
    return order.subList(1, order.size());
  }

  /**
   * The fields a class and its bases declare with an annotation, in the order {@code
   * typing.get_type_hints} gives them: along the method resolution order from its far end, each
   * name where it is first declared. A generated constructor takes its fields in this order, so a
   * base's fields come before the class's own (wala/ML#1524).
   *
   * @param receiver The class.
   * @return The fields' names.
   */
  private static List<Atom> annotatedFields(IClass receiver) {
    List<IClass> order = new ArrayList<>(linearize(receiver, new HashMap<>()));
    Collections.reverse(order);
    Set<Atom> names = new LinkedHashSet<>();
    for (IClass cls : order)
      if (cls instanceof PythonLoader.PythonClass python)
        names.addAll(python.getAnnotatedFieldNames());
    return new ArrayList<>(names);
  }

  private static List<IClass> linearize(IClass cls, Map<IClass, List<IClass>> memo) {
    List<IClass> done = memo.get(cls);
    if (done != null) return done;
    // Guard a cycle in the recorded bases with the class alone.
    memo.put(cls, Collections.singletonList(cls));
    List<IClass> bases = directBases(cls);
    List<List<IClass>> sequences = new ArrayList<>();
    for (IClass base : bases) sequences.add(new ArrayList<>(linearize(base, memo)));
    sequences.add(new ArrayList<>(bases));
    List<IClass> result = new ArrayList<>();
    result.add(cls);
    while (true) {
      sequences.removeIf(List::isEmpty);
      if (sequences.isEmpty()) break;
      IClass head = null;
      for (List<IClass> candidate : sequences) {
        IClass h = candidate.get(0);
        boolean inTail = false;
        for (List<IClass> other : sequences)
          if (other.indexOf(h) > 0) {
            inTail = true;
            break;
          }
        if (!inTail) {
          head = h;
          break;
        }
      }
      // No consistent order: take the first remaining head, in declaration order.
      if (head == null) head = sequences.get(0).get(0);
      result.add(head);
      for (List<IClass> sequence : sequences) sequence.remove(head);
    }
    memo.put(cls, result);
    return result;
  }

  /**
   * The classes a Python class's recorded bases name, in declaration order, Python classes only.
   */
  private static List<IClass> directBases(IClass cls) {
    IClassHierarchy cha = cls.getClassHierarchy();
    // Only Python classes reach here: the walk starts at the constructed Python class and descends
    // into Python-class bases alone.
    List<TypeName> names = ((IPythonClass) cls).getBaseTypeNames();
    List<IClass> bases = new ArrayList<>();
    for (TypeName name : names) {
      IClass base =
          cha.lookupClass(TypeReference.findOrCreate(cls.getClassLoader().getReference(), name));
      if (base instanceof IPythonClass && !bases.contains(base)) bases.add(base);
    }
    return bases;
  }

  /**
   * The call of a function that converts a value.
   *
   * @param pc The call's instruction index.
   * @param result The call's result.
   * @param exception The call's exception.
   * @param function The function object.
   * @param value The value.
   * @param declaredTarget The target the call declares.
   * @return The call.
   */
  private static SSAInstruction convert(
      int pc, int result, int exception, int function, int value, MethodReference declaredTarget) {
    @SuppressWarnings({"unchecked", "rawtypes"})
    Pair<String, Integer>[] noKeywords = new Pair[0];
    return new PythonInvokeInstruction(
        pc,
        result,
        exception,
        new DynamicCallSiteReference(declaredTarget, pc),
        new int[] {function, value},
        noKeywords);
  }

  /**
   * Whether {@code receiver} is a class whose constructor maps positional arguments to declared
   * fields in declaration order &mdash; i.e. a {@code typing.NamedTuple} subclass. Such a class
   * carries no explicit {@code __init__}; its fields come from PEP-526 annotations and are
   * populated positionally (wala/ML#579). Detected via the unresolved {@code NamedTuple} supertype
   * the loader records.
   *
   * @param receiver The class being constructed.
   * @return {@code true} iff positional field population applies.
   */
  public static boolean isPositionalFieldClass(IClass receiver) {
    if (!(receiver instanceof PythonLoader.PythonClass)) return false;
    return ((PythonLoader.PythonClass) receiver)
        .getMissingTypeNames().stream()
            .anyMatch(
                n ->
                    n.equals("NamedTuple")
                        || n.endsWith(".NamedTuple")
                        || n.endsWith("/NamedTuple"));
  }

  /**
   * Whether the given method is declared with {@code @property} (wala/ML#993): its class carries
   * the annotation of that name, as a static method carries {@link PythonTypes#STATIC_METHOD}.
   *
   * @param r The method.
   * @param cha The class hierarchy that resolves the method's class.
   * @return {@code true} iff the method is a property getter.
   */
  private static boolean isProperty(MethodReference r, IClassHierarchy cha) {
    IClass cls = cha.lookupClass(r.getDeclaringClass());
    return cls != null
        && cls.getAnnotations() != null
        && cls.getAnnotations().contains(Annotation.make(PythonTypes.PROPERTY));
  }

  /**
   * Whether the given method is a property's setter or deleter (wala/ML#993): its class carries an
   * annotation named {@code <property>.setter} or {@code <property>.deleter}.
   *
   * @param r The method.
   * @param cha The class hierarchy that resolves the method's class.
   * @return {@code true} iff the method is a property accessor other than the getter.
   */
  private static boolean isPropertyAccessor(MethodReference r, IClassHierarchy cha) {
    IClass cls = cha.lookupClass(r.getDeclaringClass());
    if (cls == null || cls.getAnnotations() == null) return false;
    for (Annotation annotation : cls.getAnnotations()) {
      String name = annotation.getType().getName().toString();
      if (name.endsWith(".setter") || name.endsWith(".deleter")) return true;
    }
    return false;
  }

  /**
   * Returns the instance-field name under which the trampoline for the given method reference is
   * stored on the constructed object. A source-class method reference is named by its Python
   * method, so its own name is used directly. A summary-shell method reference is named by the
   * generic function selector (wala/ML#106), so the Python method name is instead the last
   * component of its declaring class's type name (e.g. {@code add_weight} from {@code
   * Ltensorflow/keras/layers/Layer/add_weight}). Without this distinction every shell-inherited
   * method wired under the selector-name field: the first shadowed the rest in the per-name dedup,
   * and none was reachable under its Python name. See wala/ML#667.
   *
   * @param r The method reference being wired.
   * @param shellDeclared Whether the reference was declared by a {@link PythonSummaryShellClass}.
   * @return The atom to use as the instance-field name.
   */
  private static Atom instanceFieldName(MethodReference r, boolean shellDeclared) {
    if (!shellDeclared) return r.getName();
    String typeName = r.getDeclaringClass().getName().toString();
    return Atom.findOrCreateUnicodeAtom(typeName.substring(typeName.lastIndexOf('/') + 1));
  }
}
