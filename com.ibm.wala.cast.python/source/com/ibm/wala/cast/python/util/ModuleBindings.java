package com.ibm.wala.cast.python.util;

import com.ibm.wala.cast.ir.ssa.AstGlobalRead;
import com.ibm.wala.cast.ir.ssa.AstLexicalAccess.Access;
import com.ibm.wala.cast.ir.ssa.AstLexicalRead;
import com.ibm.wala.cast.ir.ssa.AstPropertyRead;
import com.ibm.wala.classLoader.IMethod;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.propagation.InstanceKey;
import com.ibm.wala.ipa.callgraph.propagation.PointerAnalysis;
import com.ibm.wala.ipa.callgraph.propagation.PropagationCallGraphBuilder;
import com.ibm.wala.ssa.IR;
import com.ibm.wala.ssa.SSAAbstractInvokeInstruction;
import com.ibm.wala.ssa.SSAInstruction;
import com.ibm.wala.ssa.SSAPutInstruction;
import com.ibm.wala.ssa.SymbolTable;
import com.ibm.wala.types.MethodReference;
import java.util.Collections;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;

/**
 * A module's top-level bindings, which the front end also writes as fields of the module object so
 * that another module can import them (wala/ML#1456). Such a write binds a name; it runs no code
 * and changes no value, so an analysis that reads every use of a value can tell it apart from a
 * store into the heap, and ask whether anything reads the field back.
 */
public final class ModuleBindings {

  /**
   * The functions through which a program may read an attribute by a name it computes, or a
   * module's whole namespace, whether read by name or as a member, such as {@code builtins.getattr}
   * or {@code operator.attrgetter}: the builtins {@code getattr}, {@code vars}, {@code globals},
   * {@code locals} (a module's namespace at its top level), {@code eval} and {@code exec}, and the
   * library functions {@code attrgetter} and {@code getmembers}. None but {@code vars} is modeled,
   * and {@code vars} only through the names its argument's attribute writes give it (wala/ML#1497),
   * so a read by a computed name through one may reach a value the analysis does not see.
   */
  private static final Set<String> DYNAMIC_READ_FUNCTIONS =
      Set.of("getattr", "vars", "globals", "locals", "eval", "exec", "attrgetter", "getmembers");

  /** The members whose read gives an object's whole namespace, or reads by a computed name. */
  private static final Set<String> DYNAMIC_READ_MEMBERS = Set.of("__dict__", "__getattribute__");

  /**
   * Per builder, the attribute names some reached code may read from a module object, or {@code
   * null} when a read may name any attribute.
   */
  private static final Map<PropagationCallGraphBuilder, Set<String>> READ_NAMES =
      new WeakHashMap<>();

  /** Per builder, whether some read may name any attribute. */
  private static final Map<PropagationCallGraphBuilder, Boolean> READS_ANY = new WeakHashMap<>();

  private ModuleBindings() {}

  /**
   * Whether a method is a module's own body, the code a script runs at its top level, rather than a
   * function or method defined in it.
   *
   * @param method The method.
   * @return {@code true} iff the method is a script's top-level body.
   */
  public static boolean isModuleBody(IMethod method) {
    String name = method.getDeclaringClass().getName().toString();
    return name.startsWith("Lscript ") && name.endsWith(".py");
  }

  /**
   * Whether an instruction binds a name at a module's top level as a field of the module object: a
   * field write on value number 1 of the module's own body, which holds the module object.
   *
   * @param method The method whose body holds the instruction.
   * @param instruction The instruction.
   * @return {@code true} iff the instruction is such a binding.
   */
  public static boolean isModuleBinding(IMethod method, SSAInstruction instruction) {
    return instruction instanceof SSAPutInstruction put
        && !put.isStatic()
        && put.getRef() == 1
        && isModuleBody(method);
  }

  /**
   * Whether some code the call graph reaches may read back a module binding, so that the value it
   * binds is visible beyond the module's body. Any read of an attribute of that name counts,
   * whatever its receiver. Any read that may name an attribute it computes counts for every name: a
   * read by a computed member whose receiver may be a module object, a read of {@code __dict__} or
   * {@code __getattribute__}, and any use of one of {@link #DYNAMIC_READ_FUNCTIONS}, in a function
   * or at a module's top level. A computed-member read whose receiver has an empty points-to set
   * counts for no name, since the analysis does not know the receiver may be a module object.
   *
   * @param builder The builder, whose call graph and pointer analysis are complete.
   * @param binding A module binding, as {@link #isModuleBinding} recognizes it.
   * @return {@code true} iff the binding may be read back.
   */
  public static boolean mayBeRead(PropagationCallGraphBuilder builder, SSAPutInstruction binding) {
    Set<String> names;
    synchronized (READ_NAMES) {
      if (!READ_NAMES.containsKey(builder)) scan(builder);
      if (READS_ANY.get(builder)) return true;
      names = READ_NAMES.get(builder);
    }
    return names.contains(binding.getDeclaredField().getName().toString());
  }

  /**
   * Forgets what was recorded for a builder.
   *
   * @param builder The builder.
   */
  public static void clearCache(PropagationCallGraphBuilder builder) {
    synchronized (READ_NAMES) {
      READ_NAMES.remove(builder);
      READS_ANY.remove(builder);
    }
  }

  /**
   * Records the attribute names the reached code reads, and whether some read may name any.
   *
   * @param builder The builder.
   */
  private static void scan(PropagationCallGraphBuilder builder) {
    Set<String> names = new HashSet<>();
    boolean any = false;
    PointerAnalysis<InstanceKey> pointerAnalysis = builder.getPointerAnalysis();
    for (CGNode node : builder.getCallGraph()) {
      IR ir = node.getIR();
      if (ir == null) continue;
      SymbolTable symbols = ir.getSymbolTable();
      for (SSAInstruction instruction : ir.getInstructions())
        if (instruction instanceof AstPropertyRead read) {
          if (symbols.isStringConstant(read.getMemberRef())) {
            String member = symbols.getStringValue(read.getMemberRef());
            names.add(member);
            if (DYNAMIC_READ_MEMBERS.contains(member) || DYNAMIC_READ_FUNCTIONS.contains(member))
              any = true;
          } else if (mayBeModule(pointerAnalysis, node, read.getObjectRef())) any = true;
        } else if (instruction instanceof AstGlobalRead global) {
          String name = global.getGlobalName();
          if (DYNAMIC_READ_FUNCTIONS.contains(name.substring(name.lastIndexOf(' ') + 1)))
            any = true;
        } else if (instruction instanceof AstLexicalRead lexical) {
          for (Access access : lexical.getAccesses())
            if (DYNAMIC_READ_FUNCTIONS.contains(access.variableName())) any = true;
        } else if (instruction instanceof SSAAbstractInvokeInstruction invoke
            && invoke.hasDef()
            && isDynamicReadImport(invoke)
            && node.getDU().getNumberOfUses(invoke.getDef()) > 0) any = true;
    }
    READ_NAMES.put(builder, Collections.unmodifiableSet(names));
    READS_ANY.put(builder, any);
  }

  /**
   * Whether an invoke is a module body's import of one of {@link #DYNAMIC_READ_FUNCTIONS}. A
   * module's body holds each builtin as a value its prelude imports, and uses that value where the
   * body names the builtin, with no global or lexical read.
   *
   * @param invoke The invoke.
   * @return {@code true} iff the invoke imports such a function.
   */
  private static boolean isDynamicReadImport(SSAAbstractInvokeInstruction invoke) {
    MethodReference target = invoke.getDeclaredTarget();
    return target.getName().toString().equals("import")
        && DYNAMIC_READ_FUNCTIONS.contains(
            target.getDeclaringClass().getName().toString().substring(1));
  }

  /**
   * Whether a value may be a module object.
   *
   * @param pointerAnalysis The pointer analysis.
   * @param node The node whose value it is.
   * @param vn The value number.
   * @return {@code true} iff some object the value may point to is a module's.
   */
  private static boolean mayBeModule(
      PointerAnalysis<InstanceKey> pointerAnalysis, CGNode node, int vn) {
    for (InstanceKey key :
        pointerAnalysis.getPointsToSet(
            pointerAnalysis.getHeapModel().getPointerKeyForLocal(node, vn))) {
      String type = key.concreteType().getName().toString();
      if (type.startsWith("Lscript ") && type.endsWith(".py")) return true;
    }
    return false;
  }
}
