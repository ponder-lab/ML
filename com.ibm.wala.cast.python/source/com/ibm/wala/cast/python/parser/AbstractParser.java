package com.ibm.wala.cast.python.parser;

import com.ibm.wala.cast.python.ipa.summaries.BuiltinFunctions;
import com.ibm.wala.cast.python.ir.PythonCAstToIRTranslator;
import com.ibm.wala.cast.tree.CAst;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.CAstSourcePositionMap;
import com.ibm.wala.cast.tree.CAstSourcePositionMap.Position;
import com.ibm.wala.cast.tree.CAstType;
import com.ibm.wala.cast.tree.impl.CAstImpl;
import com.ibm.wala.cast.tree.impl.CAstSymbolImpl;
import java.util.Collection;

public abstract class AbstractParser {

  public interface MissingType extends CAstType {

    /**
     * The fully qualified dotted name of this type, with any import alias at the root expanded to
     * the module path it is bound to (e.g. {@code tensorflow.keras.layers.Layer} for a base written
     * as {@code tf.keras.layers.Layer} under {@code import tensorflow as tf}). Falls back to {@link
     * #getName()} when the root is not an import binding, so consumers keyed on the source-level
     * name (e.g. {@link com.ibm.wala.cast.python.loader.PythonLoader.PythonClass} missing-type
     * bookkeeping) are unaffected.
     *
     * @return the fully qualified dotted name, or {@link #getName()} if no import binding applies
     */
    default String qualifiedName() {
      return getName();
    }
  }

  public interface PythonGlobalsEntity {
    java.util.Set<String> downwardGlobals();
  }

  public static String[] defaultImportNames =
      new String[] {
        "BaseException",
        "DeprecationWarning",
        "Exception",
        "FutureWarning",
        "NameError",
        "None",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "UserWarning",
        "ValueError",
        "__doc__",
        "__file__",
        "__name__",
        "abs",
        // No `all` or `any`: they are builtins with summaries in `BuiltinFunctions`
        // (wala/ML#1129).
        "bin",
        "bytes",
        "callable",
        "chr",
        "complex",
        "del",
        // No `dict`: it is a builtin with a summary in `BuiltinFunctions`, as `isinstance` is below
        // (wala/ML#1307).
        "dir",
        "divmod",
        "eval",
        "exec",
        "exit",
        "filter",
        "format",
        "frozenset",
        "get_ipython",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "hex",
        "id",
        "input",
        // No `isinstance`: it is a builtin with a summary in `BuiltinFunctions`, which an import
        // here, declared after the builtins, shadowed (wala/ML#1148).
        "locals",
        "map",
        // No `max` or `min`: they are builtins with summaries in `BuiltinFunctions`
        // (wala/ML#1129).
        "object",
        "ord",
        "pow",
        "print",
        "property",
        "repr",
        "reversed",
        "set",
        "super",
        // No `tuple`: it is a builtin with a summary in `BuiltinFunctions` (wala/ML#1129).
        // No `vars`: it is a builtin with a summary in `BuiltinFunctions` (wala/ML#1497).

        // names found in recent IPython
        "NotImplementedError",
        "Warning",
        "cd",
        "clear",
        "pylab",
        "RuntimeWarning",
        "hist",
        "matplotlib",
        "recall",
        "history",
        "time",
        "KeyError",
        "display"
      };

  protected abstract static class CAstVisitor {

    protected final CAst Ast = new CAstImpl();

    protected void defaultImports(Collection<CAstNode> elts) {
      for (String n : BuiltinFunctions.builtins()) {
        elts.add(
            notePosition(
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(n, PythonCAstToIRTranslator.Any)),
                    Ast.makeNode(CAstNode.NEW, Ast.makeConstant("wala/builtin/" + n))),
                CAstSourcePositionMap.NO_INFORMATION));
      }
      for (String n : defaultImportNames) {
        elts.add(
            notePosition(
                Ast.makeNode(
                    CAstNode.DECL_STMT,
                    Ast.makeConstant(new CAstSymbolImpl(n, PythonCAstToIRTranslator.Any)),
                    Ast.makeNode(
                        CAstNode.PRIMITIVE, Ast.makeConstant("import"), Ast.makeConstant(n))),
                CAstSourcePositionMap.NO_INFORMATION));
      }
    }

    protected abstract CAstNode notePosition(CAstNode makeNode, Position noInformation);
  }

  public AbstractParser() {
    // TODO Auto-generated constructor stub
  }
}
