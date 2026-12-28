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
package com.ibm.wala.cast.python.loader;

import static java.util.logging.Level.WARNING;

import com.ibm.wala.cast.ir.translator.ConstantFoldingRewriter;
import com.ibm.wala.cast.ir.translator.RewritingTranslatorToCAst;
import com.ibm.wala.cast.ir.translator.TranslatorToCAst;
import com.ibm.wala.cast.python.parser.PythonModuleParser;
import com.ibm.wala.cast.python.util.Python3Interpreter;
import com.ibm.wala.cast.tree.CAst;
import com.ibm.wala.cast.tree.CAstEntity;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.impl.CAstOperator;
import com.ibm.wala.cast.tree.rewrite.AstConstantFolder;
import com.ibm.wala.cast.tree.rewrite.CAstBasicRewriter.NoKey;
import com.ibm.wala.cast.tree.rewrite.CAstBasicRewriter.NonCopyingContext;
import com.ibm.wala.cast.tree.rewrite.CAstRewriterFactory;
import com.ibm.wala.cast.tree.rewrite.PatternBasedRewriter;
import com.ibm.wala.cast.util.CAstPattern;
import com.ibm.wala.cast.util.CAstPattern.Segments;
import com.ibm.wala.classLoader.IClassLoader;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.ModuleEntry;
import com.ibm.wala.classLoader.SourceModule;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import java.io.File;
import java.io.IOException;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.logging.Logger;
import org.python.core.PyException;
import org.python.core.PyFloat;
import org.python.core.PyObject;
import org.python.core.PyUnicode;
import org.python.util.PythonInterpreter;

public class Python3Loader extends PythonLoader {

  private static final Logger logger = Logger.getLogger(Python3Loader.class.getName());

  /** An assignment of a constant to a name. */
  private static final CAstPattern CONSTANT_ASSIGNMENT =
      CAstPattern.parse("ASSIGN(VAR(<name>CONSTANT()),<value>CONSTANT())");

  /**
   * Collects the names an entity, or an entity it encloses, binds to {@code None}. The constant
   * folder reads a name bound to one constant everywhere as that constant, but its collector keeps
   * the constants in a map where {@code None} is {@code null}, the map's own mark for no value: a
   * name bound to {@code None} and then to another constant, on separate branches, reads as the
   * other constant only (wala/ML#1568). Such a name is left unfolded, so each read is the variable
   * and reaches every binding.
   *
   * @param entity The entity to search.
   * @param names The names found so far.
   * @return The names bound to {@code None} in the entity or an entity it encloses.
   */
  private static Set<String> namesBoundToNone(CAstEntity entity, Set<String> names) {
    if (entity.getAST() != null)
      for (Segments s : CAstPattern.findAll(CONSTANT_ASSIGNMENT, entity))
        if (s.getSingle("value").getValue() == null)
          names.add((String) s.getSingle("name").getValue());

    for (Collection<CAstEntity> scoped : entity.getAllScopedEntities().values())
      for (CAstEntity child : scoped) namesBoundToNone(child, names);
    return names;
  }

  public Python3Loader(IClassHierarchy cha, IClassLoader parent, List<File> pythonPath) {
    super(cha, parent, pythonPath);
  }

  public Python3Loader(IClassHierarchy cha, List<File> pythonPath) {
    super(cha, pythonPath);
  }

  @Override
  protected TranslatorToCAst getTranslatorToCAst(CAst ast, ModuleEntry M, List<Module> allModules)
      throws IOException {
    RewritingTranslatorToCAst x =
        new RewritingTranslatorToCAst(
            M,
            new PythonModuleParser(
                (SourceModule) M, typeDictionary, allModules, this.getPythonPath()) {
              @Override
              public CAstEntity translateToCAst() throws Error, IOException {
                CAstEntity ce = super.translateToCAst();
                Set<String> boundToNone = namesBoundToNone(ce, new HashSet<>());
                return new AstConstantFolder() {
                  @Override
                  protected boolean skip(CAstNode n) {
                    return boundToNone.contains(n.getChild(0).getValue());
                  }
                }.fold(ce);
              }
            });

    x.addRewriter(
        new CAstRewriterFactory<NonCopyingContext, NoKey>() {
          @Override
          public PatternBasedRewriter createCAstRewriter(CAst ast) {
            return new PatternBasedRewriter(
                ast,
                sliceAssign,
                (Segments s) -> {
                  return rewriteSubscriptAssign(s);
                });
          }
        },
        false);

    x.addRewriter(
        new CAstRewriterFactory<NonCopyingContext, NoKey>() {
          @Override
          public PatternBasedRewriter createCAstRewriter(CAst ast) {
            return new PatternBasedRewriter(
                ast,
                sliceAssignOp,
                (Segments s) -> {
                  return rewriteSubscriptAssignOp(s);
                });
          }
        },
        false);

    x.addRewriter(
        new CAstRewriterFactory<NonCopyingContext, NoKey>() {
          @Override
          public ConstantFoldingRewriter createCAstRewriter(CAst ast) {
            return new ConstantFoldingRewriter(ast) {
              @Override
              protected Object eval(CAstOperator op, Object lhs, Object rhs) {
                String s = lhs + " " + op.getValue() + " " + rhs;

                PythonInterpreter ip = Python3Interpreter.getInterp();
                if (ip == null) {
                  // Jython init failed (memoized in Python3Interpreter). Skip constant folding
                  // for this expression; analysis remains correct, just less precise. Don't log
                  // an "Evaluating:" entry — nothing is actually evaluated, and the underlying
                  // init failure was already announced from getInterp().
                  return null;
                }
                logger.info(() -> "Evaluating: " + s);

                // Use the Python interpreter to evaluate the expression.
                PyUnicode unicode = new PyUnicode(s);
                PyObject x;

                try {
                  x = ip.eval(unicode);
                } catch (PyException e) {
                  // The candidate expression may not be a compile-time constant: a free runtime
                  // name (`NameError`), an attribute access, etc. raises during interpreter
                  // evaluation, and a malformed fragment raises `PySyntaxError` (a `PyException`).
                  // Skip folding this expression and leave it symbolic rather than aborting the
                  // module's class hierarchy. See wala/ML#640 (and wala/ML#631 for the parse-error
                  // surface).
                  logger.log(WARNING, e, () -> "Could not evaluate expression: " + unicode);
                  return null;
                }

                // A float folds to the `Double` the parser gives a float literal, never to a
                // truncated integer: `0.5 + 0.25` is 0.75, not 0 (wala/ML#1143). A result with no
                // literal form, such as an infinity, is left unfolded.
                if (x instanceof PyFloat) {
                  double value = x.asDouble();
                  if (!Double.isFinite(value)) return null;
                  logger.info(() -> s + " -> " + value);
                  return value;
                }

                if (x.isNumberType()) {
                  // A complex result is a number but not integer-foldable: PyComplex.asInt() raises
                  // a TypeError (a PyException). Catch it and skip folding rather than letting it
                  // abort the module's front-end translation, which would empty its entrypoint set
                  // and crash the call graph. See wala/ML#642.
                  try {
                    int value = x.asInt();
                    logger.info(() -> s + " -> " + value);
                    return value;
                  } catch (PyException e) {
                    logger.log(WARNING, e, () -> "Could not fold to an integer: " + s);
                    return null;
                  }
                }
                return null;
              }
            };
          }
        },
        false);
    return x;
  }
}
