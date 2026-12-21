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

import static com.ibm.wala.cast.python.util.Util.MODULE_INITIALIZATION_ENTITY_NAME;
import static com.ibm.wala.cast.python.util.Util.PYTHON_FILE_EXTENSION;

import com.ibm.wala.cast.python.ir.PythonCAstToIRTranslator;
import com.ibm.wala.cast.python.util.Util;
import com.ibm.wala.cast.tree.CAstEntity;
import com.ibm.wala.cast.tree.CAstNode;
import com.ibm.wala.cast.tree.impl.CAstSymbolImpl;
import com.ibm.wala.cast.tree.impl.CAstTypeDictionaryImpl;
import com.ibm.wala.cast.util.CAstPrinter;
import com.ibm.wala.classLoader.FileModule;
import com.ibm.wala.classLoader.Module;
import com.ibm.wala.classLoader.ModuleEntry;
import com.ibm.wala.classLoader.SourceModule;
import com.ibm.wala.classLoader.SourceURLModule;
import com.ibm.wala.util.collections.HashSetFactory;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.net.URI;
import java.net.URL;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;
import java.util.logging.Logger;
import java.util.stream.Collectors;
import org.antlr.runtime.ANTLRInputStream;
import org.antlr.runtime.CharStream;
import org.python.antlr.ast.Import;
import org.python.antlr.ast.ImportFrom;
import org.python.antlr.ast.Name;
import org.python.antlr.ast.alias;

public class PythonModuleParser extends PythonParser<ModuleEntry> {

  private static final Logger LOGGER = Logger.getLogger(PythonModuleParser.class.getName());

  private final Set<SourceModule> localModules = HashSetFactory.make();

  private final SourceModule fileName;

  protected URL getParsedURL() {
    return fileName.getURL();
  }

  protected WalaPythonParser makeParser() throws IOException {
    CharStream file = new ANTLRInputStream(fileName.getInputStream());
    return new WalaPythonParser(file, fileName.getName(), "UTF-8");
  }

  @Override
  protected PythonParser<ModuleEntry>.CAstVisitor makeVisitor(
      WalkContext context, WalaPythonParser parser) {
    return new CAstVisitor(context, parser) {

      @Override
      public CAstNode visitImport(Import imp) throws Exception {
        Optional<String> s =
            imp.getInternalNames().stream()
                .map(alias::getInternalName)
                .reduce((a, b) -> a + "/" + b);

        if (s.isPresent()) {
          String moduleName = s.get().replace('.', '/');
          LOGGER.finer("Module name from " + imp + " is: " + moduleName);

          // if it's a package.
          if (moduleName.indexOf('/') != -1) {
            if (!isLocalModule(moduleName)) moduleName += "/" + MODULE_INITIALIZATION_ENTITY_NAME;

            LOGGER.finer("Module name from " + imp + " is: " + moduleName);

            if (isLocalModule(moduleName)) {
              // `import a.b.mod as m` binds `m` to the module itself, not `a` to the root package
              // (wala/ML#210).
              List<alias> names = imp.getInternalNames();
              if (names.size() == 1 && names.get(0).getInternalAsname() != null)
                return createAliasedImportNode(names.get(0).getInternalAsname(), moduleName);
              return createImportNode(names, moduleName, true);
            }
          }
        }

        return super.visitImport(imp);
      }

      /**
       * Returns an import {@link CAstNode} binding the given alias to the given local module's
       * script.
       *
       * @param alias The name the import binds.
       * @param moduleName The local module's path, e.g. {@code pkg/sub/mod} or {@code
       *     pkg/sub/__init__}.
       * @return A declaration of the alias initialized by an import of the module's script.
       */
      private CAstNode createAliasedImportNode(String alias, String moduleName) {
        return Ast.makeNode(
            CAstNode.DECL_STMT,
            Ast.makeConstant(new CAstSymbolImpl(alias, PythonCAstToIRTranslator.Any)),
            Ast.makeNode(
                CAstNode.PRIMITIVE,
                Ast.makeConstant("import"),
                Ast.makeConstant(adjustModuleName(moduleName, false))));
      }

      /**
       * Returns an import {@link CAstNode} with the given {@link List} of {@link alias}s as import
       * names within the given module.
       *
       * @param importNames The names to import.
       * @param moduleName The name of the containing module.
       * @return An import {@link CAstNode} with the given {@link List} of {@link alias}s as import
       *     names within the given module.
       */
      private CAstNode createImportNode(List<alias> importNames, String moduleName) {
        return createImportNode(importNames, moduleName, false);
      }

      /**
       * Returns an import {@link CAstNode} with the given {@link List} of {@link alias}s as import
       * names within the given module.
       *
       * @param importNames The names to import.
       * @param moduleName The name of the containing module.
       * @param useInitializationFile Whether to use the `__init__.py` file.
       * @return An import {@link CAstNode} with the given {@link List} of {@link alias}s as import
       *     names within the given module.
       */
      private CAstNode createImportNode(
          List<alias> importNames, String moduleName, boolean useInitializationFile) {
        moduleName = adjustModuleName(moduleName, useInitializationFile);

        // `import pkg.mod` binds `pkg`, read off the package's initialization module. A package
        // with no `__init__.py` is an implicit namespace package, and the import binds its name,
        // which the translator binds to the package's scripts (wala/ML#1177).
        if (useInitializationFile && !isLocalModule(moduleName)) {
          String root = moduleName.split("/")[0];
          return Ast.makeNode(
              CAstNode.BLOCK_STMT,
              importNames.stream()
                  .map(
                      a ->
                          Ast.makeNode(
                              CAstNode.DECL_STMT,
                              Ast.makeConstant(
                                  new CAstSymbolImpl(
                                      a.getInternalName().split("\\.")[0],
                                      PythonCAstToIRTranslator.Any)),
                              Ast.makeNode(
                                  CAstNode.PRIMITIVE,
                                  Ast.makeConstant("import"),
                                  Ast.makeConstant(root))))
                  .collect(Collectors.toList()));
        }

        String yuck = moduleName;
        return Ast.makeNode(
            CAstNode.BLOCK_STMT,
            importNames.stream()
                .map(
                    a -> {
                      String member = a.getInternalName().split("\\.")[0];
                      // `from pkg import mod as alias` binds the alias, not the member's name: an
                      // in-scope import that declared the member left the alias unbound, so a call
                      // through it reached nothing (wala/ML#1017). The import itself names the
                      // member, as before.
                      String bound = a.getInternalAsname() != null ? a.getInternalAsname() : member;

                      return Ast.makeNode(
                          CAstNode.DECL_STMT,
                          Ast.makeConstant(new CAstSymbolImpl(bound, PythonCAstToIRTranslator.Any)),
                          Ast.makeNode(
                              CAstNode.PRIMITIVE,
                              Ast.makeConstant("import"),
                              Ast.makeConstant(yuck),
                              Ast.makeConstant(member)));
                    })
                .collect(Collectors.toList()));
      }

      @Override
      public CAstNode visitImportFrom(ImportFrom importFrom) throws Exception {
        Optional<String> s =
            importFrom.getInternalModuleNames().stream()
                .map(Name::getInternalId)
                .reduce((a, b) -> a + "/" + b);

        if (s.isPresent()) {
          String moduleName = s.get();
          LOGGER.finer("Module name from " + importFrom + " is: " + moduleName);

          if (moduleName.startsWith(".")) {
            LOGGER.info("Found relative import: " + moduleName);
            moduleName = this.resolveRelativeImport(moduleName);
            LOGGER.fine("Resolved relative import: " + moduleName);
          }

          String fromModule = moduleName;
          if (!isLocalModule(moduleName)) moduleName += "/" + MODULE_INITIALIZATION_ENTITY_NAME;

          LOGGER.finer("Module name from " + importFrom + " is: " + moduleName);

          if (isLocalModule(moduleName)) {
            // An in-scope module is imported here and never reaches the base visitor, so its
            // wildcard is recorded here for base-class resolution (wala/ML#938), and so are its
            // named bindings (wala/ML#946). A name that is itself a submodule of the package
            // (`from pkg import mod`) is bound to the submodule's own path, `pkg.mod`: recorded
            // through the package's initialization module it named a script that does not exist,
            // and a base written through it, `class C(mod.Base)`, resolved no superclass
            // (wala/ML#1018), and so is a subpackage (`from pkg import sub`, `sub/__init__.py` in
            // scope), so a base written through it, `class C(sub.Base)`, reaches the classes
            // `sub` re-exports (wala/ML#1042). A name the initialization module defines keeps
            // that module's path.
            for (alias n : importFrom.getInternalNames())
              if (n.getInternalNameNodes() != null) {
                String submodule = fromModule + "/" + n.getInternalName();
                noteImportedName(
                    n.getInternalAsname() != null ? n.getInternalAsname() : n.getInternalName(),
                    isLocalModule(submodule)
                            || isLocalModule(submodule + "/" + MODULE_INITIALIZATION_ENTITY_NAME)
                        ? submodule.replace('/', '.')
                        : moduleName.replace('/', '.') + "." + n.getInternalName());
              }
            noteReexportSource(moduleName.replace('/', '.'));
            if (importFrom.getInternalNames().stream()
                .anyMatch(a -> "*".equals(a.getInternalName())))
              noteWildcardSource(
                  importFrom.getInternalModuleNames().stream()
                      .map(Name::getInternalId)
                      .collect(Collectors.joining(".")));
            return createImportNode(importFrom.getInternalNames(), moduleName);
          }
        }

        return super.visitImportFrom(importFrom);
      }

      /**
       * Adjust the given module name relative to the PYTHONPATH.
       *
       * @param moduleName The module name to adjust.
       * @param useInitializationFile Whether to use the `__init__.py` file.
       * @return The given module's name potentially adjusted per the PYTHONPATH.
       */
      private String adjustModuleName(String moduleName, boolean useInitializationFile) {
        List<File> pythonPath = PythonModuleParser.this.getPythonPath();
        LOGGER.info("PYTHONPATH is: " + pythonPath);

        // If there is a PYTHONPATH specified.
        if (pythonPath != null && !pythonPath.isEmpty()) {
          // Adjust the module name per the PYTHONPATH.
          Optional<SourceModule> localModule = getLocalModule(moduleName);

          for (File pathEntry : pythonPath) {
            Path modulePath = getPath(localModule);
            LOGGER.finer("Found path: " + modulePath);

            if (modulePath.startsWith(pathEntry.toPath())) {
              // Found it.
              Path scriptRelativePath = pathEntry.toPath().relativize(modulePath);
              LOGGER.finer("Relativized path is: " + scriptRelativePath);

              // Remove the file extension if it exists.
              moduleName = scriptRelativePath.toString().replaceFirst("\\.py$", "");

              if (useInitializationFile)
                // Use the beginning segment initialization file.
                moduleName = moduleName.split("/")[0] + "/" + MODULE_INITIALIZATION_ENTITY_NAME;

              LOGGER.fine("Using module name: " + moduleName);
              break;
            }
          }
        }

        return moduleName;
      }

      /**
       * Given a relative import, e.g., ".", "..", ".P", "..P", where "P" represents a package,
       * subpackage, or module, returns the corresponding package, subpackage, or module's name
       * relative to the PYTHONPATH entry holding the importer, e.g. {@code pkg/layers/conv/dense}
       * for {@code from .conv.dense import ...} in {@code pkg/layers/__init__.py}.
       *
       * <p>The name is resolved against the importer's own package (<a
       * href="https://github.com/wala/ML/issues/168">wala/ML#168</a>): the first dot is the
       * importer's directory and each further dot its parent. Resolving to the trailing components
       * alone, {@code dense}, left the module to a lookup by file name among every in-scope script
       * ending in it, so a project with two packages each holding a {@code conv/dense.py} bound the
       * import by the hash order of the scripts' absolute paths. An importer outside every
       * PYTHONPATH entry keeps that trailing-components name, which is all it can have.
       *
       * <p>The importer's path is made absolute, as each entry's is, before the two are compared
       * (<a href="https://github.com/wala/ML/issues/1545">wala/ML#1545</a>). The file part of a jar
       * URL, {@code file:/.../x.jar!/pkg/layers/__init__.py}, reads as a relative path, so a script
       * read from a jar was otherwise never found under its entry and took the trailing-components
       * name.
       *
       * @param importName The relative package, subpackage, or module to resolve.
       * @return The actual corresponding package, subpackage, or module name.
       */
      private String resolveRelativeImport(String importName) {
        assert importName.startsWith(".") : "Relative import must start with a period.";

        // The leading dots, however the module names spelling them were joined, then the rest.
        int dots = 0;
        int i = 0;
        for (; i < importName.length(); i++) {
          char c = importName.charAt(i);
          if (c == '.') dots++;
          else if (c != '/') break;
        }
        String rest = importName.substring(i);

        Path importer =
            Path.of(PythonModuleParser.this.getParsedURL().getFile()).toAbsolutePath().normalize();
        Path base = importer.getParent();
        for (int up = 1; up < dots && base != null; up++) base = base.getParent();

        if (base != null) {
          Path target = rest.isEmpty() ? base : base.resolve(rest).normalize();
          List<File> pythonPath = PythonModuleParser.this.getPythonPath();
          if (pythonPath != null)
            for (File entry : pythonPath) {
              Path root = entry.toPath().toAbsolutePath().normalize();
              if (target.startsWith(root) && !target.equals(root)) {
                String resolved = root.relativize(target).toString();
                LOGGER.fine(
                    () ->
                        "Resolved relative import: "
                            + importName
                            + " against the importer's package to: "
                            + resolved
                            + " (wala/ML#168).");
                return resolved;
              }
            }
        }

        return resolveRelativeImportByTrailingComponents(importName);
      }

      /**
       * The trailing-components reading of a relative import, for an importer outside every
       * PYTHONPATH entry; see {@link #resolveRelativeImport(String)}.
       *
       * @param importName The relative package, subpackage, or module to resolve.
       * @return The trailing components of the resolved name.
       */
      private String resolveRelativeImportByTrailingComponents(String importName) {
        // Replace path separators for dots except for the last one. We'll use this to resolve the
        // import.
        importName = importName.replaceAll("\\./\\B", ".");

        URL url = PythonModuleParser.this.getParsedURL();
        String file = url.getFile();
        Path path = Path.of(file);
        Path resolvedSibling = path.resolveSibling(importName);
        Path normalizedPath = resolvedSibling.normalize();

        // Replace the dots with the actual (sub)packages.
        int numBeginningDots = getNumberOfBeginningDots(importName);

        Path subpath =
            normalizedPath.subpath(
                normalizedPath.getNameCount() - numBeginningDots, normalizedPath.getNameCount());

        return subpath.toString();
      }

      private static int getNumberOfBeginningDots(String string) {
        int ret = 0;

        for (int i = 0; i < string.length(); i++) {
          char character = string.charAt(i);

          if (character == '.') ++ret;
          else break;
        }

        return ret;
      }
    };
  }

  public PythonModuleParser(
      SourceModule fileName,
      CAstTypeDictionaryImpl<String> types,
      List<Module> allModules,
      List<File> pythonPath) {
    super(types, pythonPath);
    this.fileName = fileName;
    allModules.forEach(
        m -> {
          m.getEntries()
              .forEachRemaining(
                  new Consumer<ModuleEntry>() {
                    @Override
                    public void accept(ModuleEntry f) {
                      if (f.isModuleFile()) {
                        f.asModule()
                            .getEntries()
                            .forEachRemaining(
                                sm -> {
                                  accept(sm);
                                });
                      } else {
                        SourceModule sourceModule = (SourceModule) f;
                        String scriptName = scriptName(sourceModule);
                        LOGGER.fine(() -> "**CLS: " + scriptName);
                        localModules.add(sourceModule);
                      }
                    }
                  });
        });
  }

  @Override
  protected String scriptName() {
    return scriptName(fileName);
  }

  private static String scriptName(SourceModule fileName) {
    if (fileName instanceof FileModule) {
      return fileName.getClassName();
    } else {
      return fileName.getName();
    }
  }

  public static void main(String[] args) throws Exception {
    URL url = new URI(args[0]).toURL();
    List<File> pythonPath = Util.getPathFiles(args[1]);

    PythonParser<ModuleEntry> p =
        new PythonModuleParser(
            new SourceURLModule(url),
            new CAstTypeDictionaryImpl<String>(),
            Collections.singletonList(new SourceURLModule(url)),
            pythonPath);
    CAstEntity script = p.translateToCAst();
    System.err.println(script);
    System.err.println(CAstPrinter.print(script.getAST()));
  }

  @Override
  protected Reader getReader() throws IOException {
    return new InputStreamReader(fileName.getInputStream());
  }

  /**
   * Returns the {@link Path} corresponding to the given {@link SourceModule}. If a {@link
   * SourceModule} is not supplied, an {@link IllegalStateException} is thrown.
   *
   * @param module The {@link SourceModule} for which to extract a {@link Path}.
   * @return The {@link Path} corresponding to the given {@link SourceModule}.
   * @throws IllegalStateException If the given {@link SourceModule} is not present.
   */
  private static Path getPath(Optional<SourceModule> module) {
    return module
        .map(SourceModule::getURL)
        .map(URL::getFile)
        .map(Path::of)
        .orElseThrow(IllegalStateException::new);
  }

  /**
   * Get the {@link Path} of the parsed {@link SourceModule}.
   *
   * @see getPath(Optional<SourceModule>)
   * @return The {@link Path} corresponding to the parsed {@link SourceModule}.
   */
  @SuppressWarnings("unused")
  private Path getPath() {
    return getPath(Optional.of(this.fileName));
  }

  /**
   * Ranks a local module by the PYTHONPATH entry that holds it at the given name, as Python finds a
   * module by searching the entries in order.
   *
   * @param module The local module.
   * @param moduleFileName The module's name as a relative file path, e.g. {@code conv/dense.py}.
   * @param pythonPath The PYTHONPATH entries, in order, or {@code null}.
   * @return The index of the first entry {@code E} such that the module is {@code
   *     E/moduleFileName}, or the number of entries if there is none.
   */
  private static int entryRank(SourceModule module, String moduleFileName, List<File> pythonPath) {
    if (pythonPath == null) return 0;
    URL url = module.getURL();
    if (url != null) {
      Path path = Path.of(url.getFile()).toAbsolutePath().normalize();
      for (int i = 0; i < pythonPath.size(); i++) {
        Path entry = pythonPath.get(i).toPath().toAbsolutePath().normalize();
        if (path.equals(entry.resolve(moduleFileName).normalize())) return i;
      }
    }
    return pythonPath.size();
  }

  private boolean isLocalModule(String moduleName) {
    boolean ret = this.getLocalModule(moduleName).isPresent();
    LOGGER.finer("Module: " + moduleName + (ret ? " is" : " isn't") + " local.");
    return ret;
  }

  /**
   * Gets the local Python {@link SourceModule} represented by the given {@link String}.
   *
   * @param moduleName The name of the local Python module as a {@link String}.
   * @return The corresponding {@link SourceModule}.
   */
  private Optional<SourceModule> getLocalModule(String moduleName) {
    // A map of paths to known local modules.
    Map<String, SourceModule> pathToLocalModule = new HashMap<>();

    for (SourceModule module : this.localModules) {
      String scriptName = scriptName(module);
      pathToLocalModule.put(scriptName, module);
    }

    // first, check the current directory, i.e., the directory where the import statement is
    // executed. If the module is found here, the search stops.
    String scriptName = scriptName();
    String scriptDirectory = scriptName.substring(0, scriptName.lastIndexOf('/') + 1);
    String moduleFileName = moduleName + "." + PYTHON_FILE_EXTENSION;
    String modulePath = scriptDirectory + moduleFileName;
    SourceModule module = pathToLocalModule.get(modulePath);

    if (module != null) return Optional.of(module);

    // otherwise, go through the local modules. NOTE: Should instead traverse PYTHONPATH here per
    // https://g.co/gemini/share/310ca39fbd43. However, the problem is that the local modules may
    // not be on disk. As such, this is our best approximation.
    //
    // A candidate matches at a path-component boundary, so `dense.py` does not name
    // `superdense.py`. Among several, the choice is Python's: the candidate an earlier PYTHONPATH
    // entry holds at the module's own name, as `E/conv/dense.py` for `conv.dense` and entry `E`.
    // Candidates no entry holds that way are ranked after, in sorted order rather than the order a
    // hash map yields, so the choice does not depend on the absolute paths the project is checked
    // out under (wala/ML#168). A relative import never reaches this choice: it is resolved against
    // the importer's package to a path no other script ends with.
    String suffix = "/" + moduleFileName;
    List<File> pythonPath = this.getPythonPath();
    Map<String, Integer> entryRank = new HashMap<>();
    for (String p : pathToLocalModule.keySet())
      if (p.equals(moduleFileName) || p.endsWith(suffix))
        entryRank.put(p, entryRank(pathToLocalModule.get(p), moduleFileName, pythonPath));
    List<String> candidates =
        entryRank.keySet().stream()
            .sorted(
                Comparator.comparing((String p) -> entryRank.get(p))
                    .thenComparing(Comparator.naturalOrder()))
            .collect(Collectors.toList());
    if (candidates.size() > 1)
      LOGGER.fine(
          () ->
              "Module: "
                  + moduleName
                  + " names several local modules: "
                  + candidates
                  + "; using the first (wala/ML#168).");
    return candidates.stream().findFirst().map(pathToLocalModule::get);
  }
}
