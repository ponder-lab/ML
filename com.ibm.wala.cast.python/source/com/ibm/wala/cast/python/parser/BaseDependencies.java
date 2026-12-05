package com.ibm.wala.cast.python.parser;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.function.BiFunction;

/**
 * The modules each script's classes take their bases from, recorded by the parser at parse time and
 * read by the loader before translation, so that a base's module is translated before the module of
 * the class that extends it (wala/ML#944). Keyed by the type dictionary the parsers of one analysis
 * share, so concurrent analyses do not see each other's edges.
 *
 * <p>A dependency is a dotted module path as the import binding spells it (for example {@code
 * pkg.mod} for {@code from pkg.mod import Base; class X(Base)}, or every wildcard source of the
 * module for a bare base name no explicit binding covers). The loader resolves it against the
 * script names in scope by path suffix, the same match the importer uses.
 *
 * <p>A base an import binding names is also recorded as its qualified class name, {@code pkg.Base},
 * which the loader resolves to the script that defines the class, through any package re-exports,
 * once every module is parsed (wala/ML#1400). A package that re-exports the base is not where the
 * base is defined, and ordering by it can leave the defining module after the subclass's module
 * when the package and that module import each other.
 */
public final class BaseDependencies {

  private static final Map<Object, Map<String, Set<String>>> DEPENDENCIES =
      Collections.synchronizedMap(new WeakHashMap<>());

  private static final Map<Object, Map<String, Set<String>>> CLASSES =
      Collections.synchronizedMap(new WeakHashMap<>());

  /**
   * Finds the script that defines a qualified class in an analysis, given the analysis's type
   * dictionary. One function for every analysis, taking the dictionary as an argument: a function
   * kept per dictionary in a weak map would hold its own key and keep every analysis alive.
   */
  private static volatile BiFunction<Object, String, String> resolver;

  private BaseDependencies() {}

  /**
   * Records that the given script has a class whose base is the given qualified class
   * (wala/ML#1400).
   *
   * @param key The analysis's shared type dictionary.
   * @param script The script name, as the parser spells it.
   * @param qualifiedClass The dotted module path and class name the base is bound to.
   */
  public static void noteClass(Object key, String script, String qualifiedClass) {
    CLASSES
        .computeIfAbsent(key, k -> Collections.synchronizedMap(new LinkedHashMap<>()))
        .computeIfAbsent(script, k -> Collections.synchronizedSet(new LinkedHashSet<>()))
        .add(qualifiedClass);
  }

  /**
   * Returns the qualified base classes recorded for every script of the given analysis.
   *
   * @param key The analysis's shared type dictionary.
   * @return Script name to the qualified classes its classes take as bases; empty if none.
   */
  public static Map<String, Set<String>> getClasses(Object key) {
    Map<String, Set<String>> m = CLASSES.get(key);
    return m == null ? Collections.emptyMap() : m;
  }

  /**
   * Sets how an analysis finds the script that defines a qualified class, following re-exports. The
   * parser sets it, since it holds every module's classes and import bindings.
   *
   * @param resolver From an analysis's type dictionary and a qualified class name to the script
   *     defining the class, or {@code null}.
   */
  public static void setResolver(BiFunction<Object, String, String> resolver) {
    BaseDependencies.resolver = resolver;
  }

  /**
   * Finds the script that defines a qualified class in the given analysis.
   *
   * @param key The analysis's shared type dictionary.
   * @param qualifiedClass The dotted module path and class name.
   * @return The defining script, as the parser spells it, or {@code null} where no script in scope
   *     defines it or no resolver is set.
   */
  public static String resolve(Object key, String qualifiedClass) {
    BiFunction<Object, String, String> r = resolver;
    return r == null ? null : r.apply(key, qualifiedClass);
  }

  /**
   * Records that the given script has a class whose base comes from the given module.
   *
   * @param key The analysis's shared type dictionary.
   * @param script The script name, as the parser spells it.
   * @param module The dotted module path the base is bound to.
   */
  public static void note(Object key, String script, String module) {
    DEPENDENCIES
        .computeIfAbsent(key, k -> Collections.synchronizedMap(new LinkedHashMap<>()))
        .computeIfAbsent(script, k -> Collections.synchronizedSet(new LinkedHashSet<>()))
        .add(module);
  }

  /**
   * Returns the recorded dependencies of every script of the given analysis.
   *
   * @param key The analysis's shared type dictionary.
   * @return Script name to the dotted module paths its classes take bases from; empty if none.
   */
  public static Map<String, Set<String>> get(Object key) {
    Map<String, Set<String>> m = DEPENDENCIES.get(key);
    return m == null ? Collections.emptyMap() : m;
  }
}
