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
package com.ibm.wala.cast.python.types;

import static com.ibm.wala.cast.python.util.Util.CLASS_METHOD_ANNOTATION_NAME;
import static com.ibm.wala.cast.python.util.Util.PROPERTY_ANNOTATION_NAME;
import static com.ibm.wala.cast.python.util.Util.STATIC_METHOD_ANNOTATION_NAME;

import com.ibm.wala.cast.tree.CAstType;
import com.ibm.wala.cast.types.AstTypeReference;
import com.ibm.wala.core.util.strings.Atom;
import com.ibm.wala.types.ClassLoaderReference;
import com.ibm.wala.types.TypeName;
import com.ibm.wala.types.TypeReference;
import java.util.Collection;
import java.util.HashSet;

public class PythonTypes extends AstTypeReference {

  public static final String pythonNameStr = "Python";

  public static final String pythonLoaderNameStr = "PythonLoader";

  /** The name of the type used for CAst dynamic annotations (decorators). */
  private static final String DYNAMIC_ANNOTATION_TYPE_NAME = "DYNAMIC_ANNOTATION";

  /**
   * The method name that is used for Python callables.
   *
   * @see <a href="https://docs.python.org/3/reference/datamodel.html#class-instances">Python
   *     documentation</a>.
   */
  public static final String CALLABLE_METHOD_NAME = "__call__";

  /**
   * The method name that is used for tf.keras.Models callables. This is a workaround for
   * https://github.com/wala/ML/issues/106.
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/Model#call">TensorFlow
   *     documentation</a>.
   */
  public static final String CALLABLE_METHOD_NAME_FOR_KERAS_MODELS = "call";

  /**
   * The method name of the Keras lazy-build hook: {@code Layer.__call__} invokes {@code
   * self.build(input_shape)} before the first {@link #CALLABLE_METHOD_NAME_FOR_KERAS_MODELS call},
   * and user subclasses commonly create their sublayers there (wala/ML#595).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Layer#build">TensorFlow
   *     documentation</a>.
   */
  public static final String KERAS_BUILD_METHOD_NAME = "build";

  /**
   * The name of the first parameter of a Keras layer's {@link
   * #CALLABLE_METHOD_NAME_FOR_KERAS_MODELS call}, the argument whose arrays {@code Layer.__call__}
   * converts to tensors before it runs {@code call} (wala/ML#1428).
   *
   * @see <a
   *     href="https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Layer#__call__">TensorFlow
   *     documentation</a>.
   */
  public static final String KERAS_CALL_INPUT_NAME = "inputs";

  /** The method name that is used for summarized methods . */
  public static final String DO_METHOD_NAME = "do";

  /** The name of Python's instance initializer method. */
  public static final String INIT_METHOD_NAME = "__init__";

  /** The method name used for trampoline methods. */
  public static final String TRAMPOLINE_METHOD_NAME = "trampoline";

  /**
   * The suffix used for synthetic classes that are assigned generated trampolines. By default,
   * synthetic (summarized) classes do not receive trampolines. This suffix is used in the summary
   * to avoid naming conflicts during trampoline generation.
   */
  public static final String ARTIFICIAL_SUFFIX_FOR_TRAMPOLINED_SYNTHETIC_CLASSES = "class";

  /**
   * The name of the synthetic field on a generator function's object that holds every value the
   * generator yields. The front-end translates {@code yield x} as a write of {@code x} into this
   * field of the enclosing function object and adds a {@code return} of that object to the
   * generator's body, so calling a generator function evaluates to an object carrying its yields;
   * the {@code next} builtin and {@code for}-loop value iteration read the yields back out. Mirrors
   * the JEP front-end's modeling (<a href="https://github.com/wala/ML/issues/696">wala/ML#696</a>).
   */
  public static final String GENERATOR_CONTENT_FIELD_NAME = "__content__";

  public static final Atom pythonName = Atom.findOrCreateUnicodeAtom(pythonNameStr);

  public static final Atom pythonLoaderName = Atom.findOrCreateUnicodeAtom(pythonLoaderNameStr);

  public static final ClassLoaderReference pythonLoader =
      new ClassLoaderReference(pythonLoaderName, pythonName, null);

  public static final TypeReference Root = TypeReference.findOrCreate(pythonLoader, rootTypeName);

  public static final TypeReference BaseException =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("LBaseException"));

  public static final TypeReference Exception =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("LException"));

  public static final TypeReference CodeBody =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("LCodeBody"));

  public static final TypeReference lambda =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Llambda"));

  public static final TypeReference filter =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lfilter"));

  public static final TypeReference comprehension =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lcomprehension"));

  public static final TypeReference object =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lobject"));

  public static final TypeReference list =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Llist"));

  public static final TypeReference set =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lset"));

  public static final TypeReference dict =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ldict"));

  /**
   * Python's {@code str}. A value of this type whose value is not a literal points to one
   * type-level instance key, as {@link #PYTHON_INT} does (wala/ML#1232).
   */
  public static final TypeReference string =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lstring"));

  public static final TypeReference tuple =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltuple"));

  /**
   * Python's {@code slice} class, the key a store into a slice, {@code x[i:j] = v}, passes to the
   * subscripted object (wala/ML#1130). It is not the type of the slice builtin, {@link
   * #SLICE_BUILTIN}, whose calls a slice read lowers to.
   */
  public static final TypeReference slice =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lslice"));

  /**
   * Python's {@code int}. A value of this type whose value is not a literal points to one
   * type-level instance key (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>).
   */
  public static final TypeReference PYTHON_INT =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lint"));

  /** Python's {@code float}, keyed as {@link #PYTHON_INT} is. */
  public static final TypeReference PYTHON_FLOAT =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lfloat"));

  /** Python's {@code bool}, a subclass of {@link #PYTHON_INT}, keyed as {@link #PYTHON_INT} is. */
  public static final TypeReference PYTHON_BOOL =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lbool"));

  public static final TypeReference enumerate =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lenumerate"));

  public static final TypeReference ENUMERATE_BUILTIN =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lwala/builtin/enumerate"));

  public static final TypeReference ITER_BUILTIN =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lwala/builtin/iter"));

  /** The {@code reversed} builtin (wala/ML#1099). */
  public static final TypeReference REVERSED_BUILTIN =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lwala/builtin/reversed"));

  public static final TypeReference NEXT_BUILTIN =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lwala/builtin/next"));

  /**
   * The synthetic type of the Python {@code slice} builtin allocation. A multi-dim subscript {@code
   * x[d0, d1, ...]} lowers to {@code slice(x, d0, d1, ...)} where each {@code :}-style dimension is
   * a {@code slice(lower, upper, step)} object of this type (see {@code PythonParser.visitSlice}).
   */
  public static final TypeReference SLICE_BUILTIN =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lwala/builtin/slice"));

  public static final TypeReference trampoline =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Ltrampoline"));

  public static final TypeReference superfun =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lsuperfun"));

  /** https://docs.python.org/3/library/stdtypes.html#typeiter. */
  public static final TypeReference iterator =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Literator"));

  /** The object {@code open} returns: a text file whose reads yield strings. */
  public static final TypeReference file =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lfile"));

  /**
   * The class of the constant key a materialized {@code @click.option} default binds to its
   * parameter (wala/ML#971). It is a class of its own, under {@code Root} like every non-string
   * constant, so the key is distinct from the same value's ordinary constant key: a click default
   * is the value of ONE invocation, the one that passes no option, not the only binding the program
   * admits, and a comparison fold must not decide a guard from it. Shape and dtype readers, which
   * take the value of any constant key, read it as they read a Python default.
   */
  public static final TypeReference clickDefault =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lclick_default"));

  /**
   * The class of a string-valued {@code @click.option} default's constant key (wala/ML#971): a
   * subclass of {@code string}, so a method call on the option ({@code opt.split(",")}) still
   * dispatches through the hierarchy.
   */
  public static final TypeReference clickDefaultString =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lclick_default_string"));

  /**
   * The class of the key that stands for a value the analysis does not see, beside the default of a
   * {@code pop} or {@code get} on a dictionary the analysis doesn't allocate, such as a parsed
   * configuration (wala/ML#1339). The value may be of any type, so the class is under {@code Root}
   * and no fold decides a type or a value from it: a reader that meets it reads the value as
   * unresolved, beside the default.
   */
  public static final TypeReference unknownValue =
      TypeReference.findOrCreate(pythonLoader, TypeName.findOrCreate("Lunknown_value"));

  /** https://docs.python.org/3/library/functions.html#staticmethod. */
  public static final TypeReference STATIC_METHOD =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("L" + STATIC_METHOD_ANNOTATION_NAME));

  /** https://docs.python.org/3/library/functions.html#classmethod. */
  public static final TypeReference CLASS_METHOD =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("L" + CLASS_METHOD_ANNOTATION_NAME));

  /**
   * https://docs.python.org/3/library/functions.html#property. The annotation a method class
   * carries when the method is declared with {@code @property} (wala/ML#993).
   */
  public static final TypeReference PROPERTY =
      TypeReference.findOrCreate(
          pythonLoader, TypeName.findOrCreate("L" + PROPERTY_ANNOTATION_NAME));

  /**
   * Sentinel constant used as the {@code CAstNode} value for Python's ellipsis literal ({@code
   * ...}). Emitted by the parser's {@code visitEllipsis} so that downstream analyses can
   * distinguish ellipsis from other {@code null}-valued subscript components (notably {@code
   * None}). See wala/ML#356 for the motivating GAN-tutorial subscript case.
   */
  public static final String ELLIPSIS = "<python:Ellipsis>";

  /** A {@link CAstType} representing a dynamic annotation (decorator). */
  public static final CAstType CAST_DYNAMIC_ANNOTATION =
      new CAstType() {
        @Override
        public String getName() {
          return DYNAMIC_ANNOTATION_TYPE_NAME;
        }

        @Override
        public Collection<CAstType> getSupertypes() {
          return new HashSet<>();
        }
      };

  /**
   * Whether a type is one of the built-in containers whose instances the analysis models as holding
   * elements: {@link #list}, {@link #tuple}, {@link #set}, {@link #dict} and {@link #enumerate}.
   * This is the one authority on what a container is, so that a client deciding by type whether a
   * value holds elements agrees with the analysis rather than keeping its own list.
   *
   * @param type The type.
   * @return {@code true} iff {@code type} is a built-in container type.
   * @see #isSequence(TypeReference)
   */
  public static boolean isContainer(TypeReference type) {
    return isSequence(type) || set.equals(type) || dict.equals(type) || enumerate.equals(type);
  }

  /**
   * Whether a type is a built-in container whose elements are indexed by position: {@link #list}
   * and {@link #tuple}. A {@link #set}, a {@link #dict} and an {@link #enumerate} object are
   * containers, but not sequences.
   *
   * @param type The type.
   * @return {@code true} iff {@code type} is {@link #list} or {@link #tuple}.
   * @see #isContainer(TypeReference)
   */
  public static boolean isSequence(TypeReference type) {
    return list.equals(type) || tuple.equals(type);
  }

  /**
   * Whether a type is one of the Python scalar types whose values of unknown value share one
   * type-level instance key: {@link #PYTHON_INT}, {@link #PYTHON_FLOAT} and {@link #PYTHON_BOOL}
   * (<a href="https://github.com/wala/ML/issues/1148">wala/ML#1148</a>), and {@link #string} (<a
   * href="https://github.com/wala/ML/issues/1232">wala/ML#1232</a>). Such a key says that the value
   * is a Python scalar, so it is evidence that the value is not a tensor.
   *
   * @param type The type.
   * @return {@code true} iff {@code type} is {@link #PYTHON_INT}, {@link #PYTHON_FLOAT}, {@link
   *     #PYTHON_BOOL} or {@link #string}.
   */
  public static boolean isScalar(TypeReference type) {
    return isNumeric(type) || string.equals(type);
  }

  /**
   * Whether a type is one of the numeric Python scalar types, the {@link #isScalar} types other
   * than {@link #string}: a {@code bool} counts as a number, as it does in arithmetic.
   *
   * @param type The type.
   * @return {@code true} iff {@code type} is {@link #PYTHON_INT}, {@link #PYTHON_FLOAT} or {@link
   *     #PYTHON_BOOL}.
   */
  public static boolean isNumeric(TypeReference type) {
    return PYTHON_INT.equals(type) || PYTHON_FLOAT.equals(type) || PYTHON_BOOL.equals(type);
  }

  protected PythonTypes() {}
}
