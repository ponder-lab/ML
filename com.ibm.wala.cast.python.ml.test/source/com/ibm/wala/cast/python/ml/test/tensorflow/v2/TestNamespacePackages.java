package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * A submodule of a package with no {@code __init__.py}, an implicit namespace package, is imported
 * through the package as Python 3 imports it (<a
 * href="https://github.com/wala/ML/issues/1177">wala/ML#1177</a>). The import of such a package
 * bound nothing, so every submodule read through it was empty and a call through one reached no
 * callee.
 */
public class TestNamespacePackages extends AbstractTensorTest {

  private static final String[] FILES = {
    "namespace_package_proj/N/B.py",
    "namespace_package_proj/N/D/E.py",
    "namespace_package_proj/N/P/__init__.py",
    "namespace_package_proj/N/P/Q.py",
    "namespace_package_proj/A.py"
  };

  private static final String PROJECT = "namespace_package_proj";

  /** A module imported from the namespace package, {@code from N import B}. */
  @Test
  public void testFromImport() throws ClassHierarchyException, CancelException, IOException {
    test(FILES, "N/B.py", "f", PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /** A module of a namespace package nested in another, {@code import N.D.E}. */
  @Test
  public void testNestedNamespacePackage()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILES, "N/D/E.py", "g", PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /** A module of a regular package inside the namespace package, {@code from N.P import Q}. */
  @Test
  public void testRegularPackageInside()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILES, "N/P/Q.py", "h", PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * A loss constructed through {@code from custom import callback} and given to {@code compile}
   * receives the labels and the predictions where the model's training step calls {@code
   * self.loss}.
   */
  @Test
  public void testLossThroughNamespacePackage()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        new String[] {
          "namespace_loss_proj/custom/callback.py",
          "namespace_loss_proj/model.py",
          "namespace_loss_proj/main.py"
        },
        "custom/callback.py",
        "TransformerLoss.call",
        "namespace_loss_proj",
        2,
        3,
        Map.of(3, Set.of(TENSOR_4_INT64), 4, Set.of(TENSOR_4_3_FLOAT32)));
  }

  private static final String[] SHADOW_FILES = {
    "namespace_shadow_proj/tensorflow/example.py", "namespace_shadow_proj/main.py"
  };

  /**
   * A project directory named like a library a summary models, without an {@code __init__.py},
   * leaves {@code from tensorflow import ones} the library's, as Python's path finder does.
   */
  @Test
  public void testModeledLibraryNotShadowed()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        SHADOW_FILES,
        "main.py",
        "consume",
        "namespace_shadow_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /** The same, for {@code import tensorflow as tf} and {@code tf.ones}. */
  @Test
  public void testModeledLibraryAttributeNotShadowed()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        SHADOW_FILES,
        "main.py",
        "consume_attribute",
        "namespace_shadow_proj",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * The project's scripts, among which {@code layers/utils.py} and {@code layers/regular.py} have
   * the file names of the namespace package {@code utils} and the regular package {@code regular}
   * (<a href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  private static final String[] SUFFIX_FILES = {
    "namespace_suffix_proj/utils/featurizers.py",
    "namespace_suffix_proj/regular/__init__.py",
    "namespace_suffix_proj/regular/ops.py",
    "namespace_suffix_proj/layers/utils.py",
    "namespace_suffix_proj/layers/regular.py",
    "namespace_suffix_proj/main.py"
  };

  private static final String SUFFIX_PROJECT = "namespace_suffix_proj";

  /**
   * A function-local {@code from utils.featurizers import make} reads the namespace package {@code
   * utils}, not the global of a script named {@code utils.py}, which {@code layers/utils.py} only
   * resembles (<a href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  @Test
  public void testLocalImportBesideSameNamedScript()
      throws ClassHierarchyException, CancelException, IOException {
    test(SUFFIX_FILES, "main.py", "f", SUFFIX_PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * The same for a function-local {@code import utils.featurizers} (<a
   * href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>). The import now reads the
   * namespace package, but it binds the module {@code utils.featurizers} to the local name, while
   * {@code utils.featurizers.make()} reads the global {@code utils}, so the call reaches nothing.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1140; the call reads {@code (1, 2)} once {@code
   * import a.b} binds {@code a}.
   */
  @Test(expected = AssertionError.class)
  public void testLocalPlainImportBesideSameNamedScript()
      throws ClassHierarchyException, CancelException, IOException {
    test(SUFFIX_FILES, "main.py", "g", SUFFIX_PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }

  /**
   * A comparison against a number an object imported that way holds is a tensor of the other
   * operand's shape: the number reaches the comparison, which can then read it as a scalar (<a
   * href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  @Test
  public void testComparisonWithImportedNumber()
      throws ClassHierarchyException, CancelException, IOException {
    test(
        SUFFIX_FILES,
        "main.py",
        "h",
        SUFFIX_PROJECT,
        1,
        1,
        Map.of(2, Set.of(TensorType.of(BOOL, 1, 105))));
  }

  /**
   * A regular package, {@code regular/__init__.py}, is still what {@code from regular.ops import
   * make} reads beside a script named {@code layers/regular.py}, as Python takes a regular package
   * before a namespace one (<a href="https://github.com/wala/ML/issues/1386">wala/ML#1386</a>).
   */
  @Test
  public void testRegularPackageBesideSameNamedScript()
      throws ClassHierarchyException, CancelException, IOException {
    test(SUFFIX_FILES, "main.py", "k", SUFFIX_PROJECT, 1, 1, Map.of(2, Set.of(TENSOR_1_2_FLOAT32)));
  }
}
