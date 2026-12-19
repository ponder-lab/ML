package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.junit.Assert.assertTrue;

import com.ibm.wala.cast.python.loader.IPythonClass;
import com.ibm.wala.cast.python.ml.types.TensorType;
import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a program class subclassing a built-in Keras layer is a Keras layer in the class
 * hierarchy (wala/ML#1098): its superclass chain reaches {@code Ltensorflow/keras/layers/Layer}
 * through the built-in layer. Before, the built-in layer summaries declared no superclass, so they
 * had no class shell, the program class's base did not resolve, and its superclass was {@code
 * object}.
 */
public class TestBuiltinLayerSubclass extends AbstractTensorTest {

  private static final String FILE = "tf2_test_builtin_layer_subclass.py";

  /** The Keras layer base class. */
  private static final String LAYER = "Ltensorflow/keras/layers/Layer";

  /** A subclass of {@code BatchNormalization} that overrides {@code call}. */
  @Test
  public void testBatchNormalizationSubclass()
      throws ClassHierarchyException, CancelException, IOException {
    List<String> chain = this.superclassChain("BatchNormalization");
    assertTrue("The chain reaches Layer: " + chain, chain.contains(LAYER));
  }

  /** A subclass of {@code Dense} that adds nothing. */
  @Test
  public void testDenseSubclass() throws ClassHierarchyException, CancelException, IOException {
    List<String> chain = this.superclassChain("D");
    assertTrue("The chain reaches Layer: " + chain, chain.contains(LAYER));
  }

  /**
   * The declared bases of a subclass of {@code BatchNormalization}, walked transitively through
   * each base's own declared bases, reach {@code Layer}: the walk a client makes over {@link
   * IPythonClass#getBaseTypeNames()} to recognize a Keras layer.
   */
  @Test
  public void testBatchNormalizationSubclassBases()
      throws ClassHierarchyException, CancelException, IOException {
    Set<String> bases = declaredBaseClosure(this.classHierarchy(FILE), FILE, "BatchNormalization");
    assertTrue("The bases reach Layer: " + bases, bases.contains(LAYER));
  }

  /** As {@link #testBatchNormalizationSubclassBases()}, for a subclass of {@code Dense}. */
  @Test
  public void testDenseSubclassBases()
      throws ClassHierarchyException, CancelException, IOException {
    Set<String> bases = declaredBaseClosure(this.classHierarchy(FILE), FILE, "D");
    assertTrue("The bases reach Layer: " + bases, bases.contains(LAYER));
  }

  /**
   * A subclass of {@code Dense} that overrides {@code call}: its instances run the override, so the
   * override's input is the tensor the instance is called with. The override's {@code
   * super().call(inputs)} resolves to {@code Dense}'s {@code call} through the built-in layer's
   * class shell (wala/ML#1098), and that {@code call} is typed as {@code Dense}'s {@code __call__}
   * (wala/ML#1108), so the override's tensors are its input, the {@code super().call} result and
   * the product of that result with {@code 2.0}.
   */
  @Test
  public void testDenseSubclassOverride()
      throws ClassHierarchyException, CancelException, IOException {
    test(FILE, "Scaled.call", 1, 3, Map.of(3, Set.of(TensorType.of(FLOAT_32, 2, 3))));
  }

  /**
   * The names of a program class of the fixture and its superclasses, nearest first.
   *
   * @param name The program class's name in the fixture.
   * @return The class names along the superclass chain.
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  private List<String> superclassChain(String name)
      throws ClassHierarchyException, CancelException, IOException {
    List<String> ret = new ArrayList<>();
    for (IClass c = programClass(this.classHierarchy(FILE), FILE, name);
        c != null;
        c = c.getSuperclass()) ret.add(c.getName().toString());
    return ret;
  }
}
