package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static com.ibm.wala.cast.python.types.PythonTypes.pythonLoader;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.ibm.wala.classLoader.IClass;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.ipa.cha.IClassHierarchy;
import com.ibm.wala.types.TypeReference;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a program class whose base is a {@code CompositeTensor} class records that base in the
 * class hierarchy, however the base is spelled (wala/ML#1524). A {@code tf.function} method binds
 * per instance on an ordinary class but shares one trace cache across the instances of a {@code
 * CompositeTensor} class, so a client tells the two apart by the bases.
 */
public class TestCompositeTensorBases extends AbstractTensorTest {

  private static final String FILE = "tf2_test_composite_tensor_bases.py";

  /** The base class of TensorFlow's composite tensors. */
  private static final String COMPOSITE_TENSOR =
      "Ltensorflow/python/framework/composite_tensor/CompositeTensor";

  /** The extension type base class. */
  private static final String EXTENSION_TYPE = "Ltensorflow/experimental/ExtensionType";

  /** The name of the {@code tf.data.Iterator} class. */
  private static final String ITERATOR = "Ltensorflow/data/Iterator";

  /** The batchable extension type base class. */
  private static final String BATCHABLE_EXTENSION_TYPE =
      "Ltensorflow/experimental/BatchableExtensionType";

  /** A base spelled {@code tf.experimental.ExtensionType}, which no longer goes unresolved. */
  @Test
  public void testExtensionType() throws ClassHierarchyException, CancelException, IOException {
    IClassHierarchy cha = this.classHierarchy(FILE);
    assertReaches(cha, "Wrapped", EXTENSION_TYPE, COMPOSITE_TENSOR);
    assertEquals(Set.of(), programClass(cha, FILE, "Wrapped").getUnresolvedBaseNames());
  }

  /** A base spelled {@code tf.experimental.BatchableExtensionType}, a kind of extension type. */
  @Test
  public void testBatchableExtensionType()
      throws ClassHierarchyException, CancelException, IOException {
    assertReaches(
        this.classHierarchy(FILE),
        "Batched",
        BATCHABLE_EXTENSION_TYPE,
        EXTENSION_TYPE,
        COMPOSITE_TENSOR);
  }

  /** The bases spelled through the private module {@code extension_type}. */
  @Test
  public void testPrivateExtensionType()
      throws ClassHierarchyException, CancelException, IOException {
    IClassHierarchy cha = this.classHierarchy(FILE);
    assertReaches(cha, "PrivateWrapped", EXTENSION_TYPE, COMPOSITE_TENSOR);
    assertReaches(
        cha, "PrivateBatched", BATCHABLE_EXTENSION_TYPE, EXTENSION_TYPE, COMPOSITE_TENSOR);
  }

  /** A base spelled through the module {@code composite_tensor} that defines it. */
  @Test
  public void testCompositeTensor() throws ClassHierarchyException, CancelException, IOException {
    assertReaches(this.classHierarchy(FILE), "Composite", COMPOSITE_TENSOR);
  }

  /** The bases spelled {@code tf.SparseTensor} and {@code tf.sparse.SparseTensor}. */
  @Test
  public void testSparseTensor() throws ClassHierarchyException, CancelException, IOException {
    IClassHierarchy cha = this.classHierarchy(FILE);
    assertReaches(cha, "Sparse", COMPOSITE_TENSOR);
    assertReaches(cha, "SparseSpelled", COMPOSITE_TENSOR);
  }

  /** A base spelled {@code tf.data.Dataset}. */
  @Test
  public void testDataset() throws ClassHierarchyException, CancelException, IOException {
    assertReaches(this.classHierarchy(FILE), "Data", COMPOSITE_TENSOR);
  }

  /** A base spelled {@code tf.RaggedTensor}. */
  @Test
  public void testRaggedTensor() throws ClassHierarchyException, CancelException, IOException {
    assertReaches(this.classHierarchy(FILE), "Ragged", COMPOSITE_TENSOR);
  }

  /** A base spelled {@code tf.data.Iterator}. */
  @Test
  public void testIterator() throws ClassHierarchyException, CancelException, IOException {
    assertReaches(this.classHierarchy(FILE), "DataIterator", ITERATOR, COMPOSITE_TENSOR);
  }

  /** The iterator a dataset's {@code __iter__} returns is a {@code tf.data.Iterator}. */
  @Test
  public void testDatasetIterator() throws ClassHierarchyException, CancelException, IOException {
    IClassHierarchy cha = this.classHierarchy(FILE);
    Set<String> superclasses = new HashSet<>();
    for (IClass c =
            cha.lookupClass(TypeReference.findOrCreate(pythonLoader, "Ltensorflow/data/iterator"));
        c != null;
        c = c.getSuperclass()) superclasses.add(c.getName().toString());
    assertTrue(
        superclasses.toString(), superclasses.containsAll(Set.of(ITERATOR, COMPOSITE_TENSOR)));
  }

  /** A base spelled {@code tf.linalg.LinearOperator}. */
  @Test
  public void testLinearOperator() throws ClassHierarchyException, CancelException, IOException {
    assertReaches(this.classHierarchy(FILE), "Operator", COMPOSITE_TENSOR);
  }

  /** A Keras layer and a class with no base are no composite tensors. */
  @Test
  public void testNotCompositeTensor()
      throws ClassHierarchyException, CancelException, IOException {
    IClassHierarchy cha = this.classHierarchy(FILE);
    for (String name : List.of("KerasLayer", "Plain")) {
      Set<String> bases = declaredBaseClosure(cha, FILE, name);
      assertFalse(
          name + "'s bases reach no composite tensor: " + bases, bases.contains(COMPOSITE_TENSOR));
    }
  }

  /**
   * Asserts that the declared bases of a program class of the fixture reach classes.
   *
   * @param cha The class hierarchy.
   * @param name The program class's name in the fixture.
   * @param expected The names of the classes its declared bases reach.
   */
  private static void assertReaches(IClassHierarchy cha, String name, String... expected) {
    Set<String> bases = declaredBaseClosure(cha, FILE, name);
    for (String base : expected)
      assertTrue(name + "'s bases reach " + base + ": " + bases, bases.contains(base));
  }
}
