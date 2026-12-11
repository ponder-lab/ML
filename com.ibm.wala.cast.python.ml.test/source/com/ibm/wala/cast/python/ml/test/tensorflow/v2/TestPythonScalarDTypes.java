package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;

import com.ibm.wala.cast.python.ipa.callgraph.PythonSSAPropagationCallGraphBuilder;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.Kind;
import com.ibm.wala.cast.python.ml.client.PythonScalarDTypes.ScalarDType;
import com.ibm.wala.cast.python.ml.client.PythonTensorAnalysisEngine;
import com.ibm.wala.cast.python.ml.types.TensorFlowTypes.DType;
import com.ibm.wala.ipa.callgraph.CGNode;
import com.ibm.wala.ipa.callgraph.CallGraph;
import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.HashSet;
import java.util.Set;
import org.junit.Test;

/**
 * Tests what {@link PythonScalarDTypes#ofValue} reads for a parameter receiving Python scalars: the
 * dtype TensorFlow converts them to (<a
 * href="https://github.com/wala/ML/issues/1459">wala/ML#1459</a>). Each fixture passes its case's
 * values to the parameter {@code x} of a function {@code f}.
 */
public class TestPythonScalarDTypes extends AbstractTensorTest {

  /**
   * Python ints that fit in int32 convert to int32.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testInts() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.scalar(DType.INT32), read("tf2_test_scalar_dtype_ints.py"));
  }

  /**
   * A Python int too large for int32 converts to int64.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBigInt() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.scalar(DType.INT64), read("tf2_test_scalar_dtype_big_int.py"));
  }

  /**
   * Python floats convert to float32.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testFloats() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.scalar(DType.FLOAT32), read("tf2_test_scalar_dtype_floats.py"));
  }

  /**
   * Python bools convert to bool.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testBools() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.scalar(DType.BOOL), read("tf2_test_scalar_dtype_bools.py"));
  }

  /**
   * A Python int or a bool, by a condition at one call, converts to either of two dtypes, both
   * given.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testIntAndBool() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        new ScalarDType(Kind.MIXED, Set.of(DType.INT32, DType.BOOL)),
        read("tf2_test_scalar_dtype_int_and_bool.py"));
  }

  /**
   * A Python int of unknown value, the length of a list a loop grows, may convert to int32 or to
   * int64.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testCountedInt() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.INT_OF_UNKNOWN_VALUE, read("tf2_test_scalar_dtype_counted_int.py"));
  }

  /**
   * A string is not a Python number or bool.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testString() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.NOT_SCALAR, read("tf2_test_scalar_dtype_string.py"));
  }

  /**
   * A tensor is not a Python scalar.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testTensor() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.NOT_SCALAR, read("tf2_test_scalar_dtype_tensor.py"));
  }

  /**
   * A NumPy scalar is not a Python scalar: it converts to its own dtype, float64 here.
   *
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  @Test
  public void testNumpyScalar() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(ScalarDType.NOT_SCALAR, read("tf2_test_scalar_dtype_numpy_scalar.py"));
  }

  /**
   * What {@link PythonScalarDTypes#ofValue} reads for the parameter {@code x} of the fixture's
   * function {@code f}, the same in each of its nodes.
   *
   * @param file The fixture.
   * @return The reading.
   * @throws ClassHierarchyException On WALA class-hierarchy error.
   * @throws CancelException On analysis cancellation.
   * @throws IOException On I/O error reading the test file.
   */
  private ScalarDType read(String file)
      throws ClassHierarchyException, CancelException, IOException {
    PythonTensorAnalysisEngine engine = (PythonTensorAnalysisEngine) makeEngine(file);
    PythonSSAPropagationCallGraphBuilder builder = engine.defaultCallGraphBuilder();
    CallGraph callGraph = builder.makeCallGraph(builder.getOptions());
    Set<ScalarDType> readings = new HashSet<>();
    for (CGNode node : callGraph)
      if (node.getMethod().getDeclaringClass().getName().toString().endsWith(file + "/f"))
        // The parameters after the function object.
        readings.add(PythonScalarDTypes.ofValue(builder, node, 2));
    assertFalse("`f` has a node.", readings.isEmpty());
    assertEquals("`f`'s nodes agree: " + readings + ".", 1, readings.size());
    return readings.iterator().next();
  }
}
