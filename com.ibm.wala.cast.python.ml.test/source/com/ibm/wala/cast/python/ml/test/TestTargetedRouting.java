package com.ibm.wala.cast.python.ml.test;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * Regression guards for the routing of methods to the targeted k-CFA selector, which gives a
 * framework method a call string as long as the targeted depth, {@code 2} by default, where the
 * program's own functions get one or two sites (<a
 * href="https://github.com/wala/ML/issues/1476">wala/ML#1476</a>).
 */
public class TestTargetedRouting extends TestPythonMLCallGraphShape {

  /**
   * A function of a script whose file name contains the framework's name is program code, so it
   * gets the one site the program's functions get, not the targeted depth.
   */
  @Test
  public void testProgramFunctionOfFrameworkNamedScript()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    assertEquals(
        Set.of(1),
        callStringLengths(
            "tf2_test_tensorflow_named_routing.py",
            "Lscript tf2_test_tensorflow_named_routing.py/scale"));
  }

  /**
   * A framework function such a script calls gets the targeted depth. While the script's function
   * got two sites, the call it makes got a third (wala/ML#1305).
   */
  @Test
  public void testFrameworkFunctionOfFrameworkNamedScript()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    assertEquals(
        Set.of(2),
        callStringLengths("tf2_test_tensorflow_named_routing.py", "Ltensorflow/functions/ones"));
  }

  /**
   * Control: a method of a summary package whose name only begins with the framework's, {@code
   * tensorflow_datasets}, keeps the targeted depth.
   */
  @Test
  public void testDatasetsSummaryMethod()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    assertEquals(
        Set.of(2), callStringLengths("tf2_test_tfds_load.py", "Ltensorflow_datasets/load"));
  }

  /**
   * Control: a class of a summary package whose name only begins with the framework's, {@code
   * tensorflow_addons}, keeps the targeted depth.
   */
  @Test
  public void testAddonsSummaryClass()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    assertEquals(
        Set.of(2),
        callStringLengths("tf2_test_lr_schedule.py", "Ltensorflow_addons/optimizers/LazyAdam"));
  }
}
