package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * A method an instance of a program class that extends {@code dict} inherits from {@code dict}
 * reads the entries the program stored into it, as on a dictionary (<a
 * href="https://github.com/wala/ML/issues/1500">wala/ML#1500</a>). The class, like a configuration
 * object that reads its entries as attributes, binds {@code __getattr__} and {@code __setattr__} to
 * {@code dict}'s and declares a method of its own, which the instance's entries leave out.
 */
public class TestDictSubclass extends TestJythonCallGraphShape {

  /** A {@code get} with a default reads the stored entry and the default. */
  @Test
  public void testGet() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("461", "462"), sinkPointees("dict_subclass_get.py"));
  }

  /** A {@code pop} with a default reads the stored entry and the default. */
  @Test
  public void testPop() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("471", "472"), sinkPointees("dict_subclass_pop.py"));
  }

  /** The values are the stored entry's, not the class's method. */
  @Test
  public void testValues() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("481"), sinkPointees("dict_subclass_values.py"));
  }

  /** The items' values are the stored entry's, not the class's method. */
  @Test
  public void testItems() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("491"), sinkPointees("dict_subclass_items.py"));
  }

  /** A copy holds the stored entry, not the class's method. */
  @Test
  public void testCopy() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("501"), sinkPointees("dict_subclass_copy.py"));
  }

  /** The items' keys include an integer key, which no attribute name matches. */
  @Test
  public void testItemsIntegerKey() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("7"), sinkPointees("dict_subclass_int_key.py"));
  }
}
