package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code vars(obj)} call returns a dictionary holding {@code obj}'s attributes under their names
 * (<a href="https://github.com/wala/ML/issues/1497">wala/ML#1497</a>), so {@code **vars(obj)}
 * passes each by name and {@code vars(obj)[name]} reads one. A parameter that a {@code **} argument
 * may supply also keeps its default ({@code null} below), since the analysis does not know whether
 * the spread names it.
 */
public class TestVars extends TestJythonCallGraphShape {

  /** An attribute passed by name through {@code **vars(obj)}. */
  @Test
  public void testSpread() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("361", "null"), sinkPointees("vars_spread.py"));
  }

  /** An attribute read back from {@code vars(obj)} by its name. */
  @Test
  public void testSubscript() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("371"), sinkPointees("vars_subscript.py"));
  }

  /** An attribute written after construction is among the entries. */
  @Test
  public void testLaterAttribute() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("381"), sinkPointees("vars_later_attribute.py"));
  }

  /**
   * A method is not among the entries, since Python keeps it on the class, not in the instance's
   * {@code __dict__}, so a parameter of its name keeps its default alone.
   */
  @Test
  public void testMethod() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("null"), sinkPointees("vars_method.py"));
  }

  /** Every value an attribute may hold is in its entry. */
  @Test
  public void testTwoValues() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("441", "442"), sinkPointees("vars_two_values.py"));
  }

  /** An argument that may be {@code None} gives the attributes of the object it may be. */
  @Test
  public void testMaybeNone() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("451"), sinkPointees("vars_maybe_none.py"));
  }

  /**
   * A call with no argument, which returns the caller's locals, holds nothing the analysis reads.
   */
  @Test
  public void testNoArgument() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of(), sinkPointees("vars_no_argument.py"));
  }

  /** An attribute passed by name through {@code **vars(obj)} to a constructor. */
  @Test
  public void testConstructor() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("391", "null"), sinkPointees("vars_constructor.py"));
  }
}
