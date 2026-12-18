package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * A call to {@code min} or {@code max} with one positional argument returns the argument's extreme
 * element alone when the argument is a list or tuple display of numeric constants that nothing may
 * change, and any of its elements otherwise (<a
 * href="https://github.com/wala/ML/issues/1521">wala/ML#1521</a>).
 */
public class TestMinMaxFold extends TestJythonCallGraphShape {

  /** A {@code max} over a list display of integers returns its largest element. */
  @Test
  public void testDisplay() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("50"), sinkPointees("max_fold_display.py"));
  }

  /** A {@code min} over a tuple display of integers returns its smallest element. */
  @Test
  public void testTuple() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("3"), sinkPointees("min_fold_tuple.py"));
  }

  /** A display that a comprehension and {@code zip} only read is unchanged. */
  @Test
  public void testRead() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("50"), sinkPointees("max_fold_read.py"));
  }

  /** An integer and a float compare as numbers. */
  @Test
  public void testMixed() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("2.5"), sinkPointees("max_fold_mixed.py"));
  }

  /** Of equal numbers, the first is returned. */
  @Test
  public void testTie() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1"), sinkPointees("max_fold_tie.py"));
  }

  /** A display the program appends to may give any element. */
  @Test
  public void testAppended() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1", "2", "9"), sinkPointees("max_fold_appended.py"));
  }

  /** A display the program overwrites an element of may give any element. */
  @Test
  public void testOverwritten() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1", "3", "4"), sinkPointees("max_fold_overwritten.py"));
  }

  /** A display a called function appends to may give any element. */
  @Test
  public void testGrown() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1", "2", "7"), sinkPointees("max_fold_grown.py"));
  }

  /** A display with an element that is no constant may give any element. */
  @Test
  public void testUnknown() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1", "Lint"), sinkPointees("max_fold_unknown.py"));
  }

  /** A display with an element that may be either of two constants may give any element. */
  @Test
  public void testBranch() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("1", "3", "5"), sinkPointees("max_fold_branch.py"));
  }

  /** A call with a {@code key} may return any element, since the key orders them. */
  @Test
  public void testKeyword() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("-11", "1"), sinkPointees("max_fold_keyword.py"));
  }

  /** A display of strings may give any element. */
  @Test
  public void testStrings() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("a", "b"), sinkPointees("max_fold_strings.py"));
  }
}
