package com.ibm.wala.cast.python.test;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * A constant subscript of the list {@code zip} returns, of a tuple it holds, and of a {@code list}
 * copy reads the element at the subscript's position alone where the containers it reads hold their
 * elements by position, and every element otherwise (wala/ML#1486).
 */
public class TestPositions extends TestJythonCallGraphShape {

  /** A list copy sorted after it is made reads every element at position 0. */
  @Test
  public void testCopySort() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("3", "5"), sinkPointees("positions_copy_sort.py"));
  }

  /** A list copy reversed after it is made reads every element at position 0. */
  @Test
  public void testCopyReverse() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("11", "12"), sinkPointees("positions_copy_reverse.py"));
  }

  /** A list copy whose first element is popped reads every element at position 0. */
  @Test
  public void testCopyPop() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("41", "42"), sinkPointees("positions_copy_pop.py"));
  }

  /** A list copy whose first element is deleted reads every element at position 0. */
  @Test
  public void testCopyDel() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("51", "52"), sinkPointees("positions_copy_del.py"));
  }

  /** An empty list copy appended to reads the appended element at position 0. */
  @Test
  public void testCopyAppend() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("21"), sinkPointees("positions_copy_append.py"));
  }

  /** An empty list copy extended by {@code +=} reads the added element at position 0. */
  @Test
  public void testCopyAugmentedAssignment()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("231"), sinkPointees("positions_copy_iadd.py"));
  }

  /**
   * A list copy read in a loop before a later sort reads every element at position 0, though the
   * read was resolved before the sort was found.
   */
  @Test
  public void testCopyReadBeforeSortInLoop()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("381", "382"), sinkPointees("positions_copy_loop_sort.py"));
  }

  /**
   * A list copy of a slice of a literal reads every element of the literal, since the slice's
   * numbered fields are the literal's.
   */
  @Test
  public void testCopySlice() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("161", "162", "163"), sinkPointees("positions_copy_slice.py"));
  }

  /** A list copy of a {@code range} reads the {@code int} the range holds at every position. */
  @Test
  public void testCopyRange() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("Lint"), sinkPointees("positions_copy_range.py"));
  }

  /**
   * A list copy of an {@code enumerate} reads every pair the enumeration holds at every position.
   */
  @Test
  public void testCopyEnumerate() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("71", "72"), sinkPointees("positions_copy_enumerate.py"));
  }

  /** A list copy of a dict's items reads every pair the items hold at every position. */
  @Test
  public void testCopyItems() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("81", "82"), sinkPointees("positions_copy_items.py"));
  }

  /**
   * The tuple {@code zip} holds at position 1, over list literals, holds their elements there
   * alone.
   */
  @Test
  public void testZipLiteral() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("182"), sinkPointees("positions_zip_literal.py"));
  }

  /** The tuple {@code zip} holds over a slice of a literal holds every element of the literal. */
  @Test
  public void testZipSlice() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("161", "162", "163"), sinkPointees("positions_zip_slice.py"));
  }

  /** The tuple {@code zip} holds over a {@code range} holds the {@code int} the range holds. */
  @Test
  public void testZipRange() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("Lint"), sinkPointees("positions_zip_range.py"));
  }

  /**
   * The column {@code zip(*rows)} holds at position 1 holds each row's element there alone, though
   * the rows are appended to a list.
   */
  @Test
  public void testZipStarRows() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("421", "422"), sinkPointees("positions_zip_star_rows.py"));
  }

  /**
   * The tuple {@code zip} holds over a function's {@code *args} pack, which the builder allocates,
   * holds every element of the pack.
   */
  @Test
  public void testZipArgs() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("311", "312"), sinkPointees("positions_zip_args.py"));
  }

  /**
   * The tuple {@code zip} holds over a list another function slices holds the list's element at
   * position 0 alone, since the slice is a list of its own.
   */
  @Test
  public void testZipSlicedElsewhere()
      throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("391"), sinkPointees("positions_zip_sliced_elsewhere.py"));
  }

  /**
   * A list literal shuffled by {@code random.shuffle} reads its element at position 0 alone.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1488; {@code random.shuffle}'s summary does not
   * change its argument, so the shuffle is not known to move the list's elements and position 0
   * reads {@code 331} alone.
   */
  @Test
  public void testShuffledDisplay() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("331"), sinkPointees("positions_shuffle_display.py"));
  }

  /**
   * A list copy shuffled by {@code random.shuffle} reads its element at position 0 alone.
   *
   * <p>TODO: https://github.com/wala/ML/issues/1488; {@code random.shuffle}'s summary does not
   * change its argument, so the shuffle is not known to move the list's elements and position 0
   * reads {@code 331} alone.
   */
  @Test
  public void testShuffledCopy() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("331"), sinkPointees("positions_shuffle_copy.py"));
  }

  /**
   * A tuple whose length is unknown, a concatenation with a slice, reads its element at position 0
   * alone after a slice of it, since the slice is a tuple of its own (wala/ML#1487).
   */
  @Test
  public void testSliceHead() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("161"), sinkPointees("positions_slice_head.py"));
  }

  /**
   * A constant subscript of a slice of a tuple whose length is unknown reads every element the
   * tuple holds, never the tuple's element at the same position alone (wala/ML#1487).
   */
  @Test
  public void testSliceElement() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("161", "163"), sinkPointees("positions_slice_element.py"));
  }
}
