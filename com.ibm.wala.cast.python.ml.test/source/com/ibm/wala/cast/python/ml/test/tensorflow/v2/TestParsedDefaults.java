package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import static org.junit.Assert.assertEquals;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;

/**
 * A {@code get} or {@code pop} with a default on a dictionary the analysis doesn't allocate, as one
 * {@code json.loads} returns, yields the default, since the key may be absent, beside a value the
 * analysis does not see, since the dictionary may hold any value under the key (<a
 * href="https://github.com/wala/ML/issues/1339">wala/ML#1339</a>).
 */
public class TestParsedDefaults extends AbstractTensorTest {

  /** A {@code get} with a default. */
  @Test
  public void testGet() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("401", "Lunknown_value"), sinkPointees("dict_get_parsed_default.py"));
  }

  /** A {@code pop} with a default. */
  @Test
  public void testPop() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("411", "Lunknown_value"), sinkPointees("dict_pop_parsed_default.py"));
  }

  /**
   * A {@code get} with a default on the section a {@code get} with a default yields: the section
   * may be the parsed one, so its read is no more decided by its default than the outer one.
   */
  @Test
  public void testGetNested() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("768", "Lunknown_value"), sinkPointees("dict_get_nested_parsed_default.py"));
  }

  /**
   * A {@code get} with a default on a dictionary the analysis allocates but fills from a parsed
   * dictionary's items: the copy's keys are the parsed ones, so it may hold the read's key.
   */
  @Test
  public void testGetCopied() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("4096", "Lunknown_value"), sinkPointees("dict_get_copied_parsed_default.py"));
  }

  /**
   * A {@code get} with a default on an instance of a class that extends {@code dict}, filled from a
   * parsed dictionary's items as a configuration loader does (wala/ML#1500): the instance's keys
   * are the parsed ones, so it may hold the read's key.
   */
  @Test
  public void testGetSubclassCopied() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("4096", "Lunknown_value"), sinkPointees("dict_subclass_parsed_default.py"));
  }

  /**
   * A {@code get} with a default on a dictionary filled under names the analysis reads: every key
   * it may hold is seen, so the read takes the stored value and the default alone.
   */
  @Test
  public void testGetNamed() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("3", "4096"), sinkPointees("dict_get_named_default.py"));
  }

  /**
   * A {@code get} with a default whose key is not a constant, on a dictionary one of whose entries
   * is a value an unmodeled call returns (wala/ML#1517): the key may name that entry, so the read
   * takes an unseen value beside the seen entry and the default.
   */
  @Test
  public void testGetComputedUnseen() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(
        Set.of("7", "4096", "Lunknown_value"), sinkPointees("dict_get_computed_unseen_default.py"));
  }

  /**
   * A {@code get} with a default whose key is not a constant, on a dictionary whose entries are all
   * seen (wala/ML#1517): the read takes every entry and the default alone.
   */
  @Test
  public void testGetComputedNamed() throws ClassHierarchyException, CancelException, IOException {
    assertEquals(Set.of("3", "7", "4096"), sinkPointees("dict_get_computed_named_default.py"));
  }
}
