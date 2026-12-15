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
}
