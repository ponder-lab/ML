package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Tests that a value of more shapes than the member cap keeps its ranks, its shapes of each rank
 * widening to one whose differing sizes are unresolved, rather than widening to a value of any rank
 * (<a href="https://github.com/wala/ML/issues/1522">wala/ML#1522</a>).
 */
public class TestMemberCapRanks extends AbstractTensorTest {

  /**
   * Images of twenty-five sizes, batched: one rank.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testOneRank() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_member_cap_rank.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_1_UNRESOLVED_UNRESOLVED_3_FLOAT32)));
  }

  /**
   * Images and matrices of twenty-five sizes each, batched: two ranks.
   *
   * @throws ClassHierarchyException if the class hierarchy cannot be built.
   * @throws CancelException if the analysis is cancelled.
   * @throws IOException if the input fixture cannot be read.
   */
  @Test
  public void testTwoRanks() throws ClassHierarchyException, CancelException, IOException {
    test(
        "tf2_test_member_cap_ranks.py",
        "consume",
        1,
        1,
        Map.of(
            2,
            Set.of(
                TENSOR_1_UNRESOLVED_UNRESOLVED_3_FLOAT32, TENSOR_1_UNRESOLVED_UNRESOLVED_FLOAT32)));
  }
}
