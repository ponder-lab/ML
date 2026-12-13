package com.ibm.wala.cast.python.ml.test.tensorflow.v2;

import com.ibm.wala.ipa.cha.ClassHierarchyException;
import com.ibm.wala.util.CancelException;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import org.junit.Test;

/**
 * Guards whose operand may take a value no points-to set holds, so neither arm is decided: a field
 * rewritten from a parsed configuration, and a call whose callee may fall off its end.
 */
public class TestUnseenGuardValues extends AbstractTensorTest {

  @Test
  public void testFieldReadFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_flagged",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testControlUnguardedMethodCall()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_unguarded",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testControlBeforeGuard()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_before_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testFrameFieldReadFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_checked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** A guard on a function's explicit return is decided, so the call it guards is not made. */
  @Test
  public void testControlGuardOnExplicitReturnDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached("tf2_test_implicit_none_guard.py", "consume_never");
  }

  @Test
  public void testControlGuardOnReturnInEndlessLoopDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_implicit_none_guard.py", "consume_never_looped", 0, 0, Map.of());
  }

  @Test
  public void testMethodFieldReadFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_method_checked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testGuardOnRecursiveCalleesEnds()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_after_recursive_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testGlobalWrittenFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_mode",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testParameterFromMergeOfParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_phi_checked",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A callee whose only fall-off block a constant guard of its own never reaches returns True
   * alone, so the guard on its result is still decided.
   */
  @Test
  public void testControlGuardOnFallOffAConstantGuardKills()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_implicit_none_guard.py", "consume_never_in_mode", 0, 0, Map.of());
  }

  /**
   * A callee falls off its end after a statement, not a branch, so the guard on its result
   * declines.
   */
  @Test
  public void testAfterGuardOnFallOffEndingInAStatement()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_after_logged_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /** A callee ends in a bare return, which returns None, so the guard on its result declines. */
  @Test
  public void testAfterGuardOnBareReturn()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_after_bare_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A flag read from a parsed configuration reaches the guarded parameter through a starred call,
   * whose arguments the walk cannot place, so the guard declines.
   */
  @Test
  public void testStarredArgumentFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_starred",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A flag defaulting to {@code False} reaches the guarded parameter through a {@code **} spread of
   * a parsed configuration, which may name it, so the guard declines.
   */
  @Test
  public void testDoubleStarredArgumentFromParsedConfig()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_double_star_default_flag.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field stores a flag defaulting to {@code False}, which a constructor passes on from a {@code
   * **} spread of a parsed configuration, so the guard on the field declines.
   */
  @Test
  public void testFieldFromDoubleStarredArgument()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_double_star_field_flag.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field stores a flag defaulting to {@code False}, which a comprehension reads lexically from a
   * constructor given a {@code **} spread of a parsed configuration, so the guard on the field
   * declines.
   */
  @Test
  public void testFieldFromDoubleStarredArgumentInComprehension()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_double_star_comprehension_flag.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A nested function stores a flag in a field, reading it lexically from its enclosing function's
   * parameter, which defaults to {@code False} and which a {@code **} spread of a parsed
   * configuration may replace, so the guard on the field declines.
   */
  @Test
  public void testFieldFromLexicalReadOfDoubleStarredArgument()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_double_star_closure_flag.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A nested function reads a flag defaulting to {@code False} lexically from its enclosing
   * function, which no call passes it, so the guard on the flag is still decided, and the call it
   * guards is not made.
   */
  @Test
  public void testControlLexicalReadOfDefaultDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached("tf2_test_lexical_default_flag.py", "consume_never");
  }

  /**
   * A field stores a flag defaulting to {@code False} that no call passes, so the guard on the
   * field is still decided, and the call it guards is not made.
   */
  @Test
  public void testControlFieldFromDefaultDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached("tf2_test_double_star_field_flag.py", "consume_never");
  }

  /**
   * A phi of two field reads whose every write is seen passes the guarded parameter a seen value,
   * so the guard is still decided, and the call it guards is not made (wala/ML#1256).
   */
  @Test
  public void testControlMergeOfSeenFieldsDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached("tf2_test_field_config_flag.py", "consume_never_seen");
  }

  /**
   * A parameter a function forwards to itself, and whose one outside caller passes a constant, is
   * seen, so the guard is still decided, and the call it guards is not made (<a
   * href="https://github.com/wala/ML/issues/1256">wala/ML#1256</a>).
   */
  @Test
  public void testControlRecursiveForwardDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    testUnreached("tf2_test_field_config_flag.py", "consume_never_counted");
  }

  /**
   * A parameter forwarded through seventy functions takes the walk past its bound of 64 values,
   * which declines. The consumer reads its argument's type although no run calls it, a precision
   * the bound gives up.
   */
  @Test
  public void testWalkPastItsBoundDeclines()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_config_flag.py",
        "consume_far",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A callee whose only fall-off block, after a statement, a constant guard of its own never
   * reaches returns True alone, so the guard on its result is still decided.
   */
  @Test
  public void testControlGuardOnDeadFallOffStatementDecided()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test("tf2_test_implicit_none_guard.py", "consume_never_in_logged_mode", 0, 0, Map.of());
  }

  @Test
  public void testAfterGuardOnImplicitNone()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_after_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  @Test
  public void testLoopAfterGuardOnImplicitNone()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_implicit_none_guard.py",
        "consume_in_loop_after_guard",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A field a write through a member that is no string constant may set to a parsed value, {@code
   * settings[name] = json.loads("true")} with {@code name} a loop variable, is not decided from the
   * constructor's {@code False}, so the guarded arm runs (wala/ML#1324).
   */
  @Test
  public void testFieldWrittenThroughNonConstantMember()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_field_subscript_write.py",
        "consume_set_flag",
        1,
        1,
        Map.of(2, Set.of(TENSOR_2_3_FLOAT32)));
  }

  /**
   * A value read from a list by its position, every write of which is seen, decides an {@code
   * isinstance} guard on it: the sparse arm is ruled out for a dense tensor (<a
   * href="https://github.com/wala/ML/issues/1430">wala/ML#1430</a>).
   */
  @Test
  public void testIntegerMemberSeen()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unseen_integer_member_seen.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32)));
  }

  /**
   * A value read from a list by its position, a write of which stores a value the analysis does not
   * hold, leaves an {@code isinstance} guard on it undecided, so the sparse arm the program takes
   * is kept (<a href="https://github.com/wala/ML/issues/1430">wala/ML#1430</a>).
   */
  @Test
  public void testIntegerMemberWritten()
      throws ClassHierarchyException, IllegalArgumentException, CancelException, IOException {
    test(
        "tf2_test_unseen_integer_member_written.py",
        "consume",
        1,
        1,
        Map.of(2, Set.of(TENSOR_3_FLOAT32.asSparse())));
  }
}
