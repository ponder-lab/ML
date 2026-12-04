# Test that a `tf.while_loop`'s result is a complete container with one position per loop variable,
# each typed as the variable's last value (wala/ML#1379).
import tensorflow as tf


def sink_loop_result(result):
    assert isinstance(result, tuple) and len(result) == 2
    assert result[0].shape == () and result[0].dtype == tf.int32
    assert result[1].shape == (2, 3) and result[1].dtype == tf.float32
    return result


def loop(n):
    def cond(i, x):
        return i < n

    def body(i, x):
        return i + 1, x + 1.0

    result = tf.while_loop(cond, body, [tf.constant(0), tf.zeros([2, 3])])
    assert int(result[0]) == n
    sink_loop_result(result)


loop(3)
