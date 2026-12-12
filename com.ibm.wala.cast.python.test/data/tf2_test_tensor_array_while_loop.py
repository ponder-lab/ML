# A `tf.TensorArray` carried through a `tf.while_loop` in a namedtuple stacks to its size by its element shape (wala/ML#1035).
import collections

import tensorflow as tf

State = collections.namedtuple("State", ["index", "values"])


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


def decode(n):
    state = State(
        index=tf.constant(0),
        values=tf.TensorArray(dtype=tf.int32, size=n, element_shape=tf.TensorShape([])),
    )

    def condition(i, s):
        return tf.less(i, n)

    def body(i, s):
        return i + 1, State(index=i, values=s.values.write(i, i))

    _, state = tf.while_loop(condition, body, loop_vars=[tf.constant(0), state])
    return state.values.stack()


consume(decode(3))
