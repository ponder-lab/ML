# Test https://github.com/wala/ML/issues/1398: a negative constant subscript of a list, `xs[-k]`,
# reads element `n - k` of a list literal of length `n` while the list holds its literal's elements
# alone, and more of them once it may have changed.
import json

import tensorflow as tf


def consume_last(x):
    assert x.shape == (2, 5)


def consume_appended(x):
    assert x.shape == (2, 5)


def consume_unrepresented(x):
    assert x.shape == (2, 5)


def consume_popped(x):
    assert x.shape == (2, 5)


def consume_out_of_range(x):
    pass


def last():
    xs = [tf.ones([3, 7]), tf.ones([2, 5])]
    consume_last(xs[-1])


def appended():
    # Each appended element pushes the literal's elements back by one.
    xs = [tf.ones([3, 7]), tf.ones([2, 5])]
    xs.append(tf.ones([4, 4]))
    consume_appended(xs[-2])


def unrepresented():
    # An appended value the analysis does not model grows the list too.
    xs = [tf.ones([3, 7]), tf.ones([2, 5])]
    xs.append(json.loads("1"))
    consume_unrepresented(xs[-2])


def popped():
    xs = [tf.ones([3, 7]), tf.ones([2, 5]), tf.ones([4, 4])]
    xs.pop()
    consume_popped(xs[-1])


def out_of_range():
    xs = [tf.ones([3, 7])]
    try:
        consume_out_of_range(xs[-2])
    except IndexError:
        pass


last()
appended()
unrepresented()
popped()
out_of_range()
