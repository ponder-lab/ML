# Test: the head of a tuple whose tail is a slice of another stays its own after a slice of it
# (wala/ML#1487), as an attention layer's `(output,) + outputs[1:]` does.
import tensorflow as tf


def attend(x):
    probs = tf.ones([2, 2, 3, 3])
    outputs = (x, probs)
    return (outputs[0],) + outputs[1:]


def consume(t):
    assert t.shape == (2, 3, 4)


def layer(x):
    outputs = attend(x)
    head = outputs[0]
    consume(head)
    return (head,) + outputs[1:]


result = layer(tf.ones([2, 3, 4]))
assert result[1].shape == (2, 2, 3, 3)
