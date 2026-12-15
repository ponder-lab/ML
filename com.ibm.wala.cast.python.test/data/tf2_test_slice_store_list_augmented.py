# Test: An augmented store into a slice of a list adds the elements of the list it computes to the list (wala/ML#1130).
import tensorflow as tf


def consume(x):
    pass


def replace(values):
    values[0:1] += [tf.zeros([2, 2])]
    return values


values = replace([tf.ones([3])])
assert values[0].shape == (3,) and values[1].shape == (2, 2)
consume(values[0])
consume(values[1])
