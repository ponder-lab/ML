# A value appended to the static shape list that may be `None` keeps the `dim is None` test undecided, so the store of `tf.shape` elements runs (wala/ML#1399).
import sys

import tensorflow as tf


def shape_list(tensor, extra):
    shape = tensor.shape.as_list()
    shape.append(extra)
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def consume(size):
    assert size.dtype == tf.int32


extra = None if len(sys.argv) < 100 else 3
consume(shape_list(tf.zeros((2, 3)), extra)[2])
