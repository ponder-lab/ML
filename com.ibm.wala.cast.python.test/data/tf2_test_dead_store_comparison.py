# Test a comparison of a size read off a shape list into which a store the branch fold rules out
# would write a tensor (wala/ML#1417): where every axis is known, the store does not run, so the
# size is a Python integer and the comparison a Python `bool`; where an axis is `None`, the store
# runs, and the size and the comparison are tensors.
import tensorflow as tf


def size_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def live_size_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def consume_dead(n):
    assert isinstance(n, int)
    is_two = n == 2
    assert isinstance(is_two, bool)
    assert is_two


def consume_live(n):
    assert isinstance(n, tf.Tensor)
    assert n.dtype == tf.int32
    assert n.shape == ()
    is_six = n == 6
    assert isinstance(is_six, tf.Tensor)
    assert is_six.dtype == tf.bool


consume_dead(size_shape_list(tf.ones([2, 3]))[0])


@tf.function(input_signature=[tf.TensorSpec([None, 3], tf.float32)])
def run(x):
    consume_live(live_size_shape_list(x)[0])


run(tf.ones([2, 3]))
