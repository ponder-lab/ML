# Test a `dim is None` guard over the elements of a static shape's `as_list()`, as a
# `get_shape_list` utility tests them (wala/ML#1399): where every axis is known, no index is
# collected, the store of `tf.shape` elements does not run, and the sizes are Python integers;
# where an axis is `None`, the store runs and that size is a scalar int32 tensor.
import tensorflow as tf


def static_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def dynamic_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def cleared_shape_list(tensor):
    shape = tensor.shape.as_list()
    shape[0] = None
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def extended_shape_list(tensor):
    shape = tensor.shape.as_list()
    shape.extend([None])
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def appended_shape_list(tensor):
    shape = tensor.shape.as_list()
    shape.append(None)
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def counted_shape_list(tensor):
    shape = tensor.shape.as_list()
    rank = len(shape)
    shape.append(rank)
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    for index in non_static_indexes:
        shape[index] = tf.size(tensor)
    return shape


def consume_static(n):
    assert n == 2
    assert isinstance(n, int)


def consume_dynamic(n):
    assert isinstance(n, tf.Tensor)
    assert n.dtype == tf.int32
    assert n.shape == ()


def consume_cleared(n):
    assert isinstance(n, tf.Tensor)
    assert n.dtype == tf.int32
    assert n.shape == ()


def consume_appended(n):
    assert isinstance(n, tf.Tensor)
    assert n.dtype == tf.int32
    assert n.shape == ()


def consume_counted(n):
    assert isinstance(n, int)


def consume_extended(n):
    assert isinstance(n, tf.Tensor)
    assert n.dtype == tf.int32
    assert n.shape == ()


consume_static(static_shape_list(tf.ones([2, 3]))[0])
consume_cleared(cleared_shape_list(tf.ones([2, 3]))[0])
consume_extended(extended_shape_list(tf.ones([2, 3]))[2])
consume_appended(appended_shape_list(tf.ones([2, 3]))[2])
consume_counted(counted_shape_list(tf.ones([2, 3]))[0])


@tf.function(input_signature=[tf.TensorSpec([None, 3], tf.float32)])
def run(x):
    consume_dynamic(dynamic_shape_list(x)[0])


run(tf.ones([2, 3]))
