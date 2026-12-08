# Test the forms of a `dim is None` guard over the elements of a static shape that a
# `get_shape_list` utility may take (wala/ML#1399), on a tensor whose every axis is known: the
# negated test, the reversed operands and the `shape` attribute itself fold, so the sizes are Python
# integers, as does a list given a constant before the test; a list another object holds, or that
# another function is given, or given a value the analysis cannot read, may take `None`, so the store
# of `tf.shape` elements is kept.
import math

import tensorflow as tf


class Holder:
    pass


def log(values):
    pass


def negated_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is not None:
            continue
        non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def reversed_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if None is dim:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def attribute_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(tensor.shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def held_shape_list(tensor, holder):
    shape = tensor.shape.as_list()
    holder.shape = shape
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


def logged_shape_list(tensor):
    shape = tensor.shape.as_list()
    log(shape)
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


def constant_shape_list(tensor):
    shape = tensor.shape.as_list()
    shape[1] = 3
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


def unread_shape_list(tensor):
    shape = tensor.shape.as_list()
    shape[1] = math.floor(3.0)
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


def consume_negated(n):
    assert n == 2
    assert isinstance(n, int)


def consume_reversed(n):
    assert n == 2
    assert isinstance(n, int)


def consume_attribute(n):
    assert n == 2
    assert isinstance(n, int)


def consume_held(n):
    assert n == 2
    assert isinstance(n, int)


def consume_logged(n):
    assert n == 2
    assert isinstance(n, int)


def consume_constant(n):
    assert n == 2
    assert isinstance(n, int)


def consume_unread(n):
    assert n == 2
    assert isinstance(n, int)


consume_negated(negated_shape_list(tf.ones([2, 3]))[0])
consume_reversed(reversed_shape_list(tf.ones([2, 3]))[0])
consume_attribute(attribute_shape_list(tf.ones([2, 3]))[0])
consume_held(held_shape_list(tf.ones([2, 3]), Holder())[0])
consume_logged(logged_shape_list(tf.ones([2, 3]))[0])
consume_constant(constant_shape_list(tf.ones([2, 3]))[0])
consume_unread(unread_shape_list(tf.ones([2, 3]))[0])
