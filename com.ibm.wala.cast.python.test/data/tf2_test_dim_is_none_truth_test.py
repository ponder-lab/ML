# A truth test of the static shape list stores nothing into it, so the `dim is None` test over a fully known shape still folds and the sizes stay Python integers (wala/ML#1399).
import tensorflow as tf


def shape_list(tensor):
    shape = tensor.shape.as_list()
    if shape:
        print("rank", len(shape))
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


def consume(size):
    assert size == 2


consume(shape_list(tf.zeros((2, 3)))[0])
