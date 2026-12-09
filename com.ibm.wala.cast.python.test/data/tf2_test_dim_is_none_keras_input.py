# A `dim is None` test over the static shape of a Keras input, whose batch axis is `None`, is not folded, so the store of `tf.shape` elements runs (wala/ML#1399).
import tensorflow as tf


def shape_list(tensor):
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


def consume(size):
    assert size.dtype == tf.int32


consume(shape_list(tf.keras.Input(shape=(3,)))[0])
