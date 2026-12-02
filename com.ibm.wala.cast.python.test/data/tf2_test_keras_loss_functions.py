# Test https://github.com/wala/ML/issues/1373: the Keras loss functions reduce the prediction
# along `axis`, the last by default, to a loss of the prediction's dtype.
import tensorflow as tf


def consume_categorical(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_sparse(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_binary(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_axis(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_positional_axis(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_sparse_positional_axis(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_broadcast(x):
    assert x.shape == (5,)
    assert x.dtype == tf.float32


def consume_computed_axis(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_returned_binary(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def binary_of(a, b):
    return tf.keras.losses.binary_crossentropy(a, b)


def consume_double(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float64


def consume_wrapped(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def masked_loss(y_true, y_pred):
    loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred, from_logits=True)
    consume_wrapped(loss)
    return loss


y_true = tf.one_hot([0, 2, 1], 3)
y_pred = tf.nn.softmax(tf.ones((3, 3)))

consume_categorical(tf.keras.losses.categorical_crossentropy(y_true, y_pred))
consume_sparse(
    tf.keras.losses.sparse_categorical_crossentropy(tf.constant([0, 2, 1]), y_pred)
)
consume_binary(
    tf.keras.losses.binary_crossentropy(tf.ones((3, 4)), tf.ones((3, 4)) * 0.5)
)
consume_axis(
    tf.keras.losses.categorical_crossentropy(
        tf.one_hot([0, 1, 1], 2, axis=0), tf.nn.softmax(tf.ones((2, 3)), axis=0), axis=0
    )
)
consume_double(
    tf.keras.losses.categorical_crossentropy(
        tf.cast(y_true, tf.float64), tf.cast(y_pred, tf.float64)
    )
)
masked_loss(y_true, tf.ones((3, 3)))

# An `axis` passed positionally, after `label_smoothing` in the categorical loss and after
# `from_logits` in the sparse one, which takes no `label_smoothing`.
by_column = tf.nn.softmax(tf.ones((2, 3)), axis=0)
consume_positional_axis(
    tf.keras.losses.categorical_crossentropy(
        tf.one_hot([0, 1, 1], 2, axis=0), by_column, False, 0.0, 0
    )
)
consume_sparse_positional_axis(
    tf.keras.losses.sparse_categorical_crossentropy(
        tf.constant([0, 1, 1]), by_column, False, 0
    )
)

# The binary loss broadcasts its labels against the prediction before the mean, so labels of a
# larger rank widen the loss: (5, 1) against (5,) is (5, 5), whose mean over the last axis is (5,).
consume_broadcast(
    tf.keras.losses.binary_crossentropy(tf.ones((5, 1)), tf.ones((5,)) * 0.5)
)

# An `axis` computed at run time, which may be any of the prediction's axes.
computed_pred = tf.nn.softmax(tf.ones((2, 3)))
consume_computed_axis(
    tf.keras.losses.categorical_crossentropy(
        tf.one_hot([0, 1], 3), computed_pred, axis=len(computed_pred.shape) - 1
    )
)

# A binary loss a function returns.
consume_returned_binary(binary_of(tf.ones((3, 4)), tf.ones((3, 4)) * 0.5))
