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
