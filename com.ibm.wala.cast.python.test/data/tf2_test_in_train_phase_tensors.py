# Test https://github.com/wala/ML/issues/1553: given tensors rather than callables,
# `in_train_phase` returns one of them.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape in ((2, 3), (4,))
    assert x.dtype == tf.float32


consume(K.in_train_phase(tf.ones([2, 3]), tf.zeros([4]), training=True))
consume(K.in_train_phase(tf.ones([2, 3]), tf.zeros([4]), training=False))
