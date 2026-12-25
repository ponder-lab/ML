# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.square`'s result is typed where
# another operation reads it as an operand, so the difference broadcasts to the larger shape.
import tensorflow as tf
from tensorflow.keras import backend as K


def consume(x):
    assert x.shape == (1, 3, 5)
    assert x.dtype == tf.float32


x = tf.ones([4, 3, 5])
consume(
    K.mean(x, axis=0, keepdims=True) - K.square(K.mean(x, axis=[0, 1], keepdims=True))
)
