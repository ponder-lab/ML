# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.square`'s result is an operand of a
# subtraction, where it squares a reduction over an axis list the analysis can't read.
import tensorflow as tf
from tensorflow.keras import backend as K


def consume(x):
    assert x.shape == (1, 3, 5)
    assert x.dtype == tf.float32


x = tf.ones([4, 3, 5])
axes = list(range(3))
del axes[-1]
m = K.mean(x, axes, keepdims=True)
m2 = K.mean(m, axis=0, keepdims=True)
consume(K.mean(x, axis=0, keepdims=True) - K.square(m2))
