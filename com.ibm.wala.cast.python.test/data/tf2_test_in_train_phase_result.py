# Test https://github.com/wala/ML/issues/1553: the result of `in_train_phase` is either branch's
# tensor, or what either callable branch returns.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape in ((2, 3), (4,))
    assert x.dtype == tf.float32


def training_phase():
    return tf.ones([2, 3])


def inference_phase():
    return tf.zeros([4])


consume(K.in_train_phase(training_phase, inference_phase, training=True))
consume(K.in_train_phase(training_phase, inference_phase, training=False))
