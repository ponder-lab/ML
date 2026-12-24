# Test https://github.com/wala/ML/issues/1553: `in_train_phase` calls both callable branches, each passing
# `consume` a tensor of its own shape. One branch is passed by position and one by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape in ((1, 1, 4), (4,))
    assert x.dtype == tf.float32


def call(x, training):
    def training_phase():
        consume(tf.reduce_mean(x, axis=[0, 1], keepdims=True))
        return x

    def inference_phase():
        consume(tf.zeros([4]))
        return x

    return K.in_train_phase(training_phase, alt=inference_phase, training=training)


call(tf.ones([2, 3, 4]), True)
call(tf.ones([2, 3, 4]), False)
