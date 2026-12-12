# A row of the log probabilities of `tf.keras.backend.ctc_decode` is `float32` of one path (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1,)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
consume(tf.keras.backend.ctc_decode(probabilities, input_length=tf.constant([5]))[1][0])
