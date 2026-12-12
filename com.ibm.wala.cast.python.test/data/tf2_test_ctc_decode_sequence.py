# The first sequence `tf.keras.backend.ctc_decode` decodes is an `int64` matrix of the batch by the decoded length (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int64 and x.shape == (1, 5)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
consume(tf.keras.backend.ctc_decode(probabilities, tf.constant([5]))[0][0])
