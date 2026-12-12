# A row of the first sequence `tf.keras.backend.ctc_decode` decodes is an `int64` vector of the decoded length (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int64 and x.shape == (5,)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
decoded = tf.keras.backend.ctc_decode(probabilities, input_length=tf.constant([5]))
consume(decoded[0][0][0])
