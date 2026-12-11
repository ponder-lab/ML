# The log probabilities of a greedy `tf.keras.backend.ctc_decode` are `float32` of the batch by one path (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1, 1)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
decoded, log_probabilities = tf.keras.backend.ctc_decode(
    probabilities, input_length=tf.constant([5]), greedy=True
)
consume(log_probabilities)
