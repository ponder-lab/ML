# The log probabilities of a beam-search `tf.keras.backend.ctc_decode` are `float32` of the batch by `top_paths` (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1, 2)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
decoded, log_probabilities = tf.keras.backend.ctc_decode(
    probabilities,
    input_length=tf.constant([5]),
    greedy=False,
    beam_width=3,
    top_paths=2,
)
consume(log_probabilities)
