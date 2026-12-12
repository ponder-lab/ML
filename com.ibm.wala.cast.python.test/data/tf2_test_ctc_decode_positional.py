# A beam-search `tf.keras.backend.ctc_decode` passed `greedy`, `beam_width` and `top_paths` positionally has log probabilities of the batch by `top_paths` (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1, 2)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
decoded, log_probabilities = tf.keras.backend.ctc_decode(
    probabilities, tf.constant([5]), False, 3, 2
)
consume(log_probabilities)
