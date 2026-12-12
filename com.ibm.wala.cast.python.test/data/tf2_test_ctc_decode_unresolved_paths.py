# The log probabilities of a beam-search `tf.keras.backend.ctc_decode` whose `top_paths` the analysis does not read have an unresolved number of paths (wala/ML#1468).
import json

import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1, 2)


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
decoded, log_probabilities = tf.keras.backend.ctc_decode(
    probabilities,
    input_length=tf.constant([5]),
    greedy=False,
    beam_width=3,
    top_paths=json.loads("2"),
)
consume(log_probabilities)
