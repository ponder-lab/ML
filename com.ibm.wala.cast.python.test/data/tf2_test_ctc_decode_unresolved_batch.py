# The batch of `tf.keras.backend.ctc_decode`'s log probabilities is unresolved where `y_pred`'s shape is (wala/ML#1468).
import json

import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32 and x.shape == (1, 1)


probabilities = tf.convert_to_tensor(json.loads("[[[0.25, 0.25, 0.25, 0.25]]]"))
decoded, log_probabilities = tf.keras.backend.ctc_decode(
    probabilities, input_length=tf.constant([1])
)
consume(log_probabilities)
