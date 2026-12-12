# The list of decoded sequences `tf.keras.backend.ctc_decode` returns is no tensor (wala/ML#1468).
import tensorflow as tf


def consume(x):
    assert isinstance(x, list) and len(x) == 1


probabilities = tf.nn.softmax(tf.ones([1, 5, 4]))
consume(tf.keras.backend.ctc_decode(probabilities, input_length=tf.constant([5]))[0])
