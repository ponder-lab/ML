# A decoding loop that concatenates each step's token, of a shape the analysis doesn't know, onto
# the tokens so far: the tokens operand may hold the call's own result, so the result keeps its rank
# and its first axis, with a last axis the analysis can't bound (wala/ML#1507).
import numpy as np
import tensorflow as tf


def consume(t):
    pass


def generate(prior, raw, length):
    decode_array = tf.constant([prior])
    for _ in range(length):
        result = tf.constant(np.frombuffer(raw, "int32").reshape(1, -1))
        decode_array = tf.concat([decode_array, tf.expand_dims(result[:, -1], 0)], -1)
    assert decode_array.shape == (1, len(prior) + length)
    assert decode_array.dtype == tf.int32
    consume(decode_array)
    return decode_array


generate([1, 2, 3], bytes(8), 4)
