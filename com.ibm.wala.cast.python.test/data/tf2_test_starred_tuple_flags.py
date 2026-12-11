# A dataset whose element types a method builds with starred tuples under two flags (wala/ML#989).
import tensorflow as tf


class Pairs:

    def __init__(self, with_id=False, with_extra=True):
        self.with_id = with_id
        self.with_extra = with_extra

    def gen(self):
        for _ in range(2):
            yield ("x", [1, 2, 3], 3, [[0.0, 0.0]], 1, [[0.0]])

    def types(self):
        types = (tf.int32, tf.int64, tf.float32, tf.int32)
        if self.with_extra:
            types = (*types, tf.float32)
        if self.with_id:
            types = (tf.string, *types)
        return types


def consume_chars(chars):
    assert chars.dtype == tf.int32


def consume_lengths(lengths):
    assert lengths.dtype == tf.int64


pairs = Pairs(with_id=True)
data = tf.data.Dataset.from_generator(pairs.gen, output_types=pairs.types())
for d in data:
    name, chars, lengths, mel, mel_len, att = d
    consume_chars(chars)
    consume_lengths(lengths)
