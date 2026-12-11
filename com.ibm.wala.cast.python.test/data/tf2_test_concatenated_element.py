# A dataset whose element types a concatenation builds, read at an index below the concatenation's prefix (wala/ML#989).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32


def gen():
    for _ in range(2):
        yield (1, 2)


rest = (tf.int64,)
types = (tf.int32,) + rest
dataset = tf.data.Dataset.from_generator(gen, output_types=types)
for element in dataset:
    consume(element[0])
