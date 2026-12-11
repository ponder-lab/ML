# A comprehension copy iterated over its `items()`, which yields every key's value (wala/ML#1331).
import tensorflow as tf


def consume(value):
    assert value.dtype in (tf.float32, tf.int32, tf.string)


dataset = tf.data.Dataset.from_tensor_slices(
    {
        "mels": tf.ones((4, 3, 80)),
        "ids": tf.zeros((4,), tf.int32),
        "utt": tf.constant(["a", "b", "c", "d"]),
    }
).batch(2)
for batch in dataset:
    reduced = {k: v[0:1] for k, v in batch.items()}
    for k, v in reduced.items():
        consume(v)
