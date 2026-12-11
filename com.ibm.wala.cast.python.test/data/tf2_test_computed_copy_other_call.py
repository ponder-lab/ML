# A function a comprehension copy is spread into, and also called with another value (wala/ML#1331).
import tensorflow as tf


def consume(mels):
    assert mels.dtype in (tf.float32, tf.int32)


def infer(mels, ids=None, utt=None):
    consume(mels)


dataset = tf.data.Dataset.from_tensor_slices(
    {
        "mels": tf.ones((4, 3, 80)),
        "ids": tf.zeros((4,), tf.int32),
        "utt": tf.constant(["a", "b", "c", "d"]),
    }
).batch(2)
for batch in dataset:
    reduced = {k: v[0:1] for k, v in batch.items()}
    infer(**reduced)
infer(mels=tf.zeros((2, 2), tf.int32))
