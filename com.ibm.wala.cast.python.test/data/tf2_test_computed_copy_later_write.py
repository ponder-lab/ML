# A comprehension copy that another function writes a key of afterward keeps that write (wala/ML#1331).
import tensorflow as tf


def consume(mels):
    assert mels.dtype in (tf.float32, tf.float16)


def overwrite(d):
    d["mels"] = tf.zeros((7,), tf.float16)


def infer(mels, ids=None, utt=None):
    consume(mels)


dataset = tf.data.Dataset.from_tensor_slices(
    {
        "mels": tf.ones((4, 3, 80)),
        "ids": tf.zeros((4,), tf.int32),
        "utt": tf.constant(["a", "b", "c", "d"]),
    }
).batch(2)
for i, batch in enumerate(dataset):
    reduced = {k: v[0:1] for k, v in batch.items()}
    if i:
        overwrite(reduced)
    infer(**reduced)
