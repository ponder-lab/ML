# A comprehension copy whose value depends on the key keeps today's join (wala/ML#1331).
import tensorflow as tf


def consume(mels):
    assert mels.dtype == tf.float32
    assert mels.shape == (1, 3, 80)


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
    reduced = {k: (v[0:1] if k == "mels" else v) for k, v in batch.items()}
    infer(**reduced)
