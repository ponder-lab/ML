# A batch copied by a loop over its `items()` that slices each value, then read by a constant key (wala/ML#1331).
import tensorflow as tf


def consume(mels):
    assert mels.dtype == tf.float32
    assert mels.shape == (1, 3, 80)


dataset = tf.data.Dataset.from_tensor_slices(
    {
        "mels": tf.ones((4, 3, 80)),
        "ids": tf.zeros((4,), tf.int32),
        "utt": tf.constant(["a", "b", "c", "d"]),
    }
).batch(2)
for batch in dataset:
    reduced = {}
    for k, v in batch.items():
        reduced[k] = v[0:1]
    consume(reduced["mels"])
