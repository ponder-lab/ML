# A map function returning a tuple of a `tf.unstack` result gives its pieces to the unpacked loop variables (wala/ML#1437).
import tensorflow as tf


def consume(a):
    assert a.shape == (3,) and a.dtype == tf.int32


dataset = tf.data.Dataset.from_tensor_slices(tf.zeros([4, 2, 3], tf.int32))
for a, b in dataset.map(lambda x: tuple(tf.unstack(x))):
    consume(a)
