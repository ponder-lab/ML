# A loop over a dataset whose map function returns a `tf.unstack` result unpacks its pieces (wala/ML#1437).
import tensorflow as tf


def consume(a):
    assert a.shape == (3,) and a.dtype == tf.int32


dataset = tf.data.Dataset.from_tensor_slices(tf.zeros([4, 2, 3], tf.int32))
for a, b in dataset.map(lambda x: tf.unstack(x)):
    consume(a)
