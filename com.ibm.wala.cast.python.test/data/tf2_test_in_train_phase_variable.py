# Test https://github.com/wala/ML/issues/1553: given a variable or a sparse tensor rather than a
# callable, `in_train_phase` returns it.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape in ((2, 3), (4,))
    assert x.dtype == tf.float32


v = tf.Variable(tf.ones([2, 3]))
s = tf.sparse.SparseTensor(indices=[[0, 0]], values=[1.0], dense_shape=[2, 3])
consume(K.in_train_phase(v, tf.zeros([4]), training=True))
consume(K.in_train_phase(s, tf.zeros([4]), training=True))
