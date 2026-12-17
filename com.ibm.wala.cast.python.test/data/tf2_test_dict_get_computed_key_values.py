# Test the tensors a `get` reads when its key is not a constant:
# https://github.com/wala/ML/issues/1517.
import tensorflow as tf


def consume(t):
    assert t.shape == (2, 3) or t.shape == (4,)


TENSORS = {"ones": tf.ones([2, 3]), "zeros": tf.zeros([4])}

for name in ["ones", "zeros"]:
    consume(TENSORS.get(name))
