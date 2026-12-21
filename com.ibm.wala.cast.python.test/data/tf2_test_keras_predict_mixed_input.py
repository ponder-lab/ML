# Test https://github.com/wala/ML/issues/1535: `predict` given either an array or a generator of
# batches returns an array with the array's rows or with as many as the generator yields, a number
# the call does not show.
import numpy as np
import tensorflow as tf


def consume(x):
    assert (
        isinstance(x, np.ndarray)
        and x.shape in ((100, 3), (21, 3))
        and x.dtype == np.float32
    )


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


def batches():
    for _ in range(3):
        yield np.ones((7, 4), dtype=np.float32)


def run(model, data):
    consume(model.predict(data))


model = Net()
run(model, np.ones((100, 4), dtype=np.float32))
run(model, batches())
