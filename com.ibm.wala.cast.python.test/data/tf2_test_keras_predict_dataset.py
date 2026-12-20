# Test https://github.com/wala/ML/issues/1535: `predict` over a dataset of batches returns an array
# with a row for each of the dataset's elements, a number the batches do not show.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (100, 3) and x.dtype == np.float32


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
dataset = tf.data.Dataset.from_tensor_slices(np.ones((100, 4), dtype=np.float32)).batch(
    32
)
consume(model.predict(dataset))
