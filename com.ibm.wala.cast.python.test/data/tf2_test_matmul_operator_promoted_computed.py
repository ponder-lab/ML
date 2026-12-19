# Test https://github.com/wala/ML/issues/1418: `@` of an array the program's arithmetic makes and an array NumPy makes promotes them, so the second array's own dtype is no dtype of the product.
import numpy as np


def consume(x):
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == np.float64


a = np.ones((2, 3)) * 2.0
consume(a @ np.arange(12).reshape(3, 4))
