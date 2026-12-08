# Test https://github.com/wala/ML/issues/1423: a sequence repeats only by an integer or a bool, so a
# list times a float literal makes no list, and the array the product feeds keeps NumPy's dtype.
import numpy as np
import tensorflow as tf


def consume_scaled(x):
    assert x.shape == (2, 3)
    assert x.dtype == np.float64


def consume_cycled(x):
    assert x.shape == (2, 3)
    assert x.dtype == np.float64
    return x


def consume_tensor_scaled(x):
    assert x.shape in ((2,), (3,))
    assert x.dtype == tf.float32


def consume_first(x):
    assert x.shape == (4,)
    assert x.dtype == np.float64


def first_of_product(xs):
    try:
        ys = xs * 2.0
    except TypeError:
        return None
    return ys[0]


def tensor_scaled(x):
    return x * tf.constant(2.0)


def scaled(x):
    if isinstance(x, list):
        x = np.array(x)
    return np.array(x * 2.0)


class Graph:
    def __init__(self, x):
        self.x = Graph.cast_x(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, list):
            x = consume_cycled(np.array(x))
        return x


def double(graph):
    return Graph(graph.x * 2.0)


# A list times a tensor is the tensor's multiplication, so the list's elements still count.
consume_tensor_scaled(tensor_scaled([1.0, 2.0]))
consume_tensor_scaled(tensor_scaled(np.ones(3, dtype=np.float32)))
consume_scaled(scaled([[0.0, 1.0, 2.0], [1.0, 2.0, 0.0]]))
double(double(Graph([[0.0, 1.0, 2.0], [1.0, 2.0, 0.0]])))

# A list times a float raises, so only the array's product has a first row.
for xs in ([tf.ones([2]), tf.ones([2])], np.ones((3, 4))):
    first = first_of_product(xs)
    if first is not None:
        consume_first(first)
