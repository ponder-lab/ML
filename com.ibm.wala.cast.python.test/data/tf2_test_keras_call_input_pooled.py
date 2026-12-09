# Test https://github.com/wala/ML/issues/1428: a list of a graph's tensors a model relays through
# its pooling layers in a loop keeps each position's reading.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.int32


class Pool(tf.keras.layers.Layer):

    def call(self, inputs):
        x, edge_index, edge_weight, node_graph_index = inputs
        index = tf.range(2)
        return [
            tf.gather(x, index),
            edge_index,
            edge_weight,
            tf.gather(node_graph_index, index),
        ]


class Net(tf.keras.Model):

    def __init__(self):
        super().__init__()
        self.pools = [Pool(), Pool()]

    def call(self, inputs):
        x, edge_index, edge_weight, node_graph_index = inputs
        h = x
        for pool in self.pools:
            h, edge_index, edge_weight, node_graph_index = pool(
                [h, edge_index, edge_weight, node_graph_index]
            )
            consume(node_graph_index)
        return h


Net()(
    [
        np.ones([4, 3], dtype=np.float32),
        np.zeros([2, 5], dtype=np.int32),
        np.ones([5], dtype=np.float32),
        np.zeros([4], dtype=np.int32),
    ]
)
