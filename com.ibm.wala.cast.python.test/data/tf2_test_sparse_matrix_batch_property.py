# Test https://github.com/wala/ML/issues/1418: a batch of tensor features, read through a property
# that calls them only when they are a function, which a tensor never is, so the property's call arm
# adds nothing to the batch and the batch holds no sparse matrix. The batch flows back through
# `cast_x`, whose list arm makes an array of it: an array the analysis keeps though the arm never
# runs, and which makes nothing of the matrix the batching helper's dead arm allocates.
import types

import numpy as np
import tensorflow as tf
import tf_sparse as tfs


class Graph:

    def __init__(self, x):
        self._x = Graph.cast_x(x)

    @property
    def x(self):
        if isinstance(self._x, types.FunctionType):
            return self._x()
        else:
            return self._x

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, list):
            x = np.array(x)
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        elif (
            tf.is_tensor(x)
            and not isinstance(x, (tf.Variable, tfs.SparseMatrix, tf.SparseTensor))
            and x.dtype == tf.float64
        ):
            x = tf.cast(x, tf.float32)
        return x


class BatchGraph(Graph):

    def __init__(self, x):
        super().__init__(x)

    @classmethod
    def from_graphs(cls, graphs):
        return BatchGraph(BatchGraph.build_x(graphs))

    @classmethod
    def build_x(cls, graphs):
        x_list = [graph.x for graph in graphs]
        first_x = x_list[0]
        if tf.is_tensor(first_x):
            if isinstance(first_x, tfs.SparseMatrix):
                return tfs.concat(x_list, axis=0)
            else:
                return tf.concat(x_list, axis=0)
        else:
            return np.concatenate(x_list, axis=0)


def consume(x):
    assert tf.is_tensor(x) and tuple(x.shape) == (10, 3) and x.dtype == tf.float32


graphs = [
    Graph(tf.zeros((5, 3))),
    Graph(tf.zeros((5, 3))),
]
consume(BatchGraph.from_graphs(graphs).x)
