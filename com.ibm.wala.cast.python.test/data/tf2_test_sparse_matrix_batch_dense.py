# Test https://github.com/wala/ML/issues/1418: a batch of dense node features takes neither the
# `SparseMatrix` arm of the batching helper nor the conversion of the helper's own `cast_x`, though
# the batch's features flow back through `cast_x`, so the batch holds no sparse matrix.
import numpy as np
import tensorflow as tf
import tf_sparse as tfs


class Graph:

    def __init__(self, x):
        self.x = Graph.cast_x(x)

    @classmethod
    def cast_x(cls, x):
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
    assert isinstance(x, np.ndarray) and x.shape == (10, 3) and x.dtype == np.float32


graphs = [
    Graph(np.zeros((5, 3), dtype=np.float32)),
    Graph(np.zeros((5, 3), dtype=np.float32)),
]
consume(BatchGraph.from_graphs(graphs).x)
