import numpy as np
import tensorflow as tf


class Graph:
    def __init__(self, x):
        self.x = x


def build(graphs):
    x_list = [graph.x for graph in graphs]
    if tf.is_tensor(x_list[0]):
        return np.concatenate(x_list, axis=0)
    else:
        return np.concatenate(x_list, axis=0)


def f(x):
    assert x.dtype == np.float32


graphs = [Graph(np.zeros([3, 4], dtype=np.float32)) for _ in range(4)]
for batch_graph_index in tf.data.Dataset.range(len(graphs)).batch(2):
    f(build([graphs[i] for i in batch_graph_index]))
