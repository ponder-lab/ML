# A position embedding reshaped to a broadcast shape built from `[]` by appending `1` once per
# leading axis in a loop over a range and extending it with the sequence length and the width, as
# BERT's embedding layer does, keeps its rank, and so does the sum it is added to (wala/ML#1245).
import tensorflow as tf


def get_shape_list(tensor):
    shape = tensor.shape.as_list()
    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)
    if not non_static_indexes:
        return shape
    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def consume_tags(t):
    pass


class PositionEmbedding(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.full_position_embeddings = tf.ones([512, 32])

    def call(self, input_tensor):
        inputshape = get_shape_list(input_tensor)
        seq_length = inputshape[1]
        width = inputshape[2]
        output = input_tensor
        position_embeddings = tf.slice(
            self.full_position_embeddings, [0, 0], [seq_length, -1]
        )
        num_dims = len(output.shape.as_list())
        position_broadcast_shape = []
        for _ in range(num_dims - 2):
            position_broadcast_shape.append(1)
        position_broadcast_shape.extend([seq_length, width])
        position_embeddings = tf.reshape(position_embeddings, position_broadcast_shape)
        output += position_embeddings
        return output


embedded = PositionEmbedding()(tf.ones([8, 10, 32]))
assert embedded.shape == (8, 10, 32)

tags = tf.reshape(tf.keras.layers.Dense(46)(embedded), [8, 10, -1])
consume_tags(tags)
assert tags.shape == (8, 10, 46)
