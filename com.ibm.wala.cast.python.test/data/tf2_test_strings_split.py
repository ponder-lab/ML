# Test https://github.com/wala/ML/issues/1001: the tokenizing, hashing and densifying ops of a text
# pipeline keep their static dtype and rank.
import tensorflow as tf


def consume_scalar_split(x):
    assert x.shape == (2,)
    assert x.dtype == tf.string


def consume_vector_split(x):
    assert isinstance(x, tf.RaggedTensor)
    assert x.shape.as_list() == [2, None]
    assert x.dtype == tf.string


def consume_matrix_split(x):
    assert x.shape.as_list() == [2, 2, None]
    assert x.dtype == tf.string


def consume_hashed(x):
    assert x.shape.as_list() == [2, None]
    assert x.dtype == tf.int64


def consume_hashed_dense(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int64


def consume_hashed_strong(x):
    assert x.shape.as_list() == [2, None]
    assert x.dtype == tf.int64


def consume_constant_dense(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.string


def consume_row_lengths_dense(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.string


def consume_shaped_dense(x):
    assert x.shape == (2, 4)
    assert x.dtype == tf.string


def consume_sum_dense(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int64


def consume_box(x):
    assert x == 3


def consume_mapped(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.int64


class Box:
    def to_tensor(self):
        return 3


consume_scalar_split(tf.strings.split(tf.constant("a b")))
tokens = tf.strings.split(tf.constant(["a b", "c"]))
consume_vector_split(tokens)
consume_matrix_split(tf.strings.split(tf.constant([["a b", "c"], ["d", "e f g"]])))
hashed = tf.strings.to_hash_bucket_fast(tokens, 100)
consume_hashed(hashed)
consume_hashed_dense(hashed.to_tensor())
consume_hashed_strong(tf.strings.to_hash_bucket_strong(tokens, 100, [1, 2]))
consume_constant_dense(
    tf.ragged.constant([["a", "b"], ["c"]]).to_tensor(default_value="")
)
consume_row_lengths_dense(
    tf.RaggedTensor.from_row_lengths(
        tf.constant(["a", "b", "c", "d"]), tf.constant([1, 3], dtype=tf.int64)
    ).to_tensor(default_value="")
)
consume_shaped_dense(tokens.to_tensor(shape=[2, 4]))
consume_sum_dense((hashed + 1).to_tensor())
consume_box(Box().to_tensor())

lines = tf.data.Dataset.from_tensor_slices(["a b c", "d e"])
ids = lines.batch(2).map(
    lambda s: tf.strings.to_hash_bucket_fast(tf.strings.split(s), 100).to_tensor()
)
for batch in ids:
    consume_mapped(batch)
