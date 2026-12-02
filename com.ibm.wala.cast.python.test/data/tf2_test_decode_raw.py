# Test https://github.com/wala/ML/issues/1365: `tf.io.decode_raw` gives values of `out_type`, with
# the input's axes followed by one of the decoded values.
import tensorflow as tf


def consume_scalar(x):
    assert x.shape == (6,)
    assert x.dtype == tf.float32


def consume_vector(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int32


def consume_fixed(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int32


def consume_none_length(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int32


def consume_keyword(x):
    assert x.shape == (24,)
    assert x.dtype == tf.uint8


def consume_reshaped(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


def consume_batched(x):
    assert x.shape == (2, 1, 3)
    assert x.dtype == tf.float32


raw = tf.constant(b"\x00" * 24)
consume_scalar(tf.io.decode_raw(raw, tf.float32))
consume_vector(tf.io.decode_raw(tf.constant(["abcdefgh", "ijklmnop"]), tf.int32))
consume_fixed(
    tf.io.decode_raw(tf.constant(["abcdef", "ijklmnop"]), tf.int32, fixed_length=8)
)
consume_none_length(
    tf.io.decode_raw(tf.constant(["abcdefgh", "ijklmnop"]), tf.int32, fixed_length=None)
)
consume_keyword(tf.io.decode_raw(input_bytes=raw, out_type=tf.uint8))
consume_reshaped(tf.reshape(tf.io.decode_raw(raw, tf.float32), [-1, 3]))

records = tf.data.Dataset.from_tensor_slices(
    tf.constant(["abcdefghijkl", "mnopqrstuvwx"])
)
features = records.map(lambda r: tf.reshape(tf.io.decode_raw(r, tf.float32), [-1, 3]))
for batch in features.batch(2):
    consume_batched(batch)
