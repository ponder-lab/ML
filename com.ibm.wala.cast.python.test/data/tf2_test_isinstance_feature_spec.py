# Test https://github.com/wala/ML/issues/1422: an `isinstance` test against `tf.sparse.SparseTensor`
# keeps both arms for a `tf.io.VarLenFeature` specification, which is no `SparseTensor` until
# `tf.io.parse_single_example` parses it.
import tensorflow as tf


def consume_spec(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_parsed(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def densify_spec(value):
    if isinstance(value, tf.sparse.SparseTensor):
        return tf.zeros([2], tf.float32)
    return tf.ones([3], tf.int32)


def densify_parsed(value):
    if isinstance(value, tf.sparse.SparseTensor):
        return tf.zeros([2], tf.float32)
    return tf.ones([3], tf.int32)


features = {"v": tf.io.VarLenFeature(tf.int64)}
consume_spec(densify_spec(features["v"]))

record = tf.train.Example(
    features=tf.train.Features(
        feature={"v": tf.train.Feature(int64_list=tf.train.Int64List(value=[1, 2]))}
    )
).SerializeToString()
parsed = tf.io.parse_single_example(record, features)
consume_parsed(densify_parsed(parsed["v"]))
