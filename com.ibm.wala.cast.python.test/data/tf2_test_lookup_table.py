# Test https://github.com/wala/ML/issues/1361: a `tf.lookup` table's `lookup` gives a tensor with
# the table's value dtype and the shape of its keys.
import os
import tempfile

import tensorflow as tf


def consume_hash(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int64


def consume_vocabulary(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int64


def consume_list_values(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.int32


def consume_value_dtype(x):
    assert x.shape == ()
    assert x.dtype == tf.float64


def consume_text_file(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int64


def consume_table(table, initializer):
    assert not isinstance(table, tf.Tensor)
    assert not isinstance(initializer, tf.Tensor)


def consume_unread_value_dtype(x):
    assert x.shape == (1,)
    assert x.dtype == tf.int64


def consume_keywords(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int64


def consume_vocabulary_keywords(x):
    assert x.shape == (1, 2)
    assert x.dtype == tf.int64


def consume_mixed_arguments(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float64


def consume_mapped(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int64


vocabulary = os.path.join(tempfile.mkdtemp(), "vocabulary.txt")
with open(vocabulary, "w") as f:
    f.write("a\nb\n")

table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(
        tf.constant(["a", "b"]), tf.constant([1, 2], dtype=tf.int64)
    ),
    default_value=-1,
)
consume_hash(table.lookup(tf.constant(["a", "b"])))

vocabulary_table = tf.lookup.StaticVocabularyTable(
    tf.lookup.TextFileInitializer(vocabulary, tf.string, -2, tf.int64, -1),
    num_oov_buckets=1,
)
consume_vocabulary(vocabulary_table.lookup(tf.constant(["a", "c"])))

list_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(["a", "b"], [1, 2]), -1
)
consume_list_values(list_table.lookup(tf.constant([["a"], ["b"]])))

float_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(["a", "b"], [1.0, 2.0], value_dtype=tf.float64),
    -1.0,
)
consume_value_dtype(float_table.lookup(tf.constant("a")))

text_initializer = tf.lookup.TextFileInitializer(
    vocabulary, tf.string, -2, tf.int64, -1
)
text_table = tf.lookup.StaticHashTable(text_initializer, -1)
consume_table(text_table, text_initializer)
consume_text_file(text_table.lookup(tf.constant(["b", "a"])))
unread_dtype = getattr(tf, os.environ.get("VALUE_DTYPE", "int64"))
unread_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(["a", "b"], [1, 2], value_dtype=unread_dtype),
    -1,
)
consume_unread_value_dtype(unread_table.lookup(tf.constant(["a"])))
keyword_table = tf.lookup.StaticHashTable(
    initializer=tf.lookup.KeyValueTensorInitializer(
        keys=["a", "b"], values=[1, 2], value_dtype=tf.int64
    ),
    default_value=-1,
)
consume_keywords(keyword_table.lookup(keys=tf.constant(["a", "b", "c"])))

keyword_vocabulary_table = tf.lookup.StaticVocabularyTable(
    initializer=tf.lookup.TextFileInitializer(
        filename=vocabulary,
        key_dtype=tf.string,
        key_index=-2,
        value_dtype=tf.int64,
        value_index=-1,
    ),
    num_oov_buckets=1,
)
consume_vocabulary_keywords(
    keyword_vocabulary_table.lookup(keys=tf.constant([["a", "z"]]))
)

mixed_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(["a", "b"], [1.0, 2.0], value_dtype=tf.float64),
    default_value=-1.0,
)
consume_mixed_arguments(mixed_table.lookup(tf.constant(["b", "a"])))

dataset = tf.data.Dataset.from_tensor_slices(tf.constant([["a", "b"], ["b", "c"]]))
dataset = dataset.map(lambda s: table.lookup(s)).batch(2)
for batch in dataset:
    consume_mapped(batch)
