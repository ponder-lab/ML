# Test https://github.com/wala/ML/issues/1368: a ragged tensor's `values` attribute is its flat
# values, of the receiver's dtype, with its two outer axes merged into one.
import os
import tempfile

import tensorflow as tf


def consume_values(x):
    assert x.shape == (3,)
    assert x.dtype == tf.string


def consume_nested(x):
    assert isinstance(x, tf.RaggedTensor)
    assert x.shape.as_list() == [3, None]
    assert x.dtype == tf.int32


def consume_mapped(x):
    assert x.shape.rank == 1
    assert x.dtype == tf.string


def consume_unpacked(x):
    assert x.shape.rank == 1
    assert x.dtype == tf.int64


@tf.function
def step(sentence, labels, mask):
    assert sentence.shape.rank == 2 and sentence.dtype == tf.int64
    assert labels.shape.rank == 2 and labels.dtype == tf.int64
    assert mask.shape.rank == 2 and mask.dtype == tf.bool
    return sentence


consume_values(tf.strings.split(tf.constant(["a b", "c"])).values)
consume_nested(tf.ragged.constant([[[1, 2], [3]], [[4]]]).values)

lines = tf.data.Dataset.from_tensor_slices(["a b", "b a b"])
tokens = lines.map(lambda s: tf.strings.split([s]).values)
for t in tokens:
    consume_mapped(t)
pairs = tokens.map(lambda s: (s, tf.shape(s)[0]))
for h, n in pairs.map(lambda s, n: (tf.strings.to_hash_bucket_fast(s, 10), n)):
    consume_unpacked(h)

directory = tempfile.mkdtemp()
vocabulary = os.path.join(directory, "vocabulary.txt")
with open(vocabulary, "w") as f:
    f.write("<s>\n</s>\n<pad>\na\nb\n")
vocab = tf.lookup.StaticVocabularyTable(
    tf.lookup.TextFileInitializer(
        filename=vocabulary,
        key_dtype=tf.string,
        key_index=tf.lookup.TextFileIndex.WHOLE_LINE,
        value_dtype=tf.int64,
        value_index=tf.lookup.TextFileIndex.LINE_NUMBER,
        vocab_size=None,
        delimiter=" ",
    ),
    num_oov_buckets=1,
)
ds = lines.map(lambda s: tf.strings.split([s], sep=" ").values)
ds = ds.map(
    lambda s: tf.cond(
        tf.equal(tf.strings.length(s[-1]), tf.constant(0)),
        true_fn=lambda: s[:-1],
        false_fn=lambda: s,
    )
)
ds = ds.map(lambda s: tf.concat([["<s>"], s, ["</s>"]], axis=0))
ds = ds.filter(lambda s: tf.shape(s)[0] <= 30)
ds = ds.map(
    lambda s: (
        tf.pad(s, [[0, 30 - tf.shape(s)[0]]], mode="CONSTANT", constant_values="<pad>"),
        tf.shape(s)[0],
    )
)
ds = ds.map(lambda s, n: (vocab.lookup(s), n))
ds = ds.map(
    lambda s, n: (
        s[:-1],
        s[1:],
        tf.concat([tf.fill([n - 1], True), tf.fill([30 - n], False)], axis=0),
    )
)
ds = ds.batch(64)
for sentence, labels, mask in ds:
    step(sentence=sentence, labels=labels, mask=mask)
