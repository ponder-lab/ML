# Test https://github.com/wala/ML/issues/1371: a tuple an earlier `map` returns over a dataset of a
# file's lines, whose element is not mirrored, is spread into a later function's parameters.
import os
import tempfile

import tensorflow as tf


def consume_line(x):
    assert x.shape == ()
    assert x.dtype == tf.string


def consume_bucket(x):
    assert x.shape == ()
    assert x.dtype == tf.int64


def consume_filtered(x):
    assert x.shape == ()
    assert x.dtype == tf.string


def consume_stacked(x):
    assert x.shape == (2,)
    assert x.dtype == tf.string


def consume_flat(x):
    assert x.shape == ()
    assert x.dtype == tf.string


def consume_five(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_five_lines(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def five(a, b, c, d, e):
    consume_five(tf.ones([2]))
    return a


def five_lines(a, b, c, d, e):
    consume_five_lines(tf.ones([2]))
    return a


@tf.function
def step(sentence, labels):
    assert sentence.shape.rank == 2 and sentence.dtype == tf.int64
    assert labels.shape.rank == 2 and labels.dtype == tf.int64
    return sentence


directory = tempfile.mkdtemp()
corpus = os.path.join(directory, "corpus.txt")
with open(corpus, "w") as f:
    f.write("a b\nb a b\n")

lines = tf.data.TextLineDataset(corpus)
pairs = lines.map(lambda s: (s, tf.strings.to_hash_bucket_fast(s, 10)))
for x, n in pairs.map(lambda s, n: (tf.identity(s), tf.identity(n))):
    consume_line(x)
    consume_bucket(n)

for x, n in pairs.filter(lambda s, n: n >= 0).map(lambda s, n: (tf.identity(s), n)):
    consume_filtered(x)

triples = pairs.map(lambda s, n: (s, n, tf.stack([s, s])))
for x, n, m in triples.map(lambda s, n, m: (s, n, tf.identity(m))):
    consume_stacked(m)

for x in pairs.flat_map(lambda s, n: tf.data.Dataset.from_tensors(tf.identity(s))):
    consume_flat(x)

vocabulary = os.path.join(directory, "vocabulary.txt")
with open(vocabulary, "w") as f:
    f.write("<pad>\na\nb\n")
vocab = tf.lookup.StaticVocabularyTable(
    tf.lookup.TextFileInitializer(
        filename=vocabulary,
        key_dtype=tf.string,
        key_index=tf.lookup.TextFileIndex.WHOLE_LINE,
        value_dtype=tf.int64,
        value_index=tf.lookup.TextFileIndex.LINE_NUMBER,
    ),
    num_oov_buckets=1,
)
ds = lines.map(lambda s: tf.strings.split([s]).values)
ds = ds.map(
    lambda s: (
        tf.pad(s, [[0, 30 - tf.shape(s)[0]]], constant_values="<pad>"),
        tf.shape(s)[0],
    )
)
ds = ds.map(lambda s, n: (vocab.lookup(s), n))
ds = ds.map(lambda s, n: (s[:-1], s[1:]))
for sentence, labels in ds.batch(64, drop_remainder=True):
    step(sentence=sentence, labels=labels)

# A function of more parameters than `map`'s calls pass stays reachable, over a dataset whose
# element is mirrored and over one whose element is not.
columns = tf.data.Dataset.from_tensor_slices(
    (tf.ones([3]), tf.ones([3]), tf.ones([3]), tf.ones([3]), tf.ones([3]))
)
for x in columns.map(five):
    break
for x in lines.map(lambda s: (s, s, s, s, s)).map(five_lines):
    break
