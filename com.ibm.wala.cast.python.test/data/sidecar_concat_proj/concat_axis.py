import json
import pickle
import sys

import numpy as np
import tensorflow as tf

import params as par


class Config(dict):
    pass


def load_config():
    config = Config()
    for key, value in json.loads(
        '{"n": 36, "dtype": "float32", "int_dtype": "int64"}'
    ).items():
        config[key] = value
    return config


# Batches whose shapes are in the pickled data, which the analysis cannot read.
BATCH_36 = pickle.dumps(np.ones((2, 36, 2), np.float32))
BATCH_48 = pickle.dumps(np.ones((2, 48, 2), np.float32))
BATCH_48_WIDE = pickle.dumps(np.ones((2, 48, 3), np.float32))


def consume_annotated(y):
    pass


def consume_annotated_swapped(y):
    pass


def consume_two_sizes(y):
    pass


def consume_disagreeing(y):
    pass


def consume_unannotated(y):
    pass


def consume_unknown_dtype(y):
    pass


def consume_direct(y):
    pass


def consume_dtype_union(y):
    pass


def make_q():
    # A size the analysis cannot read, as one loaded from a configuration file.
    n = load_config().get("n")
    q = tf.reshape(tf.ones([2 * n * 3]), [2, n, 3])
    return q


def make_e():
    config = load_config()
    n = config.get("n")
    e = tf.reshape(tf.ones([2 * n * 3], dtype=config.get("dtype")), [2, n, 3])
    return e


def annotated():
    loaded = pickle.loads(BATCH_36)
    assert loaded.shape == (2, 36, 2) and loaded.dtype == np.float32
    y = tf.concat([loaded, make_q()], -1)
    assert y.shape == (2, 36, 5) and y.dtype == tf.float32
    consume_annotated(y)


def annotated_swapped():
    loaded = pickle.loads(BATCH_36)
    assert loaded.shape == (2, 36, 2) and loaded.dtype == np.float32
    y = tf.concat([make_q(), loaded], -1)
    assert y.shape == (2, 36, 5) and y.dtype == tf.float32
    consume_annotated_swapped(y)


def two_sizes():
    first = pickle.loads(BATCH_36)
    assert first.shape == (2, 36, 2) and first.dtype == np.float32
    second = pickle.loads(BATCH_48)
    assert second.shape == (2, 48, 2) and second.dtype == np.float32
    for p in [first, second]:
        q = tf.reshape(tf.ones([2 * p.shape[1] * 3]), [2, -1, 3])
        y = tf.concat([p, q], -1)
        assert y.shape in ((2, 36, 5), (2, 48, 5)) and y.dtype == tf.float32
        consume_two_sizes(y)


def disagreeing():
    loaded = pickle.loads(BATCH_36)
    assert loaded.shape == (2, 36, 2) and loaded.dtype == np.float32
    wide = pickle.loads(BATCH_48_WIDE)
    assert wide.shape == (2, 48, 3) and wide.dtype == np.float32
    y = tf.concat([make_q(), loaded, wide], -1)
    consume_disagreeing(y)


def unannotated():
    y = tf.concat([make_q(), make_q()], -1)
    assert y.shape == (2, 36, 6) and y.dtype == tf.float32
    consume_unannotated(y)


def unknown_dtype():
    loaded = pickle.loads(BATCH_36)
    assert loaded.shape == (2, 36, 2) and loaded.dtype == np.float32
    y = tf.concat([make_e(), loaded], -1)
    assert y.shape == (2, 36, 5) and y.dtype == tf.float32
    consume_unknown_dtype(y)


def dtype_union():
    # Each element may be int64 or of a dtype from the configuration, so neither narrows the dtype.
    known = tf.ones((2, 4), dtype=tf.int64)
    configured = tf.ones((2, 4), dtype=load_config().get("int_dtype"))
    for y in [known, configured]:
        start = tf.ones((2, 1), dtype=load_config().get("int_dtype")) * par.token_sos
        assert start.shape == (2, 1) and start.dtype == tf.int64
        z = tf.concat([start, y[:, :-1]], -1)
        assert z.shape == (2, 4) and z.dtype == tf.int64
        consume_dtype_union(z)


def direct():
    n = load_config().get("n")
    p = tf.reshape(tf.ones([2 * n * 2]), [2, n, 2])
    assert p.shape == (2, 36, 2) and p.dtype == tf.float32
    q = tf.reshape(tf.ones([2 * n * 3]), [2, n, 3])
    y = tf.concat([p, q], -1)
    assert y.shape == (2, 36, 5) and y.dtype == tf.float32
    consume_direct(y)


annotated()
annotated_swapped()
two_sizes()
unannotated()
unknown_dtype()
dtype_union()
direct()
if len(sys.argv) > 5:
    # Never runs: the elements disagree on axis 1, so the concatenation raises.
    disagreeing()
