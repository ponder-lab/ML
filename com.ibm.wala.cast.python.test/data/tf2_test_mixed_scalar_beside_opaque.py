# Test an operation whose rank-0 side mixes an element of an array with a Python scalar, beside an
# operand the analysis can't read (https://github.com/wala/ML/issues/1567).
import os

import numpy as np
import tensorflow as tf
import yaml


class Holder:
    pass


# An attribute set under a name the analysis can't read, so a read of it is an operand the analysis
# can't read either.
holder = Holder()
setattr(holder, os.environ.get("HOLDER_ATTRIBUTE", "start"), 0)


def consume_accumulated(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_maybe_none(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_number(x):
    assert isinstance(x, int)


def consume_batch(x):
    assert isinstance(x, int)


class RunningConfig:
    def __init__(self, config):
        self.batch_size = config.pop("batch_size", 1)


def batch(config, batch_size=None):
    global_batch_size = batch_size or config.batch_size
    global_batch_size *= tf.distribute.get_strategy().num_replicas_in_sync
    consume_batch(global_batch_size)


def accumulate(array, h):
    acc = 0
    for e in array:
        acc = acc + e
    consume_accumulated(acc - h.start)


def maybe_none(array, h, c):
    x = array[0] if c else None
    consume_maybe_none(x - h.start)


def number(h):
    acc = 0
    for i in [1, 2]:
        acc = acc + i
    consume_number(acc - h.start)


a = np.random.random_sample([4]) * 240
a = a.astype(np.int64)
accumulate(a, holder)
maybe_none(a, holder, os.environ.get("MAYBE_NONE") is None)
number(holder)
batch(RunningConfig(yaml.safe_load("batch_size: 4")))
