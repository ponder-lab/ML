import tensorflow as tf


def consume_pr(x):
    assert x.shape == (2, 2) and x.dtype == tf.float32


def consume_glob(x):
    assert x.shape == (5,) and x.dtype == tf.float32


def use():
    import pr

    consume_pr(pr.make())

    import glob

    consume_glob(glob.glob("*"))


use()
