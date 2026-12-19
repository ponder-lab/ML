# Test a negated tensor test on one value whose other path returns the value (wala/ML#1053): a tensor
# the program's arithmetic makes skips the negated test's arm.
import tensorflow as tf


def kind(x):
    if not tf.is_tensor(x):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (1,)


consume(kind(tf.ones([1]) + 1))
