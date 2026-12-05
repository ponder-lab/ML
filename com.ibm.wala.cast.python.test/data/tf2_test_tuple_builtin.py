import tensorflow as tf

# wala/ML#1129: Python's builtin `tuple` returns a tuple of its argument's elements. Each result
# feeds its own consumer, which uses it in its own body.


def scale_iterated(e):
    assert e.shape == (3,) and e.dtype == tf.float32
    return e * 2.0


def scale_subscripted(e):
    assert e.shape == (3,) and e.dtype == tf.float32
    return e * 2.0


def scale_unpacked(e):
    assert e.shape == (3,) and e.dtype == tf.float32
    return e * 2.0


def iterated_tuple(a, b):
    for e in tuple([a, b]):
        scale_iterated(e)


def subscripted_tuple(a, b):
    return scale_subscripted(tuple([a, b])[1])


def unpacked_tuple(a, b):
    _, second = tuple([a, b])
    return scale_unpacked(second)


iterated_tuple(tf.ones([3]), tf.zeros([3]))
subscripted_tuple(tf.ones([3]), tf.zeros([3]))
unpacked_tuple(tf.ones([3]), tf.zeros([3]))
