import tensorflow as tf


def consume_stack(x):
    assert x.shape == (2, 3, 7) and x.dtype == tf.float32
    return x


def consume_concat(x):
    assert x.shape == (5, 7) and x.dtype == tf.float32
    return x


def consume_ragged(x):
    assert x.shape.as_list() == [2, None] and x.dtype == tf.float32
    return x


def consume_slices(x):
    assert x.shape == (3, 7) and x.dtype == tf.float32
    return x


def stack(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([3, 7])
    return consume_stack(tf.stack(xs))


def concat(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([2, 7])
    return consume_concat(tf.concat(xs, 0))


def ragged(i):
    rows = [[1, 2], [3]]
    rows[i] = [4.5]
    return consume_ragged(tf.ragged.constant(rows))


def slices(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([3, 7])
    for x in tf.data.Dataset.from_tensor_slices(xs):
        consume_slices(x)


stack(int("0"))
concat(int("1"))
ragged(int("0"))
slices(int("1"))


def consume_element(x):
    assert x.shape == (2, 5) and x.dtype == tf.float32
    return x


def element(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([2, 5])
    return consume_element(xs[0])


element(int("0"))


def consume_appended(x):
    assert x.shape == (2, 5)
    return x


def appended(i):
    xs = []
    xs.append(tf.ones([3, 7]))
    xs.append(tf.ones([3, 7]))
    xs[i] = tf.zeros([2, 5])
    return consume_appended(xs[0])


def consume_iterated(x):
    assert x.shape in ((2, 5), (3, 7))
    return x


def iterated(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([2, 5])
    for x in xs:
        consume_iterated(x)


def consume_unpacked(x):
    assert x.shape == (2, 5)
    return x


def unpacked(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([2, 5])
    a, b = xs
    return consume_unpacked(a)


def consume_looped(x):
    assert x.shape == (3, 7)
    return x


def looped():
    xs = [tf.zeros([2, 5]), tf.zeros([2, 5])]
    for i in range(2):
        xs[i] = tf.ones([3, 7])
    return consume_looped(xs[0])


def consume_negative(x):
    assert x.shape == (2, 5)
    return x


def negative():
    xs = [tf.ones([3, 7]), tf.ones([2, 5])]
    return consume_negative(xs[-1])


def consume_negative_stored(x):
    assert x.shape == (4, 4)
    return x


def negative_stored(i):
    xs = [tf.ones([3, 7]), tf.ones([2, 5])]
    xs[i] = tf.zeros([4, 4])
    return consume_negative_stored(xs[-1])


def consume_keyed(x):
    assert x.shape == (2, 5)
    return x


def keyed(k):
    d = {"0": tf.ones([3, 7])}
    d[k] = tf.zeros([2, 5])
    return consume_keyed(d["0"])


appended(int("0"))
iterated(int("0"))
unpacked(int("0"))
looped()
negative()
negative_stored(int("1"))
keyed(str(int("0")))
