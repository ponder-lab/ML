# Test https://github.com/wala/ML/issues/1426: a `dtype` argument that is another tensor's `.dtype`
# gives the constant that tensor's dtype, and one that does not resolve gives an unknown dtype,
# never the literal's.
import tensorflow as tf


def consume_direct(c):
    assert c.shape == ()
    assert c.dtype == tf.float32


def consume_param(c):
    assert c.shape == ()
    assert c.dtype == tf.float32


def consume_unresolved(c):
    assert c.shape == ()
    assert c.dtype == tf.float32


def consume_made_omitted(c):
    assert c.shape == ()
    assert c.dtype == tf.int32


def consume_made_attribute(c):
    assert c.shape == ()
    assert c.dtype == tf.float32


def consume_member(c):
    assert c.shape == ()
    assert c.dtype in (tf.int32, tf.float32)


def consume_unseen_member(c):
    assert c.shape == ()
    assert c.dtype in (tf.int32, tf.float32)


def make(v, dtype=None):
    return tf.constant(v, dtype=dtype)


def ten_like(t):
    return tf.constant(10, dtype=t.dtype)


x = tf.math.log(tf.ones([2]))
consume_direct(tf.constant(10, dtype=x.dtype))
consume_param(ten_like(x))
consume_unresolved(tf.constant(10, dtype=tf.dtypes.as_dtype("float32")))

# A helper some calls give a dtype and some do not.
consume_made_omitted(make(10))
consume_made_attribute(make(10, dtype=x.dtype))

# A dtype that may be `None` or a dtype object.
for d in (None, tf.float32):
    consume_member(tf.constant(10, dtype=d))

# A dtype that may be `None` or another tensor's `.dtype`, which no points-to set holds.
for d in (None, x.dtype):
    consume_unseen_member(tf.constant(10, dtype=d))
