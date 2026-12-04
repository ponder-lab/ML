# Test `strategy.reduce(reduce_op, value, axis)` (wala/ML#111): `value` without `axis`, of `value`'s
# dtype, and `value` itself where `axis` is `None`.
import tensorflow as tf


def consume_axis0(x):
    assert x.shape == (3,) and x.dtype == tf.float32
    return x


def consume_axis1(x):
    assert x.shape == (4,) and x.dtype == tf.float32
    return x


def consume_none(x):
    assert x.shape == (4, 3) and x.dtype == tf.float32
    return x


def consume_mean_loss(x):
    assert x.shape == () and x.dtype == tf.float32
    return x


def consume_keyword(x):
    assert x.shape == (3,) and x.dtype == tf.float32
    return x


def consume_one_device(x):
    assert x.shape == (3,) and x.dtype == tf.float32
    return x


def double(x):
    return x * 2.0


def halve(x):
    return x / 2.0


strategy = tf.distribute.MirroredStrategy()
per_replica = strategy.run(double, args=(tf.ones((4, 3)),))
consume_axis0(strategy.reduce(tf.distribute.ReduceOp.MEAN, per_replica, axis=0))
consume_axis1(strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica, axis=1))
consume_none(strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica, axis=None))

loss_strategy = tf.distribute.MirroredStrategy()
per_example_losses = loss_strategy.run(halve, args=(tf.ones((32,)),))
consume_mean_loss(
    loss_strategy.reduce(tf.distribute.ReduceOp.MEAN, per_example_losses, axis=0)
)

consume_keyword(
    strategy.reduce(reduce_op=tf.distribute.ReduceOp.MEAN, value=per_replica, axis=0)
)

one_device = tf.distribute.OneDeviceStrategy("/cpu:0")
consume_one_device(
    one_device.reduce(tf.distribute.ReduceOp.SUM, tf.ones((4, 3)), axis=0)
)
