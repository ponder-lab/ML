# Test a helper whose return depends on a flag every call passes as a constant (wala/ML#1256): the
# return the flag rules out never runs, so the call's result is only the live return's tuple, and
# unpacking it reads the loss function where the live return puts it, never the index tensor.
import tensorflow as tf


def consume_loss(f):
    assert callable(f)


def consume_index(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def pool(h, index, return_loss_func=False):
    outputs = h, index

    def loss_func():
        return 0.0

    if return_loss_func:
        return outputs, loss_func
    return outputs


(h, index), loss_func = pool(
    tf.ones([5, 4]), tf.constant([0, 0, 1]), return_loss_func=True
)
consume_loss(loss_func)
consume_index(index)


def consume_layer_loss(f):
    assert callable(f)


def consume_layer_index(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def nn_pool(h, index, return_loss_func=False, return_losses=False):
    outputs = h, tf.reshape(index, [-1])
    if return_loss_func or return_losses:

        def loss_func():
            return 0.0

        if return_loss_func:
            return outputs, loss_func
        else:
            losses = loss_func()
            return outputs, losses
    else:
        return outputs


class Pool(tf.keras.Model):
    def call(
        self,
        inputs,
        training=None,
        mask=None,
        return_loss_func=False,
        return_losses=False,
    ):
        h, index = inputs
        outputs, loss_func = nn_pool(h, index, return_loss_func=True)
        if return_loss_func:
            return outputs, loss_func
        else:
            return outputs


class PoolModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.pool = Pool()

    def call(self, inputs, training=None, mask=None):
        (pooled_h, pooled_index), loss_func = self.pool(
            inputs, training=training, return_loss_func=True
        )
        consume_layer_loss(loss_func)
        consume_layer_index(pooled_index)
        return pooled_h


PoolModel()([tf.ones([5, 4]), tf.constant([0, 0, 1])])


def consume_pick(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def pick(flag):
    # A triangle: the edge from the test straight into the merge carries the first `y`.
    y = tf.zeros([2])
    if flag:
        y = tf.ones([3])
    return y


consume_pick(pick(True))
