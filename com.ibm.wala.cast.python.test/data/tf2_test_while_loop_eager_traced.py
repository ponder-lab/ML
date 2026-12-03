# Test how a `tf.while_loop`'s loop variables are read where the loop runs eagerly and where it may
# run traced (wala/ML#1379). Run eagerly, the body sees the initial value and then what it last
# returned, and `shape_invariants` is ignored; run traced, it sees the invariant's shape.
import tensorflow as tf


def consume_sampled(x):
    assert x.shape == (2, 1) and x.dtype == tf.int32
    return x


def consume_eager_growth(acc):
    assert acc.shape[0] >= 0 and acc.shape[1] == 4
    return acc


def consume_two_callers(acc):
    assert acc.shape in ((2, 4), (3, 4))
    return acc


def consume_fit_growth(acc):
    assert acc.shape[1] == 4
    return acc


def consume_predict_growth(acc):
    assert acc.shape[0] >= 0 and acc.shape[1] == 4
    return acc


def consume_run_eagerly_growth(acc):
    assert acc.shape[0] >= 0 and acc.shape[1] == 4
    return acc


def consume_factory_growth(acc):
    assert acc.shape[1] == 4
    return acc


def consume_jit_growth(acc):
    assert acc.shape[1] == 4
    return acc


def consume_bound_growth(acc):
    assert acc.shape[1] == 4
    return acc


def consume_wrapped_method_growth(acc):
    assert acc.shape[1] == 4
    return acc


@tf.function(input_signature=[tf.TensorSpec([], tf.int32)])
def grow_with_signature(n):
    return pick(tf.zeros([0, 4]), consume_factory_growth, n)


@tf.function(jit_compile=False)
def grow_with_option(n):
    return pick(tf.zeros([0, 4]), consume_jit_growth, n)


class Stepper:
    def __init__(self):
        self.step = tf.function(self._step)

    def _step(self, n):
        return pick(tf.zeros([0, 4]), consume_bound_growth, n)


class Grower:
    def grow(self, n):
        return pick(tf.zeros([0, 4]), consume_wrapped_method_growth, n)


def sample(n):
    # As a text sampler's loop: the samples keep their shape, and the invariant leaves an axis
    # `None` that no eager iteration needs.
    def cond(i, prev):
        return i < n

    def body(i, prev):
        consume_sampled(prev)
        return i + 1, tf.ones([2, 1], dtype=tf.int32)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), tf.zeros([2, 1], dtype=tf.int32)],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([2, None])],
    )[1]


def grow_eagerly(n):
    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_eager_growth(acc)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), tf.zeros([0, 4])],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, 4])],
    )[1]


def keep(acc, n):
    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_two_callers(acc)
        return i + 1, acc + 1.0

    return tf.while_loop(cond, body, [tf.constant(0), acc])[1]


def pick(acc, consume, n=2):
    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume(acc)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), acc],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, 4])],
    )[1]


class Picker(tf.keras.Model):
    def __init__(self, consume):
        super().__init__()
        self.dense = tf.keras.layers.Dense(4)
        self.consume = consume

    def call(self, x):
        return self.dense(x)

    def train_step(self, data):
        x, y = data
        pick(tf.zeros([0, 4]), self.consume)
        return {}

    def predict(self, x):
        return pick(tf.zeros([0, 4]), consume_predict_growth)


sample(3)
grow_eagerly(3)
keep(tf.zeros([2, 4]), 2)
keep(tf.zeros([3, 4]), 2)

traced = Picker(consume_fit_growth)
traced.compile(optimizer="sgd", loss="mse")
traced.fit(tf.ones([4, 4]), tf.ones([4, 4]), epochs=1, verbose=0)
traced.predict(tf.ones([4, 4]))

grow_with_signature(tf.constant(2))
grow_with_option(tf.constant(2))
Stepper().step(tf.constant(2))
tf.function(Grower().grow)(tf.constant(2))

eager = Picker(consume_run_eagerly_growth)
eager.compile(optimizer="sgd", loss="mse", run_eagerly=True)
eager.fit(tf.ones([4, 4]), tf.ones([4, 4]), epochs=1, verbose=0)
