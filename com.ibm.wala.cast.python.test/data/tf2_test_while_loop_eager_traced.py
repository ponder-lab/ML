# Test how a `tf.while_loop`'s loop variables are read where the loop runs eagerly and where it may
# run traced (wala/ML#1379). Run eagerly, the body sees the initial value and then what it last
# returned, and `shape_invariants` is ignored; run traced, it sees the invariant's shape.
import collections

import tensorflow as tf

Pair = collections.namedtuple("Pair", ["count", "value"])
Swapped = collections.namedtuple("Swapped", ["value", "count"])
Two = collections.namedtuple("Two", ["a", "b"])


def consume_sampled(x):
    assert x.shape == (2, 1) and x.dtype == tf.int32
    return x


def consume_unpacked_count(count):
    assert count.shape == () and count.dtype == tf.int32
    return count


def consume_unpacked_prev(prev):
    assert prev.shape == (2, 1) and prev.dtype == tf.int32
    return prev


def consume_unpacked_output(output):
    assert output.shape == (2, 4) and output.dtype == tf.int32
    return output


def consume_iterated(r):
    assert r.shape in ((), (2, 1)) and r.dtype == tf.int32
    return r


def consume_stacked(s):
    assert s.shape == (2, 2, 3) and s.dtype == tf.float32
    return s


def consume_concatenated(c):
    assert c.shape == (4, 3) and c.dtype == tf.float32
    return c


def consume_either(s):
    assert s.shape in ((2, 2, 3), (3, 2, 3)) and s.dtype == tf.float32
    return s


def consume_two_sites(s):
    assert s.shape in ((2, 2, 3), (3, 2, 3)) and s.dtype == tf.float32
    return s


def consume_nine(s):
    assert s.shape == (9, 2, 3) and s.dtype == tf.float32
    return s


def consume_ninth(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_rank_change(x):
    assert x.shape in ((3,), (2, 2)) and x.dtype == tf.float32
    return x


def consume_repeated(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_rank_growth(x):
    assert x.shape == (1, 1, 3) and x.dtype == tf.float32
    return x


def consume_stacked_growth(x):
    assert x.shape == (2, 2, 3) and x.dtype == tf.float32
    return x


def consume_named_field(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_named_index(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_named_unpacked(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_listed_named(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_body_value(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_swapped(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_named_stack(s):
    assert s.shape == (2, 2, 3) and s.dtype == tf.float32
    return s


def consume_named_growth(acc):
    assert acc.shape == (3, 4) and acc.dtype == tf.float32
    return acc


def consume_bare(x):
    return x


def consume_keyed(v):
    assert v.shape == (2, 3) and v.dtype == tf.float32
    return v


def consume_decoded(enc_out):
    assert enc_out.shape == (3, 5, 8) and enc_out.dtype == tf.float32
    return enc_out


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


def unpack(n):
    # As a text sampler's loop, unpacked into names: the count and the samples keep their shapes,
    # and the output grows by one sample per iteration.
    def cond(i, prev, output):
        return i < n

    def body(i, prev, output):
        samples = tf.ones([2, 1], dtype=tf.int32)
        return i + 1, samples, tf.concat([output, samples], axis=1)

    start = tf.zeros([2, 1], dtype=tf.int32)
    count, prev, output = tf.while_loop(cond, body, [tf.constant(0), start, start])
    assert int(count) == n
    consume_unpacked_count(count)
    consume_unpacked_prev(prev)
    consume_unpacked_output(output)


def iterate(n):
    # The result iterated as a list: each element is one loop variable's last value.
    def cond(i, prev):
        return i < n

    def body(i, prev):
        return i + 1, tf.ones([2, 1], dtype=tf.int32)

    result = tf.while_loop(
        cond, body, [tf.constant(0), tf.zeros([2, 1], dtype=tf.int32)]
    )
    # The result has one element per loop variable. Run eagerly, TensorFlow 2.9 returns a tuple
    # for a list of two; traced, a list.
    assert isinstance(result, tuple) and len(result) == 2
    for r in result:
        consume_iterated(r)


def stack_result(n):
    # The result passed whole to an operation over a list of tensors.
    def cond(x, y):
        return tf.reduce_sum(x) < n

    def body(x, y):
        return x + 1.0, y + 1.0

    start = tf.zeros([2, 3])
    listed = tf.while_loop(cond, body, [start, start])
    assert isinstance(listed, tuple) and len(listed) == 2
    consume_stacked(tf.stack(listed))
    tupled = tf.while_loop(cond, body, (start, start))
    assert isinstance(tupled, tuple) and len(tupled) == 2
    consume_concatenated(tf.concat(tupled, 0))


def stack_either(flag):
    # Loop variables that are lists of two or of three, one call: a run stacks two or three.
    def cond(*vs):
        return tf.reduce_sum(vs[0]) < 12.0

    def body(*vs):
        return [v + 1.0 for v in vs]

    start = tf.zeros([2, 3])
    vs = [start, start] if flag else [start, start, start]
    result = tf.while_loop(cond, body, vs)
    assert len(result) == len(vs)
    consume_either(tf.stack(result))


def stack_two_sites():
    # Two calls, one of two loop variables and one of three: each stacks its own count.
    def cond(*vs):
        return tf.reduce_sum(vs[0]) < 12.0

    def body(*vs):
        return [v + 1.0 for v in vs]

    start = tf.zeros([2, 3])
    two = tf.while_loop(cond, body, [start, start])
    assert len(two) == 2
    consume_two_sites(tf.stack(two))
    three = tf.while_loop(cond, body, [start, start, start])
    assert len(three) == 3
    consume_two_sites(tf.stack(three))


def stack_nine():
    # Nine loop variables, one more than the summary passes the condition and the body: the result
    # still has nine.
    def cond(*vs):
        return tf.reduce_sum(vs[0]) < 12.0

    def body(*vs):
        return [v + 1.0 for v in vs]

    start = tf.zeros([2, 3])
    result = tf.while_loop(
        cond, body, [start, start, start, start, start, start, start, start, start]
    )
    assert len(result) == 9
    consume_ninth(result[8])
    consume_nine(tf.stack(result))


def rank_change(n):
    # A body that returns a value of another rank than the loop variable's initial one, which an
    # unknown-rank invariant allows: no initial value pairs with what the body returns.
    def cond(i, x):
        return i < n

    def body(i, x):
        return i + 1, tf.ones([2, 2])

    _, x = tf.while_loop(
        cond,
        body,
        [tf.constant(0), tf.zeros([3])],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape(None)],
    )
    consume_rank_change(x)


def repeated():
    # Loop variables made by repeating a list, which has its elements in contents, not positions.
    def cond(*vs):
        return tf.reduce_sum(vs[0]) < 12.0

    def body(*vs):
        return [v + 1.0 for v in vs]

    result = tf.while_loop(cond, body, [tf.zeros([2, 3])] * 3)
    assert len(result) == 3
    first, _, _ = result
    consume_repeated(first)


def rank_growth(n):
    # A body that adds an axis to the loop variable on every iteration (wala/ML#1385).
    def cond(i, x):
        return i < n

    def body(i, x):
        return i + 1, tf.expand_dims(x, 0)

    count, x = tf.while_loop(
        cond,
        body,
        [tf.constant(0), tf.zeros([3])],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape(None)],
    )
    assert int(count) == n
    consume_rank_growth(x)


def stacked_growth(n):
    # A body that stacks the loop variable with itself on every iteration (wala/ML#1385).
    def cond(i, x):
        return i < n

    def body(i, x):
        return i + 1, tf.stack([x, x])

    count, x = tf.while_loop(
        cond,
        body,
        [tf.constant(0), tf.zeros([3])],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape(None)],
    )
    assert int(count) == n
    consume_stacked_growth(x)


def named(n):
    # Loop variables in a namedtuple, which the loop returns as one.
    def cond(count, value):
        return count < n

    def body(count, value):
        return Pair(count + 1, value * 2.0)

    result = tf.while_loop(cond, body, Pair(tf.constant(0), tf.ones([2, 3])))
    assert isinstance(result, Pair) and int(result.count) == n
    consume_named_field(result.value)
    consume_named_index(result[1])
    _, value = result
    consume_named_unpacked(value)


def listed_named(n):
    # A namedtuple as the one loop variable in a list, whose field the body reads.
    def cond(p):
        return p.count < n

    def body(p):
        consume_body_value(p.value)
        return [Pair(p.count + 1, p.value * 2.0)]

    result = tf.while_loop(cond, body, [Pair(tf.constant(0), tf.ones([2, 3]))])
    assert isinstance(result, list) and isinstance(result[0], Pair)
    assert int(result[0].count) == n
    consume_listed_named(result[0].value)


def swapped(flag):
    # Loop variables in either of two namedtuple types, whose fields are in swapped orders.
    def cond(*vs):
        return (vs[0] if flag else vs[1]) < 3

    def body(*vs):
        if flag:
            return Pair(vs[0] + 1, vs[1] * 2.0)
        return Swapped(vs[0] * 2.0, vs[1] + 1)

    if flag:
        start = Pair(tf.constant(0), tf.ones([2, 3]))
    else:
        start = Swapped(tf.ones([2, 3]), tf.constant(0))
    result = tf.while_loop(cond, body, start)
    assert isinstance(result, Pair if flag else Swapped)
    consume_swapped(result.value)


def named_stack():
    # Two loop variables in a namedtuple, stacked after the loop.
    def cond(a, b):
        return tf.reduce_sum(a) < 12.0

    def body(a, b):
        return Two(a + 1.0, b + 1.0)

    result = tf.while_loop(cond, body, Two(tf.zeros([2, 3]), tf.zeros([2, 3])))
    assert len(result) == 2
    consume_named_stack(tf.stack(result))


def named_growth(n):
    # A namedtuple loop variable the body grows, read by name after the loop.
    def cond(count, value):
        return count < n

    def body(count, value):
        return Pair(count + 1, tf.concat([value, tf.ones([1, 4])], 0))

    result = tf.while_loop(cond, body, Pair(tf.constant(0), tf.zeros([0, 4])))
    consume_named_growth(result.value)


def bare():
    # A tensor as the loop variables, which TensorFlow rejects, so `consume_bare` is never called.
    try:
        x = tf.while_loop(lambda i: i < 3, lambda i: (tf.add(i, 1),), tf.constant(1))
        consume_bare(x)
        raise AssertionError("tf.while_loop accepted a tensor as its loop variables")
    except TypeError:
        pass


def keyed(n):
    # A dict as the one loop variable in a list.
    def cond(d):
        return d["count"] < n

    def body(d):
        return [{"count": d["count"] + 1, "value": d["value"] * 2.0}]

    result = tf.while_loop(
        cond, body, [{"count": tf.constant(0), "value": tf.ones([2, 3])}]
    )
    assert isinstance(result, list) and len(result) == 1
    assert int(result[0]["count"]) == n
    consume_keyed(result[0]["value"])


def decode(enc_out):
    consume_decoded(enc_out)
    return enc_out


def eight(n):
    # As a streaming decoder's feature loop: eight loop variables, an accumulator seeded empty on
    # axis 0 whose invariant leaves its first two axes open, unpacked, and the accumulator passed
    # on to another function.
    def cond(i, step, acc, mask, a, b, c, d):
        return i < n

    def body(i, step, acc, mask, a, b, c, d):
        return (
            i + 1,
            step,
            tf.concat([acc, tf.ones([1, 5, 8])], axis=0),
            mask,
            a,
            b,
            c,
            d,
        )

    zero = tf.constant(0)
    result = tf.while_loop(
        cond,
        body,
        [zero, zero, tf.zeros([0, 5, 8]), tf.ones([2]), zero, zero, zero, zero],
        shape_invariants=[
            tf.TensorShape([]),
            tf.TensorShape([]),
            tf.TensorShape([None, None, 8]),
            tf.TensorShape([2]),
            tf.TensorShape([]),
            tf.TensorShape([]),
            tf.TensorShape([]),
            tf.TensorShape([]),
        ],
    )
    assert isinstance(result, tuple) and len(result) == 8
    _, _, acc, mask, _, _, _, _ = result
    assert int(result[0]) == n
    return decode(acc)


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
unpack(3)
iterate(3)
stack_result(12.0)
stack_either(True)
stack_either(False)
stack_two_sites()
stack_nine()
rank_change(1)
repeated()
rank_growth(2)
stacked_growth(2)
named(3)
listed_named(3)
swapped(True)
swapped(False)
named_stack()
named_growth(3)
bare()
keyed(3)
eight(3)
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
