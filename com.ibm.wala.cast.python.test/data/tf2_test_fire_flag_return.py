# Fixture for wala/ML#1498: a component `fire.Fire` runs returns a value from the arm its flag
# selects.
#
# Run with no arguments, `main` returns the `(4,)` tensor; run with `--tfrecords`, it returns the
# `(2, 3)` one. `fire.Fire` returns what the component returns, so `consume` may receive either.
import fire
import tensorflow as tf


def consume(t):
    assert t.shape in ((2, 3), (4,))


def main(tfrecords=False):
    if tfrecords:
        return tf.ones([2, 3])
    return tf.ones([4])


if __name__ == "__main__":
    consume(fire.Fire(main))
