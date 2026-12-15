# Fixture for wala/ML#1498: a flag that `fire.Fire` binds from the command line selects an arm.
#
# Run with no arguments, `main` takes the `else` arm; run with `--tfrecords`, it takes the `if` arm.
# Both arms are the program's, so both consumers are reached.
import fire
import tensorflow as tf


def consume_records(t):
    assert t.shape == (2, 3)


def consume_slices(t):
    assert t.shape == (4,)


def main(tfrecords=False):
    if tfrecords:
        consume_records(tf.ones([2, 3]))
    else:
        consume_slices(tf.ones([4]))


if __name__ == "__main__":
    fire.Fire(main)
