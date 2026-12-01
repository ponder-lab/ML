# Test for wala/ML#1355: a function reads `SPECIAL`, which `from dict_constants import *` binds to a
# dict literal, and passes it to a call.
from dict_constants import *


def consume(t):
    pass


def build(special=None):
    x = special["x"]
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32
    consume(x)


def main():
    build(special=SPECIAL)


main()
