# Fixture for wala/ML#1496: an inherited `__init__` binds the parameters a construction leaves out to
# their defaults.
#
# Each subclass below defines no `__init__`, so constructing it runs the one it inherits, and a
# parameter the construction doesn't pass takes that initializer's default.
import numpy as np


def consume(x):
    pass


def consume_beside_argument(x):
    pass


def consume_grandparent(x):
    pass


def consume_keywords(x):
    pass


class Base:
    def __init__(self, x=np.zeros([3], dtype=np.float32)):
        self.x = x


class Sub(Base):
    pass


class PairBase:
    def __init__(self, a, b=np.zeros([4], dtype=np.float32)):
        self.a = a
        self.b = b


class PairSub(PairBase):
    pass


class Middle(Base):
    pass


class Leaf(Middle):
    pass


class KeywordBase:
    def __init__(self, stage=None, x=np.zeros([5], dtype=np.float32), **kwargs):
        self.stage = stage
        self.x = x


class KeywordSub(KeywordBase):
    pass


sub = Sub()
assert sub.x.shape == (3,)
consume(sub.x)

pair = PairSub(np.zeros([2], dtype=np.int32))
assert pair.b.shape == (4,)
consume_beside_argument(pair.b)

leaf = Leaf()
assert leaf.x.shape == (3,)
consume_grandparent(leaf.x)

keywords = KeywordSub(stage="train", extra=True)
assert keywords.x.shape == (5,)
consume_keywords(keywords.x)
