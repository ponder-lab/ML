# Test: a `get` with a default whose key is not a constant, on a dictionary one of whose entries is
# a value the analysis does not see, yields that entry's unseen value beside the seen one and the
# default (wala/ML#1517).
import json


def sink(v):
    return v


d = {"h": json.loads("3"), "w": 7}
for k in ["h", "w"]:
    assert sink(d.get(k, 4096)) in (3, 7)
