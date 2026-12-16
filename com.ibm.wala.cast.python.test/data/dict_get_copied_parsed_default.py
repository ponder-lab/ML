# Test: a `get` with a default on a dictionary filled from a parsed dictionary's items yields the
# default beside an unseen value (wala/ML#1339).
import json


def sink(v):
    return v


d = {}
for k, v in json.loads('{"h": 3}').items():
    d[k] = v
assert sink(d.get("h", 4096)) == 3
