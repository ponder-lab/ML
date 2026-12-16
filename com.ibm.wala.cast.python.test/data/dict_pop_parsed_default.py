# Test: a `pop` with a default on a parsed dictionary yields the default (wala/ML#1339).
import json


def sink(v):
    return v


assert sink(json.loads('{"a": 2}').pop("b", 411)) == 411
