# Test: a `get` with a default on a parsed dictionary yields the default (wala/ML#1339).
import json


def sink(v):
    return v


assert sink(json.loads('{"a": 2}').get("b", 401)) == 401
