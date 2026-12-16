# Test: a `get` with a default on a section a parsed dictionary's `get` yields, itself with a
# default, yields the default beside an unseen value (wala/ML#1339).
import json


def sink(v):
    return v


assert (
    sink(json.loads('{"model": {"hidden": 3}}').get("model", {}).get("hidden", 768))
    == 3
)
