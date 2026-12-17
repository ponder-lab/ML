# Test: a `get` with a default on an instance of a class that extends `dict`, filled from a parsed
# dictionary's items, yields the default beside an unseen value (wala/ML#1500, wala/ML#1339).
import json


class MyDict(dict):
    __setattr__ = dict.__setitem__
    __getattr__ = dict.__getitem__


def sink(v):
    return v


def dict_to_object(source):
    if not isinstance(source, dict):
        return source
    inst = MyDict()
    for k, v in source.items():
        inst[k] = dict_to_object(v)
    return inst


param = dict_to_object(json.loads('{"h": 3}'))
assert sink(param.get("h", 4096)) == 3
