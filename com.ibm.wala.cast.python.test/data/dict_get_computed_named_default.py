# Test: a `get` with a default whose key is not a constant, on a dictionary whose entries are all
# seen, yields every entry and the default alone (wala/ML#1517).
def sink(v):
    return v


d = {"h": 3, "w": 7}
for k in ["h", "w"]:
    assert sink(d.get(k, 4096)) in (3, 7)
