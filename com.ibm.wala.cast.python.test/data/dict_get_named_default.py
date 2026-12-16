# Test: a `get` with a default on a dictionary filled under names the analysis reads yields the
# stored value and the default alone (wala/ML#1339).
def sink(v):
    return v


d = {}
for k in ["h", "w"]:
    d[k] = 3
assert sink(d.get("h", 4096)) == 3
