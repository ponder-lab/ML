# Test: `vars()` with no argument, which returns the caller's locals, holds nothing the analysis
# reads (wala/ML#1497).


def sink(v):
    return v


def f():
    width = 461
    return sink(vars()["width"])


assert f() == 461
