# A `min` of int arithmetic (wala/ML#1129) over the values of a config whose base is re-exported by its
# package (wala/ML#1400). Every value is an int at run time.
import yaml

from pkg.configs import ForwardingConfig


def consume(filters):
    assert isinstance(filters, int)
    return filters


def build(config):
    in_chs = config.filters
    for scale in config.scales:
        out_chs = min(in_chs * scale, config.max_filters)
        consume(out_chs)
        in_chs = out_chs


params = yaml.safe_load("{filters: 16, max_filters: 1024, scales: [4, 4]}")
build(ForwardingConfig(**params))
