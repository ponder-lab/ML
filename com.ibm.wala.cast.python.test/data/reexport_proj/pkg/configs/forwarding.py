# The base is imported through the package's own `__init__`, which has bound it when this module
# runs (wala/ML#1400).
from pkg.configs import Config


class ForwardingConfig(Config):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
