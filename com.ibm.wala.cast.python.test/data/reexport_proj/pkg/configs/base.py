# This module imports from its own package, whose `__init__` imports this module, a cycle Python runs
# because `__init__` binds `RootConfig` first (wala/ML#1400).
from pkg.configs import RootConfig


class OtherConfig(RootConfig):
    pass


class Config:
    def __init__(self, filters=16, max_filters=1024, scales=[4, 4], **kwargs):
        self.filters = filters
        self.max_filters = max_filters
        self.scales = scales
