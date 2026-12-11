# A value the analysis cannot resolve passed to a parameter (wala/ML#1459).
import json

import numpy as np
import tensorflow as tf


def f(x):
    return x


f(json.loads("1"))
