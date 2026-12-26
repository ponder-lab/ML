# Test that an array allocated with a size the analysis does not fold keeps its shape when a
# concatenation reads it as an element.
import numpy as np


def consume_positional(x):
    assert x.shape == (400, 8), x.shape
    assert x.dtype == np.float64, x.dtype


def consume_keyword(x):
    assert x.shape == (400, 8), x.shape
    assert x.dtype == np.float64, x.dtype


def consume_mixed(x):
    assert x.shape == (400, 8), x.shape
    assert x.dtype == np.float64, x.dtype


def consume_zeros(x):
    assert x.shape == (400,), x.shape
    assert x.dtype == np.float64, x.dtype


# An integer the analysis does not fold.
n = int(2e2)
mean = np.repeat(-1, 8)
cov = np.diag(np.repeat(2, 8))

a1 = np.random.multivariate_normal(mean, cov, n)
a2 = np.random.multivariate_normal(mean, cov, n)
consume_positional(np.concatenate((a1, a2), axis=0))

b1 = np.random.multivariate_normal(mean=mean, cov=cov, size=n)
b2 = np.random.multivariate_normal(mean=mean, cov=cov, size=n)
consume_keyword(np.concatenate((b1, b2), axis=0))

c1 = np.random.multivariate_normal(mean, cov, size=n)
c2 = np.random.multivariate_normal(mean, cov, size=n)
consume_mixed(np.concatenate((c1, c2), axis=0))

z1 = np.zeros(n)
z2 = np.zeros(n)
consume_zeros(np.concatenate((z1, z2)))
