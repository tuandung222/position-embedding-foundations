import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(20261224)


def random_orthogonal(rng, dim):
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q * np.sign(np.diag(r))
