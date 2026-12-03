import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import value_and_grad
from numba import njit

from smoove.filter import IKfilter, Kfilter, Kfilter2
from smoove.smoother import RTSsmoother

jax.config.update("jax_enable_x64", True)

pmp = pytest.mark.parametrize


def func(x, a, b, c):
    return a * np.sin(b * x) * np.exp(c * x), a * b * np.cos(b * x) * np.exp(
        c * x
    ) + a * c * np.sin(b * x) * np.exp(c * x)


def func2(x, a, b):
    return jnp.exp(a * jnp.sin(b * x))


@pmp("a", (-10, 1, 20))
@pmp("b", (-5, 5))
@pmp("c", (-1, 0, 1))
@pmp("N", (128, 512))
def test_filtersmoother(a, b, c, N):
    np.random.seed(42)
    x = np.linspace(0.1, 0.9, N)  # np.sort(np.random.random(N))
    f, df = func(x, a, b, c)
    sigmas = np.ones(N)  # np.exp(np.random.randn(N))
    n = sigmas * np.random.randn(N)
    w = 1 / sigmas**2
    y = f + n

    # find optimal sigmaf by brute force
    sigmafs = np.linspace(0.1, 2 * N, 2 * N)
    m0 = np.array((f[0], df[0]), dtype=np.float64)
    P0 = np.array(((np.var(n), 0), (0, 1)), dtype=np.float64)
    H = np.zeros((1, 2), dtype=np.float64)
    H[0, 0] = 1
    Zs = np.zeros(2 * N)
    for i, sigmaf in enumerate(sigmafs):
        muf, covf, Z = Kfilter(sigmaf, x, y, w, m0, P0, H)
        Zs[i] = Z.squeeze()

    idx = np.where(Zs == Zs.min())[0][0]
    sigmaf = sigmafs[idx]
    muf, covf, Z = Kfilter(sigmaf, x, y, w, m0, P0, H)
    muf2, covf2, Z2 = Kfilter2(sigmaf, x, y, w, m0, P0, H)
    assert np.abs(muf - muf2).max() < 1e-12
    assert np.abs(covf - covf2).max() < 1e-12
    assert np.abs(Z - Z2) < 1e-12
    mus, covs = RTSsmoother(muf, covf, x, sigmaf)

    # check that at least 67% of the true function lies in the 1-sigma confidence intervals
    diff = f - mus[:, 0]
    Iin = np.abs(diff) <= np.sqrt(covs[:, 0, 0])
    frac_in = np.sum(Iin) / Iin.size
    assert frac_in >= 0.4


@pmp("a", (-1,))
@pmp("b", (15,))
@pmp("N", (128, 512))
def test_ifiltersmoother(a, b, N):
    np.random.seed(42)
    x = jnp.linspace(0.1, 0.9, N)
    fdf = value_and_grad(func2)
    f = np.zeros(N)
    df = np.zeros(N)
    for i in range(N):
        f[i], df[i] = fdf(x[i], a, b)
    sigmas = np.ones(N) * 0.1
    n = sigmas * np.random.randn(N)
    w = 1 / sigmas**2
    y = f + n

    x = np.asarray(x, dtype=np.float64)

    # find optimal sigmaf by brute force
    sigmafs = np.linspace(0.0001, 10, N)
    m0 = np.array((np.log(f[0]), 0.0), dtype=np.float64)
    P0 = np.array(((np.var(n), 0), (0, 1)), dtype=np.float64)
    H = np.zeros((1, 2), dtype=np.float64)
    H[0, 0] = 1
    Zs = np.zeros(N)

    @njit
    def h(x):
        return np.exp(H @ x)

    @njit
    def hjac(x):
        return np.exp(H @ x) * H

    for i, sigmaf in enumerate(sigmafs):
        muf, covf, Z = IKfilter(sigmaf, x, y, w, m0, P0, h, hjac)
        Zs[i] = Z.squeeze()

    I = np.isnan(Zs)
    Zs[I] = np.inf
    idx = np.where(Zs == Zs.min())[0][0]
    sigmaf = sigmafs[idx]
    print("optimal sigmaf:", sigmaf)
    muf, covf, Z = IKfilter(sigmaf, x, y, w, m0, P0, h, hjac)
    # mus, covs = RTSsmoother(muf, covf, x, sigmaf)

    import matplotlib.pyplot as plt

    plt.plot(x, f, "k", label="f")
    plt.plot(x, np.exp(muf[:, 0]), "b", label="mus")
    plt.errorbar(x, y, yerr=sigmas, fmt="rx", label="y")
    plt.show()

    # # check that at least 67% of the true function lies in the 1-sigma confidence intervals
    # diff = f - muf[:, 0]
    # Iin = np.abs(diff) <= np.sqrt(covf[:, 0, 0])
    # frac_in = np.sum(Iin) / Iin.size
    # assert frac_in >= 0.4
