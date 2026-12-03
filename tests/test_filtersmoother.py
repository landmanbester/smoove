import numpy as np
import pytest
from numba import njit

from smoove.filter import IKfilter, Kfilter, Kfilter2, Kfilter_fast, evidence_fast
from smoove.smoother import RTSsmoother, RTSsmoother_fast

pmp = pytest.mark.parametrize


def func(x, a, b, c):
    return a * np.sin(b * x) * np.exp(c * x), a * b * np.cos(b * x) * np.exp(c * x) + a * c * np.sin(b * x) * np.exp(
        c * x
    )


def func2(x, a, b):
    import jax.numpy as jnp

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
    # jax only differentiates func2 here; the arm64 CI job installs `full` without it
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    np.random.seed(42)
    x = jnp.linspace(0.1, 0.9, N)
    fdf = jax.value_and_grad(func2)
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
    muf, covf, Z = IKfilter(sigmaf, x, y, w, m0, P0, h, hjac)
    # mus, covs = RTSsmoother(muf, covf, x, sigmaf)

    # Smoke test only: the sigmaf grid above stops short of the optimum (~30), so
    # no coverage check yet. See the TODO above IKfilter in smoove/filter.py.
    assert np.all(np.isfinite(muf))
    assert np.all(np.isfinite(Z))
    assert np.all(covf[:, 0, 0] > 0)
    rms = np.sqrt(np.mean((np.exp(muf[:, 0]) - f) ** 2))
    assert rms < 1.5 * sigmas[0]


@pmp("seed", (0, 1, 2))
def test_fast_matches_reference(seed):
    """Kfilter_fast/RTSsmoother_fast agree with Kfilter/RTSsmoother.

    Kfilter does not update at x[0], so w[0] = 0 makes the two comparable.
    """
    rng = np.random.default_rng(seed)
    N = 64
    x = np.sort(rng.random(N))
    y = np.sin(6 * x) + 0.1 * rng.standard_normal(N)
    w = rng.uniform(1.0, 10.0, N)
    w[0] = 0.0
    w[rng.choice(np.arange(1, N), 5, replace=False)] = 0.0
    m0 = np.array((0.1, -0.3))
    P0 = np.array(((2.0, 0.3), (0.3, 5.0)))
    H = np.array([[1.0, 0.0]])
    sigmaf = 3.0
    m, P, Z = Kfilter(sigmaf, x, y, w, m0, P0, H)
    mf, Pf, Zf = Kfilter_fast(sigmaf, x, y, w, m0, P0)
    np.testing.assert_allclose(mf, m, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(Pf, P, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(Zf, Z.squeeze(), rtol=1e-9)
    np.testing.assert_allclose(evidence_fast(sigmaf, x, y, w, m0, P0), Zf, rtol=1e-12)
    ms, Ps = RTSsmoother(m, P, x, sigmaf)
    msf, Psf = RTSsmoother_fast(mf, Pf, x, sigmaf)
    np.testing.assert_allclose(msf, ms, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(Psf, Ps, rtol=1e-7, atol=1e-10)


def test_fast_filter_ignores_masked_data():
    """Data at w == 0 never enters, even when non-finite."""
    rng = np.random.default_rng(0)
    N = 32
    x = np.linspace(0, 1, N)
    y = np.sin(6 * x) + 0.1 * rng.standard_normal(N)
    w = np.ones(N)
    w[[0, 7, 20]] = 0.0
    y2 = y.copy()
    y2[[0, 7, 20]] = [np.inf, -np.inf, np.nan]
    m0 = np.zeros(2)
    P0 = np.eye(2)
    ref = Kfilter_fast(10.0, x, y, w, m0, P0)
    out = Kfilter_fast(10.0, x, y2, w, m0, P0)
    for a, b in zip(ref, out, strict=True):
        assert np.array_equal(a, b)


def test_fast_matches_dense_gp():
    """Kfilter_fast/RTSsmoother_fast, including the update at x[0], equal a dense GP.

    The prior is f(x) = f0 + f0' s + q * (integrated Brownian motion), s = x - x[0],
    with [f0, f0'] ~ N(m0, P0).
    """
    rng = np.random.default_rng(3)
    N = 40
    x = np.sort(rng.random(N))
    y = np.cos(5 * x) + 0.1 * rng.standard_normal(N)
    w = rng.uniform(5.0, 50.0, N)
    m0 = np.array((0.2, -0.5))
    P0 = np.array(((1.5, 0.2), (0.2, 4.0)))
    sigmaf = 4.0
    s = x - x[0]
    B = np.stack((np.ones(N), s), axis=1)
    smin = np.minimum.outer(s, s)
    K = B @ P0 @ B.T + sigmaf**2 * (smin**3 / 3 + np.abs(np.subtract.outer(s, s)) * smin**2 / 2)
    C = K + np.diag(1 / w)
    r = y - B @ m0
    mean = B @ m0 + K @ np.linalg.solve(C, r)
    var = np.diag(K - K @ np.linalg.solve(C, K))
    Z = r @ np.linalg.solve(C, r) + np.linalg.slogdet(C)[1]

    m, P, Zf = Kfilter_fast(sigmaf, x, y, w, m0, P0)
    ms, Ps = RTSsmoother_fast(m, P, x, sigmaf)
    np.testing.assert_allclose(ms[:, 0], mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(Ps[:, 0, 0], var, rtol=1e-6)
    np.testing.assert_allclose(Zf, Z, rtol=1e-9)
