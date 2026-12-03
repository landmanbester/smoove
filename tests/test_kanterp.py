import os
import subprocess
import sys
import time

import numpy as np
import pytest

from smoove.kanterp import kanterp

pmp = pytest.mark.parametrize


def func(x, a, b, c):
    return a * np.sin(b * x) * np.exp(c * x), a * b * np.cos(b * x) * np.exp(
        c * x
    ) + a * c * np.sin(b * x) * np.exp(c * x)


@pmp("a", (-10, 20))
@pmp("b", (-5, 5))
@pmp("c", (-1, 1))
@pmp("N", (128, 256))
def test_kanterp(a, b, c, N):
    np.random.seed(42)
    x = np.linspace(0.1, 0.9, N)
    f, df = func(x, a, b, c)
    sigman = np.ones(N)
    # sigman = np.exp(np.random.randn(N)) #/10000
    n = sigman * np.random.randn(N)
    w = 1 / sigman**2
    y = f + n

    # add outliers
    for _i in range(int(0.1 * N)):
        idx = np.random.randint(0, N)
        y[idx] += 10 * np.random.randn()

    theta, muf, covf, nu_out = kanterp(x, y, w, niter=100, nu=2)

    diff = f - muf

    Iin = np.abs(diff) <= np.sqrt(covf)
    frac_in = np.sum(Iin) / Iin.size
    # about 67% needs to be within contours but that doe snot always work
    assert frac_in >= 0.4


def binned_data(N=32, nzero=3, outlier=3.0, noise=0.1, seed=0):
    """Smooth trend with count-like weights, empty bins and one outlier bin.

    The noise scales as 1/sqrt(w), as kanterp's model assumes.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.02, 0.98, N)
    f = 0.3 - 1.2 * x + 0.4 * np.sin(6 * x)
    w = rng.integers(50, 5000, N).astype(float)
    y = f + noise * np.sqrt(w.mean() / w) * rng.standard_normal(N)
    zero = rng.choice(np.setdiff1d(np.arange(N), [N // 2]), nzero, replace=False)
    w[zero] = 0.0
    y[zero] = -np.inf  # log of an empty bin
    y[N // 2] += outlier
    return x, y, w, f, zero


def test_kanterp_small_binned():
    x, y, w, f, zero = binned_data()
    theta, muf, covf, nu = kanterp(x, y, w)
    assert np.all(np.isfinite(muf)) and np.all(np.isfinite(covf))
    assert np.all(covf > 0)
    assert np.all(np.isfinite(theta)) and np.isfinite(nu)
    # the outlier bin follows the trend, not the outlier
    assert abs(muf[16] - f[16]) < 0.3
    # empty bins are interpolated
    assert np.max(np.abs(muf[zero] - f[zero])) < 0.3
    assert np.sqrt(np.mean((muf - f) ** 2)) < 0.15


@pmp("seed", range(5))
def test_kanterp_many_outliers(seed):
    """Four large outliers in 32 bins must not flatten the fit.

    Without the grid start the optimiser could get stuck on the evidence plateau at
    small sigmaf, which fits a straight line through the trend.
    """
    x, y, w, f, zero = binned_data(nzero=0, outlier=0.0, seed=seed)
    rng = np.random.default_rng(100 + seed)
    idx = rng.choice(x.size, 4, replace=False)
    y[idx] += 3.0 * rng.choice([-1.0, 1.0], 4)
    res = kanterp(x, y, w)
    assert np.sqrt(np.mean((res.muf - f) ** 2)) < 0.12


def test_kanterp_lognormal_powerlaw():
    """log-normal scatter around a power law in baseline length is recovered."""
    rng = np.random.default_rng(1)
    N = 32
    b = np.geomspace(10.0, 8000.0, N)  # bin centres, arbitrary units
    x = np.log(b)  # not normalised: kanterp handles the domain
    w = rng.integers(50, 5000, N).astype(float)
    s = 3.0 * b**-0.7 * np.exp(0.1 * np.sqrt(w.mean() / w) * rng.standard_normal(N))
    ftrue = np.log(3.0) - 0.7 * x
    res = kanterp(x, np.log(s), w)
    assert np.sqrt(np.mean((res.muf - ftrue) ** 2)) < 0.05


def test_kanterp_result_named():
    x, y, w, _, _ = binned_data()
    res = kanterp(x, y, w)
    assert res.theta.shape == (2,)
    assert res.muf.shape == res.covf.shape == x.shape
    assert isinstance(res.nu, float)


def test_kanterp_fixed_nu():
    x, y, w, _, _ = binned_data()
    assert kanterp(x, y, w, nu=5.0, fixed_nu=True).nu == 5.0
    assert kanterp(x, y, w, nu=5.0).nu != 5.0


def test_kanterp_gaussian_limit():
    """nu = inf with fixed_nu is plain Gaussian smoothing, and close to a large fixed nu."""
    x, y, w, _, _ = binned_data(outlier=0.0)
    res = kanterp(x, y, w, nu=np.inf, fixed_nu=True)
    assert np.all(np.isfinite(res.muf)) and res.nu == np.inf
    res2 = kanterp(x, y, w, nu=1e6, fixed_nu=True)
    np.testing.assert_allclose(res2.muf, res.muf, atol=1e-3)
    with pytest.raises(ValueError):
        kanterp(x, y, w, nu=np.inf)


@pmp("theta0", [1.0, (1.0, 2.0, 3.0), (1.0, -1.0), (np.nan, 1.0)])
def test_kanterp_invalid_theta0(theta0):
    with pytest.raises(ValueError, match="theta0"):
        kanterp(*_valid(), theta0=theta0)


@pmp("seed", range(10))
def test_kanterp_fits_nu(seed):
    """nu is fitted even when muf converges early; clean data come out near Gaussian."""
    x, y, w, _, _ = binned_data(outlier=0.0, seed=seed)
    assert kanterp(x, y, w).nu > 10.0
    assert kanterp(x, np.full_like(y, 1.5), w).nu > 10.0  # constant data


def test_kanterp_scale_invariance():
    x, y, w, _, _ = binned_data()
    res = kanterp(x, y, w)
    res2 = kanterp(1000 * x + 5, 7 * y + 3, 1e-3 * w)
    np.testing.assert_allclose((res2.muf - 3) / 7, res.muf, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res2.covf / 49, res.covf, rtol=1e-5)
    # sigmaf is in units of y / x**1.5 and sigman in units of y * sqrt(w)
    np.testing.assert_allclose(
        res2.theta, res.theta * [7 / 1000**1.5, 7 * np.sqrt(1e-3)], rtol=1e-5
    )


def test_kanterp_warm_start():
    x, y, w, _, _ = binned_data()
    res = kanterp(x, y, w)
    res2 = kanterp(x, y, w, theta0=res.theta)
    np.testing.assert_allclose(res2.muf, res.muf, atol=1e-4)


def test_kanterp_deterministic():
    x, y, w, _, _ = binned_data()
    state = np.random.get_state()
    res = kanterp(x, y, w)
    res2 = kanterp(x, y, w)
    assert np.array_equal(res.muf, res2.muf) and np.array_equal(res.covf, res2.covf)
    assert np.array_equal(np.random.get_state()[1], state[1])


def test_kanterp_three_points():
    x, y, w, f, _ = binned_data(N=8, nzero=5, outlier=0.0)
    assert np.count_nonzero(w) == 3
    res = kanterp(x, y, w)
    assert np.all(np.isfinite(res.muf)) and np.all(res.covf > 0)


def _valid():
    x, y, w, _, _ = binned_data()
    return x, y, w


@pmp(
    "change",
    [
        lambda x, y, w: (x[::-1], y, w),  # decreasing
        lambda x, y, w: (np.r_[x[0], x[:-1]], y, w),  # repeated value
        lambda x, y, w: (x, y[:-1], w),  # shape mismatch
        lambda x, y, w: (x, y, -w),  # negative weights
        lambda x, y, w: (x, y, np.where(np.arange(x.size) < 30, 0.0, w)),  # 2 points
        lambda x, y, w: (x, np.where(w > 0, np.nan, y), w),  # nan data with w > 0
        lambda x, y, w: (np.where(np.arange(x.size) == 3, np.nan, x), y, w),  # nan x
        lambda x, y, w: (x, y, np.r_[np.zeros(x.size - 3), 1e3, 1e3, 5e-324]),  # underflow
    ],
)
def test_kanterp_invalid_inputs(change):
    with pytest.raises(ValueError, match="^(x|y|w|kanterp)"):
        kanterp(*change(*_valid()))


def test_kanterp_raises_when_smoother_fails(monkeypatch):
    import smoove.kanterp as mod

    def nan_smoother(m, P, x, sigmaf):
        return np.full_like(m, np.nan), np.full_like(P, np.nan)

    monkeypatch.setattr(mod, "RTSsmoother_fast", nan_smoother)
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError):
        kanterp(*_valid())


def test_kanterp_recovers_from_smoother_failure(monkeypatch):
    """A failure above some sigmaf is avoided by refitting with sigmaf capped."""
    import smoove.kanterp as mod

    x, y, w, f, _ = binned_data()
    ref = kanterp(x, y, w)
    seen = []
    orig = mod.RTSsmoother_fast

    def spy(m, P, x, sigmaf):
        seen.append(sigmaf)
        return orig(m, P, x, sigmaf)

    monkeypatch.setattr(mod, "RTSsmoother_fast", spy)
    kanterp(x, y, w)
    threshold = 0.8 * max(seen)

    def flaky(m, P, x, sigmaf):
        if sigmaf > threshold:
            return np.full_like(m, np.nan), np.full_like(P, np.nan)
        return orig(m, P, x, sigmaf)

    monkeypatch.setattr(mod, "RTSsmoother_fast", flaky)
    with pytest.warns(RuntimeWarning, match="non-finite"):
        res = kanterp(x, y, w)
    assert np.all(np.isfinite(res.muf))
    assert np.sqrt(np.mean((res.muf - f) ** 2)) < 2 * np.sqrt(np.mean((ref.muf - f) ** 2)) + 0.02


def test_kanterp_speed():
    """pfb-imaging calls kanterp thousands of times on ~32 bins.

    The best of several runs measures the cost of the algorithm rather than the load
    on the machine. Shared CI runners are several times slower, so they get 3x the
    10 ms budget, which still catches a regression to the ~40 ms of the old version.
    """
    x, y, w, _, _ = binned_data()
    kanterp(x, y, w)  # compile
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        kanterp(x, y, w)
        times.append(time.perf_counter() - t0)
    budget = 30e-3 if os.environ.get("CI") else 10e-3
    assert min(times) < budget


def test_import_without_extras():
    """import smoove.kanterp must not pull in the optional dependencies."""
    code = (
        "import sys, smoove.kanterp; "
        "heavy = {'jax', 'optax', 'jaxtyping', 'sympy', 'matplotlib'}; "
        "print(sorted(heavy & {m.split('.')[0] for m in sys.modules}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
