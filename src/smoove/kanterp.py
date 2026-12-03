import math
import warnings
from typing import NamedTuple

import numba
import numpy as np
from scipy.optimize import fmin_l_bfgs_b as fmin
from scipy.optimize import minimize_scalar

from smoove.filter import Kfilter_fast, evidence_fast
from smoove.smoother import RTSsmoother_fast

# bounds in internal (normalised) units, see kanterp
SIGMAF_BOUNDS = (1e-3, 1e4)
SIGMAN_MAX = 1e3
NU_BOUNDS = (1e-1, 1e3)
MIN_POINTS = 3
MAX_RECOVERIES = 3


class KanterpResult(NamedTuple):
    """Result of ``kanterp``. Unpacks as ``theta, muf, covf, nu``.

    Attributes:
        theta: ``[sigmaf, sigman]`` in the units of the inputs: ``sigmaf`` in units of
            ``y / x**1.5`` and ``sigman`` in units of ``y * sqrt(w)``, i.e. the noise
            standard deviation of a point with ``w == 1``.
        muf: Posterior mean of ``f`` at ``x``.
        covf: Posterior variance of ``f`` at ``x``.
        nu: Degrees of freedom of the Student-t noise.
    """

    theta: np.ndarray
    muf: np.ndarray
    covf: np.ndarray
    nu: float


def weighted_median(y: np.ndarray, w: np.ndarray) -> float:
    """Weighted median of ``y`` with non-negative weights ``w`` (not all zero)."""
    idx = np.argsort(y)
    cw = np.cumsum(w[idx])
    return y[idx][np.searchsorted(cw, 0.5 * cw[-1])]


@numba.njit(nogil=True, cache=True)
def evidence(logtheta, x, y, w, m0, P0):
    """Twice the negative log marginal likelihood as a function of ``log([sigmaf, sigman])``."""
    sigmaf = np.exp(logtheta[0])
    sigman = np.exp(logtheta[1])
    return evidence_fast(sigmaf, x, y, w / sigman**2, m0, P0)


@numba.njit(nogil=True, cache=True)
def evidence_and_grad(logtheta, x, y, w, m0, P0):
    """``evidence`` and its gradient by central differences.

    Doing the differences inside numba avoids the per-call overhead of
    ``approx_grad=True``, which otherwise dominates the run time for small N.
    """
    h = 1e-5
    Z = evidence(logtheta, x, y, w, m0, P0)
    grad = np.empty(2)
    for i in range(2):
        tp = logtheta.copy()
        tm = logtheta.copy()
        tp[i] += h
        tm[i] -= h
        grad[i] = (evidence(tp, x, y, w, m0, P0) - evidence(tm, x, y, w, m0, P0)) / (2 * h)
    return Z, grad


@numba.njit(nogil=True, cache=True)
def best_start(logtheta, logsf_grid, logsn_grid, x, y, w, m0, P0):
    """Lowest-evidence point among ``logtheta`` and a grid of ``log([sigmaf, sigman])``.

    The evidence has a flat plateau at small ``sigmaf`` (a straight-line fit) where
    the gradient vanishes, so a local optimiser started there never leaves it. A
    coarse grid finds the right basin for a few hundred microseconds.
    """
    best = logtheta.copy()
    Zbest = evidence(logtheta, x, y, w, m0, P0)
    trial = np.empty(2)
    for a in logsf_grid:
        for b in logsn_grid:
            trial[0] = a
            trial[1] = b
            Z = evidence(trial, x, y, w, m0, P0)
            if Z < Zbest:
                Zbest = Z
                best[:] = trial
    return best


def fit_theta(
    logtheta: np.ndarray,
    bnds: tuple[tuple[float, float], tuple[float, float]],
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    m0: np.ndarray,
    P0: np.ndarray,
) -> np.ndarray:
    """Maximise the evidence over ``log([sigmaf, sigman])`` within ``bnds``.

    L-BFGS-B starts from ``logtheta`` and, if a coarse grid finds a lower evidence,
    also from the best grid point; the lower of the two optima is kept. Either start
    alone can end in the wrong basin.
    """
    (sf_lo, sf_hi), (sn_lo, sn_hi) = bnds
    sf_grid = np.clip(np.linspace(np.log(1e-2), np.log(1e3), 11), sf_lo, sf_hi)
    sn_start = max(sn_lo, np.log(1e-2))
    sn_grid = np.linspace(sn_start, max(sn_start, min(sn_hi, np.log(10.0))), 7)
    prev = np.clip(logtheta, (sf_lo, sn_lo), (sf_hi, sn_hi))
    start = best_start(prev, sf_grid, sn_grid, x, y, w, m0, P0)
    best, Zbest, _ = fmin(evidence_and_grad, prev, args=(x, y, w, m0, P0), bounds=bnds)
    if not np.array_equal(start, prev):
        other, Z, _ = fmin(evidence_and_grad, start, args=(x, y, w, m0, P0), bounds=bnds)
        if Z < Zbest:
            best = other
    return best


@numba.njit(nogil=True, cache=True)
def t_negloglik(lognu, ressq):
    """Negative log likelihood of standardised Student-t residuals, ``ressq = r**2``."""
    nu = np.exp(lognu)
    n = ressq.size
    Z = n * (math.lgamma(nu / 2) - math.lgamma((nu + 1) / 2) + 0.5 * np.log(nu))
    for i in range(n):
        Z += 0.5 * (nu + 1) * np.log1p(ressq[i] / nu)
    return Z


def update_nu(ressq: np.ndarray) -> float:
    """Maximum likelihood ``nu`` for standardised Student-t residuals ``ressq = r**2``.

    This is the ECME update for ``nu``: it maximises the likelihood of the data
    directly instead of taking an EM step through the weights, which converges in
    a few iterations instead of creeping towards the optimum. Clipped to ``NU_BOUNDS``.
    """
    res = minimize_scalar(
        t_negloglik,
        bounds=np.log(NU_BOUNDS),
        args=(ressq,),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(np.exp(res.x))


def kanterp(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    niter: int = 20,
    nu: float = 2.0,
    tol: float = 1e-3,
    sigman_min: float | None = None,
    fixed_nu: bool = False,
    theta0: np.ndarray | None = None,
) -> KanterpResult:
    """Robust smoothing with an integrated Wiener process prior and Student-t noise.

    The data are modelled as ``y = f(x) + sigman * eps / sqrt(w)`` where ``eps`` is
    Student-t distributed with ``nu`` degrees of freedom and ``f`` has a 2nd order
    integrated Wiener process (cubic smoothing spline) prior with ``f'' = sigmaf * white
    noise``. The Student-t noise is written as a Gaussian scale mixture and fitted with
    EM: each iteration fits ``sigmaf`` and ``sigman`` by maximising the Kalman filter
    evidence (L-BFGS-B started from the best of the previous estimate and a coarse
    grid), smooths with the RTS smoother, then (unless ``fixed_nu``) fits ``nu`` to
    the residuals by maximum likelihood and updates the per-point weights.

    Internally ``x`` is mapped to [0, 1], ``y`` is centred on its weighted median and
    scaled by its weighted median absolute deviation, and ``w`` is scaled to unit mean
    over non-zero entries. Results are returned on the caller's grid and in the units
    of the inputs, so the fit does not depend on how they are scaled.

    Args:
        x: Strictly increasing coordinates, shape (N,).
        y: Data, shape (N,). Entries where ``w == 0`` are ignored and may be non-finite.
        w: Non-negative relative inverse variances, shape (N,). ``w == 0`` marks missing
            data, and at least 3 entries must be non-zero.
        niter: Maximum number of EM iterations. Clean data usually converge in a few;
            many outliers can need 10 to 20 before they are fully down-weighted.
        nu: Initial (or, with ``fixed_nu``, fixed) degrees of freedom. Must be in
            ``NU_BOUNDS`` unless ``fixed_nu`` is set, in which case ``np.inf`` gives
            Gaussian noise.
        tol: Stop when the RMS change in ``muf`` between iterations, in units of the
            scale of ``y``, falls below ``tol``.
        sigman_min: Lower bound on ``sigman``, the noise standard deviation of a point
            with ``w == 1`` (the noise at point i is ``sigman / sqrt(w[i])``). Defaults
            to 1e-3 of the scale of ``y`` at the mean weight.
        fixed_nu: Keep ``nu`` fixed instead of estimating it.
        theta0: Candidate starting ``[sigmaf, sigman]`` for the first hyperparameter
            optimisation, in the units of ``theta``, for example the ``theta`` of a
            previous call on similar data. It is used if its evidence beats the
            coarse grid; it does not shorten the EM iterations.

    Returns:
        KanterpResult with ``theta``, ``muf``, ``covf`` and ``nu``.

    Raises:
        ValueError: If the inputs are malformed, ``x`` is not strictly increasing, or
            fewer than 3 points have non-zero weight.
        RuntimeError: If the smoother keeps producing non-finite values.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or w.shape != x.shape:
        raise ValueError(
            f"x, y and w must be 1D arrays of the same shape, got {x.shape}, {y.shape} and {w.shape}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("x must be strictly increasing")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("w must be finite and non-negative")
    I = w > 0.0
    if I.sum() < MIN_POINTS:
        raise ValueError(f"kanterp needs at least {MIN_POINTS} points with w > 0, got {I.sum()}")
    if not np.all(np.isfinite(y[I])):
        raise ValueError("y must be finite where w > 0")
    if niter < 1:
        raise ValueError(f"niter must be at least 1, got {niter}")
    if fixed_nu:
        if not nu > 0.0:
            raise ValueError(f"nu must be positive, got {nu}")
    elif not NU_BOUNDS[0] <= nu <= NU_BOUNDS[1]:
        raise ValueError(f"nu must be in {NU_BOUNDS} unless fixed_nu is set, got {nu}")

    # normalise x, y and w
    x0 = x[0]
    xscale = x[-1] - x[0]
    xn = (x - x0) / xscale
    wbar = w[I].mean()
    wn = w / wbar
    I = wn > 0.0  # weights negligible next to the mean underflow to zero
    if I.sum() < MIN_POINTS:
        raise ValueError(
            f"kanterp needs at least {MIN_POINTS} points with non-negligible weight, got {I.sum()}"
        )
    yloc = weighted_median(y[I], wn[I])
    yscale = 1.4826 * weighted_median(np.abs(y[I] - yloc), wn[I])
    if yscale == 0.0:
        yscale = np.sqrt(np.sum(wn[I] * (y[I] - yloc) ** 2) / np.sum(wn[I]))
    if yscale == 0.0:
        yscale = 1.0
    yn = np.where(I, (y - yloc) / yscale, 0.0)

    # theta in input units = theta in internal units * tscale
    tscale = np.array((yscale / xscale**1.5, yscale * np.sqrt(wbar)))
    if sigman_min is None:
        sigman_lo = 1e-3
    else:
        sigman_lo = sigman_min / tscale[1]
    if not 0.0 < sigman_lo < SIGMAN_MAX:
        raise ValueError(
            f"sigman_min must be in (0, {SIGMAN_MAX * tscale[1]:.3e}) for these data, "
            f"got {sigman_min}"
        )
    bnds = (
        (np.log(SIGMAF_BOUNDS[0]), np.log(SIGMAF_BOUNDS[1])),
        (np.log(sigman_lo), np.log(SIGMAN_MAX)),
    )
    if theta0 is None:
        theta = np.array((10.0, 0.5))
    else:
        theta = np.asarray(theta0, dtype=np.float64)
        if theta.shape != (2,) or not np.all(theta > 0.0) or not np.all(np.isfinite(theta)):
            raise ValueError(f"theta0 must be two positive finite numbers, got {theta0}")
        theta = theta / tscale
    logtheta = np.log(theta)

    # broad prior on [f, f'] at x[0] in normalised units
    m0 = np.zeros(2)
    P0 = np.diag((10.0, 100.0))

    tau = np.ones_like(yn)
    muf = None
    recoveries = 0
    nu_fitted = fixed_nu or np.isinf(nu)  # no convergence before nu is fitted once
    k = 0
    while k < niter:
        weff = wn * tau
        logtheta = fit_theta(logtheta, bnds, xn, yn, weff, m0, P0)
        sigmaf, sigman = np.exp(logtheta)
        m, P = Kfilter_fast(sigmaf, xn, yn, weff / sigman**2, m0, P0)[0:2]
        ms, Ps = RTSsmoother_fast(m, P, xn, sigmaf)
        mufk = ms[:, 0]
        covfk = Ps[:, 0, 0]

        if not (np.all(np.isfinite(mufk)) and np.all(np.isfinite(covfk))):
            recoveries += 1
            sf_cap = logtheta[0] + np.log(0.5)
            if recoveries > MAX_RECOVERIES or sf_cap <= bnds[0][0]:
                raise RuntimeError(
                    f"kanterp: smoother produced non-finite values {recoveries} times "
                    f"(last sigmaf={sigmaf:.3e}, sigman={sigman:.3e} in normalised units)"
                )
            warnings.warn(
                f"kanterp: non-finite smoother output at sigmaf={sigmaf:.3e}, "
                f"sigman={sigman:.3e} (normalised units), refitting with sigmaf at most "
                f"half of that",
                RuntimeWarning,
                stacklevel=2,
            )
            # cap sigmaf below the failing value, so the refit cannot return to it
            bnds = ((bnds[0][0], sf_cap), bnds[1])
            continue

        converged = nu_fitted and muf is not None and np.sqrt(np.mean((mufk - muf) ** 2)) < tol
        muf, covf = mufk, covfk
        k += 1
        if converged or k == niter:
            break

        if np.isinf(nu):
            break  # Gaussian noise: tau stays 1, so the fit is final
        # the first fit is Gaussian, so outliers can hide in its residuals; take one
        # E-step at the initial nu before fitting nu
        if not fixed_nu and k > 1:
            nu = update_nu(wn[I] * (yn[I] - muf[I]) ** 2 / sigman**2)
            nu_fitted = True
        # E-step: expected precision scale of each point under the Student-t model
        ressq = wn[I] * ((yn[I] - muf[I]) ** 2 + covf[I]) / sigman**2
        tau[I] = (nu + 1) / (nu + ressq)

    theta = np.exp(logtheta) * tscale
    return KanterpResult(theta, muf * yscale + yloc, covf * yscale**2, float(nu))
