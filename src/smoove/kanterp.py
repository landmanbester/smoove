import warnings
from typing import NamedTuple

import numba
import numpy as np
from scipy.optimize import brentq
from scipy.optimize import fmin_l_bfgs_b as fmin
from scipy.special import digamma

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
        theta: ``[sigmaf, sigman]`` in the units of the inputs.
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
    return float(y[idx][np.searchsorted(cw, 0.5 * cw[-1])])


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


def update_nu(meantau: float, meanlogtau: float) -> float:
    """Solve the Student-t M-step ``digamma(nu/2) - log(nu/2) = 1 + E[log tau] - E[tau]`` for nu.

    The left hand side increases with nu (towards 0), so the root is bracketed
    by ``NU_BOUNDS`` or clipped to them.
    """
    const = 1.0 + meanlogtau - meantau

    def g(nu):
        return digamma(nu / 2) - np.log(nu / 2) - const

    lo, hi = NU_BOUNDS
    if g(lo) >= 0.0:
        return lo
    if g(hi) <= 0.0:
        return hi
    return float(brentq(g, lo, hi, xtol=1e-6))


def kanterp(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    niter: int = 5,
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
    evidence, smooths with the RTS smoother, then updates the per-point weights and
    (unless ``fixed_nu``) ``nu``.

    Internally ``x`` is mapped to [0, 1], ``y`` is centred on its weighted median and
    scaled by its weighted median absolute deviation, and ``w`` is scaled to unit mean
    over non-zero entries. Results are returned on the caller's grid and in the units
    of the inputs, so the fit does not depend on how they are scaled.

    Args:
        x: Strictly increasing coordinates, shape (N,).
        y: Data, shape (N,). Entries where ``w == 0`` are ignored and may be non-finite.
        w: Non-negative relative inverse variances, shape (N,). ``w == 0`` marks missing
            data, and at least 3 entries must be non-zero.
        niter: Maximum number of EM iterations.
        nu: Initial (or, with ``fixed_nu``, fixed) degrees of freedom.
        tol: Stop when the RMS change in ``muf`` between iterations, in units of the
            scale of ``y``, falls below ``tol``.
        sigman_min: Lower bound on ``sigman`` in the units of ``theta``. Defaults to
            1e-3 of the scale of ``y``.
        fixed_nu: Keep ``nu`` fixed instead of estimating it.
        theta0: Initial ``[sigmaf, sigman]`` in the units of ``theta``, for example the
            ``theta`` of a previous call on similar data.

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
    if not NU_BOUNDS[0] <= nu <= NU_BOUNDS[1]:
        raise ValueError(f"nu must be in {NU_BOUNDS}, got {nu}")

    # normalise x, y and w
    x0 = x[0]
    xscale = x[-1] - x[0]
    xn = (x - x0) / xscale
    wbar = w[I].mean()
    wn = np.where(I, w / wbar, 0.0)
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
        raise ValueError(f"sigman_min out of range, got {sigman_min}")
    bnds = (np.log(SIGMAF_BOUNDS), (np.log(sigman_lo), np.log(SIGMAN_MAX)))
    if theta0 is None:
        theta = np.array((10.0, 0.5))
    else:
        theta = np.asarray(theta0, dtype=np.float64) / tscale
        if theta.shape != (2,) or not np.all(theta > 0.0):
            raise ValueError(f"theta0 must be two positive numbers, got {theta0}")
    logtheta = np.clip(np.log(theta), [b[0] for b in bnds], [b[1] for b in bnds])

    # broad prior on [f, f'] at x[0] in normalised units
    m0 = np.zeros(2)
    P0 = np.diag((10.0, 100.0))

    tau = np.ones_like(yn)
    muf = None
    recoveries = 0
    k = 0
    while k < niter:
        weff = wn * tau
        logtheta, _, _ = fmin(evidence_and_grad, logtheta, args=(xn, yn, weff, m0, P0), bounds=bnds)
        sigmaf, sigman = np.exp(logtheta)
        m, P = Kfilter_fast(sigmaf, xn, yn, weff / sigman**2, m0, P0)[0:2]
        ms, Ps = RTSsmoother_fast(m, P, xn, sigmaf)
        mufk = ms[:, 0]
        covfk = Ps[:, 0, 0]

        if not (np.all(np.isfinite(mufk)) and np.all(np.isfinite(covfk))):
            recoveries += 1
            if recoveries > MAX_RECOVERIES:
                raise RuntimeError(
                    f"kanterp: smoother produced non-finite values {recoveries} times "
                    f"(last sigmaf={sigmaf:.3e}, sigman={sigman:.3e} in normalised units)"
                )
            warnings.warn(
                f"kanterp: non-finite smoother output at sigmaf={sigmaf:.3e}, "
                f"sigman={sigman:.3e} (normalised units), retrying with a smoother fit",
                RuntimeWarning,
                stacklevel=2,
            )
            logtheta = np.clip(
                logtheta + np.log((0.5, 10.0)), [b[0] for b in bnds], [b[1] for b in bnds]
            )
            continue

        converged = muf is not None and np.sqrt(np.mean((mufk - muf) ** 2)) < tol
        muf, covf = mufk, covfk
        k += 1
        if converged or k == niter:
            break

        # E-step: expected precision scale of each point under the Student-t model
        ressq = wn[I] * ((yn[I] - muf[I]) ** 2 + covf[I]) / sigman**2
        tauI = (nu + 1) / (nu + ressq)
        tau[I] = tauI
        if not fixed_nu:
            logtau = digamma((nu + 1) / 2) - np.log((nu + ressq) / 2)
            nu = update_nu(np.mean(tauI), np.mean(logtau))

    theta = np.exp(logtheta) * tscale
    return KanterpResult(theta, muf * yscale + yloc, covf * yscale**2, float(nu))
