import numba
import numpy as np

from smoove.utils import Afunc, Qfunc, inv


@numba.njit(nogil=True, cache=True)
def RTSsmoother(m, P, x, sigmaf):
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m[0, :].size
    ms = np.zeros((N, M), dtype=np.float64)
    Ps = np.zeros((N, M, M), dtype=np.float64)
    ms[N - 1] = m[N - 1]
    Ps[N - 1] = P[N - 1]

    for k in range(N - 2, -1, -1):
        A = Afunc(delta[k], M)
        Q = Qfunc(sigmaf**2, delta[k], M)

        mp = A @ m[k]
        Pp = A @ P[k] @ A.T + Q
        Pinv = inv(Pp)

        G = P[k] @ A.T @ Pinv

        ms[k] = m[k] + G @ (ms[k + 1] - mp)
        Ps[k] = P[k] + G @ (Ps[k + 1] - Pp) @ G.T

    return ms, Ps


@numba.njit(nogil=True, fastmath=False, cache=True)
def RTSsmoother_fast(m, P, x, sigmaf):
    """Rauch-Tung-Striebel smoother for the output of ``Kfilter_fast``.

    Same algorithm as ``RTSsmoother`` written out for 2x2 states. The predicted
    covariance is inverted exactly: its determinant is positive for strictly
    increasing ``x`` because Q is positive definite.

    Args:
        m: Filtered means, shape (N, 2).
        P: Filtered covariances, shape (N, 2, 2).
        x: Strictly increasing coordinates, shape (N,).
        sigmaf: Driving noise standard deviation of ``f''``.

    Returns:
        ms: Smoothed means, shape (N, 2).
        Ps: Smoothed covariances, shape (N, 2, 2).
    """
    N = x.size
    q = sigmaf * sigmaf
    ms = np.empty((N, 2), dtype=np.float64)
    Ps = np.empty((N, 2, 2), dtype=np.float64)
    ms[N - 1] = m[N - 1]
    Ps[N - 1] = P[N - 1]
    for k in range(N - 2, -1, -1):
        d = x[k + 1] - x[k]
        d2 = d * d
        p00 = P[k, 0, 0]
        p01 = P[k, 0, 1]
        p11 = P[k, 1, 1]
        # prediction to x[k+1]
        mp0 = m[k, 0] + d * m[k, 1]
        mp1 = m[k, 1]
        pp00 = p00 + 2.0 * d * p01 + d2 * p11 + q * d2 * d / 3.0
        pp01 = p01 + d * p11 + q * d2 / 2.0
        pp11 = p11 + q * d
        det = pp00 * pp11 - pp01 * pp01
        # G = P A^T Pp^{-1} with P A^T = [[p00 + d p01, p01], [p01 + d p11, p11]]
        a00 = p00 + d * p01
        a10 = p01 + d * p11
        g00 = (a00 * pp11 - p01 * pp01) / det
        g01 = (p01 * pp00 - a00 * pp01) / det
        g10 = (a10 * pp11 - p11 * pp01) / det
        g11 = (p11 * pp00 - a10 * pp01) / det
        dm0 = ms[k + 1, 0] - mp0
        dm1 = ms[k + 1, 1] - mp1
        ms[k, 0] = m[k, 0] + g00 * dm0 + g01 * dm1
        ms[k, 1] = m[k, 1] + g10 * dm0 + g11 * dm1
        # Ps = P + G (Ps[k+1] - Pp) G^T
        d00 = Ps[k + 1, 0, 0] - pp00
        d01 = Ps[k + 1, 0, 1] - pp01
        d11 = Ps[k + 1, 1, 1] - pp11
        b00 = g00 * d00 + g01 * d01
        b01 = g00 * d01 + g01 * d11
        b10 = g10 * d00 + g11 * d01
        b11 = g10 * d01 + g11 * d11
        Ps[k, 0, 0] = p00 + b00 * g00 + b01 * g01
        Ps[k, 0, 1] = p01 + b00 * g10 + b01 * g11
        Ps[k, 1, 1] = p11 + b10 * g10 + b11 * g11
        Ps[k, 1, 0] = Ps[k, 0, 1]
    return ms, Ps
