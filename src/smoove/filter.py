import numba
import numpy as np

from smoove.utils import Afunc, Qfunc, inv

# inv = np.linalg.inv
# import warnings
# warnings.filterwarnings("error")


@numba.njit(nogil=True, cache=True)
def Kfilter(sigmaf, x, y, w, m0, P0, H):
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m0.size
    m = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M, M), dtype=np.float64)
    m[0, :] = m0
    P[0, :, :] = P0
    Z = np.zeros((1, 1))  # evidence
    # Z2 = 0.0
    for k in range(1, N):
        A = Afunc(delta[k - 1], M)
        AT = (A.T).copy()
        Q = Qfunc(sigmaf**2, delta[k - 1], M)

        mp = A @ m[k - 1]
        Pp = A @ P[k - 1] @ AT + Q

        if w[k] > 1e-6:
            v = y[k] - H @ mp
            # v2 = y[k] - mp[0]
            # print(v, v2)

            # Use WMI to write inverse ito weights (not variance)
            Ppinv = inv(Pp)
            # Ppinv[0, 0] += w[k]
            tmp = Ppinv + H.T @ (w[k] * H)
            tmpinv = inv(tmp)
            # tmpinv = inv(Ppinv)

            # tmpinv = inv(Ppinv)
            Sinv = w[k] - w[k] * H @ tmpinv @ (H.T * w[k])
            # Sinv2 = w[k] - w[k] **2 * tmpinv[0,0]

            Z += v * Sinv * v - np.log(Sinv)

            # Z2 += v2*Sinv2*v2 - np.log(Sinv2)

            K = Pp @ (H.T * Sinv)
            # K2 = Pp[:, 0] * Sinv2

            m[k] = mp + K @ v
            # m[k, :] = mp + K2 * v2
            # print(m[k,:] - (mp + K2 * v2))
            P[k] = Pp - K @ H @ Pp

        else:
            m[k] = mp
            P[k] = Pp

    return m, P, Z


@numba.njit(nogil=True, fastmath=True, cache=True)
def Kfilter2(sigmaf, x, y, w, m0, P0, H):
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m0.size
    m = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M, M), dtype=np.float64)
    m[0] = m0
    P[0] = P0
    Z = np.zeros((1, 1))  # evidence
    R = 1.0 / w
    for k in range(1, N):
        A = Afunc(delta[k - 1], M)
        Q = Qfunc(sigmaf**2, delta[k - 1], M)

        mp = A @ m[k - 1]
        Pp = A @ P[k - 1] @ A.T + Q

        v = y[k] - H @ mp
        S = H @ Pp @ H.T + R[k]
        Sinv = np.linalg.inv(S)

        Z += 0.5 * v * Sinv * v + 0.5 * np.log(2 * np.pi * S)

        K = Pp @ H.T @ Sinv

        m[k] = mp + K @ v
        P[k] = Pp - K @ H @ Pp
        # P[k, :, :] = Pp - K @ S @ K.T

    return m, P, Z


@numba.njit(nogil=True, fastmath=False, cache=True)
def Kfilter_fast(sigmaf, x, y, w, m0, P0):
    """Kalman filter for the 2nd order integrated Wiener process, written out for 2x2 states.

    The state is ``[f, f']`` and only ``f`` is observed. Unlike ``Kfilter``, the
    measurement update is also applied at ``x[0]``, so ``m0`` and ``P0`` are a prior
    at ``x[0]`` rather than the filtered state there. Points with ``w == 0`` are
    skipped, so ``y`` may hold anything (even non-finite values) at those points.

    Args:
        sigmaf: Driving noise standard deviation of ``f''``.
        x: Strictly increasing coordinates, shape (N,).
        y: Observations, shape (N,).
        w: Inverse noise variances (zero for missing data), shape (N,).
        m0: Prior state mean at ``x[0]``, shape (2,).
        P0: Prior state covariance at ``x[0]``, shape (2, 2).

    Returns:
        m: Filtered means, shape (N, 2).
        P: Filtered covariances, shape (N, 2, 2).
        Z: ``sum(v**2 / S + log(S))`` over observed points, i.e. twice the negative
            log marginal likelihood up to a constant.
    """
    N = x.size
    q = sigmaf * sigmaf
    m = np.empty((N, 2), dtype=np.float64)
    P = np.empty((N, 2, 2), dtype=np.float64)
    mp0 = m0[0]
    mp1 = m0[1]
    pp00 = P0[0, 0]
    pp01 = P0[0, 1]
    pp11 = P0[1, 1]
    Z = 0.0
    for k in range(N):
        if k > 0:
            # predict with A = [[1, d], [0, 1]] and Q = q [[d^3/3, d^2/2], [d^2/2, d]]
            d = x[k] - x[k - 1]
            d2 = d * d
            f0 = m[k - 1, 0]
            f1 = m[k - 1, 1]
            p00 = P[k - 1, 0, 0]
            p01 = P[k - 1, 0, 1]
            p11 = P[k - 1, 1, 1]
            mp0 = f0 + d * f1
            mp1 = f1
            pp00 = p00 + 2.0 * d * p01 + d2 * p11 + q * d2 * d / 3.0
            pp01 = p01 + d * p11 + q * d2 / 2.0
            pp11 = p11 + q * d
        if w[k] > 0.0:
            # S^{-1} written in terms of the weight so that w -> 0 stays finite
            Sinv = w[k] / (1.0 + w[k] * pp00)
            v = y[k] - mp0
            k0 = pp00 * Sinv
            k1 = pp01 * Sinv
            m[k, 0] = mp0 + k0 * v
            m[k, 1] = mp1 + k1 * v
            # cancellation-free forms of Pp - K H Pp
            P[k, 0, 0] = pp00 / (1.0 + w[k] * pp00)
            P[k, 0, 1] = pp01 / (1.0 + w[k] * pp00)
            P[k, 1, 1] = pp11 - k1 * pp01
            Z += v * v * Sinv - np.log(Sinv)
        else:
            m[k, 0] = mp0
            m[k, 1] = mp1
            P[k, 0, 0] = pp00
            P[k, 0, 1] = pp01
            P[k, 1, 1] = pp11
        P[k, 1, 0] = P[k, 0, 1]
    return m, P, Z


@numba.njit(nogil=True, fastmath=False, cache=True)
def evidence_fast(sigmaf, x, y, w, m0, P0):
    """``Z`` from ``Kfilter_fast`` without storing the filtered states.

    Used inside the hyperparameter optimisation, where only ``Z`` is needed.
    """
    N = x.size
    q = sigmaf * sigmaf
    f0 = m0[0]
    f1 = m0[1]
    p00 = P0[0, 0]
    p01 = P0[0, 1]
    p11 = P0[1, 1]
    Z = 0.0
    for k in range(N):
        if k > 0:
            d = x[k] - x[k - 1]
            d2 = d * d
            f0 = f0 + d * f1
            p00 = p00 + 2.0 * d * p01 + d2 * p11 + q * d2 * d / 3.0
            p01 = p01 + d * p11 + q * d2 / 2.0
            p11 = p11 + q * d
        if w[k] > 0.0:
            Sinv = w[k] / (1.0 + w[k] * p00)
            v = y[k] - f0
            k0 = p00 * Sinv
            k1 = p01 * Sinv
            f0 = f0 + k0 * v
            f1 = f1 + k1 * v
            p11 = p11 - k1 * p01
            p01 = p01 / (1.0 + w[k] * p00)
            p00 = p00 / (1.0 + w[k] * p00)
            Z += v * v * Sinv - np.log(Sinv)
    return Z
