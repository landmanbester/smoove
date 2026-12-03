import numba
import numpy as np

from smoove.utils import Afunc, Qfunc, inv


@numba.njit(nogil=True, cache=True)
def Kfilter(sigmaf, x, y, w, m0, P0, H):
    """
    Kalman filter implementation of integrated Wiener process.
    Written in terms of weights (not variance) so can handle missing data.

    :param sigmaf: driving noise parameter
    :param x: coordinates
    :param y: data
    :param w: weights
    :param m0: initial state vector
    :param P0: initial state covariance
    :param H: model operator
    """
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m0.size
    m = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M, M), dtype=np.float64)
    m[0, :] = m0
    P[0, :, :] = P0
    Z = np.zeros((1, 1))  # evidence
    for k in range(1, N):
        A = Afunc(delta[k - 1], M)
        AT = (A.T).copy()
        Q = Qfunc(sigmaf**2, delta[k - 1], M)

        mp = A @ m[k - 1]
        Pp = A @ P[k - 1] @ AT + Q

        if w[k] > 1e-6:
            v = y[k] - H @ mp

            # Use WMI to write inverse ito weights (not variance)
            Ppinv = inv(Pp)
            tmp = Ppinv + H.T @ (w[k] * H)
            tmpinv = inv(tmp)
            Sinv = w[k] - w[k] * H @ tmpinv @ (H.T * w[k])

            Z += v * Sinv * v - np.log(Sinv)

            K = Pp @ (H.T * Sinv)

            m[k] = mp + K @ v
            P[k] = Pp - K @ H @ Pp

        else:
            m[k] = mp
            P[k] = Pp

    return m, P, Z


@numba.njit(nogil=True, fastmath=True, cache=True)
def Kfilter2(sigmaf, x, y, w, m0, P0, H):
    """
    Explicit implementation used for testing.
    Cannot contain zero weights.
    """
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

        K = Pp @ H.T @ Sinv

        m[k] = mp + K @ v
        P[k] = Pp - K @ H @ Pp
        # P[k, :, :] = Pp - K @ S @ K.T

        Z += v * Sinv * v + np.log(S)

    return m, P, Z


# TODO(IKfilter, ICKfilter): known weaknesses, to fix before these leave WIP.
# - Z uses v = y - h(x) at the last linearisation point, i.e. the residual after
#   the update. It should be the corrected prediction error v + H (x - mp) used in
#   the state update, which reduces to y - H mp for linear h.
# - eps starts at 1.0, so tol >= 1 skips the loop and K, H, v, Sinv are unset; the
#   loop should run at least once, and maxit < 1 should raise.
# - test_ifiltersmoother picks sigmaf on linspace(1e-4, 10), but the optimum for its
#   data is ~30. At the optimum about 79% of log f lies within 1-sigma of the
#   filtered mean (35% at sigmaf = 10), so the test only smoke-tests for now.
# - Kfilter-style details: x[0] is never assimilated, w <= 1e-6 counts as missing
#   (see Kfilter_fast for the w > 0 weight form), and the loop variable shadows x.
@numba.njit(nogil=True, cache=True)
def IKfilter(sigmaf, x, y, w, m0, P0, h, hjac, tol=1e-4, maxit=10):
    """
    Iterative Kalman filter implementation of integrated Wiener process.
    Written in terms of weights (not variance) so can handle missing data.

    :param sigmaf: driving noise parameter
    :param x: coordinates
    :param y: data
    :param w: weights
    :param m0: initial state vector
    :param P0: initial state covariance
    :param h: model function
    :param hjac: jacobian of model function
    :param tol: tolerance for convergence
    :param maxit: maximum number of iterations
    :return: state vector, state covariance, evidence
    """
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m0.size
    m = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M, M), dtype=np.float64)
    m[0, :] = m0
    P[0, :, :] = P0
    Z = np.zeros((1, 1))  # evidence
    for k in range(1, N):
        A = Afunc(delta[k - 1], M)
        AT = (A.T).copy()
        Q = Qfunc(sigmaf**2, delta[k - 1], M)

        mp = A @ m[k - 1]
        Pp = A @ P[k - 1] @ AT + Q

        if w[k] > 1e-6:
            Ppinv = inv(Pp)
            eps = 1.0
            i = 0
            x = mp.copy()
            while i < maxit and eps > tol:
                H = hjac(x)
                v = y[k] - h(x)

                # Use WMI to write inverse ito weights (not variance)
                tmp = Ppinv + H.T @ (w[k] * H)
                tmpinv = inv(tmp)
                Sinv = w[k] - w[k] * H @ tmpinv @ (H.T * w[k])

                K = Pp @ (H.T * Sinv)

                x_new = mp + K @ (v + H @ (x - mp))
                eps = np.abs(x_new - x).max()
                x = x_new
                i += 1

            m[k] = x
            P[k] = Pp - K @ H @ Pp

            Z += v * Sinv * v - np.log(Sinv)

        else:
            m[k] = mp
            P[k] = Pp

    return m, P, Z


# @numba.njit(nogil=True, cache=True)
def ICKfilter(sigmaf, x, y, w, m0, P0, h, hjac, tol=1e-4, maxit=10):
    """
    Iterative Kalman filter to smooth complex valued data.
    The implementation models the complex signal as

    function f(x) = exp(2*(sigma(x) - 0.5) + i phi(x))

    where a(x) =  and phi(x) are modelled as IWP processes.

    It is written in terms of weights to allow for missing data.

    :param sigmaf: driving noise parameter
    :param x: coordinates
    :param y: data
    :param w: weights
    :param m0: initial state vector
    :param P0: initial state covariance
    :param h: model function
    :param hjac: jacobian of model function
    :param tol: tolerance for convergence
    :param maxit: maximum number of iterations
    :return: state vector, state covariance, evidence
    """
    N = x.size
    delta = x[1:] - x[0:-1]
    M = m0.size
    m = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M, M), dtype=np.float64)
    m[0, :] = m0
    P[0, :, :] = P0
    Z = np.zeros((1, 1))  # evidence
    for k in range(1, N):
        A = Afunc(delta[k - 1], M)
        AT = (A.T).copy()
        Q = Qfunc(sigmaf**2, delta[k - 1], M)

        mp = A @ m[k - 1]
        Pp = A @ P[k - 1] @ AT + Q

        if w[k] > 1e-6:
            Ppinv = inv(Pp)
            eps = 1.0
            i = 0
            x = mp.copy()
            while i < maxit and eps > tol:
                H = hjac(x)
                v = y[k] - h(x)

                # Use WMI to write inverse ito weights (not variance)
                tmp = Ppinv + H.T @ (w[k] * H)
                tmpinv = inv(tmp)
                Sinv = w[k] - w[k] * H @ tmpinv @ (H.T * w[k])

                K = Pp @ (H.T * Sinv)

                x_new = mp + K @ (v + H @ (x - mp))
                eps = np.abs(x_new - x).max()
                x = x_new
                i += 1

            m[k] = x
            P[k] = Pp - K @ H @ Pp

            Z += v * Sinv * v - np.log(Sinv)

        else:
            m[k] = mp
            P[k] = Pp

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
