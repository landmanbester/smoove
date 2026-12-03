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
