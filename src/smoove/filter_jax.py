"""JAX versions of ``Kfilter_fast``, ``evidence_fast`` and ``RTSsmoother_fast``.

The recursions match the numba kernels in ``smoove.filter`` and ``smoove.smoother``
exactly, but are written with ``lax.scan`` so they can be jitted, vmapped and
differentiated. ``jax.grad(evidence)`` gives the gradient of the evidence with
respect to ``sigmaf`` (and, through ``w``, ``sigman``).

JAX computes in float32 unless ``jax.config.update("jax_enable_x64", True)`` is set
before any arrays are made. The evidence needs float64 for anything but small, well
scaled problems.

Requires the ``jax`` extra: ``pip install smoove[jax]``.
"""

import jax.numpy as jnp
from jax import Array, lax


def _as_float(*args) -> tuple[Array, ...]:
    """Cast to one floating dtype, so the ``lax.scan`` carry keeps its dtype.

    Integer inputs (e.g. ``P0 = np.diag([10, 100])``) become the default float.
    """
    dtype = jnp.result_type(float, *args)
    return tuple(jnp.asarray(a, dtype=dtype) for a in args)


def _predict(m: Array, P: Array, d: Array, q: Array) -> tuple[Array, Array]:
    """Predict with A = [[1, d], [0, 1]] and Q = q [[d^3/3, d^2/2], [d^2/2, d]]."""
    d2 = d * d
    mp = jnp.array([m[0] + d * m[1], m[1]])
    pp00 = P[0, 0] + 2.0 * d * P[0, 1] + d2 * P[1, 1] + q * d2 * d / 3.0
    pp01 = P[0, 1] + d * P[1, 1] + q * d2 / 2.0
    pp11 = P[1, 1] + q * d
    Pp = jnp.array([[pp00, pp01], [pp01, pp11]])
    return mp, Pp


def Kfilter(
    sigmaf: Array, x: Array, y: Array, w: Array, m0: Array, P0: Array
) -> tuple[Array, Array, Array]:
    """Kalman filter for the 2nd order integrated Wiener process.

    Same recursion as ``smoove.filter.Kfilter_fast``. The state is ``[f, f']`` and
    only ``f`` is observed. The measurement update is applied at ``x[0]`` too, so
    ``m0`` and ``P0`` are a prior at ``x[0]``. Points with ``w == 0`` are skipped, so
    ``y`` may hold anything (even non-finite values) there; gradients stay finite.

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
    sigmaf, x, y, w, m0, P0 = _as_float(sigmaf, x, y, w, m0, P0)
    q = sigmaf * sigmaf
    d = jnp.diff(x, prepend=x[:1])  # d = 0 at x[0], so the first prediction is the prior
    obs = w > 0.0
    # Substitute harmless values at unobserved points so neither the values nor
    # the gradients of the masked branch can be non-finite.
    ws = jnp.where(obs, w, 1.0)
    ys = jnp.where(obs, y, 0.0)

    def step(
        carry: tuple[Array, Array], inputs: tuple[Array, Array, Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        m, P = carry
        d_k, y_k, w_k, obs_k = inputs
        mp, Pp = _predict(m, P, d_k, q)
        pp00, pp01, pp11 = Pp[0, 0], Pp[0, 1], Pp[1, 1]
        # S^{-1} written in terms of the weight so that w -> 0 stays finite
        Sinv = w_k / (1.0 + w_k * pp00)
        v = y_k - mp[0]
        k1 = pp01 * Sinv
        mu = mp + jnp.array([pp00, pp01]) * Sinv * v
        # cancellation-free forms of Pp - K H Pp
        u00 = pp00 / (1.0 + w_k * pp00)
        u01 = pp01 / (1.0 + w_k * pp00)
        u11 = pp11 - k1 * pp01
        Pu = jnp.array([[u00, u01], [u01, u11]])
        m = jnp.where(obs_k, mu, mp)
        P = jnp.where(obs_k, Pu, Pp)
        z = jnp.where(obs_k, v * v * Sinv - jnp.log(Sinv), 0.0)
        return (m, P), (m, P, z)

    _, (m, P, z) = lax.scan(step, (m0, P0), (d, ys, ws, obs))
    return m, P, jnp.sum(z)


def evidence(sigmaf: Array, x: Array, y: Array, w: Array, m0: Array, P0: Array) -> Array:
    """``Z`` from ``Kfilter``, the quantity to minimise over ``sigmaf`` and ``sigman``.

    Pass ``w / sigman**2`` as ``w`` to fit the noise scale as well. Under ``jit`` the
    unused filtered states are not kept.
    """
    return Kfilter(sigmaf, x, y, w, m0, P0)[2]


def RTSsmoother(m: Array, P: Array, x: Array, sigmaf: Array) -> tuple[Array, Array]:
    """Rauch-Tung-Striebel smoother for the output of ``Kfilter``.

    Same recursion as ``smoove.smoother.RTSsmoother_fast``. The predicted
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
    m, P, x, sigmaf = _as_float(m, P, x, sigmaf)
    q = sigmaf * sigmaf
    d = jnp.diff(x)

    def step(
        carry: tuple[Array, Array], inputs: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        ms_next, Ps_next = carry
        m_k, P_k, d_k = inputs
        mp, Pp = _predict(m_k, P_k, d_k, q)
        det = Pp[0, 0] * Pp[1, 1] - Pp[0, 1] * Pp[0, 1]
        Ppinv = jnp.array([[Pp[1, 1], -Pp[0, 1]], [-Pp[0, 1], Pp[0, 0]]]) / det
        A = jnp.array([[1.0, d_k], [0.0, 1.0]])
        G = P_k @ A.T @ Ppinv
        ms_k = m_k + G @ (ms_next - mp)
        Ps_k = P_k + G @ (Ps_next - Pp) @ G.T
        Ps_k = 0.5 * (Ps_k + Ps_k.T)
        return (ms_k, Ps_k), (ms_k, Ps_k)

    _, (ms, Ps) = lax.scan(step, (m[-1], P[-1]), (m[:-1], P[:-1], d), reverse=True)
    ms = jnp.concatenate([ms, m[-1:]])
    Ps = jnp.concatenate([Ps, P[-1:]])
    return ms, Ps
