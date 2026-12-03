import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from smoove.filter import Kfilter_fast, evidence_fast  # noqa: E402
from smoove.filter_jax import Kfilter, RTSsmoother, evidence  # noqa: E402
from smoove.smoother import RTSsmoother_fast  # noqa: E402

pmp = pytest.mark.parametrize


def make_data(
    seed: int, N: int = 64, nzero: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, N))
    f = np.sin(6 * x) + 2 * x
    w = rng.uniform(0.5, 50.0, N)
    y = f + rng.standard_normal(N) / np.sqrt(w)
    idx = rng.choice(N, nzero, replace=False)
    idx[0] = 0  # also mask the first point, where the prior is updated
    w[idx] = 0.0
    y[idx] = -np.inf  # must be ignored where w == 0
    m0 = np.zeros(2)
    P0 = np.diag([10.0, 100.0])
    return x, y, w, m0, P0


@pmp("seed", range(4))
@pmp("sigmaf", (0.1, 3.0, 50.0))
def test_jax_matches_numba(seed: int, sigmaf: float) -> None:
    x, y, w, m0, P0 = make_data(seed)
    m, P, Z = Kfilter_fast(sigmaf, x, y, w, m0, P0)
    ms, Ps = RTSsmoother_fast(m, P, x, sigmaf)

    mj, Pj, Zj = jax.jit(Kfilter)(sigmaf, x, y, w, m0, P0)
    msj, Psj = jax.jit(RTSsmoother)(mj, Pj, x, sigmaf)

    np.testing.assert_allclose(mj, m, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Pj, P, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Zj, Z, rtol=1e-10)
    np.testing.assert_allclose(msj, ms, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(Psj, Ps, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(evidence(sigmaf, x, y, w, m0, P0), Z, rtol=1e-10)


@pmp("seed", range(3))
def test_jax_evidence_gradient(seed: int) -> None:
    """Gradient in (log sigmaf, log sigman) matches central differences of evidence_fast."""
    x, y, w, m0, P0 = make_data(seed)

    def loss(logtheta: jax.Array) -> jax.Array:
        sigmaf, sigman = jnp.exp(logtheta)
        return evidence(sigmaf, x, y, w / sigman**2, m0, P0)

    logtheta = np.log([2.0, 1.3])
    g = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(logtheta)))
    assert np.all(np.isfinite(g))

    def loss_np(lt: np.ndarray) -> float:
        return evidence_fast(np.exp(lt[0]), x, y, w / np.exp(lt[1]) ** 2, m0, P0)

    h = 1e-5
    gfd = np.array(
        [(loss_np(logtheta + h * e) - loss_np(logtheta - h * e)) / (2 * h) for e in np.eye(2)]
    )
    np.testing.assert_allclose(g, gfd, rtol=1e-6, atol=1e-6)


def test_jax_vmap_over_sigmaf() -> None:
    x, y, w, m0, P0 = make_data(0)
    sigmafs = np.array([0.1, 1.0, 10.0])
    Zs = jax.vmap(evidence, in_axes=(0, None, None, None, None, None))(sigmafs, x, y, w, m0, P0)
    expected = [evidence_fast(s, x, y, w, m0, P0) for s in sigmafs]
    np.testing.assert_allclose(Zs, expected, rtol=1e-10)


def test_jax_integer_inputs() -> None:
    """Integer x, w, sigmaf and prior are cast to float rather than breaking lax.scan."""
    _, y, w, m0, P0 = make_data(1)
    xi = np.arange(y.size)
    wi = np.where(w > 0, 2, 0)
    m, P, Z = Kfilter_fast(1.0, xi.astype(float), y, wi.astype(float), m0, P0)
    ms, _ = RTSsmoother_fast(m, P, xi.astype(float), 1.0)

    mj, Pj, Zj = jax.jit(Kfilter)(1, xi, y, wi, np.zeros(2, dtype=int), np.diag([10, 100]))
    msj, _ = jax.jit(RTSsmoother)(mj, Pj, xi, 1)

    np.testing.assert_allclose(Zj, Z, rtol=1e-10)
    np.testing.assert_allclose(msj, ms, rtol=1e-9, atol=1e-11)
