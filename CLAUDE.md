# CLAUDE.md — Project Context

This project was bootstrapped with [`hip-cargo init`](https://github.com/landmanbester/hip-cargo).
It is a **hip-cargo package**: a Python CLI whose commands are decorated so that
Stimela cab definitions are generated automatically from the CLI source. Cabs
let the same commands be invoked from Stimela recipes and from `smoove`
on the command line interchangeably.

When working in this repo, treat the patterns in the rules below as load-bearing
— they are what makes the round-trip between CLI source, generated cabs, and
container fallback work. If you find yourself wanting to deviate, stop and check
[hip-cargo's own docs](https://github.com/landmanbester/hip-cargo) first.

*Note: Detailed architecture/domain logic, Python standards, and testing/CI
rules have been modularized into the `.claude/rules/` directory for progressive
disclosure. Read the relevant file before editing the matching files.*

| Rule file | Read it when editing |
|---|---|
| `.claude/rules/architecture.md` | `src/smoove/**` — package layout, install modes, container fallback, cab generation. |
| `.claude/rules/python-standards.md` | any `**/*.py` — type hints, lazy imports, Typer syntax, hip-cargo types. |
| `.claude/rules/testing-and-ci.md` | `tests/**` or `.github/workflows/**` — round-trip tests, dev workflow, commits. |

**Never change the container image tag** (`CONTAINER_IMAGE` in
`src/smoove/_container_image.py`, or the `image:` line in `cabs/*.yml`).
The maintainer sets it by hand — see `.claude/rules/architecture.md`.

---

## Where to Go Deeper

- hip-cargo source & docs: <https://github.com/landmanbester/hip-cargo>
- Stimela: <https://github.com/caracal-pipeline/stimela>
- Twelve-factor principles guide most architectural decisions in this repo:
  <https://12factor.net/>

---

## smoove: project context

smoove is a small library of fast 1D smoothing routines: Kalman filtering and
RTS smoothing with an integrated Wiener process (cubic smoothing spline) prior,
Gaussian process regression, and robust Student-t variants of both. It favours
**simplicity and performance**: plain functions over classes, explicit
arguments, no abstractions that are not needed yet.

### Library modules (need `smoove[full]`)

| Module | Contents |
|---|---|
| `kanterp.py` | `kanterp(x, y, w, ...) -> KanterpResult(theta, muf, covf, nu)`: robust smoothing with Student-t noise (EM), hyperparameters by L-BFGS-B on the evidence. Used by pfb-imaging. |
| `filter.py` | `Kfilter_fast`, `evidence_fast` (2x2 weight form, `w == 0` is missing, updates at `x[0]`); generic `Kfilter`, `Kfilter2` for reference and tests. |
| `smoother.py` | `RTSsmoother_fast` (exact 2x2 inverse); generic `RTSsmoother`. |
| `filter_jax.py` | JAX `Kfilter`, `evidence`, `RTSsmoother` matching the numba kernels; needs `smoove[jax]`. |
| `gpr.py` | `gplearn`, `emterp`: GP regression and its Student-t EM variant. |
| `kernels/` | `mat52`, `sqexp` kernels with sympy-derived gradients. |
| `utils.py` | `Afunc`, `Qfunc` (IWP transition and process noise), `inv`, `abs_diff`, `diag_dot`, `nufunc`. |

These are imported directly (`from smoove.kanterp import kanterp`), never from
`cli/`. `import smoove.kanterp` must not load jax, sympy or matplotlib
(`tests/test_kanterp.py::test_import_without_extras`).

### Numerical conventions

- The IWP state is `[f, f']`: `A = [[1, d], [0, 1]]`,
  `Q = sigmaf**2 [[d**3/3, d**2/2], [d**2/2, d]]`, and only `f` is observed.
- Filters take inverse variances `w` (not variances), so `w == 0` marks missing
  data and `y` there may be non-finite.
- `Z = sum(v**2 / S + log S)` is twice the negative log marginal likelihood up
  to a constant; optimisers minimise it.
- Keep a simple reference version next to each optimised kernel
  (`Kfilter`/`Kfilter_fast`) and test that they agree.
- Names follow the maths (`P0`, `H`, `Kfilter`), so pep8-naming is disabled for
  the library modules in `pyproject.toml`.

### Numba

- Use `@numba.njit(nogil=True, cache=True)` for inner loops and anything
  called inside an optimiser; profile first.
- No scipy inside `njit`; `math.lgamma` and NumPy basics are fine.
- Avoid `fastmath=True` where cancellation matters (cf.
  `fastmath=False` in `Kfilter_fast` and `evidence_fast`).

### Testing

- Synthetic data with fixed seeds (`np.random.default_rng(seed)`); assert
  properties and tolerances, not exact values.
- Cover missing data (`w == 0`), outliers, small N and scale invariance.
- Tests that need jax use `pytest.importorskip("jax")`: the arm64 CI job
  installs only `full`.
