# smoove

Miscellaneous fast smoothing utilities

## Installation

```bash
pip install smoove              # lightweight: the `smoove` CLI, runs commands in a container
pip install "smoove[full]"      # Python 3.11+: numpy, scipy, numba, sympy; runs natively and gives the library
pip install "smoove[full,jax]"  # adds jax for smoove.filter_jax
```

The container image is `ghcr.io/landmanbester/smoove`.

## Usage

```bash
smoove --help
```

The Stimela cabs for the commands are in `src/smoove/cabs/`.

## Robust smoothing with `kanterp`

Needs `smoove[full]`.

`kanterp` smooths 1D data with a cubic smoothing spline (integrated Wiener process) prior
and Student-t noise, so isolated outliers barely move the fit. Points with `w == 0` are
treated as missing.

```python
import numpy as np
from smoove.kanterp import kanterp

x = np.linspace(0.0, 1.0, 32)                  # any strictly increasing coordinates
w = np.full(32, 100.0)                         # relative inverse variances, 0 = missing
y = np.sin(6 * x) + np.random.default_rng(0).standard_normal(32) / np.sqrt(w)
y[10] += 3.0                                   # an outlier

res = kanterp(x, y, w)                         # or: theta, muf, covf, nu = kanterp(...)
res.muf, np.sqrt(res.covf)                     # posterior mean and standard deviation of f
```
