# smoove
Miscellaneous fast smoothing utilities

## Robust smoothing with `kanterp`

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
