"""Small, dependency-free statistics used by the suite analysis (numpy + stdlib only).

Student-t CDF via the regularized incomplete beta function (Lentz continued fraction,
Numerical Recipes 6.4), quantiles by bisection; paired t intervals; TOST equivalence;
Wilson score interval for proportions. Verified against reference values in tests/.
"""
import math
from statistics import NormalDist

import numpy as np


def _betacf(a, b, x, max_iter=500, eps=3e-16):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError('incomplete beta continued fraction did not converge')


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError('x outside [0, 1]')
    if x in (0.0, 1.0):
        return x
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p, df):
    if not 0.0 < p < 1.0:
        raise ValueError('p outside (0, 1)')
    if p == 0.5:
        return 0.0
    lo, hi = -1.0, 1.0
    while t_cdf(lo, df) > p:
        lo *= 2.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def mean_ci(values, level=0.95):
    """Mean and two-sided t interval of a sample (e.g. paired differences)."""
    v = np.asarray(values, dtype=float)
    n = v.size
    mean = float(v.mean())
    if n < 2:
        return dict(n=n, mean=mean, sd=float('nan'), se=float('nan'), low=float('nan'), high=float('nan'), level=level)
    sd = float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    q = t_ppf(0.5 + level / 2.0, n - 1)
    return dict(n=n, mean=mean, sd=sd, se=se, low=mean - q * se, high=mean + q * se, level=level)


def tost(values, margin, alpha=0.05):
    """Two one-sided tests for equivalence of the mean to 0 within +/- margin.
    Equivalent iff the (1 - 2 alpha) two-sided t interval lies inside (-margin, margin)."""
    ci = mean_ci(values, level=1.0 - 2.0 * alpha)
    return dict(margin=margin, alpha=alpha, ci_low=ci['low'], ci_high=ci['high'],
                equivalent=bool(ci['low'] > -margin and ci['high'] < margin))


def wilson(successes, n, level=0.95):
    if n == 0:
        return dict(k=successes, n=0, rate=float('nan'), low=float('nan'), high=float('nan'))
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return dict(k=successes, n=n, rate=p, low=max(0.0, centre - half), high=min(1.0, centre + half))
