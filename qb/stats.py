"""qb.stats: small, deterministic statistics for research questions (numpy + stdlib only, no scipy).
Every function returns plain numbers (a `Test` dict with attribute access, `qb.show(test)` = metrics card) and takes lists, numpy
arrays or polars Series (NaN/null are dropped). p-values are exact where cheap: t / chi2 tails use the regularised incomplete
beta / gamma functions (Numerical Recipes 6.2 / 6.4), binomial is exact up to n=10000.
WARNING: these are SINGLE-hypothesis tests. Testing many variants (hours x coins x thresholds) and keeping the best inflates false
positives: use `bh_fdr` across the family at least; multiple-testing safe verification of a searched strategy (deflated Sharpe, PBO,
White reality check) is Phase 6."""
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
_TINY = 1e-300


class Test(dict):
    """Result dict with attribute access (`t.p`, `t["p"]`). `qb.show(t)` shows its scalar fields as a metrics card."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __repr__(self):
        f = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
        return f"{self.get('test', 'test')}(" + ", ".join(f"{k}={f(v)}" for k, v in self.items() if k != "test" and np.isscalar(v)) + ")"

    def __qb_show__(self, title=None, tab=None, id=None, **opts):
        import qb
        return qb.metrics({k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.items() if np.isscalar(v)}, title=title or self.get("test"), tab=tab, id=id, **opts)


def _a(x) -> np.ndarray:
    a = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, dtype="float64").ravel()
    return a[np.isfinite(a)]


# ---- special functions ----
def _betacf(a, b, x):
    qab, qap, qam, c, d = a + b, a + 1, a - 1, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d, c = 1 + aa * d, 1 + aa / c
            d, c = 1 / (d if abs(d) > _TINY else _TINY), (c if abs(c) > _TINY else _TINY)
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b) (continued fraction, NR 6.4)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def gammaincc(a, x):
    """Regularised upper incomplete gamma Q(a, x) (series / continued fraction, NR 6.2)."""
    if x <= 0:
        return 1.0
    lg = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        s = d = 1 / a
        ap = a
        while abs(d) > abs(s) * 1e-16:
            ap += 1
            d *= x / ap
            s += d
        return max(0.0, 1 - s * math.exp(lg))
    b, c, d = x + 1 - a, 1 / _TINY, 1 / (x + 1 - a)
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2
        d, c = an * d + b, b + an / c
        d, c = 1 / (d if abs(d) > _TINY else _TINY), (c if abs(c) > _TINY else _TINY)
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(lg) * h


def t_cdf(t, df):
    """CDF of Student's t distribution with df degrees of freedom at t."""
    if not np.isfinite(t):
        return float(t > 0) if not np.isnan(t) else np.nan
    tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
    return 1 - tail if t > 0 else tail


def t_ppf(q, df):
    """Quantile of Student t (bisection on t_cdf, 1e-12)."""
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2


def chi2_sf(x, df):
    """P(X > x) for chi-square(df) = Q(df/2, x/2); for df=1 this equals erfc(sqrt(x/2))."""
    return gammaincc(df / 2, x / 2)


def _p(t, df, alternative):
    if not np.isfinite(t):
        return np.nan
    c = t_cdf(t, df)
    return {"two-sided": 2 * min(c, 1 - c), "greater": 1 - c, "less": c}[alternative]


# ---- tests ----
def t_test(x, y=None, mu0=0.0, welch=True, alternative="two-sided", conf=0.95) -> Test:
    """One-sample t (mean(x) vs mu0) or two-sample (mean(x) - mean(y); Welch-Satterthwaite df, or pooled with welch=False).
    estimate = mean difference, CI = estimate +- t_{1-a/2, df} * se. Assumes independent observations (overlapping returns are NOT)."""
    x = _a(x)
    if y is None:
        n, m = len(x), x.mean() if len(x) else np.nan
        se, df, est = (x.std(ddof=1) / math.sqrt(n) if n > 1 else np.nan), n - 1, m - mu0
    else:
        y = _a(y)
        n1, n2 = len(x), len(y)
        n, v1, v2 = n1 + n2, (x.var(ddof=1) if n1 > 1 else np.nan), (y.var(ddof=1) if n2 > 1 else np.nan)
        est = x.mean() - y.mean() - mu0 if n1 and n2 else np.nan
        if welch:
            se = math.sqrt(v1 / n1 + v2 / n2) if n1 > 1 and n2 > 1 else np.nan
            df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) if se and se > 0 else np.nan
        else:
            df = n - 2
            se = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df * (1 / n1 + 1 / n2)) if n1 > 1 and n2 > 1 else np.nan
    t = est / se if se and se > 0 else np.nan
    h = t_ppf(0.5 + conf / 2, df) * se if np.isfinite(t) else np.nan
    return Test(test="t_test", estimate=float(est), t=float(t), df=float(df), p=float(_p(t, df, alternative)), ci_lo=float(est - h), ci_hi=float(est + h), se=float(se), n=int(n))


def proportion_ci(k, n, conf=0.95) -> tuple[float, float]:
    """Wilson score interval for k successes in n (good also near 0/1 and for small n)."""
    if n <= 0:
        return (np.nan, np.nan)
    z, p = _N.inv_cdf(0.5 + conf / 2), k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def binom_test(k, n, p0=0.5, alternative="two-sided", conf=0.95) -> Test:
    """Binomial test of k successes in n vs rate p0. Exact for n <= 10000 (two-sided = sum of outcomes no more likely than k, as R/scipy);
    larger n: normal approximation with continuity correction. CI = Wilson."""
    k, n = int(k), int(n)
    if n <= 0:
        return Test(test="binom_test", k=k, n=n, rate=np.nan, p0=p0, p=np.nan, ci_lo=np.nan, ci_hi=np.nan, method="none")
    if n <= 10_000:
        i = np.arange(n + 1)
        lg = math.lgamma(n + 1) - np.array([math.lgamma(j + 1) + math.lgamma(n - j + 1) for j in i])
        with np.errstate(divide="ignore"):
            pmf = np.exp(lg + i * math.log(p0) + (n - i) * math.log1p(-p0)) if 0 < p0 < 1 else (i == (n if p0 >= 1 else 0)).astype(float)
        p = {"two-sided": pmf[pmf <= pmf[k] * (1 + 1e-7)].sum(), "greater": pmf[k:].sum(), "less": pmf[: k + 1].sum()}[alternative]
        method = "exact"
    else:
        sd = math.sqrt(n * p0 * (1 - p0))
        z = {"two-sided": (abs(k - n * p0) - 0.5) / sd, "greater": (k - 0.5 - n * p0) / sd, "less": (n * p0 - k - 0.5) / sd}[alternative]
        p, method = (2 if alternative == "two-sided" else 1) * (1 - _N.cdf(max(z, 0) if alternative == "two-sided" else z)), "normal+cc"
    lo, hi = proportion_ci(k, n, conf)
    return Test(test="binom_test", k=k, n=n, rate=k / n, p0=float(p0), p=float(min(1.0, p)), ci_lo=lo, ci_hi=hi, method=method)


def _idx(rng, L, block):
    if not block or block <= 1:
        return rng.integers(0, L, L)
    new = rng.random(L) < 1 / block  # stationary bootstrap (Politis & Romano 1994): geometric block lengths, mean `block`
    new[0] = True
    bid = np.cumsum(new) - 1
    starts, pos = rng.integers(0, L, int(new.sum())), np.flatnonzero(new)
    return (starts[bid] + np.arange(L) - pos[bid]) % L


def bootstrap_ci(x, stat=np.mean, n=2000, conf=0.95, block=None, seed=0) -> Test:
    """Percentile bootstrap CI of stat(x). block=None: iid resampling; block=b: stationary bootstrap with mean block length b
    (keeps autocorrelation/volatility clustering; use for time series, e.g. b ~ n**(1/3)). Deterministic for a given seed."""
    x = _a(x)
    rng = np.random.default_rng(seed)
    if len(x) < 2:
        return Test(test="bootstrap_ci", estimate=float(stat(x)) if len(x) else np.nan, ci_lo=np.nan, ci_hi=np.nan, se=np.nan, n=len(x), n_boot=0)
    b = np.array([stat(x[_idx(rng, len(x), block)]) for _ in range(n)], dtype=float)
    a = (1 - conf) / 2
    return Test(test="bootstrap_ci", estimate=float(stat(x)), ci_lo=float(np.quantile(b, a)), ci_hi=float(np.quantile(b, 1 - a)), se=float(b.std(ddof=1)), n=len(x), n_boot=n, block=block or 0)


def skew(x) -> float:
    """Sample skewness of x (third standardised moment)."""
    x = _a(x)
    m2 = ((x - x.mean()) ** 2).mean() if len(x) else 0
    return float(((x - x.mean()) ** 3).mean() / m2**1.5) if m2 > 0 else np.nan


def sharpe_ci(r, ppy=365, rf=0.0, conf=0.95, method="lo", block=None, n=2000, seed=0) -> Test:
    """Annualised Sharpe of per-period returns r with CI. method "lo": Lo (2002) / Mertens (2002) se = sqrt((1 + SR^2/2 - skew SR + exkurt/4 SR^2)/n)
    (per period, non-normal returns; still assumes no autocorrelation). method "bootstrap": percentile CI (block = stationary bootstrap)."""
    r = _a(r) - rf / ppy
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    sp = r.mean() / sd if sd and sd > 0 else np.nan
    if method == "bootstrap":
        f = lambda a: a.mean() / a.std(ddof=1) * math.sqrt(ppy) if a.std(ddof=1) > 0 else np.nan
        b = bootstrap_ci(r, f, n=n, conf=conf, block=block, seed=seed)
        return Test(test="sharpe_ci", sharpe=b.estimate, ci_lo=b.ci_lo, ci_hi=b.ci_hi, se=b.se, n=len(r), method="bootstrap")
    m2 = ((r - r.mean()) ** 2).mean()
    k = ((r - r.mean()) ** 4).mean() / m2**2 - 3 if m2 > 0 else 0
    se = math.sqrt(max(0.0, 1 + 0.5 * sp**2 - skew(r) * sp + k / 4 * sp**2) / len(r)) * math.sqrt(ppy) if np.isfinite(sp) else np.nan
    z, sr = _N.inv_cdf(0.5 + conf / 2), sp * math.sqrt(ppy)
    return Test(test="sharpe_ci", sharpe=float(sr), ci_lo=float(sr - z * se), ci_hi=float(sr + z * se), se=float(se), p=float(2 * (1 - _N.cdf(abs(sr / se)))) if se and se > 0 else np.nan, n=len(r), method="lo")


def _pairs(x, y):
    x, y = (np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype="float64").ravel() for v in (x, y))
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def rankdata(a) -> np.ndarray:
    """Average ranks 1..n (ties share the mean rank)."""
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv].astype(float)


def correlation(x, y, method="pearson", conf=0.95) -> Test:
    """Pearson r (or Spearman rho = Pearson of ranks) with t-test p (df n-2) and Fisher-z CI. Pairs with NaN dropped."""
    x, y = _pairs(x, y)
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1]) if n > 2 and x.std() > 0 and y.std() > 0 else np.nan
    t = r * math.sqrt((n - 2) / max(1 - r * r, 1e-300)) if np.isfinite(r) else np.nan
    z, h = (math.atanh(min(max(r, -0.9999999), 0.9999999)), _N.inv_cdf(0.5 + conf / 2) / math.sqrt(n - 3)) if np.isfinite(r) and n > 3 else (np.nan, np.nan)
    return Test(test=f"correlation_{method}", r=r, t=float(t), p=float(_p(t, n - 2, "two-sided")), ci_lo=float(math.tanh(z - h)) if np.isfinite(z) else np.nan, ci_hi=float(math.tanh(z + h)) if np.isfinite(z) else np.nan, n=n)


def ols(x, y, nw_lags=None) -> Test:
    """OLS y = a + b x (x 1-D or 2-D columns). se classic, or Newey-West HAC with nw_lags (int, or "auto" = floor(4 (n/100)^(2/9));
    Bartlett weights, no small-sample correction) for autocorrelated residuals (e.g. overlapping forward returns). p from t(n-k)."""
    x = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, dtype="float64")
    x = x.reshape(len(x), -1)
    y = np.asarray(y.to_numpy() if hasattr(y, "to_numpy") else y, dtype="float64").ravel()
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    X, y = np.column_stack([np.ones(ok.sum()), x[ok]]), y[ok]
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    xtx = np.linalg.pinv(X.T @ X)
    if nw_lags:
        L = int(4 * (n / 100) ** (2 / 9)) if nw_lags == "auto" else int(nw_lags)
        u = X * e[:, None]
        S = u.T @ u
        for lag in range(1, L + 1):
            g = u[lag:].T @ u[:-lag]
            S += (1 - lag / (L + 1)) * (g + g.T)
        cov = xtx @ S @ xtx
    else:
        cov = xtx * (e @ e) / max(n - k, 1)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    with np.errstate(all="ignore"):
        t = beta / se
    ss = ((y - y.mean()) ** 2).sum()
    out = Test(test="ols", intercept=float(beta[0]), slope=float(beta[1]), se=float(se[1]), t=float(t[1]), p=float(_p(t[1], n - k, "two-sided")),
               r2=float(1 - (e @ e) / ss) if ss > 0 else np.nan, n=int(n), nw_lags=int(L) if nw_lags else 0)
    out.update(coef=beta.tolist(), coef_se=se.tolist(), coef_t=t.tolist(), coef_p=[float(_p(v, n - k, "two-sided")) for v in t])
    return out


def autocorr(x, lags=10):
    """polars DataFrame lag, acf, ljung_box Q (cumulative up to that lag), p. acf_k = sum (x_t-m)(x_{t-k}-m) / sum (x_t-m)^2."""
    import polars as pl
    x = _a(x)
    d, n = x - x.mean(), len(x)
    den = (d * d).sum()
    ac = np.array([(d[k:] * d[:-k]).sum() / den if den > 0 else np.nan for k in range(1, lags + 1)])
    q = n * (n + 2) * np.cumsum(ac**2 / (n - np.arange(1, lags + 1)))
    return pl.DataFrame({"lag": np.arange(1, lags + 1), "acf": ac, "ljung_box": q, "p": [chi2_sf(v, i + 1) for i, v in enumerate(q)]})


def ljung_box(x, lags=10) -> Test:
    """Ljung-Box Q = n(n+2) sum_{k<=lags} acf_k^2/(n-k) ~ chi2(lags) under no autocorrelation."""
    a = autocorr(x, lags)
    return Test(test="ljung_box", q=float(a["ljung_box"][-1]), df=lags, p=float(a["p"][-1]), n=len(_a(x)))


def chi2_test(table, correction=False) -> Test:
    """Pearson chi-square test of independence for an r x c count table (rows = condition, cols = outcome). df = (r-1)(c-1),
    p = chi2 survival function (exact gamma tail). correction=True: Yates for 2x2. Expected counts < 5 make p unreliable (flagged)."""
    o = np.asarray(table, dtype="float64")
    o = o[o.sum(1) > 0][:, o.sum(0) > 0]
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    df = (o.shape[0] - 1) * (o.shape[1] - 1)
    if df == 0:
        return Test(test="chi2_test", chi2=np.nan, df=0, p=np.nan, n=int(o.sum()), cramers_v=np.nan, min_expected=float(e.min()) if e.size else np.nan, expected=e)
    d = np.abs(o - e) - (0.5 if correction and o.shape == (2, 2) else 0)
    x = float((np.maximum(d, 0) ** 2 / e).sum())
    return Test(test="chi2_test", chi2=x, df=df, p=float(chi2_sf(x, df)), n=int(o.sum()), cramers_v=float(math.sqrt(x / o.sum() / max(1, min(o.shape) - 1))), min_expected=float(e.min()), expected=e)


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), same order as the input; NaN stays NaN. Reject at FDR a: q <= a."""
    p = np.asarray(pvals, dtype="float64")
    out, ok = np.full(p.shape, np.nan), np.isfinite(p)
    v = p[ok]
    if v.size:
        o = np.argsort(v)
        q = np.minimum.accumulate((v[o] * v.size / np.arange(1, v.size + 1))[::-1])[::-1]
        r = np.empty_like(q)
        r[o] = np.minimum(q, 1)
        out[ok] = r
    return out
