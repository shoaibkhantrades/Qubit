"""qb.nb: numba-friendly indicator helpers for sweep kernels. Pure numpy loops over float64 arrays, valid under @qb.kernel (numba) and
under QB_NOJIT=1 (plain Python). Same values as qb.ta (tested): value at i uses x[0..i] only, warm-up = NaN. Window arguments may be
float (sweep params arrive as float64) and are truncated with int(). Comparisons with NaN are False, so warm-up bars give no signal."""
import numpy as np

from .jit import njit


@njit
def sma(x, n):
    """Simple moving average of x over n bars (NaN warm-up)."""
    n, N = int(n), len(x)
    out, s = np.full(N, np.nan), 0.0
    for i in range(N):
        s += x[i]
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


@njit
def smooth(x, n, alpha):
    """SMA-seeded exponential smoothing (qb.ta convention): first value at the n-th non-NaN input. ema: alpha=2/(n+1), wilder: alpha=1/n."""
    n, N = int(n), len(x)
    out, k, s = np.full(N, np.nan), 0, 0.0
    for i in range(N):
        if np.isnan(x[i]):
            continue
        k += 1
        if k < n:
            s += x[i]
        elif k == n:
            s += x[i]
            out[i] = s / n
        else:
            out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
    return out


@njit
def ema(x, n):
    """Exponential moving average, alpha = 2/(n+1) (NaN warm-up)."""
    return smooth(x, n, 2.0 / (int(n) + 1))


@njit
def wilder(x, n):
    """Wilder smoothing (RMA), alpha = 1/n; used by rsi/atr."""
    return smooth(x, n, 1.0 / int(n))


@njit
def diff(x, k=1):
    """x[i] - x[i-k] (NaN for the first k bars)."""
    k, N = int(k), len(x)
    out = np.full(N, np.nan)
    for i in range(k, N):
        out[i] = x[i] - x[i - k]
    return out


@njit
def shift(x, k=1):
    """Lag x by k bars (x[i-k]); NaN fill. Never use a negative k (look-ahead)."""
    k, N = int(k), len(x)
    out = np.full(N, np.nan)
    for i in range(k, N):
        out[i] = x[i - k]
    return out


@njit
def roc(x, n):
    """x[i] / x[i-n] - 1."""
    n, N = int(n), len(x)
    out = np.full(N, np.nan)
    for i in range(n, N):
        out[i] = x[i] / x[i - n] - 1.0
    return out


@njit
def rsi(x, n):
    """Wilder RSI (qb.ta.rsi values): first value at bar n, a flat window = 50."""
    N = len(x)
    up, dn = np.full(N, np.nan), np.full(N, np.nan)
    for i in range(1, N):
        d = x[i] - x[i - 1]
        up[i], dn[i] = max(d, 0.0), max(-d, 0.0)
    au, ad = wilder(up, n), wilder(dn, n)
    out = np.full(N, np.nan)
    for i in range(N):
        if not np.isnan(au[i]):
            out[i] = 50.0 if au[i] + ad[i] == 0 else 100.0 * au[i] / (au[i] + ad[i])
    return out


@njit
def true_range(h, l, c):
    """True range from high/low/close arrays: max(h-l, |h-c_prev|, |l-c_prev|)."""
    N = len(c)
    out = np.empty(N)
    out[0] = h[0] - l[0]
    for i in range(1, N):
        out[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    return out


@njit
def atr(h, l, c, n):
    """Wilder ATR (qb.ta.atr values): first value at bar n-1."""
    return wilder(true_range(h, l, c), n)


@njit
def _extreme(x, n, sign):
    n, N = int(n), len(x)
    out, q, a, b = np.full(N, np.nan), np.empty(N, np.int64), 0, 0  # monotone deque of indices q[a:b]
    for i in range(N):
        while b > a and sign * x[q[b - 1]] <= sign * x[i]:
            b -= 1
        q[b] = i
        b += 1
        if q[a] <= i - n:
            a += 1
        if i >= n - 1:
            out[i] = x[q[a]]
    return out


@njit
def rolling_max(x, n):
    """Highest value of the last n bars INCLUDING the current one (use shift(rolling_max(h, n), 1) for a breakout level)."""
    return _extreme(x, n, 1.0)


@njit
def rolling_min(x, n):
    """Minimum of the last n values of x (NaN warm-up)."""
    return _extreme(x, n, -1.0)


@njit
def rolling_std(x, n, ddof=1):
    """Rolling standard deviation of x over n bars (ddof=1 default, NaN warm-up)."""
    n, N = int(n), len(x)
    out, s, s2, x0 = np.full(N, np.nan), 0.0, 0.0, x[0]  # sums of (x - x0): keeps the cancellation small for price-level inputs
    for i in range(N):
        d = x[i] - x0
        s += d
        s2 += d * d
        if i >= n:
            e = x[i - n] - x0
            s -= e
            s2 -= e * e
        if i >= n - 1 and n > ddof:
            out[i] = np.sqrt(max((s2 - s * s / n) / (n - ddof), 0.0))
    return out


@njit
def zscore(x, n):
    """(x - rolling mean) / rolling std (ddof=1), like qb.ta.zscore."""
    m, sd = sma(x, n), rolling_std(x, n, 1)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if sd[i] > 0:
            out[i] = (x[i] - m[i]) / sd[i]
    return out


@njit
def crossover(a, b):
    """1.0 on the bar where a crosses above b (a > b now, a <= b on the previous bar), else 0.0. Use crossover(b, a) for crossing below."""
    out = np.zeros(len(a))
    for i in range(1, len(a)):
        if a[i] > b[i] and a[i - 1] <= b[i - 1]:
            out[i] = 1.0
    return out


@njit
def hold(entry, exit_):
    """State machine: 1.0 from a bar where entry > 0 until a bar where exit_ > 0 (exit wins on the same bar), else 0.0."""
    out, st = np.zeros(len(entry)), 0.0
    for i in range(len(entry)):
        if exit_[i] > 0:
            st = 0.0
        elif entry[i] > 0:
            st = 1.0
        out[i] = st
    return out
