"""Real data: SMA-cross sweep on BTCUSDT 1h -> verify the best variant. Needs stored data (qb.pull("BTCUSDT")).
qb.verify.grid is a minimal in-memory sweep on the P6a engine; with your own qb.sweep result use `v = qb.verify(sw)` (or sw.verify())."""
import time

import numpy as np

import qb
from qb.verify import _SMA, grid

df = qb.load("BTCUSDT", "1h", start="2021-01-01")
t = time.time()
pk = grid(df, _SMA, {"fast": np.arange(2, 102), "slow": np.arange(20, 420, 4)}, bps=5.0, delay=1)  # 100 x 100 = 10,000 variants
print(f"sweep: {pk.meta['n_trials']:,} variants x {df.height:,} bars in {time.time() - t:.1f}s")
t = time.time()
v = qb.verify(pk, "best", n_random=5000, n_mc=5000, seed=0)
print(f"verify: {time.time() - t:.1f}s -> {v.verdict}\n" + "\n".join(v.reasons))
qb.show(v, title="BTCUSDT SMA cross")
# next steps: replay the chosen variant in full (trades, equity) and report it
best = int(np.flatnonzero(pk.table["id"].to_numpy() == v.target)[0])
r = pk.replay(best)
print({k: round(x, 3) for k, x in r["metrics"].items()})
