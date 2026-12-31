"""Quick checks (about one minute):  python test_rcht.py"""
import numpy as np
from rcht import fe
from rcht.campaign import draw_probabilities, horvitz_thompson, inclusion
from rcht.law import Phys, simulate
from rcht.pool import DATA, Pool

r = np.random.default_rng(0); N = 2000; p = r.uniform(0.001, 0.2, N); y = (r.uniform(size=N) < p).astype(float); unl = np.arange(N) >= 100
pi = inclusion(draw_probabilities(r.uniform(size=N), unl), unl, 300); assert abs(pi.sum() - 300) < 1e-6
P = np.array([horvitz_thompson(y[~unl].sum(), p[unl], pi[unl], np.where(r.uniform(size=N) < pi, y, np.nan)[unl]) for _ in range(4000)])
V = ((1 - pi[unl]) / pi[unl] * (y - p)[unl] ** 2).sum()
assert abs(P[:, 0].mean() - y.sum()) < 3 * np.sqrt(V / 4000) and abs(P[:, 0].var() / V - 1) < 0.1 and abs(P[:, 1].mean() / V - 1) < 0.1
print("estimator unbiased, variance formula correct")
for name in ("sac", "edefense"):
    pool = Pool(name, N=20); ref = np.load(f"{DATA}/{name}_peak.npy"); f = pool.frame
    err = max(np.abs(fe.run(f, *f.sample(i, f.PGA_MEDIAN))["peak"] / ref[i] - 1).max() for i in range(5)); assert err < 1e-6, err
    el = np.log(simulate(None, Phys(pool, np.arange(20)))[1].numpy()); d = np.abs(el - pool.feat[:, :f.NS]).max(); assert d < 0.05, d                 # not zero: the FFT is periodic, the stepper is not
    print(f"{name}: OpenSees peaks equal the stored ones ({err:.0e}); ln elastic peaks of the stepper and the transfer function differ by at most {d:.3f}")
