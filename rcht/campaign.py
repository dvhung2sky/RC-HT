"""One RC-HT campaign: initial design (60) -> fit 1 -> training stage (about 40) -> fit 2 -> final Poisson sample -> Horvitz-Thompson estimate."""
import time
import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, DotProduct, Matern, WhiteKernel
from .law import CrossFit
from .pool import Oracle

N0, STAGE, INFLATION, FLOOR = 60, 40, 1.5, 0.05


def design(e, rng, per_bin=N0 // 6):
    """10 samples in each of 6 equal bins of the elastic demand between its median and its maximum; a shortfall goes to the bin below."""
    lo, hi = np.median(e), e.max(); b = np.floor((e - lo) / (hi - lo) * 6).astype(int); b[e == hi] = 5; out, carry = [], 0
    for j in range(5, -1, -1):
        pool = np.flatnonzero(b == j); take = min(per_bin + carry, len(pool)); carry += per_bin - take; out.append(rng.choice(pool, take, replace=False))
    assert carry == 0; return np.concatenate(out)


def gaussian_process(X, g, L, seed):
    """-> mean and standard deviation of g over the pool."""
    d = X.shape[1]; k = C(1.0, (1e-3, 1e3)) * DotProduct(1.0) + C(1.0, (1e-3, 1e3)) * Matern(np.ones(d), [(1e-2, 1e3)] * d, nu=2.5) + WhiteKernel(1e-2, (1e-6, 1e1))
    gp = GaussianProcessRegressor(kernel=k, alpha=1e-10, normalize_y=True, n_restarts_optimizer=2, random_state=seed).fit(X[L], g)
    Kt = gp.kernel_(X, gp.X_train_); V = np.linalg.solve(gp.L_, Kt.T)
    return Kt @ gp.alpha_ * gp._y_train_std + gp._y_train_mean, np.sqrt(np.maximum(gp.kernel_.diag(X) - (V * V).sum(0), 1e-20)) * gp._y_train_std


def draw_probabilities(p, unl):
    a = np.sqrt(p * (1 - p)) * unl; return np.where(unl, FLOOR / unl.sum() + (1 - FLOOR) * a / a.sum(), 0.0)


def inclusion(q, unl, n):
    """pi = min(1, c q) on the unlabelled samples, with c such that the expected sample size is n."""
    lo, hi = 0.0, 1.0 / q[unl].min()
    for _ in range(200):
        c = 0.5 * (lo + hi); lo, hi = (c, hi) if np.minimum(1, c * q).sum() < n else (lo, c)
    return np.minimum(1, hi * q)


def horvitz_thompson(y_labelled, p, pi, y):
    """p, pi of the drawn and undrawn unlabelled samples; y = nan where not drawn. -> estimate and variance estimate, both times N and N^2."""
    s = ~np.isnan(y); r = y[s] - p[s]
    return y_labelled + p.sum() + (r / pi[s]).sum(), ((1 - pi[s]) / pi[s] ** 2 * r ** 2).sum()


def run(pool, seed, B=276, y_true=None):
    """y_true (all pool labels) is used only for the study metric M1, after the campaign has ended."""
    t0 = time.perf_counter(); N = pool.N; rng = lambda s: np.random.default_rng([20261113, seed, s]); r_fold, r_draw = rng(1), rng(2)
    oracle, cf = Oracle(pool), CrossFit(pool, seed); L = design(pool.e, rng(0)); lab = oracle.label(L); cf.assign(L, r_fold); unl = np.ones(N, bool); unl[L] = False
    for fit in (1, 2):
        cf.fit(L, lab); z = cf.predict(L); X = np.column_stack([pool.feat, z]); X = (X - X.mean(0)) / X.std(0); mu, sd = gaussian_process(X, lab["g"], L, seed)
        p, p_infl = ndtr(mu / sd), ndtr(mu / (INFLATION * sd)); q = draw_probabilities(p_infl, unl)
        if fit == 1:
            S = np.flatnonzero((r_draw.uniform(size=N) < inclusion(q, unl, STAGE)) & unl); new = oracle.label(S)
            lab = {k: np.concatenate([lab[k], new[k]]) for k in lab}; L = np.concatenate([L, S]); unl[S] = False; cf.assign(S, r_fold)
    r = lab["peak"].max(1) / pool.d_c; band = (r >= 0.7) & (r <= 1.4); band = band if band.sum() >= 10 else np.ones(len(L), bool)
    s_z = np.sqrt(np.mean((z[L] - lab["g"])[band] ** 2)); q = 0.5 * q + 0.5 * draw_probabilities(ndtr(z / (INFLATION * s_z)), unl)
    pi = inclusion(q, unl, B - len(L)); S = np.flatnonzero((r_draw.uniform(size=N) < pi) & unl); y = np.full(N, np.nan); y[S] = oracle.label(S)["y"]
    P, V_ht = horvitz_thompson(lab["y"].sum(), p[unl], pi[unl], y[unl]); w = (1 - pi[unl]) / pi[unl]
    V_mod = (w * (p_infl * (1 - p_infl) + (p_infl - p) ** 2)[unl]).sum(); P, V_ht, V_mod = P / N, V_ht / N ** 2, V_mod / N ** 2; V2 = max(V_ht, V_mod)
    out = dict(frame=pool.name, seed=seed, P=P, V_HT=V_ht, V_mod=V_mod, low=P - 1.96 * np.sqrt(V2), high=P + 1.96 * np.sqrt(V2), n_fe=len(oracle.done), fe_s=oracle.secs,
               total_s=time.perf_counter() - t0)
    if y_true is not None:
        P_N = y_true.mean(); out |= dict(P_N=P_N, M1=np.sqrt((w * (y_true - p)[unl] ** 2).sum()) / N / P_N, error=(P - P_N) / P_N, covered=bool(abs(P - P_N) <= 1.96 * np.sqrt(V2)))
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}
