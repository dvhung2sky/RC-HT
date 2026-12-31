"""Fast surrogate: modal Newmark solver (known) + hysteresis law (learned).

The law maps the drift history to the plastic drift through play operators (fixed thresholds) and 64 fixed random tanh features.
Its readout is linear: a ridge solution on the measured drift histories, followed by 30 closed-loop Adam steps. Three cross-fitted copies."""
import copy
import numpy as np
import torch
from .motion import DT, NT, FY0, E0
from .pool import G, damping

F64 = torch.float64; torch.set_num_threads(1)
CFG = dict(J=12, rmin=0.4, rmax=6.0, H=64, hscale=3.0, ridge=1e-2, steps=30, lr=3e-3)


class Phys:
    """Constants of the modal solver for the samples idx (label-free)."""
    def __init__(self, pool, idx):
        th = pool.theta[idx]; om, B, L, r = pool.frame.modal(th, pool.nom); zeta, a1 = damping(th, om, r); t = lambda a: torch.tensor(np.asarray(a), dtype=F64)
        a = pool.acc[idx].astype(float).transpose(0, 2, 1) * G; self.n = len(idx)
        self.ag = t(np.concatenate([a, np.zeros_like(a[:, :1])], 1)); self.L = t(L); self.B = t(B); self.Binv = torch.linalg.inv(self.B)
        self.k, self.c, self.a1k = t(om ** 2), t(2 * zeta * om), t(a1[:, None] * om ** 2)
        self.dref = t(0.01 * (th[:, 0] / FY0) / (th[:, 1] / E0))[:, None]                  # reference drift: proportional to the yield strain
        f = pool.frame; self.xy, self.rc = (t(f.CORNERS), f.RC) if f.NC == 12 else (None, None)

    def cast(self, dtype):
        for k, v in vars(self).items():
            if torch.is_tensor(v): setattr(self, k, v.to(dtype))
        return self

    def storey(self, d):
        """drift components -> storey drift demand (3-D: largest resultant of the four corners)."""
        if self.xy is None: return d.abs()
        dx, dy, th = d[..., 0:4, None], d[..., 4:8, None], d[..., 8:, None] / self.rc
        return torch.sqrt((dx - self.xy[:, 1] * th) ** 2 + (dy + self.xy[:, 0] * th) ** 2 + 1e-16).amax(-1)


def stack(phs):
    """Pad K sets of samples to one length and stack them, so that the three fold models are polished together."""
    n = max(p.n for p in phs); out = copy.copy(phs[0]); pad = lambda a: torch.cat([a, a[:1].expand(n - len(a), *a.shape[1:])])
    for k in ("ag", "k", "c", "a1k", "dref"): setattr(out, k, torch.stack([pad(getattr(p, k)) for p in phs]))
    return out, pad, torch.stack([(torch.arange(n) < p.n).to(F64) for p in phs])


class Play(torch.autograd.Function):
    """Play operator update m' = max(x - r, min(x + r, m)); the backward pass stores only a boolean mask."""
    @staticmethod
    def forward(ctx, x, m, r):
        out = torch.maximum(x - r, torch.minimum(x + r, m)); ctx.save_for_backward(out == m); return out

    @staticmethod
    def backward(ctx, g):
        stay, = ctx.saved_tensors; return (g * ~stay).sum(-1, keepdim=True), g * stay, None


class Law(torch.nn.Module):
    """Weights carry a leading dimension K (number of fold models)."""
    def __init__(self, C, seeds):
        super().__init__(); nc, nx = C.shape; nf = nc * CFG["J"]; W1 = []
        for s in seeds:                                                                    # W1: PyTorch's default initialisation, times 3, then fixed until the polish
            torch.manual_seed(s); torch.nn.Linear(nf, nx, bias=False, dtype=F64); W1.append(torch.nn.Linear(nf, CFG["H"], bias=False, dtype=F64).weight.detach() * CFG["hscale"])
        self.register_buffer("C", torch.tensor(C, dtype=F64)); self.register_buffer("r", torch.tensor(np.geomspace(CFG["rmin"], CFG["rmax"], CFG["J"]), dtype=F64))
        self.lin = torch.nn.Parameter(torch.zeros(len(seeds), nx, nf, dtype=F64)); self.W1 = torch.nn.Parameter(torch.stack(W1)); self.W2 = torch.nn.Parameter(torch.zeros(len(seeds), nx, CFG["H"], dtype=F64))

    def play(self, x, m): return Play.apply((x.clamp(-30, 30) @ self.C.T)[..., None], m, self.r)

    def forward(self, x, m):
        m = self.play(x, m); f = m.flatten(-2)
        return f @ self.lin.transpose(1, 2) + torch.tanh(f @ self.W1.transpose(1, 2)) @ self.W2.transpose(1, 2), m

    def one(self, k):
        l = copy.deepcopy(self)
        for p in ("lin", "W1", "W2"): setattr(l, p, torch.nn.Parameter(getattr(self, p)[k:k + 1].detach().clone()))
        return l


def simulate(law, ph):
    """Newmark average acceleration; the law sees a Taylor prediction of the next drift. law=None: elastic. -> drift every 0.02 s, storey peaks."""
    D = torch.zeros_like(ph.k); V = torch.zeros_like(D); A = -(ph.ag[..., 0, :] @ ph.L.T); Dp = torch.zeros_like(D)
    m = 0 if law is None else torch.zeros(*D.shape[:-1], len(law.C), len(law.r), dtype=D.dtype)
    kd = 4 / DT ** 2 + 2 * ph.c / DT; den = kd + ph.k; kv = 4 / DT + ph.c; out, pk = [], 0
    for i in range(NT):
        f = -(ph.ag[..., i + 1, :] @ ph.L.T)
        if law is not None:
            p, m = law(((D + DT * V + 0.5 * DT * DT * A) @ ph.B) / ph.dref, m); Dn = (p * ph.dref) @ ph.Binv
            f = f + ph.k * Dn + ph.a1k * (Dn - Dp) / DT; Dp = Dn
        Dn = (f + kd * D + kv * V + A) / den; Vn = 2 * (Dn - D) / DT - V; A = 4 * (Dn - D) / DT ** 2 - 4 * V / DT - A; D, V = Dn, Vn
        d = D @ ph.B; s = ph.storey(d); pk = s if i == 0 else torch.maximum(pk, s)
        if i % 2 == 1: out.append(d)
    return torch.stack(out, -1), pk


@torch.no_grad()
def normal_equations(law, pool, idx, drift, chunk=10):
    """Teacher forcing: play states follow the FE drift, and the solver is linear in the plastic drift, so the readout solves G w = b.
    Each drift history is weighted by the inverse of its norm."""
    n_f = law.lin.shape[2] + law.W1.shape[1]; n_c = law.C.shape[1]; P = n_c * n_f; Gm = torch.zeros(P, P, dtype=F64); b = torch.zeros(P, dtype=F64)
    for a in range(0, len(idx), chunk):
        ph = Phys(pool, idx[a:a + chunk]); d = torch.tensor(drift[a:a + chunk], dtype=F64); n = len(d); dT = d.transpose(1, 2)
        x = torch.stack([(torch.cat([torch.zeros_like(dT[:, :1]), dT[:, :-1]], 1) + dT) / 2, dT], 2).reshape(n, NT, n_c) / ph.dref[:, None]
        m = torch.zeros(n, len(law.C), len(law.r), dtype=F64); f = []
        for i in range(NT): m = law.play(x[:, i], m); f.append(m.flatten(-2))
        f = torch.stack(f, 1); u = (torch.cat([f, torch.tanh(f @ law.W1[0].T)], -1) * ph.dref[:, :, None]).transpose(1, 2)      # (n, features, steps)
        k, c, a1k = ph.k[:, None], ph.c[:, None], ph.a1k[:, None]; kd = 4 / DT ** 2 + 2 * c / DT; den = kd + k; kv = 4 / DT + c
        D = torch.zeros(n, n_f, n_c, dtype=F64); V = torch.zeros_like(D); A = torch.zeros_like(D); up = 0; S = []
        for i in range(NT):                                                                # modal response to each feature
            ui = u[:, :, i, None]; q = k * ui + a1k * (ui - up) / DT; up = ui
            Dn = (q + kd * D + kv * V + A) / den; Vn = 2 * (Dn - D) / DT - V; A = 4 * (Dn - D) / DT ** 2 - 4 * V / DT - A; D, V = Dn, Vn
            if i % 2 == 1: S.append(D)
        S = torch.stack(S, -1); w = 1.0 / (d / pool.d_c).norm(dim=-1).clamp_min(1e-9); Y = (d - simulate(None, ph)[0]) / pool.d_c
        for i in range(n):
            Bw = ph.B * (w[i] ** 2)[None]; M = Bw @ ph.B.T / pool.d_c ** 2; Z = Bw @ Y[i] / pool.d_c; Si = S[i].reshape(n_f * n_c, -1)
            T = (Si @ Si.T).reshape(n_f, n_c, n_f, n_c) * M[None, :, None, :]
            Gm += torch.einsum("swvk,tk->swtv", torch.einsum("sj,wjvk->swvk", ph.Binv, T), ph.Binv).reshape(P, P)
            b += torch.einsum("sj,wjt,jt->sw", ph.Binv, S[i], Z).reshape(P)
    return Gm, b


def polish(law, ph, U, PK, w, d_c):
    """Closed-loop Adam steps (cosine schedule, gradient norm clipped per model). The best weights of each model are kept; a model whose
    loss exceeds twice its best value is reset to them and its step size is halved."""
    opt = torch.optim.Adam(law.parameters(), lr=CFG["lr"]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["steps"]); pars = list(law.parameters())
    K = len(w); best = torch.full((K,), float("inf"), dtype=F64); bestw = [p.detach().clone() for p in pars]; mult = torch.ones(K, dtype=F64); inf = float("inf")

    def losses():
        dr, pk = simulate(law, ph); hist = (((dr / d_c).clamp(-10, 10) - U).norm(dim=-1) / U.norm(dim=-1)).mean(-1)
        return ((hist + ((torch.log((pk / d_c).clamp(1e-6, 10)) - PK) ** 2).mean(-1)) * w).sum(1) / w.sum(1)

    def keep(l):
        nonlocal best
        imp = l < best; best = torch.where(imp, l, best)
        for bw, p in zip(bestw, pars): bw[imp] = p.detach()[imp]

    for _ in range(CFG["steps"]):
        opt.zero_grad(set_to_none=True); lk = losses(); l = torch.nan_to_num(lk.detach(), nan=inf, posinf=inf); keep(l); bad = l > 2 * best
        torch.nan_to_num(lk, nan=0.0, posinf=0.0).sum().backward(); old = [p.detach().clone() for p in pars]
        for p in pars: p.grad.nan_to_num_()
        gn = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in pars))
        for p in pars: p.grad.mul_((1.0 / (gn + 1e-6)).clamp(max=1.0).view(K, 1, 1))
        opt.step(); sch.step()
        with torch.no_grad():
            for p, o, bw in zip(pars, old, bestw):
                if (mult != 1).any(): p.copy_(o + mult.view(K, 1, 1) * (p - o))
                if bad.any(): p[bad] = bw[bad]; opt.state[p]["exp_avg"][bad] = 0; opt.state[p]["exp_avg_sq"][bad] = 0
        mult[bad] *= 0.5
    with torch.no_grad():
        keep(torch.nan_to_num(losses(), nan=inf, posinf=inf))
        for p, bw in zip(pars, bestw): p.copy_(bw)


class CrossFit:
    """Three laws; law k is trained without fold k, and labelled samples are predicted by the law that did not see them."""
    def __init__(self, pool, seed):
        self.pool, self.seed, self.fold, self.count = pool, seed, np.full(pool.N, -1), 0; self.eq = [None] * 3; self.used = [np.array([], int)] * 3

    def assign(self, idx, rng):
        idx = np.sort(idx); idx = idx[rng.permutation(len(idx))]; self.fold[idx] = (self.count + np.arange(len(idx))) % 3; self.count += len(idx)

    def fit(self, L, lab):
        pool, C = self.pool, self.pool.frame.COMBOS; self.law = Law(C, [self.seed * 10 + k for k in range(3)]); phs, Us, PKs = [], [], []
        for k in range(3):
            tr = self.fold[L] != k; new = tr & ~np.isin(L, self.used[k]); Gm, b = normal_equations(self.law.one(k), pool, L[new], lab["drift"][new])
            if self.eq[k]: Gm, b = self.eq[k][0] + Gm, self.eq[k][1] + b                   # the equations are only updated with the new samples
            self.eq[k] = (Gm, b); self.used[k] = L[tr]; ridge = CFG["ridge"] * torch.diagonal(Gm).mean() * torch.eye(len(b), dtype=F64)
            W = torch.linalg.solve(Gm + ridge, b).reshape(C.shape[1], -1); nf = self.law.lin.shape[2]
            with torch.no_grad(): self.law.lin[k] = W[:, :nf]; self.law.W2[k] = W[:, nf:]
            phs.append(Phys(pool, L[tr])); Us.append(torch.tensor(lab["drift"][tr], dtype=F64) / pool.d_c)
            PKs.append(torch.tensor(np.log(np.minimum(lab["peak"][tr], 0.10) / pool.d_c)))
        ph, pad, w = stack(phs); polish(self.law, ph, torch.stack([pad(u) for u in Us]), torch.stack([pad(p) for p in PKs]), w, pool.d_c)

    @torch.no_grad()
    def predict(self, L, chunk=4000):
        """z = ln(predicted peak drift / d_c) of every pool sample."""
        z = np.empty((3, self.pool.N)); dt = torch.float32 if self.pool.frame.FLOAT32 else F64
        for k in range(3):
            law = self.law.one(k).to(dt)
            for a in range(0, self.pool.N, chunk):
                ph = Phys(self.pool, np.arange(a, min(a + chunk, self.pool.N))).cast(dt)
                for q in ("k", "c", "a1k", "dref"): setattr(ph, q, getattr(ph, q)[None])
                ph.ag = ph.ag[None]; pk = simulate(law, ph)[1][0].amax(1).double().numpy()
                z[k, a:a + chunk] = np.log(np.clip(np.where(np.isfinite(pk), pk, 0.10), 1e-8, 0.10) / self.pool.d_c)
        out = z.mean(0); out[L] = z[self.fold[L], L]; return out
