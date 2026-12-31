"""Sample pool: random variables, motions and the label-free features. FE labels are served one by one by the Oracle.

Elastic features use the exact transfer function of the Newmark scheme, so they agree with an elastic OpenSees run."""
import json, os
import numpy as np
from . import fe
from .motion import DT, NT

G, DATA = 9.81, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def damping(theta, om, r):
    """Rayleigh damping with the sampled ratio at modes 1 and r+1 -> zeta (n, modes), stiffness coefficient a1 (n,)."""
    z, w1, w2 = theta[:, 3], om[:, 0], om[:, r]; a0, a1 = z * 2 * w1 * w2 / (w1 + w2), z * 2 / (w1 + w2)
    return a0[:, None] / (2 * om) + a1[:, None] * om / 2, a1


def _sdof(A, om, zeta, nfft, newmark=False):
    w = 2 * np.pi * np.fft.rfftfreq(nfft, DT); w = 2 / DT * np.tan(w * DT / 2) if newmark else w; om, zeta = om[..., None], zeta[..., None]
    return np.fft.irfft(A * (-1.0 / (om ** 2 - w ** 2 + 2j * zeta * om * w)), nfft, axis=-1)


def features(frame, nom, theta, acc):
    """(n, 14) planar or (n, 20) 3-D: ln elastic storey peaks, ln Sa(T1, 1.5 T1, 2 T1), ln PGA, ln PGV, ln Arias, duration, ln Fy, ln E, mass scale, ln damping."""
    acc = acc.astype(float); n, nd = acc.shape[:2]; nfft = 4096 if nd == 1 else 16384
    om, B, L, r = frame.modal(theta, nom); zeta, _ = damping(theta, om, r); A = np.fft.rfft(acc * G, nfft)
    q = _sdof(np.einsum("ncf,jc->njf", A, L), om, zeta, nfft, newmark=True)[:, :, 1:NT + 1]
    f = [np.log(frame.storey_drift(np.swapaxes(np.matmul(B.T, q), 1, 2)).max(1))]
    ws = 2 * np.pi / (np.array([1.0, 1.5, 2.0]) * nom["periods_s"][0])
    for c in range(nd): f.append(np.log(ws ** 2 * np.abs(_sdof(A[:, c, None], ws[None], np.full((1, 3), 0.05), nfft)).max(-1) / G))
    a = (acc - acc.mean(2, keepdims=True)) * G; v = np.cumsum(0.5 * (a[..., 1:] + a[..., :-1]) * DT, 2); e2 = (acc ** 2).sum(1); c = np.cumsum(e2, 1)
    f += [np.log(np.abs(acc).max(2)), np.log(np.abs(v).max(2)), np.log(np.pi / (2 * G) * np.trapezoid(e2 * G ** 2, dx=DT, axis=1)),
          (np.argmax(c >= 0.95 * c[:, -1:], 1) - np.argmax(c >= 0.05 * c[:, -1:], 1)) * DT, np.log(theta[:, 0]), np.log(theta[:, 1]), theta[:, 2], np.log(theta[:, 3])]
    return np.column_stack(f)


class Pool:
    def __init__(self, name, N=20000):
        import importlib
        self.name, self.frame, self.N = name, importlib.import_module("rcht." + name), N
        self.info = json.load(open(f"{DATA}/{name}.json")); self.nom, self.d_c = self.info["modal"], self.info["d_c"]
        s = [self.frame.sample(i, self.frame.PGA_MEDIAN) for i in range(N)]
        self.theta = np.array([t for t, _ in s]); self.acc = np.array([a.astype(np.float32) for _, a in s]); del s
        self.feat = np.concatenate([features(self.frame, self.nom, self.theta[i:i + 250], self.acc[i:i + 250]) for i in range(0, N, 250)])
        self.e = self.feat[:, :self.frame.NS].max(1) - np.log(self.d_c)                    # elastic demand


class Oracle:
    """Runs OpenSees for the requested samples (each at most once)."""
    def __init__(self, pool): self.pool, self.done, self.secs = pool, set(), 0.0

    def label(self, idx):
        out = []
        for i in idx:
            assert int(i) not in self.done; self.done.add(int(i))
            out.append(fe.run(self.pool.frame, *self.pool.frame.sample(i, self.pool.frame.PGA_MEDIAN))); self.secs += out[-1]["secs"]
        peak = np.array([o["peak"] for o in out]); g = np.log(peak.max(1) / self.pool.d_c)
        return dict(drift=np.array([o["drift"] for o in out]), peak=peak, g=np.minimum(g, np.log(fe.COLLAPSE / self.pool.d_c)), y=(g > 0).astype(float))
