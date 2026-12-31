"""Nonlinear time-history analysis shared by the two OpenSees models (Newmark average acceleration, dt = 0.01 s). Units kN, m, s."""
import time
import numpy as np
import openseespy.opensees as ops
from .motion import DT
ops.logFile("/dev/null", "-noEcho")

G, COLLAPSE = 9.81, 0.10
LADDER = [(sub, alg) for sub in (2, 10, 50) for alg in (("Newton",), ("ModifiedNewton",), ("NewtonLineSearch", "tol", 0.8), ("KrylovNewton",))]


def gravity():
    ops.integrator("LoadControl", 0.1); ops.test("NormDispIncr", 1e-8, 20); ops.algorithm("Newton"); ops.analysis("Static")
    ok = ops.analyze(10) == 0
    ops.loadConst("-time", 0.0); return ok


def run(frame, theta, acc):
    """theta: random variables; acc (directions, 2000) in g -> dict(drift (components, 1000) every 0.02 s, peak (storeys,), secs)."""
    t0 = time.perf_counter(); Fy, E, ms, zeta = (float(v) for v in theta[:4]); n = acc.shape[1]
    frame.build(Fy, E, ms)
    if not gravity(): raise RuntimeError("gravity analysis failed")
    w1, w2 = frame.rayleigh_frequencies()
    ops.rayleigh(zeta * 2 * w1 * w2 / (w1 + w2), zeta * 2 / (w1 + w2), 0.0, 0.0)            # current-stiffness Rayleigh damping
    for d, a in enumerate(acc, 1):
        ops.timeSeries("Path", 2 + d, "-dt", DT, "-values", *(a * G).tolist()); ops.pattern("UniformExcitation", 2 + d, d, "-accel", 2 + d)
    ops.wipeAnalysis(); ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-6, 30); ops.algorithm("Newton"); ops.integrator("Newmark", 0.5, 0.25); ops.analysis("Transient")
    D = np.zeros((n, frame.NC))
    for k in range(n):
        if ops.analyze(1, DT) != 0:                                                        # smaller sub-steps, then other algorithms
            for sub, alg in LADDER:
                left = int(round(((k + 1) * DT - ops.getTime()) / (DT / sub)))
                if left <= 0: break
                ops.algorithm(*alg)
                if ops.analyze(left, DT / sub) == 0: break
            else: raise RuntimeError(f"no convergence at step {k}")                        # did not happen in the two pools
            ops.algorithm("Newton")
        D[k] = frame.components()
        if frame.storey_drift(D[k]).max() > COLLAPSE: D[k + 1:] = D[k]; break              # collapse: hold the last value (none in the two pools)
    return dict(drift=D[1::2].T.astype(np.float32), peak=frame.storey_drift(D).max(0), secs=time.perf_counter() - t0)
