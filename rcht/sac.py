"""SAC Los Angeles 3-storey, 4-bay planar steel moment frame (Ohtori et al. 2004; FEMA-355C).

Force-based fibre elements, Steel02, P-Delta, fixed bases, centre-line joints. The last bay is a pinned beam. An elastic leaning column carries
the part of half the building weight that is not on the frame. Assumptions: line-3 column section taken from FEMA-355C; perimeter frame."""
import numpy as np
import openseespy.opensees as ops
from .motion import FY0, sample_2d as sample                                               # noqa: F401

NS, NC, NBAY, LB, HS, IN = 3, 3, 4, 9.15, 3.96, 0.0254
PGA_MEDIAN, FLOAT32 = 0.20, True                                                           # FLOAT32: pool prediction in single precision
FY_BEAM, HARD_B = 2.48e5, 0.03
SECT = dict(W14X257=(16.4, 16.0, 1.89, 1.18), W14X311=(17.1, 16.2, 2.26, 1.41), W14X68=(14.0, 10.0, 0.72, 0.415),
            W33X118=(32.9, 11.5, 0.74, 0.55), W30X116=(30.0, 10.5, 0.85, 0.565), W24X68=(23.7, 8.97, 0.585, 0.415))   # d, bf, tf, tw (in)
COLS, BEAMS = ("W14X257", "W14X311", "W14X311", "W14X257", "W14X68"), ("W33X118", "W30X116", "W24X68")               # last column: weak axis
A_PIN_BEAM = 13.0 * IN ** 2                                                                # W21x44
MASS = (9.57e5 / 2 / 1e3, 9.57e5 / 2 / 1e3, 1.04e6 / 2 / 1e3)                              # t per frame
PLAN_NS, PLAN_EW, LIVE = 36.58, 54.87, 20 * 0.04788                                        # m, m, kPa
STRIP, TRIB = (LB / 2) / PLAN_EW, (0.5, 1, 1, 1, 0.5)
COMBOS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5]])             # drift combinations seen by the play operators
node = lambda i, j: 1 + i * (NBAY + 1) + j
lean = lambda i: 100 + i


def _isec(tag, mat, name, weak=False):
    d, bf, tf, tw = (v * IN for v in SECT[name]); ops.section("Fiber", tag); p = lambda *a: ops.patch("rect", mat, *a)
    if not weak:
        p(4, 1, d / 2 - tf, -bf / 2, d / 2, bf / 2); p(4, 1, -d / 2, -bf / 2, -d / 2 + tf, bf / 2); p(12, 1, -d / 2 + tf, -tw / 2, d / 2 - tf, tw / 2)
    else:
        p(10, 1, -bf / 2, d / 2 - tf, bf / 2, d / 2); p(10, 1, -bf / 2, -d / 2, bf / 2, -d / 2 + tf); p(1, 4, -tw / 2, -d / 2 + tf, tw / 2, d / 2 - tf)


def build(Fy, E, mass_scale=1.0):
    ops.wipe(); ops.model("basic", "-ndm", 2, "-ndf", 3)
    for i in range(NS + 1):
        for j in range(NBAY + 1): ops.node(node(i, j), j * LB, i * HS)
    for j in range(NBAY + 1): ops.fix(node(0, j), 1, 1, 1)
    for i in range(1, NS + 1):
        for j in range(1, NBAY + 1): ops.equalDOF(node(i, 0), node(i, j), 1)               # rigid floors
    ops.uniaxialMaterial("Steel02", 1, Fy, E, HARD_B, 18.5, 0.925, 0.15)
    ops.uniaxialMaterial("Steel02", 2, FY_BEAM * (Fy / FY0), E, HARD_B, 18.5, 0.925, 0.15)
    ops.uniaxialMaterial("Elastic", 3, E); ops.geomTransf("PDelta", 1)
    for j, n in enumerate(COLS): _isec(1 + j, 1, n, weak=j == NBAY)
    for i, n in enumerate(BEAMS): _isec(6 + i, 2, n)
    for t in range(1, 9): ops.beamIntegration("Lobatto", t, t, 5)
    e = 1
    for i in range(NS):
        for j in range(NBAY + 1): ops.element("forceBeamColumn", e, node(i, j), node(i + 1, j), 1, 1 + j); e += 1
    for i in range(1, NS + 1):
        for j in range(NBAY - 1): ops.element("forceBeamColumn", e, node(i, j), node(i, j + 1), 1, 5 + i); e += 1
        ops.element("Truss", e, node(i, NBAY - 1), node(i, NBAY), A_PIN_BEAM, 3); e += 1
    ops.node(lean(0), (NBAY + 1) * LB, 0.0); ops.fix(lean(0), 1, 1, 1)
    for i in range(1, NS + 1):
        ops.node(lean(i), (NBAY + 1) * LB, i * HS); ops.equalDOF(node(i, 0), lean(i), 1)
        ops.element("elasticBeamColumn", e, lean(i - 1), lean(i), 1.0, E, 1e-6, 1); e += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for i in range(1, NS + 1):
        W = (MASS[i - 1] * 2 * 1e3 * 9.81 / 1e3 + LIVE * PLAN_NS * PLAN_EW) * mass_scale; wf = W * STRIP
        for j in range(NBAY + 1): ops.load(node(i, j), 0.0, -wf * TRIB[j] / NBAY, 0.0)
        ops.load(lean(i), 0.0, -(W / 2 - wf), 0.0); ops.mass(node(i, 0), MASS[i - 1] * mass_scale, 1e-6, 1e-6)
        for j in range(1, NBAY + 1): ops.mass(node(i, j), 1e-6, 1e-6, 1e-6)
        ops.mass(lean(i), 1e-6, 1e-6, 1e-6)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Transformation")


def rayleigh_frequencies():
    lam = np.sort([l for l in ops.eigen("-fullGenLapack", ops.systemSize()) if 0 < l < 1e9]); return lam[0] ** 0.5, lam[2] ** 0.5


def components():
    return np.diff([ops.nodeDisp(node(i, 0), 1) for i in range(NS + 1)]) / HS


def storey_drift(c): return np.abs(c)


# ---- elastic modal model: known part of the surrogate
def modal(theta, nom):
    """-> omega (n, 3), B (3 modes, 3 drift components), L (3 modes, 1 direction), index of the second Rayleigh mode."""
    phi, m, h = np.array(nom["mode_shapes"]), np.array(nom["floor_masses_kNs2_per_m"]), np.array(nom["story_heights_m"])
    om = np.array(nom["omega_rad_s"])[None] * np.sqrt(theta[:, 1] / nom["nominal"]["E_kNm2"] / theta[:, 2])[:, None]
    B = (m @ phi)[:, None] * np.diff(np.vstack([np.zeros(3), phi]), axis=0).T / h[None]
    return om, B, np.ones((3, 1)), 2                                                       # Rayleigh damping at modes 1 and 3 (index 2)
