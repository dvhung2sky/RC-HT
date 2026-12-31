"""Three-dimensional 4-storey steel frame modelled after the 2007 E-Defense specimen (Yamada et al. 2008).

Model X = 2 bays of 5 m, model Y = 1 bay of 6 m. Box columns and I-beams as force-based fibre elements, Steel02, P-Delta, rigid floors.
Deviations from the specimen: bare steel (no composite slab), fixed bases, centre-line joints.
Drift components (12): dx, dy of the centre of mass and the torsional drift at radius RC, for storeys 1..4."""
import numpy as np
import openseespy.opensees as ops
from .motion import FY0, sample_3d as sample                                               # noqa: F401

NS, NC, NBX, NBY, LX, LY, NU, HARD_B = 4, 12, 2, 1, 5.0, 6.0, 0.3, 0.01
PGA_MEDIAN, FLOAT32 = 0.168, False
HEIGHTS = np.array([3875, 3500, 3500, 3500]) * 1e-3; ZF = np.concatenate([[0.0], np.cumsum(HEIGHTS)])
_mm = lambda *v: tuple(x * 1e-3 for x in v)
COL = _mm(300, 9)                                                                          # SHS-300x300x9, BCR295
BEAMS = [[_mm(400, 200, 13, 8), _mm(400, 200, 13, 8), _mm(390, 200, 16, 10)], [_mm(396, 199, 11, 7), _mm(400, 200, 13, 8), _mm(400, 200, 13, 8)],
         [_mm(350, 175, 11, 7), _mm(350, 175, 11, 7), _mm(340, 175, 14, 9)], [_mm(346, 174, 9, 6)] * 3]   # floors 2F..RF: X beams, outer Y, middle Y (d, bf, tf, tw)
FY_BEAM, FY_COL = 2.35e5, 2.95e5
_net = np.array([340.87, 342.675, 356.401, 437.028]); WFLOOR = 2113.0 * _net / _net.sum()  # total weight split by the net floor weights, kN
PX, PY = NBX * LX, NBY * LY; RC = 0.5 * float(np.hypot(PX, PY))
CORNERS = np.array([[-PX / 2, -PY / 2], [PX / 2, -PY / 2], [PX / 2, PY / 2], [-PX / 2, PY / 2]])
_I = np.eye(NC)
COMBOS = np.array([*_I] + [0.5 * (_I[4 * g + s] + _I[4 * g + s + 1]) for g in range(3) for s in range(3)]
                  + [(_I[s] + sg * _I[4 + s]) / np.sqrt(2) for s in range(4) for sg in (1.0, -1.0)])
node = lambda i, jx, jy: 1 + 100 * i + 10 * jx + jy
master = lambda i: 9000 + i


def build(Fy, E, mass_scale=1.0):
    s = Fy / FY0; ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6); grid = [(jx, jy) for jx in range(NBX + 1) for jy in range(NBY + 1)]
    for i in range(NS + 1):
        for jx, jy in grid: ops.node(node(i, jx, jy), jx * LX, jy * LY, ZF[i])
    for jx, jy in grid: ops.fix(node(0, jx, jy), 1, 1, 1, 1, 1, 1)
    ops.uniaxialMaterial("Steel02", 1, FY_COL * s, E, HARD_B, 18.5, 0.925, 0.15); ops.uniaxialMaterial("Steel02", 2, FY_BEAM * s, E, HARD_B, 18.5, 0.925, 0.15)
    Gs = E / (2 * (1 + NU)); b, t = COL; p = lambda *a: ops.patch("rect", *a)
    ops.section("Fiber", 1, "-GJ", Gs * t * (b - t) ** 3)
    p(1, 8, 1, -b / 2, b / 2 - t, b / 2, b / 2); p(1, 8, 1, -b / 2, -b / 2, b / 2, -b / 2 + t)
    p(1, 1, 6, b / 2 - t, -b / 2 + t, b / 2, b / 2 - t); p(1, 1, 6, -b / 2, -b / 2 + t, -b / 2 + t, b / 2 - t)
    ops.beamIntegration("Lobatto", 1, 1, 5); tag = lambda i, g: 10 * (g + 1) + i
    for i in range(1, NS + 1):
        for g, (d, bf, tf, tw) in enumerate(BEAMS[i - 1]):
            ops.section("Fiber", tag(i, g), "-GJ", Gs * (2 * bf * tf ** 3 + (d - 2 * tf) * tw ** 3) / 3)
            p(2, 3, 1, d / 2 - tf, -bf / 2, d / 2, bf / 2); p(2, 3, 1, -d / 2, -bf / 2, -d / 2 + tf, bf / 2); p(2, 12, 1, -d / 2 + tf, -tw / 2, d / 2 - tf, tw / 2)
            ops.beamIntegration("Lobatto", tag(i, g), tag(i, g), 5)
    ops.geomTransf("PDelta", 1, 1.0, 0.0, 0.0); ops.geomTransf("Linear", 2, 0.0, -1.0, 0.0); ops.geomTransf("Linear", 3, 1.0, 0.0, 0.0)
    e = 1
    for i in range(NS):
        for jx, jy in grid: ops.element("forceBeamColumn", e, node(i, jx, jy), node(i + 1, jx, jy), 1, 1); e += 1
    for i in range(1, NS + 1):
        for jx in range(NBX):
            for jy in range(NBY + 1): ops.element("forceBeamColumn", e, node(i, jx, jy), node(i, jx + 1, jy), 2, tag(i, 0)); e += 1
        for jx in range(NBX + 1): ops.element("forceBeamColumn", e, node(i, jx, 0), node(i, jx, 1), 3, tag(i, 2 if jx == 1 else 1)); e += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for i in range(1, NS + 1):
        W = WFLOOR[i - 1] * mass_scale; m = W / 9.81
        ops.node(master(i), PX / 2, PY / 2, ZF[i]); ops.fix(master(i), 0, 0, 1, 1, 1, 0); ops.rigidDiaphragm(3, master(i), *[node(i, *g) for g in grid])
        ops.mass(master(i), m, m, 0.0, 0.0, 0.0, m * (PX ** 2 + PY ** 2) / 12)
        for jx, jy in grid:
            ops.load(node(i, jx, jy), 0.0, 0.0, -W * (LX * (1.0 if 0 < jx < NBX else 0.5)) * (LY * 0.5) / (PX * PY), 0.0, 0.0, 0.0)
            ops.mass(node(i, jx, jy), 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Transformation")


def rayleigh_frequencies():
    lam = np.array(ops.eigen(4)); return lam[0] ** 0.5, lam[3] ** 0.5


def components():
    u = np.array([[0.0] * 3] + [[ops.nodeDisp(master(i), d) for d in (1, 2, 6)] for i in range(1, NS + 1)])
    d = np.diff(u, axis=0) / HEIGHTS[:, None]; return np.concatenate([d[:, 0], d[:, 1], RC * d[:, 2]])


def storey_drift(c):
    """(..., 12) -> (..., 4): largest resultant drift ratio of the four plan corners."""
    dx, dy, th = c[..., 0:4, None], c[..., 4:8, None], c[..., 8:12, None] / RC
    return np.hypot(dx - CORNERS[:, 1] * th, dy + CORNERS[:, 0] * th).max(-1)


# ---- elastic modal model: known part of the surrogate
def modal(theta, nom):
    """-> omega (n, 12), B (12 modes, 12 drift components), L (12 modes, 2 directions), index of the second Rayleigh mode."""
    om0, ome, phi, M = (np.array(nom[k]) for k in ("omega_rad_s", "omega_e_rad_s", "mode_shapes", "masses"))
    om = np.sqrt(ome[None] ** 2 * (theta[:, 1] / nom["nominal"]["E_kNm2"] / theta[:, 2])[:, None] - (ome ** 2 - om0 ** 2)[None])   # P-Delta part does not scale
    D = (np.eye(4) - np.eye(4, k=-1)) / np.array(nom["story_heights_m"])[:, None]; T = np.zeros((12, 12)); T[:4, :4] = T[4:8, 4:8] = D; T[8:, 8:] = RC * D
    r = np.zeros((12, 2)); r[:4, 0] = 1.0; r[4:8, 1] = 1.0
    return om, (T @ phi).T, phi.T @ (M[:, None] * r), 3                                    # Rayleigh damping at modes 1 and 4 (index 3)
