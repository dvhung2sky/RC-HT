"""Recompute the reference labels of a pool (20,000 OpenSees runs):  python make_pool.py sac --procs 6 [--n 20000]
Writes runs/<frame>_peak.npy and compares it with data/<frame>_peak.npy."""
import argparse, os
from functools import partial
from multiprocessing import get_context
import numpy as np
from rcht import fe
from rcht.pool import DATA


def peak(name, i):
    import importlib
    f = importlib.import_module("rcht." + name); return fe.run(f, *f.sample(i, f.PGA_MEDIAN))["peak"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("frame", choices=("sac", "edefense")); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--n", type=int, default=20000); a = ap.parse_args()
    with get_context("spawn").Pool(a.procs) as p: pk = np.array(p.map(partial(peak, a.frame), range(a.n), chunksize=20))
    os.makedirs("runs", exist_ok=True); np.save(f"runs/{a.frame}_peak.npy", pk); m = pk.max(1); ref = np.load(f"{DATA}/{a.frame}_peak.npy")[:a.n]
    print("largest relative difference from data/:", np.abs(pk / ref - 1).max())
    if a.n == 20000: s = np.sort(m)[::-1]; print("threshold d_c for P_N = 0.01:", 0.5 * (s[199] + s[200]))
