"""Run one RC-HT campaign with live OpenSees analyses:  python run.py sac --seed 0   |   python run.py edefense --seed 0"""
import argparse, csv, json, os
import numpy as np
from rcht.campaign import run
from rcht.pool import DATA, Pool

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("frame", choices=("sac", "edefense")); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--B", type=int, default=276)
    a = ap.parse_args(); pool = Pool(a.frame); y = (np.load(f"{DATA}/{a.frame}_peak.npy").max(1) > pool.d_c).astype(float)
    r = run(pool, a.seed, a.B, y); os.makedirs("runs", exist_ok=True); json.dump(r, open(f"runs/{a.frame}_s{a.seed}_B{a.B}.json", "w"), indent=1); print(json.dumps(r, indent=1))
    ref = [x for x in csv.DictReader(open("results/per_seed.csv")) if (x["frame"], x["method"], int(x["seed"])) == (a.frame, "RC-HT", a.seed)]
    if ref and a.B == 276: print(f"paper: P {float(ref[0]['P']):.6f}  M1 {float(ref[0]['M1']):.5f}  n_fe {ref[0]['n_fe']}\nhere:  P {r['P']:.6f}  M1 {r['M1']:.5f}  n_fe {r['n_fe']}")
