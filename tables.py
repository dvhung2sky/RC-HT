"""Rebuild the main comparison table and the RC-HT summary from results/per_seed.csv (no analysis is run)."""
import csv
import numpy as np

R = list(csv.DictReader(open("results/per_seed.csv"))); col = lambda rows, k: np.array([float(r[k]) for r in rows])
for frame in ("sac", "edefense"):
    print(f"\n{frame}: comparison, seeds 0-9 (5 seeds for FNO-AL and F-NARX-AL)\n{'method':17s} seeds  FE runs  CPU (s)  mean M1  rel. RMSE  error (%)")
    for m in dict.fromkeys(r["method"] for r in R):
        s = [r for r in R if r["frame"] == frame and r["method"] == m and int(r["seed"]) < 10]
        if not s: continue
        e = col(s, "P") / col(s, "P_N") - 1; m1 = f"{col(s, 'M1').mean():.3g}" if s[0]["M1"] else "-"
        print(f"{m:17s} {len(s):5d} {col(s, 'n_fe').mean():8.0f} {col(s, 'cpu_s').mean():8.0f} {m1:>8s} {np.sqrt((e ** 2).mean()):10.3g} {100 * e.mean():+10.1f}")
    s = [r for r in R if r["frame"] == frame and r["method"] == "RC-HT"]; n, m1, PN = len(s), col(s, "M1"), col(s, "P_N")
    print(f"RC-HT, all {n} seeds: mean M1 {m1.mean():.3g}, largest {m1.max():.3g}, interval covers P_N in {int(((col(s, 'low') <= PN) & (PN <= col(s, 'high'))).sum())}/{n}; "
          f"crude Monte Carlo with {col(s, 'n_fe').mean():.0f} runs: M1 {np.sqrt((1 - PN[0]) / PN[0] / col(s, 'n_fe').mean()):.3f}")
