# RC-HT

Code and data for the main results of *Seismic reliability analysis of nonlinear structures using a learned hysteresis law and Horvitz–Thompson sampling*.

RC-HT estimates the failure probability of a pool of 20,000 samples with about 276 nonlinear time-history analyses:

1. a modal solver with a learned hysteresis law predicts the peak drift of every sample;
2. a Gaussian process turns the predictions into failure probabilities;
3. a Poisson sample of extra analyses and a Horvitz–Thompson estimator correct the remaining error.

## Quick start

```bash
pip install -r requirements.txt        # tested with Python 3.14 on macOS (Apple silicon)
python tables.py                       # comparison table of the paper, from the stored results (seconds)
python test_rcht.py                    # checks of the estimator, the FE models and the solver
python run.py sac --seed 0             # one full campaign, planar SAC frame
python run.py edefense --seed 0        # one full campaign, 3-D E-Defense-style frame
```

`run.py` builds the pool, runs OpenSees for each sample it selects, and prints its estimate next to the value in the paper. The paper uses seeds 0–19 for `sac` and 0–9 for `edefense`. One campaign takes about 7 min (`sac`, 3 GB of memory) or 25 min (`edefense`, 8 GB) on one core of an Apple M1 Max. Scikit-learn prints convergence warnings about length scales at their bounds; they are expected.

## Data

No ground motions or response histories are stored. Each sample is regenerated from its index and a fixed seed (`rcht/motion.py`).

| File | Content |
|---|---|
| `data/<frame>.json` | failure threshold, pool settings, modal properties of the nominal model |
| `data/<frame>_peak.npy` | FE peak drift of each storey for the 20,000 samples |
| `results/per_seed.csv` | estimate, M1, number of FE runs and CPU time of every method and seed in the comparison table |

A campaign uses `<frame>_peak.npy` only after it has ended, to compute the exact error measure M1 (the relative standard error of the estimate given the surrogate). To recompute this file:

```bash
python make_pool.py sac --procs 6      # 20,000 analyses: about 0.6 h (sac) or 2.5 h (edefense) on 6 cores
```

## Main results

| Frame | Seeds | Mean M1 | Largest M1 | Mean FE runs |
|---|---|---|---|---|
| SAC (2-D) | 20 | 0.0143 | 0.0455 | 274 |
| E-Defense (3-D) | 10 | 0.0486 | 0.0624 | 276 |

The comparison table uses seeds 0–9, for which the SAC mean M1 is 0.0114.

## Layout

```
rcht/motion.py      random variables and ground motions
rcht/sac.py         OpenSees model and elastic modal model of the SAC frame
rcht/edefense.py    the same for the E-Defense-style frame
rcht/fe.py          nonlinear time-history analysis
rcht/pool.py        features of the pool, FE oracle
rcht/law.py         hysteresis law: play operators, ridge fit, polish, cross-fitting
rcht/campaign.py    initial design, Gaussian process, sampling, estimator
```

## Scope

- This is a condensed version of the code used for the paper. It was checked on three campaigns (`sac` seeds 0 and 13, `edefense` seed 0): the number of FE runs was identical to the paper, and the estimate and M1 agreed within 0.05%. Small differences come from round-off and may be larger on other platforms.
- The code of the compared methods and the supplementary studies (sensitivity, failure levels, redraws) are not included; only the per-seed results of the compared methods are.
- FNO-AL and F-NARX-AL were run with 5 seeds, the other methods with 10. FNO-AL was not run on the E-Defense-style frame.
- M1 describes the error with respect to the pool failure probability (0.01), not the error of the pool itself.
