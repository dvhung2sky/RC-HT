"""Random variables and synthetic ground motions. Sample i is fully determined by (frame seed, i, median PGA).

Clough-Penzien filtered white noise times a build-up / strong-phase / decay envelope, scaled to the sampled PGA; 2000 points at 0.01 s, in g."""
import numpy as np

DT, NT, NFFT = 0.01, 2000, 4096
FY0, E0 = 3.45e5, 2.0e8                                                    # nominal yield stress and Young's modulus, kN/m^2
MEDIAN = (FY0, E0, 1.0, 0.03)                                              # Fy, E, mass (and gravity) scale, damping ratio: lognormal
COV = (0.10, 0.05, 0.10, 0.30)
FREQ_MEDIAN, FREQ_SIGMA, FREQ_CLIP = 15.0 / (2 * np.pi), 0.25, 2.5         # ground filter frequency (Hz): lognormal, clipped at 2.5 sigma
ZETA_G, PGA_SIGMA, PGA_RATIO = (0.4, 0.9), 0.5, (0.5, 1.0)                 # filter damping: uniform; PGA: lognormal; minor / major PGA (3-D): uniform


def filtered_noise(w, freq, zeta_g, pga):
    wg = 2 * np.pi * freq; wf = 0.1 * wg; om = np.fft.rfftfreq(NFFT, DT) * 2 * np.pi
    kt = (wg ** 2 + 2j * zeta_g * wg * om) / (wg ** 2 - om ** 2 + 2j * zeta_g * wg * om)      # Kanai-Tajimi filter
    hp = -om ** 2 / (wf ** 2 - om ** 2 + 2j * 0.6 * wf * om)                                  # high-pass filter
    a = np.fft.irfft(np.fft.rfft(w, NFFT) * kt * hp, NFFT)[:NT]; t = np.arange(NT) * DT
    a = a * np.where(t < 3.0, (t / 3.0) ** 2, np.where(t < 10.0, 1.0, np.exp(-0.25 * (t - 10.0))))
    return a * (pga / np.abs(a).max())


def _structure(z, pga_median):
    th = [m * np.exp(np.sqrt(np.log1p(c ** 2)) * zz) for m, c, zz in zip(MEDIAN, COV, z)]
    return th, FREQ_MEDIAN * np.exp(FREQ_SIGMA * np.clip(z[4], -FREQ_CLIP, FREQ_CLIP)), pga_median * np.exp(PGA_SIGMA * z[5])


def sample_2d(i, pga_median, seed=20261113):
    """-> theta (7,) = [Fy, E, mass scale, damping, filter freq, filter damping, PGA], acc (1, 2000)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(i)]))
    w = rng.standard_normal(NT); z = rng.standard_normal(6); zg = rng.uniform(*ZETA_G)
    th, freq, pga = _structure(z, pga_median)
    return np.array([*th, freq, zg, pga]), filtered_noise(w, freq, zg, pga)[None]


def sample_3d(i, pga_median, seed=20261115):
    """-> theta (9,) = the 7 variables above + [minor / major PGA, incidence angle], acc (2, 2000) along X and Y."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(i)]))
    w = rng.standard_normal((2, NT)); z = rng.standard_normal(6)
    zg, ratio, ang = rng.uniform(*ZETA_G), rng.uniform(*PGA_RATIO), rng.uniform(0.0, np.pi)
    th, freq, pga = _structure(z, pga_median)
    a1, a2 = filtered_noise(w[0], freq, zg, pga), filtered_noise(w[1], freq, zg, ratio * pga); c, s = np.cos(ang), np.sin(ang)
    return np.array([*th, freq, zg, pga, ratio, ang]), np.stack([c * a1 - s * a2, s * a1 + c * a2])
