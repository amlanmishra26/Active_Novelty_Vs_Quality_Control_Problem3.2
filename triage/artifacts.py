"""Artifact injector: realistic ways an instrument can corrupt one spectroscopy measurement.

Every function takes a clean spectrum `x` (1-D array), a random generator and a dataset-level
scale (robust signal range), and returns (corrupted_spectrum, params). The params dict records
exactly what was done, so every artifact has a ground-truth label for later evaluation.

These are the *artifact* class of the benchmark. Real physics (novelty) comes from the data itself.
"""
import numpy as np

# Short human descriptions, shown in the GUI.
DESCRIPTIONS = {
    "spike": "1-3 single-point spikes (electrical glitch, cosmic event)",
    "step_jump": "sudden offset from one point onward (tip change / tip pick-up)",
    "drift": "slow linear baseline drift across the sweep (thermal drift)",
    "clipping": "signal flattened at a ceiling (amplifier / ADC saturation)",
    "noise_burst": "a stretch of strong random noise (vibration, loose contact)",
    "dropout": "a stretch where the signal freezes at one value (lost lock-in / data drop)",
    "gain_change": "whole spectrum scaled up or down (wrong gain / contact change)",
}
ARTIFACT_TYPES = list(DESCRIPTIONS)


def spike(x, rng, scale):
    y = x.copy()
    n = int(rng.integers(1, 4))
    idx = rng.choice(len(x), size=n, replace=False)
    amp = rng.uniform(0.4, 1.2, size=n) * scale * rng.choice([-1, 1], size=n)
    y[idx] += amp
    return y, dict(indices=idx.tolist(), amplitudes=amp.tolist())


def step_jump(x, rng, scale):
    y = x.copy()
    k = int(rng.integers(len(x) // 8, 7 * len(x) // 8))
    off = rng.uniform(0.3, 0.8) * scale * rng.choice([-1, 1])
    y[k:] += off
    return y, dict(start=k, offset=float(off))


def drift(x, rng, scale):
    total = rng.uniform(0.3, 0.9) * scale * rng.choice([-1, 1])
    return x + np.linspace(0, total, len(x)), dict(total_drift=float(total))


def clipping(x, rng, scale):
    frac = rng.uniform(0.55, 0.8)                     # keep this fraction of the range
    lo, hi = np.min(x), np.max(x)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * frac
    return np.clip(x, mid - half, mid + half), dict(kept_fraction=float(frac))


def noise_burst(x, rng, scale):
    y = x.copy()
    L = int(rng.integers(len(x) // 10, len(x) // 4))
    k = int(rng.integers(0, len(x) - L))
    s = rng.uniform(0.15, 0.4) * scale
    y[k:k + L] += rng.normal(0, s, L)
    return y, dict(start=k, length=L, sigma=float(s))


def dropout(x, rng, scale):
    y = x.copy()
    L = int(rng.integers(len(x) // 10, len(x) // 4))
    k = int(rng.integers(1, len(x) - L))
    y[k:k + L] = y[k - 1]
    return y, dict(start=k, length=L)


def gain_change(x, rng, scale):
    g = float(rng.choice([rng.uniform(0.3, 0.6), rng.uniform(1.7, 2.5)]))
    return x * g, dict(gain=g)


FUNCS = dict(spike=spike, step_jump=step_jump, drift=drift, clipping=clipping,
             noise_burst=noise_burst, dropout=dropout, gain_change=gain_change)


def inject(x, kind, rng, scale):
    """Apply one artifact of type `kind`. Returns (spectrum, params)."""
    return FUNCS[kind](np.asarray(x, float), rng, scale)
