"""RealisticScope: wraps the mexpsimu playback microscope so that it behaves like a real instrument.

mexpsimu returns the *same* recorded spectrum every time you measure a pixel. A real microscope does
not: every measurement has fresh noise, and now and then something goes wrong (an artifact).
RealisticScope adds both, logs every measurement with its hidden truth, and counts the budget.

    scope = RealisticScope("PTO_BEPS_3um", seed=0, noise_level=0.03, artifact_prob=0.15)
    m = scope.measure(row=40, col=12)          # dict with voltage, response, and hidden truth
    scope.save("results/step1")                # measurement log (CSV), spectra (NPZ), config (JSON)

The truth (artifact type and parameters) is stored for evaluation only. Triage methods must not read it.
"""
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import mexpsimu

from . import artifacts as A

DATASETS = ["PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um", "artificial_defect_cAFM"]
DATASET_INFO = {
    "PTO_BEPS_1d3um": "Ferroelectric PbTiO3, 1.3 um, 65x65. Spectrum = piezoresponse hysteresis loop, 3 cycles of +-12 V.",
    "PTO_BEPS_1d7um": "Ferroelectric PbTiO3, 1.7 um, 100x100. Same kind of loops, 256 points per spectrum.",
    "PTO_BEPS_3um": "Ferroelectric PbTiO3, 3 um, 100x100. Same kind of loops, larger area with several domain families.",
    "artificial_defect_cAFM": "Conductive AFM, 50x50. Spectrum = current vs voltage (0-1.25 V); planted defects turn on early.",
}


@dataclass
class ScopeConfig:
    dataset: str = "PTO_BEPS_3um"
    seed: int = 0
    noise_level: float = 0.03            # Gaussian noise, as a fraction of the dataset's signal range
    artifact_prob: float = 0.15          # chance that one measurement carries an artifact
    artifact_types: list = field(default_factory=lambda: list(A.ARTIFACT_TYPES))
    cost_per_spectrum: float = 1.0       # budget units per spectroscopy call


class RealisticScope:
    def __init__(self, dataset="PTO_BEPS_3um", seed=0, noise_level=0.03, artifact_prob=0.15,
                 artifact_types=None, cost_per_spectrum=1.0):
        self.cfg = ScopeConfig(dataset, seed, noise_level, artifact_prob,
                               list(artifact_types) if artifact_types is not None else list(A.ARTIFACT_TYPES),
                               cost_per_spectrum)
        self.scope = mexpsimu.Microscope(dataset)
        self.rng = np.random.default_rng(seed)
        self.voltage = np.asarray(self.scope.excitation_waveform, float)
        S = self.scope.dataset.spectra
        self.shape = S.shape[:2]
        # dataset-level robust signal range: artifact and noise amplitudes are relative to this
        self.scale = float(np.percentile(S, 99) - np.percentile(S, 1))
        self.log, self.spectra, self.budget_used = [], {}, 0.0

    def strong_pixel(self, q=90):
        """A pixel whose spectrum has a large swing (q-th percentile): a good, clear example to start from."""
        S = self.scope.dataset.spectra
        amp = np.percentile(S, 95, axis=2) - np.percentile(S, 5, axis=2)
        i = np.argmin(np.abs(amp - np.percentile(amp, q)))
        return int(i // amp.shape[1]), int(i % amp.shape[1])

    # ---------------------------------------------------------------- cheap, no budget
    def channels(self):
        return self.scope.list_channels()

    def image(self, channel=None):
        return self.scope.scan_image(channel)

    # ---------------------------------------------------------------- oracle (GUI/evaluation only)
    def clean(self, row, col):
        """The recorded spectrum with no noise and no artifact. Ground truth: never use it inside triage."""
        return self.scope.dataset.spectra[int(row), int(col)].astype(float).copy()

    def all_clean(self):
        return self.scope.dataset.spectra.astype(float)

    # ---------------------------------------------------------------- the expensive measurement
    def measure(self, row, col, purpose="explore", force_artifact=None):
        """One spectroscopy measurement at pixel (row, col) with fresh noise and maybe an artifact.

        purpose: free text logged with the measurement (explore / repeat / neighbour / ...).
        force_artifact: an artifact type to apply for sure (for the gallery and tests), or "none".
        """
        self.scope.move_tip_pixel(int(col), int(row))
        _, x = self.scope.spectroscopy()
        x = np.asarray(x, float)
        y = x + self.rng.normal(0, self.cfg.noise_level * self.scale, x.size)

        kind, params = "none", {}
        if force_artifact is not None:
            kind = force_artifact
        elif self.cfg.artifact_types and self.rng.uniform() < self.cfg.artifact_prob:
            kind = str(self.rng.choice(self.cfg.artifact_types))
        if kind != "none":
            y, params = A.inject(y, kind, self.rng, self.scale)

        mid = len(self.log)
        self.budget_used += self.cfg.cost_per_spectrum
        rec = dict(id=mid, row=int(row), col=int(col), purpose=purpose,
                   true_artifact=kind, artifact_params=json.dumps(params),
                   budget_after=self.budget_used)
        self.log.append(rec)
        self.spectra[mid] = y
        return dict(rec, voltage=self.voltage, response=y)

    # ---------------------------------------------------------------- bookkeeping
    def log_frame(self):
        return pd.DataFrame(self.log, columns=["id", "row", "col", "purpose", "true_artifact",
                                               "artifact_params", "budget_after"])

    def save(self, out_dir):
        """Write measurements.csv, spectra.npz and config.json to out_dir. Returns the folder path."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.log_frame().to_csv(d / "measurements.csv", index=False)
        ids = sorted(self.spectra)
        np.savez_compressed(d / "spectra.npz", ids=np.array(ids, int), voltage=self.voltage,
                            responses=np.array([self.spectra[i] for i in ids]) if ids else np.zeros((0, self.voltage.size)))
        (d / "config.json").write_text(json.dumps(dict(asdict(self.cfg), scale=self.scale,
                                                       shape=list(self.shape),
                                                       n_measurements=len(ids),
                                                       budget_used=self.budget_used), indent=1))
        return d


def unusualness_map(spectra, k=4):
    """How badly each pixel's spectrum is explained by the k main patterns of the whole dataset (PCA).

    High values mark spectra that are unusual compared with the rest. This is only a *map* of
    unusualness: it cannot tell novelty from artifacts. That is the point of the challenge.
    """
    R, C, N = spectra.shape
    X = spectra.reshape(-1, N)
    Xs = (X - X.mean(0)) / (X.std() + 1e-30)
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    rec = (U[:, :k] * s[:k]) @ Vt[:k]
    err = np.sqrt(((Xs - rec) ** 2).mean(1)).reshape(R, C)
    explained = float((s[:k] ** 2).sum() / (s ** 2).sum())
    return err, explained
