"""TriageSession: the decider packaged for use by any instrument (behind the REST API in api.py).

Inside the simulation the robot can measure again by itself. A real instrument is driven by its own
software, so here the conversation goes the other way round:

    1. The client sends a spectrum.                 -> decision "normal" / "real" / "glitch", or
    2. If the evidence is not enough yet, the reply is decision "uncertain", next_action "measure_again".
       The client measures the same spot again and sends the first spectrum plus the repeat(s).
    3. The reply then settles it by majority vote, and the session learns from the outcome (earned trust).

Same rules as the simulated smart robot (triage/decider.py): unusual? -> hard glitch fingerprint ->
matches a confirmed neighbour (when zooming in) -> repeat + majority vote, with earned trust.
"""
import uuid
from pathlib import Path

import numpy as np

from .decider import (NormalModel, Decider, shape_features, repeat_agrees, neighbour_agrees, n_cycles)

ACTIONS = {"normal": "move_on", "real": "zoom_in", "glitch": "ignore", "uncertain": "measure_again"}
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "artifact_classifier.joblib"


def load_classifier():
    """The glitch classifier, trained on all bundled samples. Trained once (~15 s) and cached in models/."""
    import joblib
    from .scope import DATASETS
    from .robot import train_classifier
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:                 # e.g. saved by another scikit-learn version: retrain
            pass
    clf = train_classifier(None, DATASETS)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    return clf


class TriageSession:
    def __init__(self, reference_spectra, clf, voltage=None, n_cycles_hint=None, unusual_threshold=None,
                 alarm_budget=None):
        ref = np.asarray(reference_spectra, float)
        if ref.ndim != 2 or len(ref) < 10:
            raise ValueError("reference_spectra must be a list of at least 10 spectra of equal length "
                             "(100+ recommended)")
        self.id = uuid.uuid4().hex[:12]
        self.n_points = ref.shape[1]
        self.warning = ("fewer than 100 reference spectra: a few glitches among them can make real features look "
                        "normal; 100+ recommended") if len(ref) < 100 else None
        ncyc = n_cycles_hint or (n_cycles(np.asarray(voltage, float)) if voltage is not None else 1)
        self.model = NormalModel().fit(ref)
        sc = np.array([self.model.unusual_score(y) for y in ref])
        med = float(np.median(sc))
        thr = unusual_threshold or max(4.0, med + 3 * 1.4826 * float(np.median(np.abs(sc - med))))
        self.decider = Decider(self.model, clf, ncyc, unusual_thr=thr)
        self.counts = {"normal": 0, "real": 0, "glitch": 0, "uncertain": 0}
        # keeps learning like the simulated robot: new "normal" exploration spectra refine the model, and
        # the alarm budget keeps roughly the strangest 6 % of non-glitch exploration spots above the bar
        self.normals, self.explored, self.since_refit, self._pending = list(ref), list(ref), 0, None
        self.alarm_budget = alarm_budget          # e.g. 0.06; None keeps the bar set by the reference

    # ------------------------------------------------------------------
    def _check(self, y):
        y = np.asarray(y, float)
        if y.shape != (self.n_points,):
            raise ValueError(f"spectrum must have {self.n_points} points, got {y.shape}")
        return y

    def _reply(self, decision, confidence, evidence, **extra):
        self.counts[decision] += 1
        if self._pending is not None and decision != "uncertain":
            if decision != "glitch":               # alarm budget counts only spots not judged glitches
                self.explored.append(self._pending)
            self._pending = None
        return dict(decision=decision, next_action=ACTIONS[decision], confidence=round(float(confidence), 3),
                    evidence=evidence, threshold=round(self.decider.thr, 2),
                    trust=dict(glitch_calls=bool(self.decider.trusted()), clean_calls=bool(self.decider.trusted_clean()),
                               verified_checks=len(self.decider.checks)), **extra)

    def triage(self, spectrum, repeats=(), neighbour=None, context="explore"):
        """Decide about one spot. repeats: earlier/later spectra of the SAME spot; neighbour: spectrum of an
        adjacent spot already confirmed real (when zooming in); context: "explore" or "chase"."""
        d = self.decider
        y = self._check(spectrum)
        reps = [self._check(r) for r in (repeats or [])]
        chasing = context == "chase"
        self._pending = y if not chasing else None
        f = shape_features(y, self.model, d.ncyc)
        u = f["unusual"]
        base = dict(unusual_score=round(float(u), 2), p_artifact=None)
        if u < d.thr:
            if not chasing:
                self._learn(y)
            return self._reply("normal", min(0.99, 0.6 + 0.4 * (d.thr - u) / d.thr), "close to what is normal on this sample", **base)
        if neighbour is not None and chasing:
            ok, rel = neighbour_agrees(y, self._check(neighbour))
            if ok:
                return self._reply("real", 0.9, f"matches the confirmed neighbour (difference {rel:.0%})", **base)
        pa = d.clf.prob(f)
        base["p_artifact"] = round(pa, 3)
        if not reps:
            if pa >= d.hi and d.trusted() and f["flat_run"] >= 0.03 and not chasing:
                return self._reply("glitch", pa, "frozen stretch (hard glitch fingerprint); classifier trusted on this sample", **base)
            if pa <= d.lo and d.trusted_clean():
                return self._reply("real", 1 - pa, "clean shape; classifier trusted on this sample", **base)
            return self._reply("uncertain", 0.5, "unusual: measure the same spot again to see whether it repeats", **base)

        # majority vote over the first spectrum and its repeats
        if any(repeat_agrees(y, r)[0] for r in reps):
            d.checks.append((pa, False))
            return self._reply("real", 0.95, f"repeats agree ({1 + len(reps)} measurements)", **base)
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                if repeat_agrees(reps[i], reps[j])[0]:
                    d.checks.append((pa, True))
                    if self.model.unusual_score(reps[i]) >= d.thr:
                        return self._reply("real", 0.85, "first was a glitch; the repeats agree and are unusual", **base)
                    return self._reply("glitch", 0.9, "first was a glitch; the repeats agree and look normal", **base)
        needed = 3 if chasing else 2
        if len(reps) < needed:
            return self._reply("uncertain", 0.5, "measurements disagree: one more repeat will settle it", **base)
        d.checks.append((pa, True))
        return self._reply("glitch", 0.8, "no two measurements agree: unreliable spot", **base)

    def _learn(self, y, every=50):
        self.normals.append(y)
        self.since_refit += 1
        if self.since_refit >= every:
            self.model.fit(self.normals[-400:])
            if self.alarm_budget:
                sc = np.array([self.model.unusual_score(v) for v in self.explored[-300:]])
                self.decider.thr = max(4.0, float(np.percentile(sc, 100 * (1 - self.alarm_budget))))
            self.since_refit = 0

    def stats(self):
        return dict(session_id=self.id, n_points=self.n_points, warning=self.warning, threshold=round(self.decider.thr, 2),
                    decisions=self.counts, verified_checks=len(self.decider.checks),
                    trusted_glitch_calls=bool(self.decider.trusted()),
                    trusted_clean_calls=bool(self.decider.trusted_clean()))
