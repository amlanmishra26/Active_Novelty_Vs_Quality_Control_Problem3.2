"""The decider: is a measurement normal, real novelty, or a glitch (artifact)?

Three layers, cheapest first:

1. NormalModel ("is it unusual?")
   Learns what ordinary spectra look like from measurements judged normal so far (PCA on compressed
   spectra) and scores how far a new spectrum is from that. Most measurements stop here as "normal".

2. Free shape checks + ArtifactClassifier ("does it carry a glitch fingerprint?")
   Numbers computed from the spectrum alone, at no measurement cost: spikes, frozen/flat stretches,
   roughness, steps, disagreement between the repeated voltage cycles. A gradient-boosting classifier
   turns them into P(artifact). It is trained on *other* datasets with injected, labelled artifacts,
   so it is never trained on the dataset it is tested on.

   While zooming in on a confirmed feature, an unusual spectrum that closely matches its confirmed
   neighbour is accepted as real without a repeat (spatial coherence, also free).

3. Repeat check ("does it come back?"), costs 1 measurement
   Only when layer 2 is unsure. A real feature repeats, a glitch almost never does. If the two
   disagree, a third measurement settles it by majority vote.

Earned trust: a classifier trained on other samples can be confidently wrong on a new one. So the
Decider starts by repeating *every* unusual measurement, records whether the classifier's "certain
glitch" calls were confirmed by the repeats on *this* sample, and only skips repeats on the
classifier's word once it has proven itself here (>= 8 checked calls, >= 90 % right). Trust is earned
separately for "certain glitch" calls (P >= 0.95) and "certainly clean" calls (P <= 0.2). Even when
trusted, 1 in 4 confident calls is still spot-checked with a repeat, and trust is judged on the most
recent 20 checks, so a classifier that starts failing on a new kind of spot loses trust quickly. A
trusted "glitch" call may only discard a measurement that also shows a hard fingerprint (a frozen
stretch of identical values): a classifier trained elsewhere once called a real defect a glitch.

Decision outputs: "normal", "novel" (chase it), "glitch" (ignore it), each with the evidence used.
"""
import numpy as np
from scipy.signal import medfilt
from sklearn.ensemble import HistGradientBoostingClassifier

from .truth import compress

FEATURES = ["spike", "flat_run", "rough_res", "local_res", "step_res", "cycle_dis",
            "noise_ratio", "outlier_frac", "burst"]


def n_cycles(voltage):
    N = len(voltage)
    for m in (4, 3, 2):
        if N % m == 0 and all(np.allclose(p, voltage[:N // m]) for p in np.split(voltage, m)):
            return m
    return 1


def noise_sigma(y):
    """Robust noise estimate from one spectrum (point-to-point differences, ignoring outliers)."""
    d = np.diff(y)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) + 1e-30


# ============================================================================ layer 1
class NormalModel:
    def __init__(self, k=5):
        self.k = k

    def fit(self, Y):
        Y = np.asarray(Y, float)
        self.a0 = np.median(np.percentile(Y, 95, 1) - np.percentile(Y, 5, 1)) + 1e-30
        Z = compress(Y, self.a0)
        keep = np.ones(len(Z), bool)
        for _ in range(2):                                   # fit, drop the worst 10 %, refit
            self._fit_z(Z[keep])
            d = self._dist(Z)
            keep = d <= np.percentile(d, 90)
        self._fit_z(Z[keep])
        d = self._dist(Z[keep])
        self.med = np.median(d)
        self.mad = 1.4826 * np.median(np.abs(d - self.med)) + 1e-12
        return self

    def _fit_z(self, Z):
        self.mu = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.mu, full_matrices=False)
        k = min(self.k, len(Z) - 1)
        self.V = Vt[:k]
        coef = (Z - self.mu) @ self.V.T
        self.coef_sd = coef.std(0) + 1e-12
        res = (Z - self.mu) - coef @ self.V
        self.res_sd = np.sqrt((res ** 2).mean()) + 1e-12

    def _dist(self, Z):
        coef = (Z - self.mu) @ self.V.T
        res = (Z - self.mu) - coef @ self.V
        maha2 = ((coef / self.coef_sd) ** 2).sum(-1)
        res2 = ((res / self.res_sd) ** 2).mean(-1) * self.k
        return np.sqrt(maha2 + res2)

    def residual(self, y):
        z = compress(np.asarray(y, float), self.a0)
        coef = (z - self.mu) @ self.V.T
        return (z - self.mu) - coef @ self.V

    def unusual_score(self, y):
        """Robust z-score of the distance from normal. Above ~4 counts as unusual."""
        d = self._dist(compress(np.asarray(y, float)[None], self.a0))[0]
        return float((d - self.med) / self.mad)


# ============================================================================ layer 2
def shape_features(y, model, ncyc):
    y = np.asarray(y, float)
    s = noise_sigma(y)
    r = model.residual(y)
    rs = r.std() + 1e-12
    N = len(y)
    w = max(3, N // 16)
    c = np.cumsum(np.r_[0, r])
    means_l = (c[w:N - w + 1] - c[:N - 2 * w + 1]) / w
    means_r = (c[2 * w:] - c[w:N - w + 1]) / w
    eq = np.r_[0, (np.diff(y) == 0).astype(int), 0]
    runs = np.diff(np.flatnonzero(np.diff(eq) != 0))[::2] if eq.any() else [0]
    if ncyc > 1:
        cyc = y.reshape(ncyc, -1)
        cycle_dis = float(np.mean(cyc.std(0)) / s)
    else:
        cycle_dis = np.nan          # unknown for single-sweep spectra (the classifier handles missing values)
    d = np.diff(y)
    e = np.sort(r ** 2)[::-1]
    hf = (y - medfilt(y, 7)) / s                        # high-frequency part, in noise units
    win = max(4, N // 12)
    wstd = np.sqrt(np.convolve(hf ** 2, np.ones(win) / win, mode="valid"))
    return dict(
        unusual=model.unusual_score(y),
        spike=float(np.max(np.abs(y - medfilt(y, 5))) / s),
        flat_run=float(np.max(runs) / N),
        rough_res=float(np.std(np.diff(r)) / rs),
        local_res=float(e[:max(1, N // 20)].sum() / (e.sum() + 1e-30)),
        step_res=float(np.max(np.abs(means_r - means_l)) / rs) if len(means_l) else 0.0,
        cycle_dis=cycle_dis,
        noise_ratio=float(np.std(d) / (np.sqrt(2) * s)),
        outlier_frac=float(np.mean(np.abs(hf) > 4)),
        burst=float(wstd.max() / (np.median(wstd) + 1e-12)),
    )


class ArtifactClassifier:
    """P(artifact | shape features). Train with `fit` on labelled feature rows from other datasets."""

    def __init__(self):
        self.clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=24,
                                                  l2_regularization=1.0, random_state=0)

    def fit(self, F, is_artifact):
        self.clf.fit(np.asarray(F, float), np.asarray(is_artifact, int))
        return self

    def prob(self, feats):
        x = np.array([[feats[k] for k in FEATURES]])
        return float(self.clf.predict_proba(x)[0, 1])


# ============================================================================ layer 3
def repeat_agrees(y1, y2):
    """Do two measurements of the same pixel agree within noise? Returns (agree, rms_dev, max_dev)."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    s = 0.5 * (noise_sigma(y1) + noise_sigma(y2))
    dif = (y1 - y2) / (np.sqrt(2) * s)
    rms, mx = float(np.sqrt(np.mean(dif ** 2))), float(np.max(np.abs(dif)))
    return (rms < 1.6 and mx < 6.5), rms, mx


def neighbour_agrees(y, y_nb, max_rel=0.15):
    """Does a new spectrum match an already-confirmed real neighbour? Free check used while zooming in.
    No spikes or jumps in the difference, and the smooth difference is small compared with the signal."""
    y, y_nb = np.asarray(y, float), np.asarray(y_nb, float)
    s = 0.5 * (noise_sigma(y) + noise_sigma(y_nb))
    d = y - y_nb
    sm = medfilt(d, 5)
    spiky = np.max(np.abs(d - sm)) / (np.sqrt(2) * s)
    amp = np.percentile(y_nb, 95) - np.percentile(y_nb, 5) + 1e-30
    rel = float(np.sqrt(np.mean(sm ** 2)) / amp)
    return (spiky < 6.5 and rel < max_rel), rel


# ============================================================================ the full decision
class Decider:
    """Applies the three layers. `measure` is a callable(row, col, purpose) -> spectrum, used for repeats."""

    def __init__(self, model, clf, ncyc, unusual_thr=4.0, lo=0.2, hi=0.95, use_repeats=True,
                 trust_min_checks=8, trust_min_precision=0.9, spot_check=0.25, trust_window=20, seed=0):
        self.model, self.clf, self.ncyc = model, clf, ncyc
        self.thr, self.lo, self.hi, self.use_repeats = unusual_thr, lo, hi, use_repeats
        self.trust_n, self.trust_p = trust_min_checks, trust_min_precision
        self.checks = []          # (p_artifact, first_measurement_was_glitch) verified by repeats
        self.spot, self.window = spot_check, trust_window
        self.rng = np.random.default_rng(seed)

    def trusted(self):
        """Has the classifier's "certain glitch" call proven reliable on this sample?"""
        conf = [g for p, g in self.checks if p >= self.hi][-self.window:]
        return len(conf) >= self.trust_n and np.mean(conf) >= self.trust_p

    def trusted_clean(self):
        """Has the classifier's "certainly clean" call proven reliable on this sample?"""
        conf = [not g for p, g in self.checks if p <= self.lo][-self.window:]
        return len(conf) >= self.trust_n and np.mean(conf) >= self.trust_p

    def _verdict(self, out, pa, glitch_first, **kw):
        self.checks.append((pa, glitch_first))
        return dict(out, **kw)

    def decide(self, y, row, col, measure, neighbour=None, context="explore"):
        """neighbour: spectrum of an adjacent pixel already confirmed real (when zooming in), or None.
        context: "chase" when zooming in next to a confirmed feature. A real feature is then likely, so the
        robot never discards on the classifier's word alone and allows a 4th measurement to break a tie."""
        chasing = context == "chase"
        f = shape_features(y, self.model, self.ncyc)
        out = dict(unusual=f["unusual"], p_artifact=np.nan, repeats=0, evidence="", trusted=self.trusted(),
                   trusted_clean=self.trusted_clean())
        if f["unusual"] < self.thr:
            return dict(out, decision="normal", evidence="close to normal")
        if neighbour is not None:
            ok, rel = neighbour_agrees(y, neighbour)
            if ok:
                return dict(out, decision="novel", evidence=f"matches confirmed neighbour (diff {rel:.0%})")
        pa = self.clf.prob(f)
        out["p_artifact"] = pa
        out["trusted"] = self.trusted()
        spot = self.rng.uniform() < self.spot
        hard = f["flat_run"] >= 0.03        # a stretch of identical (frozen) values: no real physics does that
        if pa >= self.hi and out["trusted"] and hard and not spot and not chasing:
            return dict(out, decision="glitch", evidence=f"frozen stretch, glitch fingerprint (P={pa:.2f}), classifier trusted")
        out["trusted_clean"] = self.trusted_clean()
        if pa <= self.lo and out["trusted_clean"] and not spot:
            return dict(out, decision="novel", evidence=f"clean shape (P={pa:.2f}), classifier trusted")
        if not self.use_repeats:
            return dict(out, decision="novel" if pa < 0.5 else "glitch", evidence=f"no repeats (P={pa:.2f})")
        # unsure: measure again
        y2 = measure(row, col, "repeat")
        agree, rms, mx = repeat_agrees(y, y2)
        out["repeats"] = 1
        if agree:
            return self._verdict(out, pa, False, decision="novel", evidence=f"repeat agrees (rms {rms:.1f})")
        # disagreement: one of the two is a glitch. A third measurement breaks the tie (majority vote).
        y3 = measure(row, col, "repeat")
        out["repeats"] = 2
        if repeat_agrees(y, y3)[0]:
            return self._verdict(out, pa, False, decision="novel", evidence="2 of 3 agree with the first: real")
        if repeat_agrees(y2, y3)[0]:
            if self.model.unusual_score(y2) >= self.thr:
                return self._verdict(out, pa, True, decision="novel",
                                     evidence="first was a glitch; the other two agree and are unusual")
            return self._verdict(out, pa, True, decision="glitch",
                                 evidence="first was a glitch; the other two agree and look normal")
        if chasing:                    # next to a confirmed feature: worth one more look before giving up
            y4 = measure(row, col, "repeat")
            out["repeats"] = 3
            if repeat_agrees(y, y4)[0]:
                return self._verdict(out, pa, False, decision="novel", evidence="4th measurement agrees with the first: real")
            for yk in (y2, y3):
                if repeat_agrees(yk, y4)[0]:
                    real = self.model.unusual_score(yk) >= self.thr
                    return self._verdict(out, pa, True, decision="novel" if real else "glitch",
                                         evidence="first was a glitch; 2 of 4 agree and are " + ("unusual" if real else "normal"))
        return self._verdict(out, pa, True, decision="glitch", evidence="no two measurements agree: unreliable spot")
