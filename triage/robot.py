"""The robot: runs a whole autonomous experiment with a fixed measurement budget.

Every strategy explores the sample in the same random order. When a pixel is declared *novel*, the
robot "chases" it: its 4 neighbours jump to the front of the queue (that is how a real autonomous
loop zooms in on something interesting). The strategies differ only in what they call novel:

    naive   every unusual measurement is novel (chases glitches too)
    ignore  never chases, just explores (finds features only by luck)
    smart   uses the Decider: chase novel, ignore glitches, repeat when unsure
    oracle  knows the hidden truth (upper bound, not achievable in practice)
"""
import numpy as np
import pandas as pd

from .scope import RealisticScope
from .truth import novelty_truth, pixel_category, SKIP_ROWS
from .decider import (NormalModel, ArtifactClassifier, Decider, shape_features, n_cycles, FEATURES)
from . import artifacts as A

STRATEGIES = ["naive", "ignore", "smart", "oracle"]
N_INIT = 40           # first measurements, used to learn what "normal" looks like
REFIT_EVERY = 50
ALARM_RATE = 0.06     # alarm budget: roughly the strangest 6 % of exploration spots count as "unusual"


# ============================================================================ training the classifier
def training_rows(dataset, seed, n=900, unusual_only=True, thr=4.0):
    """Labelled feature rows from one dataset: random pixels plus extra novel pixels, half with artifacts.
    Only measurements that look unusual are kept: those are the only ones the classifier is ever asked about."""
    rng = np.random.default_rng(seed)
    scope = RealisticScope(dataset, seed=seed, noise_level=float(rng.choice([0.02, 0.03, 0.05])),
                           artifact_prob=0.0)
    novel, *_ = novelty_truth(dataset)
    R, C = scope.shape
    init = [scope.measure(int(rng.integers(SKIP_ROWS, R)), int(rng.integers(C)))["response"]
            for _ in range(N_INIT)]
    model = NormalModel().fit(init)
    ncyc = n_cycles(scope.voltage)
    nov_px = np.argwhere(novel)
    rows, labels = [], []
    for i in range(n):
        if rng.uniform() < 0.3 and len(nov_px):
            r, c = nov_px[rng.integers(len(nov_px))]
        else:
            r, c = rng.integers(SKIP_ROWS, R), rng.integers(C)
        art = str(rng.choice(A.ARTIFACT_TYPES)) if rng.uniform() < 0.5 else "none"
        y = scope.measure(int(r), int(c), force_artifact=art)["response"]
        f = shape_features(y, model, ncyc)
        if unusual_only and f["unusual"] < thr:
            continue
        if rng.uniform() < 0.35:
            f["cycle_dis"] = np.nan          # teach the classifier to cope with single-sweep spectra
        rows.append([f[k] for k in FEATURES])
        labels.append(art != "none")
    return np.array(rows), np.array(labels)


def train_classifier(test_dataset, datasets, seed=0):
    """Train on every dataset except `test_dataset` (leave-one-dataset-out: no peeking)."""
    F, y = [], []
    for j, d in enumerate(datasets):
        if d == test_dataset:
            continue
        f, l = training_rows(d, seed=1000 + 17 * j + seed)
        F.append(f); y.append(l)
    return ArtifactClassifier().fit(np.vstack(F), np.concatenate(y))


# ============================================================================ one experiment
def run_experiment(dataset, strategy, clf, seed=0, budget_frac=0.08, noise_level=0.03, artifact_prob=0.15):
    scope = RealisticScope(dataset, seed=seed, noise_level=noise_level, artifact_prob=artifact_prob)
    novel, rarity, regions, n_regions = novelty_truth(dataset)
    R, C = scope.shape
    budget = int(round(budget_frac * (R - SKIP_ROWS) * C))
    ncyc = n_cycles(scope.voltage)

    order = np.random.default_rng(10_000 + seed).permutation((R - SKIP_ROWS) * C)   # same for all strategies
    explore = [(int(i // C) + SKIP_ROWS, int(i % C)) for i in order]
    chase_q, visited = [], set()
    status = {}                        # pixel -> final decision
    events = []                        # one row per decision
    trig = {}                          # chased pixel -> pixel that triggered it
    confirmed = {}                     # pixel declared real -> its best (agreed) spectrum

    def measure(r, c, purpose):
        return scope.measure(r, c, purpose)["response"]

    def next_pixel():
        while chase_q:
            p = chase_q.pop(0)
            if p not in visited:
                return p, "chase"
        while explore:
            p = explore.pop(0)
            if p not in visited:
                return p, "explore"
        return None, None

    def chase(p):
        r, c = p
        for q in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
            if SKIP_ROWS <= q[0] < R and 0 <= q[1] < C and q not in visited:
                chase_q.insert(0, q)
                trig[q] = p

    def classify(p, y, purpose, mid):
        r, c = p
        truth_art = scope.log[mid]["true_artifact"]
        truth_nov = bool(novel[r, c])
        if strategy == "oracle":
            dec = dict(decision="novel" if (truth_nov and truth_art == "none") else
                       ("glitch" if truth_art != "none" else "normal"),
                       unusual=dec_model.unusual_score(y), p_artifact=np.nan, repeats=0, evidence="truth")
        elif strategy == "smart":
            n0 = len(scope.log)
            nb = confirmed.get(trig.get(p)) if purpose == "chase" else None
            dec = decider.decide(y, r, c, measure, neighbour=nb, context=purpose)
            dec["repeat_ids"] = " ".join(str(i) for i in range(n0, len(scope.log)))
            if dec["decision"] == "novel":
                ids = [mid] + list(range(n0, len(scope.log)))
                good = y if not dec["evidence"].startswith("first was a glitch") else scope.spectra[ids[-1]]
                confirmed[p] = good
        else:
            u = dec_model.unusual_score(y)
            dec = dict(decision="novel" if u >= decider.thr else "normal",
                       unusual=u, p_artifact=np.nan, repeats=0, evidence="unusual" if u >= decider.thr else "")
        status[p] = dec["decision"]
        events.append(dict(id=mid, row=r, col=c, purpose=purpose, triggered_by=str(trig.get(p, "")),
                           true_artifact=truth_art, true_novel=truth_nov, budget=scope.budget_used, **dec))
        if dec["decision"] == "novel" and strategy != "ignore":
            chase(p)

    # --- initial exploration: learn "normal"
    init = []
    for _ in range(N_INIT):
        p, purpose = next_pixel()
        visited.add(p)
        init.append((p, measure(*p, purpose), len(scope.log) - 1, purpose))
    dec_model = NormalModel().fit([y for _, y, _, _ in init])
    init_scores = [dec_model.unusual_score(y) for _, y, _, _ in init]
    med = float(np.median(init_scores))
    thr = max(4.0, med + 3 * 1.4826 * float(np.median(np.abs(np.array(init_scores) - med))))  # samples differ in variety
    decider = Decider(dec_model, clf, ncyc, unusual_thr=thr, seed=seed)
    for p, y, mid, purpose in init:
        classify(p, y, purpose, mid)

    curve = []
    ev_ids_explore = [mid for (_, _, mid, _) in init]
    normals = [y for (p, y, mid, pu) in init if status.get(p) == "normal"]
    last_refit = len(scope.log)
    while scope.budget_used < budget:
        p, purpose = next_pixel()
        if p is None:
            break
        visited.add(p)
        y = measure(*p, purpose)
        mid = len(scope.log) - 1
        if purpose == "explore":
            ev_ids_explore.append(mid)
        classify(p, y, purpose, mid)
        if status[p] == "normal" and purpose == "explore":
            # learn "normal" only from random exploration spots: chase spots sit next to features and would
            # slowly teach the robot that feature-like spectra are normal (it then stops noticing them)
            normals.append(y)
        if len(scope.log) - last_refit >= REFIT_EVERY:        # keep learning what "normal" looks like
            dec_model.fit(normals[-400:])
            # alarm budget: re-set the bar so that about ALARM_RATE of recent exploration spots would ring
            ex = [scope.spectra[i] for i in ev_ids_explore[-300:]]
            sc = np.array([dec_model.unusual_score(v) for v in ex])
            decider.thr = max(4.0, float(np.percentile(sc, 100 * (1 - ALARM_RATE))))
            last_refit = len(scope.log)
        found = sum(1 for q, s in status.items() if s == "novel" and novel[q])
        curve.append((scope.budget_used, found))

    ev = pd.DataFrame(events)
    log = scope.log_frame()
    return dict(dataset=dataset, strategy=strategy, seed=seed, budget=budget, events=ev, log=log, thr=thr,
                spectra=dict(scope.spectra),
                curve=np.array(curve), metrics=metrics(ev, log, novel, regions, n_regions, status, pixel_category(dataset)),
                status=status)


def metrics(ev, log, novel, regions, n_regions, status, cat):
    """Scores for one run, graded per pixel with the hidden truth:
    novel_found       declared novel and truly among the rarest 3 %                       (the goal)
    borderline        declared novel, real but only moderately unusual (next 12 %)        (neither good nor bad)
    glitch_chases     declared novel on an ordinary pixel whose measurement carried a glitch (what triage must stop)
    ordinary_alarms   declared novel on an ordinary pixel with no glitch: the spectrum really is a bit unusual
                      and repeats, but is outside the top 15 % (the "unusual" bar, not triage, decides these)
    wasted            chase measurements spent around glitch chases"""
    declared = [p for p, s in status.items() if s == "novel"]
    true_found = [p for p in declared if cat[p] == 2]
    border = [p for p in declared if cat[p] == 1]
    first = ev.drop_duplicates(["row", "col"]).set_index(["row", "col"]).true_artifact
    false_alarm = [p for p in declared if cat[p] == 0]
    glitchy = [p for p in false_alarm if first.get(p, "none") != "none"]
    ordinary = [p for p in false_alarm if first.get(p, "none") == "none"]
    reg_found = {regions[p] for p in true_found}
    chase = ev[ev.purpose == "chase"]
    wasted = int(chase.triggered_by.isin({str(p) for p in glitchy}).sum())
    return dict(
        novel_found=len(true_found),
        novel_total=int(novel.sum()),
        regions_found=len(reg_found),
        regions_total=n_regions,
        glitch_chases=len(glitchy),
        ordinary_alarms=len(ordinary),
        wasted_on_glitches=wasted,
        borderline_found=len(border),
        glitches_in_data=int((log.true_artifact != "none").sum()),
        measurements=len(log),
        explore=int((log.purpose == "explore").sum()),
        chase=int((log.purpose == "chase").sum()),
        repeats=int((log.purpose == "repeat").sum()),
    )
