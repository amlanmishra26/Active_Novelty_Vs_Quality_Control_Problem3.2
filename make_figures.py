"""Static figures (PNG) for slides, README and the write-up.

    python make_figures.py                         # uses results/latest/summary.json (run run_all.py first)
    python make_figures.py --summary path/to/summary.json --out figures

Figures:
  fig1_data.png       what the microscope measures: maps and one spectrum per pixel
  fig2_glitches.png   the seven glitch types on one real loop
  fig3_repeat.png     the key idea: real physics repeats, a glitch does not
  fig4_maps.png       where the naive and the smart robot measured (PbTiO3 3 um, run 1)
  fig5_results.png    main results per sample (glitch chases, glitch-free share, features found)
  fig6_sweep.png      what happens as the instrument glitches more
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from triage import RealisticScope, DATASETS
from triage import artifacts as A
from triage.truth import pixel_category

NAVY, PAPER, BLUE, ORANGE, GREEN, GREY = "#14213D", "#F7F6F2", "#2A6FDB", "#C8641A", "#2E9E5B", "#8A8F98"
SHORT = {"PTO_BEPS_1d3um": "PbTiO₃ 1.3 µm", "PTO_BEPS_1d7um": "PbTiO₃ 1.7 µm", "PTO_BEPS_3um": "PbTiO₃ 3 µm",
         "artificial_defect_cAFM": "cAFM defects"}
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.labelsize": 15,
                     "axes.edgecolor": "#9AA3AD", "axes.facecolor": "white", "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlecolor": NAVY, "axes.labelcolor": "#333B47", "xtick.color": "#333B47",
                     "ytick.color": "#333B47"})


def save(fig, out, name):
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def fig1_data(out):
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw=dict(width_ratios=[1, 1.25, 1, 1.25]))
    s = RealisticScope("PTO_BEPS_3um")
    ax[0].imshow(s.image(s.channels()[0]), cmap="gray"); ax[0].set_axis_off()
    ax[0].set_title("PbTiO₃: piezoresponse map")
    r, c = s.strong_pixel(); ax[0].plot(c, r, "o", ms=12, mfc="none", mec=ORANGE, mew=3)
    ax[1].plot(s.voltage, s.clean(r, c) * 1e3, color=BLUE, lw=2)
    ax[1].set_title("…each pixel: a hysteresis loop"); ax[1].set_xlabel("voltage (V)"); ax[1].set_ylabel("response (a.u.)")
    k = RealisticScope("artificial_defect_cAFM"); S = k.all_clean(); imax = S.max(2); med = np.median(imax)
    ax[2].imshow(np.log10(imax / med), cmap="viridis"); ax[2].set_axis_off(); ax[2].set_title("cAFM: current map")
    i = np.unravel_index(np.argmax(imax), imax.shape); t = np.unravel_index(np.argmin(np.abs(imax - med)), imax.shape)
    ax[2].plot(i[1], i[0], "o", ms=12, mfc="none", mec=ORANGE, mew=3)
    ax[3].plot(k.voltage, S[t] * 1e12, color=GREY, lw=2, label="typical pixel")
    ax[3].plot(k.voltage, S[i] * 1e12, color=ORANGE, lw=2, label="defect (rare)")
    ax[3].set_yscale("symlog", linthresh=10); ax[3].legend(loc="upper left")
    ax[3].set_title("…each pixel: a current–voltage curve"); ax[3].set_xlabel("voltage (V)"); ax[3].set_ylabel("current (pA)")
    fig.tight_layout(); save(fig, out, "fig1_data.png")


def fig2_glitches(out):
    g = RealisticScope("PTO_BEPS_3um", seed=4, noise_level=0.02, artifact_prob=0)
    r, c = g.strong_pixel(); clean = g.clean(r, c)
    kinds = ["none"] + A.ARTIFACT_TYPES
    nice = {"none": "noise only (normal)", "spike": "spike", "step_jump": "step jump (tip change)", "drift": "drift",
            "clipping": "clipping (saturation)", "noise_burst": "noise burst", "dropout": "dropout (frozen)",
            "gain_change": "gain change"}
    fig, axs = plt.subplots(2, 4, figsize=(20, 7.2), sharex=True)
    for a, kd in zip(axs.ravel(), kinds):
        y = g.measure(r, c, force_artifact=kd)["response"]
        a.plot(clean * 1e3, color="#C5CAD1", lw=3, label="true signal")
        a.plot(y * 1e3, color=BLUE if kd == "none" else ORANGE, lw=1.6, label="what the microscope returns")
        a.set_title(nice[kd], color=NAVY if kd == "none" else ORANGE); a.set_yticks([])
    axs[1, 0].set_xlabel("measurement step"); axs[0, 0].legend(loc="lower left", fontsize=12)
    fig.tight_layout(); save(fig, out, "fig2_glitches.png")


def fig3_repeat(out):
    s = RealisticScope("artificial_defect_cAFM", seed=11, artifact_prob=0)
    S = s.all_clean(); imax = S.max(2); i = np.unravel_index(np.argsort(imax.ravel())[-30], imax.shape)
    t = np.unravel_index(np.argmin(np.abs(imax - np.median(imax) * 1.5)), imax.shape)
    v = s.voltage
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.4), sharey=False)
    for k in range(3):
        ax[0].plot(v, s.measure(*i)["response"] * 1e12, color=BLUE, lw=1.6, alpha=.85, label="3 measurements" if k == 0 else None)
    ax[0].plot(v, S[t] * 1e12, color=GREY, lw=2, ls="--", label="a typical pixel")
    ax[0].set_title("Real feature (defect): unusual, and it repeats"); ax[0].legend(loc="upper left")
    first = s.measure(*t, force_artifact="spike")["response"]
    ax[1].plot(v, first * 1e12, color=ORANGE, lw=2, label="1st measurement: unusual (spikes)")
    for k in range(2):
        ax[1].plot(v, s.measure(*t)["response"] * 1e12, color=GREY, lw=1.6, label="repeats: normal again" if k == 0 else None)
    ax[1].set_title("Glitch: unusual once, gone on repeat"); ax[1].legend(loc="upper left")
    for a in ax:
        a.set_xlabel("voltage (V)"); a.set_ylabel("current (pA)")
    fig.tight_layout(); save(fig, out, "fig3_repeat.png")


def fig4_maps(out, dataset="PTO_BEPS_3um"):
    from triage.robot import train_classifier, run_experiment
    clf = train_classifier(dataset, DATASETS); cat = pixel_category(dataset)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.2))
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(["#F1F1EE", "#FFD9A8", "#E0662A"])
    for a, st in zip(ax, ["naive", "smart"]):
        r = run_experiment(dataset, st, clf, seed=0); e = r["events"]; m = r["metrics"]
        a.imshow(cat, cmap=cm, vmin=0, vmax=2); a.set_xticks([]); a.set_yticks([])
        n = e[e.decision == "normal"]; a.scatter(n.col, n.row, s=7, c="#9AA3AD", lw=0)
        nv = e[e.decision == "novel"]
        bad = nv[[cat[p] == 0 and x != "none" for p, x in zip(zip(nv.row, nv.col), nv.true_artifact)]]
        good = nv[[cat[p] > 0 for p in zip(nv.row, nv.col)]]
        a.scatter(good.col, good.row, s=22, c=BLUE, lw=0)
        a.scatter(bad.col, bad.row, s=90, marker="X", c="#B00020", lw=0.6, edgecolors="white")
        a.set_title(f"{'Naive' if st == 'naive' else 'Smart'} robot: {m['novel_found']} rare features, "
                    f"{m['glitch_chases']} glitch chases", color=ORANGE if st == "naive" else BLUE)
    fig.legend(handles=[Patch(color="#E0662A", label="rare real feature (target)"),
                        Patch(color="#FFD9A8", label="moderately unusual"),
                        Line2D([], [], marker="o", ls="", color="#9AA3AD", label="measured: normal"),
                        Line2D([], [], marker="o", ls="", color=BLUE, label="reported: real feature"),
                        Line2D([], [], marker="X", ls="", color="#B00020", ms=11, label="reported, but only a glitch")],
               loc="lower center", ncol=5, fontsize=14, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, out, "fig4_maps.png")


def fig5_results(out, summ):
    R = summ["results"]; ds = [d for d in DATASETS if f"{d}|smart" in R]
    x = np.arange(len(ds)); w = 0.26
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.8))
    panels = [("glitch_chases_mean", "Glitch chases per experiment ↓", ["naive", "smart"]),
              ("trust_mean", "Glitch-free share of reported features ↑", ["naive", "smart"]),
              ("novel_found_mean", "Rare real features found ↑", ["naive", "smart", "oracle"])]
    col = {"naive": ORANGE, "smart": BLUE, "oracle": GREEN}
    lab = {"naive": "naive robot", "smart": "smart robot (ours)", "oracle": "oracle (knows truth)"}
    for a, (k, title, sts) in zip(ax, panels):
        off = (np.arange(len(sts)) - (len(sts) - 1) / 2) * w
        for o, st in zip(off, sts):
            vals = [R[f"{d}|{st}"][k] for d in ds]
            vals = [100 * v for v in vals] if k == "trust_mean" else vals
            b = a.bar(x + o, vals, w, color=col[st], label=lab[st])
            a.bar_label(b, fmt="%.0f%%" if k == "trust_mean" else "%.1f" if k == "glitch_chases_mean" else "%.0f",
                        fontsize=11, padding=2, color="#333B47")
        a.set_xticks(x, [SHORT[d].replace(" ", "\n", 1) for d in ds], fontsize=13); a.set_title(title)
        if k == "trust_mean":
            a.set_ylim(0, 108); a.set_ylabel("%")
    fig.legend(handles=[Patch(color=col[s], label=lab[s]) for s in ["naive", "smart", "oracle"]],
               loc="upper center", ncol=3, fontsize=15, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); save(fig, out, "fig5_results.png")


def fig6_sweep(out, summ):
    sw = summ.get("sweep", {})
    rates = sorted({float(k.split("|")[2]) for k in sw})
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.6))
    for st, cl, lb in [("naive", ORANGE, "naive robot"), ("smart", BLUE, "smart robot (ours)"), ("oracle", GREEN, "oracle")]:
        tr, nf = [], []
        for p in rates:
            vs = [v for k, v in sw.items() if k.split("|")[1] == st and float(k.split("|")[2]) == p]
            tr.append(100 * np.mean([v["trust"] for v in vs])); nf.append(np.mean([v["novel_found"] for v in vs]))
        if st != "oracle":
            ax[0].plot([100 * r for r in rates], tr, "-o", color=cl, lw=3, ms=9, label=lb)
            for xr, yv in zip(rates, tr):
                ax[0].annotate(f"{yv:.0f}%", (100 * xr, yv), textcoords="offset points", xytext=(0, 10 if st == "smart" else -22),
                               ha="center", color=cl, fontsize=13, fontweight="bold")
        ax[1].plot([100 * r for r in rates], nf, "-o", color=cl, lw=3, ms=9, label=lb)
    ax[0].set_ylim(60, 104); ax[0].set_title("Glitch-free share of reported features ↑"); ax[0].set_ylabel("%")
    ax[1].set_title("Rare real features found (average per sample) ↑")
    for a in ax:
        a.set_xlabel("glitch rate: % of measurements corrupted"); a.set_xticks([100 * r for r in rates]); a.legend(loc="lower left")
    fig.tight_layout(); save(fig, out, "fig6_sweep.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/latest/summary.json")
    ap.add_argument("--out", default="results/latest/figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig1_data(out); fig2_glitches(out); fig3_repeat(out)
    if Path(a.summary).exists():
        summ = json.load(open(a.summary))
        fig5_results(out, summ); fig6_sweep(out, summ)
    else:
        print(f"no {a.summary}: run run_all.py first for fig5 and fig6")
    fig4_maps(out)


if __name__ == "__main__":
    main()
