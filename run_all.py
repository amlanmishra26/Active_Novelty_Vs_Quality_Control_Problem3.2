"""One command runs the whole study and writes the report.

    python run_all.py                 # full run (4 samples x 5 runs x 4 robots), a few minutes on a laptop
    python run_all.py --quick         # 1 run per sample, for a fast check

Outputs (in results/latest/):
    report.html        open in a browser; upload this one for analysis
    summary.json       all averaged numbers (also embedded in the report)
    runs.csv           one row per (sample, robot, run)
    events.csv         every decision every robot made
    config.json        the settings used
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from triage import DATASETS
from triage.robot import train_classifier, run_experiment, STRATEGIES
from triage.report import build_report

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5, help="runs per sample (default 5)")
    ap.add_argument("--budget", type=float, default=0.08, help="fraction of pixels the robot may measure (default 0.08)")
    ap.add_argument("--noise", type=float, default=0.03, help="noise level, fraction of signal range (default 0.03)")
    ap.add_argument("--artifact-prob", type=float, default=0.15, help="chance of a glitch per measurement (default 0.15)")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--quick", action="store_true", help="1 run per sample, no glitch-rate sweep")
    ap.add_argument("--no-sweep", action="store_true", help="skip the glitch-rate sweep")
    ap.add_argument("--sweep-rates", type=float, nargs="*", default=[0.05, 0.30],
                    help="extra glitch rates to test (default 0.05 0.30), 3 runs each")
    ap.add_argument("--out", default="results/latest")
    a = ap.parse_args()
    seeds = 1 if a.quick else a.seeds
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(n_seeds=seeds, budget_frac=a.budget, noise_level=a.noise, artifact_prob=a.artifact_prob,
               datasets=a.datasets, strategies=STRATEGIES, generated=datetime.now().strftime("%Y-%m-%d %H:%M"))
    t0 = time.time()
    runs, classifiers = [], {}
    for d in a.datasets:
        print(f"[{time.time() - t0:5.0f}s] {d}: training glitch classifier on the other samples...", flush=True)
        clf = classifiers[d] = train_classifier(d, DATASETS)
        for seed in range(seeds):
            for st in STRATEGIES:
                runs.append(run_experiment(d, st, clf, seed=seed, budget_frac=a.budget, noise_level=a.noise,
                                           artifact_prob=a.artifact_prob))
            m = {r["strategy"]: r["metrics"] for r in runs[-len(STRATEGIES):]}
            print(f"[{time.time() - t0:5.0f}s]   run {seed + 1}/{seeds}: real features found  naive {m['naive']['novel_found']:3d} | "
                  f"smart {m['smart']['novel_found']:3d} | oracle {m['oracle']['novel_found']:3d}   glitches chased  "
                  f"naive {m['naive']['glitch_chases']:3d} | smart {m['smart']['glitch_chases']:3d}", flush=True)

    sweep = [dict(dataset=r["dataset"], strategy=r["strategy"], seed=r["seed"], artifact_prob=a.artifact_prob,
                  **r["metrics"]) for r in runs]
    if not (a.quick or a.no_sweep):
        for rate in a.sweep_rates:
            for d in a.datasets:
                clf = classifiers[d]
                for seed in range(3):
                    for st in ["naive", "smart", "oracle"]:
                        m = run_experiment(d, st, clf, seed=100 + seed, budget_frac=a.budget, noise_level=a.noise,
                                           artifact_prob=rate)["metrics"]
                        sweep.append(dict(dataset=d, strategy=st, seed=100 + seed, artifact_prob=rate, **m))
            print(f"[{time.time() - t0:5.0f}s] glitch-rate sweep: {rate:.0%} done", flush=True)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "sweep.csv", index=False)
    pd.DataFrame([dict(dataset=r["dataset"], strategy=r["strategy"], seed=r["seed"], budget=r["budget"], **r["metrics"])
                  for r in runs]).to_csv(out / "runs.csv", index=False)
    pd.concat([r["events"].assign(dataset=r["dataset"], strategy=r["strategy"], seed=r["seed"]) for r in runs]) \
        .to_csv(out / "events.csv", index=False)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    summary = build_report(runs, cfg, out / "report.html", sweep=sweep)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if not a.quick:
        import subprocess, sys
        print(f"[{time.time() - t0:5.0f}s] making figure images (results/latest/figures/)...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "make_figures.py"), "--summary", str(out / "summary.json"),
                        "--out", str(out / "figures")], check=False, cwd=ROOT)
    print(f"\nDone in {time.time() - t0:.0f}s.  Open {out / 'report.html'} in your browser and upload it for analysis.")


if __name__ == "__main__":
    main()
