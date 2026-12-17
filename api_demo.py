"""Shows the API working: a small experiment where the simulated microscope talks to the triage API.

    python api_demo.py                      # in-process, no server needed
    python api_demo.py --url http://localhost:8000    # against a running server (uvicorn api:app)

For each spot: send the spectrum; if the API says "measure_again", measure the same spot again and resend
with the repeats. At the end it compares the API's decisions with the hidden truth and writes
results/api_demo/summary.md and decisions.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage import RealisticScope
from triage.truth import pixel_category

ROOT = Path(__file__).parent


def client_for(url):
    if url:
        import httpx
        c = httpx.Client(base_url=url, timeout=120)
        return lambda m, p, **kw: getattr(c, m)(p, **kw).json()
    from fastapi.testclient import TestClient
    from api import app
    c = TestClient(app)
    return lambda m, p, **kw: getattr(c, m)(p, **kw).json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--dataset", default="artificial_defect_cAFM")
    ap.add_argument("--spots", type=int, default=150)
    ap.add_argument("--glitch-rate", type=float, default=0.2)
    a = ap.parse_args()
    call = client_for(a.url)
    out = ROOT / "results" / "api_demo"
    out.mkdir(parents=True, exist_ok=True)

    print("Creating a session (first run trains and caches the glitch classifier, ~15 s)...")
    sess = call("post", "/sessions", json={"demo_dataset": a.dataset, "seed": 0})
    sid = sess["session_id"]
    print("session", sid, "threshold", sess["threshold"])

    scope = RealisticScope(a.dataset, seed=7, artifact_prob=a.glitch_rate)
    cat = pixel_category(a.dataset)
    R, C = scope.shape
    rng = np.random.default_rng(3)
    spots = [(int(rng.integers(1, R)), int(rng.integers(C))) for _ in range(a.spots)]
    rare = np.argwhere(cat == 2)
    spots += [tuple(map(int, rare[i])) for i in rng.choice(len(rare), size=min(25, len(rare)), replace=False)]

    rows, example = [], None
    for r, c in spots:
        m = scope.measure(r, c)
        first, reps, glitches = m["response"], [], [m["true_artifact"]]
        reply = call("post", f"/sessions/{sid}/triage", json={"spectrum": first.tolist()})
        while reply["next_action"] == "measure_again":
            m2 = scope.measure(r, c, "repeat")
            reps.append(m2["response"].tolist())
            glitches.append(m2["true_artifact"])
            reply = call("post", f"/sessions/{sid}/triage", json={"spectrum": first.tolist(), "repeats": reps})
        if reps and reply["decision"] == "real" and (example is None or example["decision"] != "real"):
            example = reply
        elif example is None and reps:
            example = reply
        rows.append(dict(row=r, col=c, truth=["ordinary", "moderately unusual", "rare feature"][cat[r, c]],
                         first_glitch=glitches[0], measurements=1 + len(reps), decision=reply["decision"],
                         next_action=reply["next_action"], confidence=reply["confidence"], evidence=reply["evidence"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "decisions.csv", index=False)

    df["truth_kind"] = np.where(df.truth == "rare feature", "rare feature",
                                np.where(df.first_glitch != "none", "glitch on a non-rare spot", "no glitch, not rare"))
    table = pd.crosstab(df.truth_kind, df.decision)
    stats = call("get", f"/sessions/{sid}")
    rare_found = (df[df.truth == "rare feature"].decision == "real").mean()
    glitch_caught = (df[df.truth_kind == "glitch on a non-rare spot"].decision.isin(["glitch", "normal"])).mean()
    extra = df.measurements.sum() - len(df)
    md = f"""# API demo ({a.dataset}, {len(df)} spots, glitch rate {a.glitch_rate:.0%})

- Rare real features declared **real**: **{rare_found:.0%}**
- Glitches on non-rare spots kept out (declared glitch or normal): **{glitch_caught:.0%}**
- Extra measurements requested ("measure_again"): {extra} ({extra / len(df):.2f} per spot)

## Decisions vs hidden truth

{table.to_markdown() if hasattr(table, "to_markdown") else table.to_string()}

## Example reply (after a repeat)

```json
{json.dumps(example, indent=1)}
```

## Session status

```json
{json.dumps(stats, indent=1)}
```
"""
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(table.to_string())
    print(f"\nRare features declared real: {rare_found:.0%} | glitches kept out: {glitch_caught:.0%} | "
          f"extra measurements: {extra}")
    print("Example reply:", json.dumps(example, indent=1))
    print(f"\nWritten: {out / 'summary.md'} and decisions.csv")


if __name__ == "__main__":
    main()
