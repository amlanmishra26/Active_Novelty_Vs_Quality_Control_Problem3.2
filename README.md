# Active Novelty Discovery vs. Quality Control

**Telling real physics from instrument glitches in autonomous microscopy** · ML for Microscopy Hackathon 3, Challenge 3.14

Author: **Amlan Mishra**, Department of Physics, Indian Institute of Technology Kharagpur

📄 **Two-page summary:** [docs/summary.pdf](docs/summary.pdf) · 📊 **Final report:** [results/final_run/report.html](results/final_run/report.html) (download and open in a browser)

> An autonomous microscope that zooms in on everything unusual wastes its time on instrument glitches and
> fills its discovery list with them. We built a triage step that decides, during the experiment, whether
> an unusual measurement is **real new physics** (zoom in), a **glitch** (ignore), or needs **one more look**
> (measure again). It works on any spectroscopy-style autonomous experiment and is served as a REST API.

## Result in one table

Same experiment, same measurement budget (8 % of pixels), 5 runs per sample, 15 % of measurements glitched.

| Sample | Glitch chases (smart / naive) | Glitch-free share of reported (smart / naive) | Real features found (smart / naive / oracle) |
|---|---|---|---|
| PbTiO₃ 1.3 µm | **0.4** / 5.0 | **100 %** / 95 % | 37 / 47 / 51 |
| PbTiO₃ 1.7 µm | **5.0** / 20.4 | **98 %** / 90 % | 64 / 85 / 106 |
| PbTiO₃ 3 µm | **1.0** / 18.4 | **99 %** / 89 % | 85 / 91 / 99 |
| cAFM defects | **0.2** / 7.2 | **99 %** / 85 % | 35 / 39 / 42 |

In total: **87 % fewer** glitches reported as discoveries (6.6 vs 51.0) and **91 % fewer** measurements wasted on
glitches (13.6 vs 155.4).

As the instrument gets worse, the smart robot's list stays clean (averaged over the four samples):

| Glitch rate | Glitch-free share (smart / naive) | Glitch chases (smart / naive) |
|---|---|---|
| 5 % | 100 % / 97.4 % | 0.0 / 4.4 |
| 15 % | 98.9 % / 89.6 % | 1.6 / 12.8 |
| 30 % | **99.3 %** / 74.8 % | **0.3** / 21.4 |

**Trade-off, stated honestly:** checking costs measurements, so the smart robot finds 74–93 % as many rare
features as the naive one at a 15 % glitch rate (about half at 30 %). In exchange its discovery list can be
trusted without re-checking by hand. Numbers above are from the final run, saved in `results/final_run/` (`report.html`, interactive, works
offline; `summary.json`). Rerunning `python run_all.py` writes a fresh copy to `results/latest/`.

![Results](docs/figures/fig5_results.png)
![One run, naive vs ours](docs/figures/fig4_maps.png)
![Glitch-rate sweep](docs/figures/fig6_sweep.png)

*Glitch chase*: a spot reported as interesting only because its measurement carried a glitch.
*Glitch-free share*: of everything a robot reported, the part not caused by a glitch.
*Naive robot*: zooms in on every unusual measurement. *Oracle*: knows the hidden truth (ceiling).

## How the smart robot decides

For every new measurement, cheapest check first:

1. **Is it unusual?** Compared with what normal spectra look like on *this* sample (a PCA model learned only
   from random exploration spots, with an alarm budget of about the strangest 6 %). Most measurements stop here.
2. **Hard glitch fingerprint?** A gradient-boosting classifier on shape features (spikes, frozen stretches,
   roughness, steps, cycle disagreement, noise bursts), trained on *other* samples with injected, labelled glitches.
3. **Matches a confirmed neighbour?** While zooming in on a confirmed feature, a matching spectrum is accepted for free.
4. **Measure again.** Real physics repeats, glitches don't. If two measurements disagree, a third (a fourth while
   zooming in) settles it by majority vote.

**Earned trust.** A classifier trained on other samples can be confidently wrong on a new one: ours called the
real cAFM defects glitches. So the robot repeats every unusual measurement at first, records whether the
classifier's confident calls were confirmed on *this* sample, and only skips repeats once the classifier has
proven itself (≥ 8 verified calls, ≥ 90 % right over the last 20, 1 in 4 still spot-checked). On its own word it
may only discard measurements with a hard fingerprint (a frozen stretch of identical values).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # the whole study, ~2 min → results/latest/report.html + figures/*.png
python api_demo.py           # a mini experiment through the API → results/api_demo/summary.md
uvicorn api:app --port 8000  # the API as a server; interactive docs at http://localhost:8000/docs
streamlit run app.py         # optional GUI: explore the data, artifacts and the realistic microscope
```

Laptop only (numpy, scikit-learn), no GPU. Data comes with the challenge simulator [`mexpsimu`](https://pypi.org/project/mexpsimu/).

## The API

```text
POST /sessions                  {"reference_spectra": [[...], ...], "voltage": [...]}   (≥ 100 spectra recommended)
                                or {"demo_dataset": "artificial_defect_cAFM"}           → {"session_id": ...}
POST /sessions/{id}/triage      {"spectrum": [...], "repeats": [], "context": "explore"}
GET  /sessions/{id}             decision counts and trust status
```

Reply:

```json
{"decision": "real", "next_action": "zoom_in", "confidence": 0.95,
 "evidence": "repeats agree (2 measurements)", "unusual_score": 6.73, "p_artifact": 0.995,
 "trust": {"glitch_calls": false, "clean_calls": false, "verified_checks": 1}}
```

`decision` / `next_action`: `normal` / `move_on`, `real` / `zoom_in`, `glitch` / `ignore`, `uncertain` /
`measure_again`. When asked to measure again, the instrument re-measures the same spot and resends the first
spectrum with `"repeats": [...]`. Use `"context": "chase"` and `"neighbour": [...]` when zooming in next to a
confirmed feature.

API demo (`python api_demo.py`, cAFM, 20 % glitch rate, 225 spots): **97 %** of rare defects declared real,
**94 %** of glitches kept out, 0.35 extra measurements per spot. On the PbTiO₃ samples 44–79 % of rare features
are declared real with 98–100 % of glitches kept out.

## How we tested it (and what is simulated)

- **Data:** the challenge simulator `mexpsimu` replays real recorded scanning-probe data: three PbTiO₃
  piezoresponse hysteresis-loop maps and one conductive-AFM map with planted defects.
- **Realistic microscope:** `mexpsimu` returns identical data on repeated measurements, so `RealisticScope`
  adds fresh noise to every measurement and, with a set probability, one of seven labelled glitches (spike,
  step jump, drift, clipping, noise burst, dropout, gain change). Repeatability can then be used as evidence.
- **Ground truth (grading only):** the data has no labels. A pixel is a *rare feature* if its noise-free
  spectrum is among the 3 % furthest from the sample's typical behaviour (robust MCD distance in PCA space);
  the next 12 % are *moderately unusual*. Row 0 is excluded (start-of-scan artifacts in the recordings).
- **No peeking:** the glitch classifier is trained leave-one-sample-out, and the robots never see the truth.
- **Variability:** runs are chaotic once one decision differs, so smart-robot numbers differ slightly between
  machines (library versions); naive-robot numbers are identical.

## Limitations and next steps

- The 1.7 µm sample is hardest: its rare features are only mildly distinct, so all robots miss many.
- Checking costs measurements; a smarter repeat policy (verify one spot per feature region) could recover
  part of the discovery gap.
- Tested on simulated glitches on top of real recordings; the next step is a real instrument (for example
  automated spin-Hall nano-oscillator spectroscopy, where the same "new mode or spurious peak?" question arises).

## Project layout

```
run_all.py            the study: 4 samples × 5 runs × 4 robots + glitch-rate sweep → report.html, figures
make_figures.py       the six figure images (data, glitches, repeat idea, maps, results, sweep)
docs/summary.pdf      two-page summary for the judges
docs/figures/         figures of the final run
results/final_run/    report.html + summary.json of the final run
api.py, api_demo.py   REST API (FastAPI) and a demo client
app.py                Streamlit GUI
triage/
  scope.py            RealisticScope (noise + labelled glitches), unusualness map
  artifacts.py        the seven glitch types
  truth.py            hidden ground truth (grading only)
  decider.py          the decider: unusual → fingerprint → neighbour → repeat, earned trust
  robot.py            the autonomous experiment loop and the four robots
  service.py          the decider packaged for the API (client-driven repeats)
  report.py           builds report.html
results/              report, run tables, API demo output
```

## Licence

MIT. `mexpsimu` and its bundled data: MIT, © Yongtao Liu (ORNL).
