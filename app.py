"""Novelty vs Artifact Triage: interactive GUI (Streamlit).

Run:  streamlit run app.py
Each workflow step is a tab. Results are written to ./results/ for the submission.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

from triage import RealisticScope, DATASETS, DATASET_INFO, unusualness_map, artifacts as A
from triage import plots as P

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
st.set_page_config(page_title="Novelty vs Artifact Triage", layout="wide")


# ============================================================================ sidebar: microscope settings
st.sidebar.title("Microscope settings")
dataset = st.sidebar.selectbox("Dataset", DATASETS, index=2)
st.sidebar.caption(DATASET_INFO[dataset])
seed = st.sidebar.number_input("Random seed", 0, 10_000, 0, help="Same seed = same noise and artifacts, so runs are reproducible.")
noise = st.sidebar.slider("Noise level (fraction of signal range)", 0.0, 0.15, 0.03, 0.005)
p_art = st.sidebar.slider("Artifact probability per measurement", 0.0, 1.0, 0.15, 0.05)
types = st.sidebar.multiselect("Artifact types that can occur", A.ARTIFACT_TYPES, default=A.ARTIFACT_TYPES)

cfg_key = (dataset, int(seed), float(noise), float(p_art), tuple(types))
if st.session_state.get("cfg_key") != cfg_key:
    if st.session_state.get("scope") is not None and st.session_state["scope"].log:
        st.sidebar.warning("Settings changed: a fresh microscope was started (the old log was not saved unless you saved it).")
    st.session_state.scope = RealisticScope(dataset, int(seed), float(noise), float(p_art), types)
    st.session_state.cfg_key = cfg_key
    R, C = st.session_state.scope.shape
    r0, c0 = st.session_state.scope.strong_pixel()
    st.session_state.row, st.session_state.col = r0, c0
    for _p in ("t1", "t2", "t3"):
        st.session_state[f"{_p}_row"], st.session_state[f"{_p}_col"] = r0, c0
    st.session_state.last_click = None
scope: RealisticScope = st.session_state.scope
R, C = scope.shape

st.sidebar.divider()
budget_box = st.sidebar.empty()   # filled at the end, after this run's measurements
if st.sidebar.button("Reset microscope (clear log)"):
    st.session_state.cfg_key = None
    st.rerun()


@st.cache_data(show_spinner=False)
def cached_unusualness(name, k):
    s = RealisticScope(name)
    return unusualness_map(s.all_clean(), k)


PICKERS = ("t1", "t2", "t3")


def set_pixel(r, c):
    """Select pixel (r, c) everywhere: the shared state and every row/col box. Call before widgets render."""
    r, c = int(np.clip(r, 0, R - 1)), int(np.clip(c, 0, C - 1))
    st.session_state.row, st.session_state.col = r, c
    for p in PICKERS:
        st.session_state[f"{p}_row"], st.session_state[f"{p}_col"] = r, c


def apply_click(key):
    """If the user clicked a pixel on the map with this key, move the selected pixel there."""
    ev = st.session_state.get(key)
    try:
        pts = ev["selection"]["points"]
    except (TypeError, KeyError):
        pts = []
    if pts and pts[0].get("x") is not None:
        p = pts[0]
        sig = (key, p.get("x"), p.get("y"))
        if sig != st.session_state.get("last_click"):
            st.session_state.last_click = sig
            set_pixel(round(p["y"]), round(p["x"]))


def pixel_picker(prefix):
    if f"{prefix}_row" not in st.session_state:
        set_pixel(st.session_state.row, st.session_state.col)
    c1, c2 = st.columns(2)
    c1.number_input("row", 0, R - 1, key=f"{prefix}_row",
                    on_change=lambda: set_pixel(st.session_state[f"{prefix}_row"], st.session_state.col))
    c2.number_input("col", 0, C - 1, key=f"{prefix}_col",
                    on_change=lambda: set_pixel(st.session_state.row, st.session_state[f"{prefix}_col"]))
    return st.session_state.row, st.session_state.col


# map clicks from the previous run are applied before any widget renders
for _k in ("map_img", "map_unusual", "map_measure"):
    apply_click(_k)

st.title("Novelty vs Artifact Triage")
st.caption("ML for Microscopy Hackathon 3 · Challenge 3.14 · an unusual measurement: new physics, or the instrument misbehaving?")

tabs = st.tabs(["① Explore the data", "② Artifact gallery", "③ Measure like a real microscope", "Next steps"])

# ============================================================================ tab 1: explore
with tabs[0]:
    st.markdown("**Goal:** see what the sample looks like, what a spectrum is, and where the *unusual* spectra are. "
                "Click any pixel on a map (or type row/col) to see its spectrum. Nothing here costs budget: "
                "it shows the clean recorded data.")
    left, right = st.columns([1, 1])
    with left:
        chan = st.radio("Image channel", scope.channels(), horizontal=True)
        st.plotly_chart(P.map_figure(scope.image(chan), st.session_state.row, st.session_state.col,
                                     f"Image scan: {chan}"), key="map_img", on_select="rerun",
                        selection_mode="points", width="stretch")
    with right:
        k = st.slider("Main patterns kept (PCA components)", 1, 10, 4,
                      help="A spectrum the main patterns can't reproduce is 'unusual'.")
        err, expl = cached_unusualness(dataset, k)
        st.plotly_chart(P.map_figure(err, st.session_state.row, st.session_state.col,
                                     f"Unusualness map ({expl:.0%} of variation in the {k} main patterns)",
                                     colorscale="Magma"), key="map_unusual", on_select="rerun",
                        selection_mode="points", width="stretch")
    st.info("Bright spots on the unusualness map are candidates for *novelty or artifact*. "
            "Notice how most of them follow the domain structure in the image: that is real physics. "
            "This map alone cannot tell the two apart; building that is the challenge.")

    c1, c2 = st.columns([1, 3])
    with c1:
        row, col = pixel_picker("t1")
        order = np.argsort(err.ravel())[::-1][:10]
        top = [f"row {i // C}, col {i % C} (score {err.ravel()[i]:.2f})" for i in order]
        pick = st.selectbox("…or jump to one of the 10 most unusual pixels", ["-"] + top)
        if pick != "-":
            i = order[top.index(pick)]
            st.button("Go", on_click=set_pixel, args=(int(i // C), int(i % C)))
        st.metric("Unusualness here", f"{err[row, col]:.2f}", delta=f"median {np.median(err):.2f}", delta_color="off")
    with c2:
        typical = np.unravel_index(np.argsort(err.ravel())[len(err.ravel()) // 2], err.shape)
        st.plotly_chart(P.spectrum_figure(scope.voltage, [
            (f"pixel ({row},{col})", scope.clean(row, col), P.BLUE, "solid"),
            (f"a typical pixel ({typical[0]},{typical[1]})", scope.clean(*typical), P.GREY, "dot")]),
            width="stretch")

# ============================================================================ tab 2: artifact gallery
with tabs[1]:
    st.markdown("**Goal:** see every kind of artifact our realistic microscope can produce, on the pixel you picked. "
                "These are the *fake* outliers, each with a known label. Real physics (novelty) comes from the data itself.")
    c1, c2 = st.columns([1, 3])
    with c1:
        row, col = pixel_picker("t2")
        gseed = st.number_input("Gallery draw", 0, 9999, 1, help="Change to see other random versions of each artifact.")
        show_types = st.multiselect("Show", A.ARTIFACT_TYPES, default=A.ARTIFACT_TYPES, key="gal_types")
        st.markdown("\n".join(f"- **{t}**: {A.DESCRIPTIONS[t]}" for t in show_types))
    with c2:
        g = RealisticScope(dataset, seed=int(gseed), noise_level=float(noise), artifact_prob=0.0)
        clean = g.clean(row, col)
        curves = [g.measure(row, col, force_artifact="none")["response"]] + \
                 [g.measure(row, col, force_artifact=t)["response"] for t in show_types]
        titles = ["noise only (no artifact)"] + show_types
        st.plotly_chart(P.gallery_figure(scope.voltage, clean, curves, titles), width="stretch")
    st.caption("Look at what makes each artifact recognisable: spikes are single points, a step jump stays shifted "
               "afterwards, clipping has flat tops, a dropout is perfectly flat. Gain change is the hardest: "
               "the shape is intact, only its size changes, just as weaker real physics would look.")

# ============================================================================ tab 3: measure
with tabs[2]:
    st.markdown("**Goal:** use the microscope the way the autonomous loop will. Each measurement has fresh noise and, "
                f"with probability **{p_art:.0%}**, a random artifact. **Repeat** a point to see that real features come back "
                "and artifacts usually don't.")
    left, right = st.columns([1, 1])
    with left:
        row, col = pixel_picker("t3")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Measure here", type="primary"):
            scope.measure(row, col, "explore")
        if b2.button("Repeat ×3"):
            for _ in range(3):
                scope.measure(row, col, "repeat")
        if b3.button("4 neighbours"):
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                if 0 <= row + dr < R and 0 <= col + dc < C:
                    scope.measure(row + dr, col + dc, "neighbour")
        if b4.button("20 random"):
            rng = np.random.default_rng(len(scope.log) + 1000)
            for _ in range(20):
                scope.measure(int(rng.integers(R)), int(rng.integers(C)), "random")
        show_truth = st.toggle("Show hidden truth (artifact labels, clean spectrum)", value=True,
                               help="Algorithms never see this; it is here so you can learn and evaluate.")
        log = scope.log_frame()
        shown = log if show_truth else log.assign(true_artifact="hidden")
        st.plotly_chart(P.map_figure(scope.image(scope.channels()[0]), row, col, "Measured locations",
                                     measured=shown if len(log) else None),
                        key="map_measure", on_select="rerun", selection_mode="points", width="stretch")
    with right:
        here = log[(log.row == row) & (log.col == col)] if len(log) else log
        if len(here):
            curves = []
            for _, m in here.iterrows():
                lab = f"#{m.id} {m.purpose}" + (f" · {m.true_artifact}" if show_truth else "")
                color = P.ART_COLORS.get(m.true_artifact, P.BLUE) if show_truth else P.BLUE
                curves.append((lab, scope.spectra[m.id], color, "solid"))
            if show_truth:
                curves.append(("recorded clean (truth)", scope.clean(row, col), "black", "dot"))
            st.plotly_chart(P.spectrum_figure(scope.voltage, curves, f"All measurements at ({row},{col})", h=420),
                            width="stretch")
        else:
            st.info("No measurement at this pixel yet. Press **Measure here**.")
        if len(log):
            n_art = int((log.true_artifact != "none").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Measurements", len(log))
            m2.metric("With an artifact", n_art if show_truth else "hidden")
            m3.metric("Distinct pixels", log[["row", "col"]].drop_duplicates().shape[0])

    if len(log):
        st.dataframe(shown.drop(columns=[] if show_truth else ["artifact_params"]), height=220, width="stretch")
        c1, c2 = st.columns([1, 3])
        if c1.button("💾 Save to results/"):
            out = scope.save(RESULTS / f"step1_{dataset}_seed{seed}")
            c2.success(f"Saved: {out.relative_to(ROOT)}/ (measurements.csv, spectra.npz, config.json)")

# ============================================================================ tab 4: roadmap
with tabs[3]:
    st.markdown("""
| Step | What | Status |
|---|---|---|
| 1 | Explore the data · realistic microscope with artifact injection | ✅ this version |
| A | Decider (unusual? → glitch fingerprint → neighbour match → repeat + majority vote, earned trust) and robot loop: run `python run_all.py` | ✅ |
| B | Clean "normal" model, alarm budget, hard-fingerprint rule, glitch-rate sweep: `results/latest/report.html` | ✅ |
| C | REST API (`uvicorn api:app`, demo `python api_demo.py`), final README, slides | ✅ |
| C | API, README, slides | |
""")
    saved = sorted(p.relative_to(ROOT).as_posix() for p in RESULTS.glob("*/config.json")) if RESULTS.exists() else []
    st.markdown("**Saved results so far:** " + (", ".join(saved) if saved else "none yet"))

budget_box.metric("Budget used (spectra measured)", f"{scope.budget_used:.0f}",
                  help="Every spectroscopy call costs 1. Image scans are free.")
