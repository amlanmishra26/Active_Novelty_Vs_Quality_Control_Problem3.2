"""Builds report.html from the results of run_all.py: plain-language summary, figures, tables, raw numbers."""
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .truth import pixel_category
from .scope import RealisticScope, DATASET_INFO

COLORS = {"naive": "#d6453d", "ignore": "#8a8f98", "smart": "#2a6fdb", "oracle": "#2e9e5b"}
LABEL = {"naive": "Naive robot", "ignore": "Explore-only robot", "smart": "Smart robot (ours)", "oracle": "Oracle (knows truth)"}
SHORT = {"PTO_BEPS_1d3um": "PbTiO₃ 1.3 µm", "PTO_BEPS_1d7um": "PbTiO₃ 1.7 µm", "PTO_BEPS_3um": "PbTiO₃ 3 µm",
         "artificial_defect_cAFM": "cAFM defects"}


def plotly_js():
    """The plotting library itself, embedded so the report's charts work offline (no internet needed)."""
    from pathlib import Path
    import plotly
    return (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")


def _fig(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})


def _style(fig, h=380, title=None):
    fig.update_layout(height=h, template="plotly_white", title=title, margin=dict(l=40, r=20, t=60 if title else 30, b=40),
                      legend=dict(orientation="h", y=-0.15), font=dict(size=13))
    return fig


def add_trust(df):
    """Glitch-free share: of everything a robot reported as interesting, the part NOT caused by a glitch."""
    oa = df.ordinary_alarms if "ordinary_alarms" in df else 0
    tot = df.novel_found + df.borderline_found + df.glitch_chases + oa
    return df.assign(trust=(1 - df.glitch_chases / tot.where(tot > 0)).fillna(1.0))


def verdict_lines(agg, datasets):
    out = []
    for d in datasets:
        a = agg.loc[d]
        n, s, o = a.loc["naive"], a.loc["smart"], a.loc["oracle"]
        rel = s["novel_found_mean"] / max(1e-9, n["novel_found_mean"])
        gl = 1 - s["glitch_chases_mean"] / max(1e-9, n["glitch_chases_mean"])
        if rel >= 0.95 and gl >= 0.5:
            tone = "✅ better on both"
        elif gl >= 0.5:
            tone = "⚖️ more trustworthy, finds less"
        else:
            tone = "⚠️ needs work"
        out.append(dict(dataset=SHORT[d], tone=tone,
                        text=(f"Smart robot found <b>{s['novel_found_mean']:.0f}</b> real features vs <b>{n['novel_found_mean']:.0f}</b> "
                              f"for the naive robot ({rel:.0%}), and chased <b>{s['glitch_chases_mean']:.1f}</b> glitches vs "
                              f"<b>{n['glitch_chases_mean']:.1f}</b> ({gl:.0%} fewer). <b>{s['trust_mean']:.0%}</b> of what it reported was free of "
                              f"glitches vs <b>{n['trust_mean']:.0%}</b> for the naive robot. It spent <b>{s['repeats_mean']:.0f}</b> "
                              f"measurements on repeats. The oracle reaches {o['novel_found_mean']:.0f}.")))
    return out


def build_report(runs, cfg, path, sweep=None):
    """runs: list of result dicts from robot.run_experiment (without the big arrays is fine)."""
    datasets = list(dict.fromkeys(r["dataset"] for r in runs))
    strategies = ["naive", "ignore", "smart", "oracle"]
    M = add_trust(pd.DataFrame([dict(dataset=r["dataset"], strategy=r["strategy"], seed=r["seed"], budget=r["budget"],
                                     **r["metrics"]) for r in runs]))
    num = [c for c in M.columns if c not in ("dataset", "strategy", "seed")]
    agg = M.groupby(["dataset", "strategy"])[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    parts = []

    # ------------------------------------------------------------------ 1. verdict
    v = verdict_lines(agg, datasets)
    rows = "".join(f"<tr><td>{x['dataset']}</td><td>{x['tone']}</td><td>{x['text']}</td></tr>" for x in v)
    parts.append(f"""<h2>1 · The answer in plain words</h2>
<p>Four robots ran the same experiment on each sample with the same measurement budget
({cfg['budget_frac']:.0%} of the pixels), {cfg['n_seeds']} times each with different random noise and glitches. Numbers are averages.</p>
<table class="t"><tr><th>Sample</th><th>Verdict</th><th>What happened</th></tr>{rows}</table>
<p class="note"><b>Real features found</b>: pixels declared interesting that truly are among the rarest 3 % of the sample.
<b>Glitches chased</b>: pixels declared interesting where there is nothing real, so a glitch fooled the robot.
Lower is better; every glitch chase also wastes about 4 follow-up measurements.
<b>Glitch-free share</b>: of everything the robot reported as interesting, how much was NOT caused by a glitch (could a scientist trust its list?).
Spots that really are somewhat unusual and repeat, but sit outside the top 15 %, are counted separately as
<i>ordinary alarms</i> (section 9): they depend on how sensitive the "unusual" bar is, not on triage.</p>""")

    # ------------------------------------------------------------------ 2. main bars
    fig = make_subplots(rows=1, cols=4, subplot_titles=("Real features found ↑", "Glitches chased ↓",
                                                        "Measurements wasted on glitches ↓", "Glitch-free share of reported ↑"))
    for st in strategies:
        for j, met in enumerate(["novel_found", "glitch_chases", "wasted_on_glitches", "trust"]):
            y = [agg.loc[(d, st), f"{met}_mean"] for d in datasets]
            e = [agg.loc[(d, st), f"{met}_std"] for d in datasets]
            fig.add_trace(go.Bar(x=[SHORT[d] for d in datasets], y=y, error_y=dict(type="data", array=e), name=LABEL[st],
                                 marker_color=COLORS[st], showlegend=(j == 0), legendgroup=st), 1, j + 1)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=1, col=4)
    parts.append("<h2>2 · Smart vs naive, side by side</h2>" + _fig(_style(fig, 430)) +
                 "<p class='note'>Error bars: spread over the random repeats of the experiment. The explore-only robot never zooms in, "
                 "so its false alarms are only mislabels and cost no extra measurements.</p>")

    # ------------------------------------------------------------------ 3. budget
    fig = make_subplots(rows=1, cols=len(datasets), subplot_titles=[SHORT[d] for d in datasets])
    for j, d in enumerate(datasets):
        for part, col in [("explore", "#b9c2cf"), ("chase", "#2a6fdb"), ("repeats", "#e08a1e")]:
            fig.add_trace(go.Bar(x=[LABEL[s].split(" (")[0].replace(" robot", "") for s in strategies],
                                 y=[agg.loc[(d, s), f"{part}_mean"] for s in strategies], name=part, marker_color=col,
                                 showlegend=(j == 0), legendgroup=part), 1, j + 1)
    fig.update_layout(barmode="stack")
    parts.append("<h2>3 · Where each robot spent its measurements</h2>" + _fig(_style(fig, 400)) +
                 "<p class='note'><b>explore</b>: new random spots · <b>chase</b>: zooming in around something declared interesting · "
                 "<b>repeats</b>: re-measuring to check a suspicious result (only the smart robot does this).</p>")

    # ------------------------------------------------------------------ 4. discovery curves
    fig = make_subplots(rows=1, cols=len(datasets), subplot_titles=[SHORT[d] for d in datasets])
    for j, d in enumerate(datasets):
        for st in strategies:
            cs = [r["curve"] for r in runs if r["dataset"] == d and r["strategy"] == st and len(r["curve"])]
            if not cs:
                continue
            B = cs[0][:, 0].max()
            grid = np.linspace(0, B, 60)
            Y = np.mean([np.interp(grid, c[:, 0], c[:, 1]) for c in cs], 0)
            fig.add_trace(go.Scatter(x=grid, y=Y, name=LABEL[st], line=dict(color=COLORS[st], width=2.5),
                                     showlegend=(j == 0), legendgroup=st), 1, j + 1)
        fig.update_xaxes(title_text="measurements used", row=1, col=j + 1)
    parts.append("<h2>4 · How fast each robot finds real features</h2>" + _fig(_style(fig, 380)) +
                 "<p class='note'>Steeper is better. Flat stretches mean measurements spent without new discoveries.</p>")

    # ------------------------------------------------------------------ 5. decider quality
    tabs = []
    for d in datasets:
        cat = pixel_category(d)
        ev = pd.concat([r["events"] for r in runs if r["dataset"] == d and r["strategy"] == "smart"], ignore_index=True)
        u = ev[ev.decision != "normal"].copy()
        if not len(u):
            continue
        u["truth"] = [["ordinary spot", "moderately unusual (real)", "rare feature (real)"][cat[r, c]] +
                      (" + glitch" if a != "none" else "") for r, c, a in zip(u.row, u.col, u.true_artifact)]
        ct = pd.crosstab(u.truth, u.decision).reindex(columns=["novel", "glitch"], fill_value=0)
        ct.columns = ["→ declared real", "→ declared glitch"]
        trust = ev[["trusted", "trusted_clean"]].astype(float).mean() if "trusted_clean" in ev else pd.Series([np.nan, np.nan])
        evid = u.evidence.str.replace(r"\s*\(.*?\)", "", regex=True).value_counts()
        tabs.append(f"<h3>{SHORT[d]}</h3><div class='row'><div>{ct.to_html(classes='t')}</div>"
                    f"<div>{evid.rename('times').to_frame().to_html(classes='t')}</div></div>"
                    f"<p class='note'>Classifier trusted for glitch calls in {trust.iloc[0]:.0%} of decisions, "
                    f"for clean calls in {trust.iloc[1]:.0%}.</p>")
    parts.append("<h2>5 · How good were the smart robot's decisions?</h2>"
                 "<p>Every measurement the smart robot found unusual, by what was really there (rows) and what it decided (columns). "
                 "Ideal: ordinary spots + glitch → declared glitch; real features (with or without a glitch on top) → declared real. "
                 "The right-hand table shows which evidence settled each case.</p>" + "".join(tabs))

    # ------------------------------------------------------------------ 6. maps
    fig = make_subplots(rows=2, cols=len(datasets), vertical_spacing=0.08,
                        subplot_titles=[f"{SHORT[d]} · naive" for d in datasets] + [f"{SHORT[d]} · smart" for d in datasets])
    for j, d in enumerate(datasets):
        cat = pixel_category(d)
        for i, st in enumerate(["naive", "smart"]):
            r = next(x for x in runs if x["dataset"] == d and x["strategy"] == st and x["seed"] == 0)
            fig.add_trace(go.Heatmap(z=cat, colorscale=[[0, "#f2f2f2"], [0.5, "#ffd9a8"], [1, "#e0662a"]], showscale=False,
                                     hoverinfo="skip"), i + 1, j + 1)
            ev = r["events"]
            for dec, col, sym in [("normal", "#9aa3ad", "circle"), ("novel", "#2a6fdb", "circle"), ("glitch", "#111", "x")]:
                e = ev[ev.decision == dec]
                fig.add_trace(go.Scatter(x=e.col, y=e.row, mode="markers", marker=dict(size=4 if dec == "normal" else 6, color=col, symbol=sym),
                                         name={"normal": "measured: normal", "novel": "declared real feature", "glitch": "declared glitch"}[dec],
                                         showlegend=(i == 0 and j == 0) or (dec == "glitch" and i == 1 and j == 0), legendgroup=dec), i + 1, j + 1)
            fig.update_yaxes(autorange="reversed", showticklabels=False, row=i + 1, col=j + 1)
            fig.update_xaxes(showticklabels=False, row=i + 1, col=j + 1)
    parts.append("<h2>6 · Where the robots measured (run 1)</h2>" + _fig(_style(fig, 700)) +
                 "<p class='note'>Background: <span style='color:#e0662a'>■</span> rare real features (the targets), "
                 "<span style='color:#d9a066'>■</span> moderately unusual, ▢ ordinary. Dots: where each robot measured and what it decided.</p>")

    # ------------------------------------------------------------------ 7. example decisions
    ex = []
    for r in runs:
        if r["strategy"] != "smart" or r["seed"] != 0:
            continue
        ev, log = r["events"], r["log"]
        cat = pixel_category(r["dataset"])
        for key in ["repeat agrees", "2 of 3 agree", "first was a glitch", "no two", "glitch fingerprint", "clean shape"]:
            e = ev[ev.evidence.str.startswith(key)]
            if len(e):
                ex.append((r, e.iloc[0], cat))
    if ex:
        n = min(8, len(ex))
        ex = ex[:: max(1, len(ex) // n)][:n]
        fig = make_subplots(rows=int(np.ceil(n / 4)), cols=4, vertical_spacing=0.16,
                            subplot_titles=[f"{SHORT[r['dataset']]} ({e.row},{e.col}): {e.decision}" for r, e, _ in ex])
        shown = set()
        for k, (r, e, cat) in enumerate(ex):
            rr, cc = k // 4 + 1, k % 4 + 1
            ids = [int(e.id)] + [int(i) for i in str(e.get("repeat_ids", "") or "").split()]
            for m_i, mid in enumerate(ids):
                y = r["spectra"][mid] if "spectra" in r else None
                if y is None:
                    continue
                art = r["log"].loc[mid, "true_artifact"]
                fig.add_trace(go.Scatter(y=y, mode="lines", line=dict(width=1.4, color=["#2a6fdb", "#e08a1e", "#2e9e5b", "#8e44ad"][m_i]),
                                         name=["1st measurement", "repeat 1", "repeat 2", "repeat 3"][m_i], showlegend=(m_i not in shown),
                                         legendgroup=str(m_i), hovertext=f"true glitch: {art}"), rr, cc)
                shown.add(m_i)
            fig.add_annotation(text=html.escape(e.evidence[:48]), xref=f"x{k + 1 if k else ''} domain",
                               yref=f"y{k + 1 if k else ''} domain", x=0.02, y=0.02, showarrow=False, font=dict(size=10),
                               xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,.7)")
        parts.append("<h2>7 · Example decisions</h2>" + _fig(_style(fig, 290 * int(np.ceil(n / 4)) + 80)) +
                     "<p class='note'>Each panel: the first measurement and any repeats the smart robot took, with the evidence it used. "
                     "Hover a line to see whether it truly carried a glitch.</p>")

    # ------------------------------------------------------------------ 8. glitch-rate sweep
    if sweep is not None and sweep.artifact_prob.nunique() > 1:
        fig = make_subplots(rows=3, cols=len(datasets), vertical_spacing=0.1,
                            subplot_titles=[f"{SHORT[d]}: real features ↑" for d in datasets] +
                                           [f"{SHORT[d]}: glitches chased ↓" for d in datasets] +
                                           [f"{SHORT[d]}: glitch-free share ↑" for d in datasets])
        g = add_trust(sweep).groupby(["dataset", "strategy", "artifact_prob"])[["novel_found", "glitch_chases", "trust"]].mean().reset_index()
        for j, d in enumerate(datasets):
            for st in ["naive", "smart", "oracle"]:
                q = g[(g.dataset == d) & (g.strategy == st)].sort_values("artifact_prob")
                for i, met in enumerate(["novel_found", "glitch_chases", "trust"]):
                    if st == "oracle" and met in ("glitch_chases", "trust"):
                        continue
                    fig.add_trace(go.Scatter(x=100 * q.artifact_prob, y=q[met], mode="lines+markers", name=LABEL[st],
                                             line=dict(color=COLORS[st], width=2.5), showlegend=(i == 0 and j == 0),
                                             legendgroup=st), i + 1, j + 1)
                fig.update_xaxes(title_text="glitch rate (%)", row=3, col=j + 1)
                fig.update_yaxes(tickformat=".0%", row=3, col=j + 1)
        parts.append("<h2>8 · What if the instrument glitches more (or less)?</h2>"
                     "<p>The same study at different glitch rates (chance that one measurement is corrupted). "
                     "A robot that chases every oddity gets worse as the instrument gets worse; triage should hold up.</p>"
                     + _fig(_style(fig, 860)) +
                     f"<p class='note'>{cfg['n_seeds']} runs at the main glitch rate, 3 runs at the others.</p>")

    # ------------------------------------------------------------------ 9. raw numbers
    table = agg[[c for c in agg.columns if c.endswith("_mean")]].round(1)
    table.columns = [c[:-5] for c in table.columns]
    summary = dict(config=cfg, results={f"{d}|{s}": {k: round(float(agg.loc[(d, s), k]), 2) for k in agg.columns}
                                        for d in datasets for s in strategies})
    if sweep is not None:
        summary["sweep"] = {f"{d}|{s}|{p}": {k: round(float(v), 3) for k, v in grp[["novel_found", "glitch_chases", "repeats", "trust"]].mean().items()}
                            for (d, s, p), grp in add_trust(sweep).groupby(["dataset", "strategy", "artifact_prob"])}
    parts.append("<h2>9 · All numbers</h2>" + table.to_html(classes="t") +
                 "<h3>Machine-readable summary</h3><pre id='summary-json'>" + html.escape(json.dumps(summary, indent=1)) + "</pre>")

    info = "".join(f"<li><b>{SHORT[d]}</b>: {DATASET_INFO[d]}</li>" for d in datasets)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Novelty vs Artifact Triage: report</title>
<script>{plotly_js()}</script>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1200px;margin:30px auto;padding:0 20px;color:#1c2430;line-height:1.5}}
h1{{margin-bottom:0}} h2{{margin-top:42px;border-bottom:2px solid #e6e9ee;padding-bottom:4px}}
table.t{{border-collapse:collapse;font-size:14px;margin:8px 0}} .t td,.t th{{border:1px solid #dde1e7;padding:5px 9px;text-align:left;vertical-align:top}}
.t th{{background:#f4f6f9}} .note{{color:#5a6472;font-size:14px}} .row{{display:flex;gap:28px;flex-wrap:wrap}}
pre{{background:#f6f8fa;padding:12px;font-size:11px;max-height:320px;overflow:auto}}</style></head><body>
<h1>Novelty vs Artifact Triage</h1>
<p class="note">ML for Microscopy Hackathon 3 · Challenge 3.14 · generated {cfg['generated']}</p>
<p>An autonomous microscope keeps meeting unusual measurements. Some are <b>real new physics</b> (worth zooming in on), some are
<b>glitches</b> of the instrument (worth ignoring). This report compares four robots that explore the same samples:</p>
<ul><li><b>Naive robot</b>: zooms in on every unusual measurement.</li>
<li><b>Explore-only robot</b>: never zooms in, just samples new spots.</li>
<li><b>Smart robot (ours)</b>: checks each unusual measurement (glitch fingerprints, then a repeat measurement and a majority vote
when unsure) and zooms in only on what it believes is real. It trusts its glitch classifier only after the classifier has proven itself on the current sample.</li>
<li><b>Oracle</b>: knows the hidden truth. Not possible in practice; shows the ceiling.</li></ul>
<p class="note">Settings: noise {cfg['noise_level']:.0%} of signal range, glitch probability {cfg['artifact_prob']:.0%} per measurement,
budget {cfg['budget_frac']:.0%} of pixels, {cfg['n_seeds']} runs per sample. Samples:</p><ul class="note">{info}</ul>
{''.join(parts)}
</body></html>"""
    path.write_text(page, encoding="utf-8")
    return summary
