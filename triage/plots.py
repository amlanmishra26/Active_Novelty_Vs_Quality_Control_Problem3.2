"""Plotly figures shared by the GUI and the notebooks."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE, RED, GREY, ORANGE = "#2a6fdb", "#d6453d", "#8a8f98", "#e08a1e"
ART_COLORS = {"none": "#2e9e5b", "spike": "#d6453d", "step_jump": "#8e44ad", "drift": "#e08a1e",
              "clipping": "#16a085", "noise_burst": "#c0392b", "dropout": "#7f8c8d", "gain_change": "#2c3e50"}


def _layout(fig, h=380, title=None, top=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=top if top is not None else (40 if title else 10), b=10),
                      title=title, template="plotly_white", legend=dict(orientation="h", y=-0.18))
    return fig


def map_figure(img, row, col, title, colorscale="gray", measured=None):
    """Heatmap with a crosshair at (row, col). An invisible scatter on every pixel makes clicks selectable.
    measured: optional DataFrame (row, col, true_artifact) drawn as coloured markers."""
    R, C = img.shape
    fig = go.Figure(go.Heatmap(z=img, colorscale=colorscale, showscale=True, hoverinfo="skip",
                               colorbar=dict(thickness=10)))
    rr, cc = np.mgrid[0:R, 0:C]
    fig.add_trace(go.Scatter(x=cc.ravel(), y=rr.ravel(), mode="markers",
                             marker=dict(size=max(3, 400 // max(R, C)), opacity=0.0),
                             hovertemplate="row %{y}, col %{x}<extra></extra>", showlegend=False))
    if measured is not None and len(measured):
        for kind, g in measured.groupby("true_artifact"):
            fig.add_trace(go.Scatter(x=g["col"], y=g["row"], mode="markers", name=kind,
                                     marker=dict(size=9, color=ART_COLORS.get(kind, ORANGE),
                                                 line=dict(width=1, color="white")),
                                     hovertemplate=f"{kind}: row %{{y}}, col %{{x}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[col], y=[row], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(symbol="cross-thin", size=22, line=dict(width=3, color=RED))))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title="row")
    fig.update_xaxes(title="col", constrain="domain")
    return _layout(fig, 430, title)


def spectrum_figure(voltage, curves, title=None, h=360):
    """Two panels: response vs measurement step (the time order) and response vs voltage (the loop).
    curves: list of (label, y, color, dash)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("vs step (time order)", "vs voltage (loop / I-V)"))
    for i, (label, y, color, dash) in enumerate(curves):
        kw = dict(name=label, line=dict(color=color, dash=dash, width=1.6), legendgroup=label)
        fig.add_trace(go.Scatter(y=y, mode="lines", **kw), 1, 1)
        fig.add_trace(go.Scatter(x=voltage, y=y, mode="lines", showlegend=False, **kw), 1, 2)
    fig.update_xaxes(title_text="step index", row=1, col=1)
    fig.update_xaxes(title_text="voltage (V)", row=1, col=2)
    fig.update_yaxes(title_text="response", row=1, col=1)
    return _layout(fig, h + (30 if title else 0), title, top=90 if title else 45)


def gallery_figure(voltage, clean, corrupted, titles, ncols=4):
    """Small multiples: clean spectrum (grey) vs each corrupted version (red), vs step index."""
    n = len(corrupted)
    nrows = int(np.ceil(n / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, vertical_spacing=0.14)
    for i, y in enumerate(corrupted):
        r, c = i // ncols + 1, i % ncols + 1
        fig.add_trace(go.Scatter(y=clean, mode="lines", line=dict(color=GREY, width=1.2),
                                 name="recorded (clean)", showlegend=(i == 0), legendgroup="c"), r, c)
        fig.add_trace(go.Scatter(y=y, mode="lines", line=dict(color=RED, width=1.2),
                                 name="what the microscope returns", showlegend=(i == 0), legendgroup="a"), r, c)
    return _layout(fig, 250 * nrows + 80, top=45)
