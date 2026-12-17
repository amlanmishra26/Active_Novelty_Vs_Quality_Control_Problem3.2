"""Novelty-vs-glitch triage as a REST API.

Run:   uvicorn api:app --port 8000          then open http://localhost:8000/docs (interactive docs)
Demo:  python api_demo.py                   (runs a small experiment through the API, no server needed)

Flow for any instrument:
    POST /sessions                       reference spectra of the sample (or a bundled demo dataset) -> session_id
    POST /sessions/{id}/triage           one spectrum -> decision, confidence, next_action, evidence
         if next_action == "measure_again": measure the same spot again and resend with "repeats"
    GET  /sessions/{id}                  counts and trust status
"""
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from triage.service import TriageSession, load_classifier, ACTIONS

app = FastAPI(title="Novelty vs Glitch Triage API", version="1.0",
              description="Tells an autonomous instrument whether an unusual measurement is real new physics "
                          "(zoom in), a glitch (ignore), or needs one more look (measure again). "
                          "ML for Microscopy Hackathon 3, challenge 3.14.")
SESSIONS = {}
_CLF = {}


def clf():
    if "c" not in _CLF:
        _CLF["c"] = load_classifier()
    return _CLF["c"]


class NewSession(BaseModel):
    reference_spectra: Optional[List[List[float]]] = Field(
        None, description="Spectra from random spots of the sample (what 'normal' looks like). At least 10; "
                          "100 or more recommended, because glitches among a small reference distort 'normal'.")
    voltage: Optional[List[float]] = Field(None, description="Voltage per point, used to detect repeated cycles.")
    demo_dataset: Optional[str] = Field(
        None, description="Instead of reference_spectra: one of PTO_BEPS_1d3um, PTO_BEPS_1d7um, PTO_BEPS_3um, "
                          "artificial_defect_cAFM. n_reference random spots are measured with the simulator.")
    n_reference: int = Field(150, ge=10, le=2000)
    alarm_budget: Optional[float] = Field(None, ge=0.005, le=0.5, description="Optional: keep roughly this fraction "
                                          "of exploration spots above the 'unusual' bar (e.g. 0.06). Default: off.")
    seed: int = 0


class TriageRequest(BaseModel):
    spectrum: List[float] = Field(..., description="The new measurement.")
    repeats: List[List[float]] = Field(default_factory=list, description="Repeat measurements of the SAME spot.")
    neighbour: Optional[List[float]] = Field(None, description="Spectrum of an adjacent spot already confirmed real.")
    context: str = Field("explore", description='"explore" (new spot) or "chase" (zooming in next to a feature).')


@app.get("/")
def root():
    return {"service": "novelty-vs-glitch triage", "docs": "/docs", "actions": ACTIONS,
            "sessions": len(SESSIONS)}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/sessions")
def new_session(req: NewSession):
    try:
        if req.demo_dataset:
            from triage.scope import RealisticScope, DATASETS
            if req.demo_dataset not in DATASETS:
                raise ValueError(f"unknown demo_dataset; choose from {DATASETS}")
            sc = RealisticScope(req.demo_dataset, seed=req.seed, artifact_prob=0.15)
            rng = np.random.default_rng(req.seed)
            R, C = sc.shape
            ref = [sc.measure(int(rng.integers(1, R)), int(rng.integers(C)))["response"] for _ in range(req.n_reference)]
            s = TriageSession(ref, clf(), voltage=sc.voltage, alarm_budget=req.alarm_budget)
        elif req.reference_spectra:
            s = TriageSession(req.reference_spectra, clf(), voltage=req.voltage, alarm_budget=req.alarm_budget)
        else:
            raise ValueError("give reference_spectra or demo_dataset")
    except ValueError as e:
        raise HTTPException(422, str(e))
    SESSIONS[s.id] = s
    return {"session_id": s.id, **s.stats()}


@app.post("/sessions/{sid}/triage")
def triage(sid: str, req: TriageRequest):
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "unknown session_id")
    try:
        return s.triage(req.spectrum, req.repeats, req.neighbour, req.context)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/sessions/{sid}")
def session_stats(sid: str):
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "unknown session_id")
    return s.stats()


@app.delete("/sessions/{sid}")
def end_session(sid: str):
    SESSIONS.pop(sid, None)
    return {"deleted": sid}
