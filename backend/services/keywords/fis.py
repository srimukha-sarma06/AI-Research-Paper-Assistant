"""Mamdani fuzzy inference system that scores a keyword set.

Inputs (0-1): salience, specificity, coherence, novelty. Output: quality (0-1).
Sets are trapezoidal (LOW/MEDIUM/HIGH have shoulders at the ends); AND = min,
implication = clipping, aggregation = max, defuzzification = centroid.
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

U = np.arange(0.0, 1.0001, 0.01)

LOW = [0.0, 0.0, 0.2, 0.45]
MED = [0.25, 0.4, 0.6, 0.75]
HIGH = [0.55, 0.8, 1.0, 1.0]
# output sets: four trapezoids that tile 0-1
POOR = [0.0, 0.0, 0.15, 0.35]
FAIR = [0.2, 0.35, 0.45, 0.6]
GOOD = [0.45, 0.6, 0.7, 0.85]
EXCELLENT = [0.7, 0.85, 1.0, 1.0]


def _build():
    sal, spe, coh, nov = (ctrl.Antecedent(U, n) for n in ("salience", "specificity", "coherence", "novelty"))
    for v in (sal, spe, coh, nov):
        v["low"], v["medium"], v["high"] = (fuzz.trapmf(U, p) for p in (LOW, MED, HIGH))
    q = ctrl.Consequent(U, "quality", defuzzify_method="centroid")
    q["poor"], q["fair"], q["good"], q["excellent"] = (fuzz.trapmf(U, p) for p in (POOR, FAIR, GOOD, EXCELLENT))

    R = ctrl.Rule
    mh = lambda v: v["medium"] | v["high"]
    rules = [
        # hard vetoes
        R(spe["low"], q["poor"]),                       # generic words ("model", "data")
        R(nov["low"], q["poor"]),                       # near-duplicate of a chosen set
        R(sal["low"], q["poor"]),                       # not central to the paper
        R(coh["low"] & sal["medium"], q["poor"]),       # incoherent and only moderately salient
        # top quality
        R(sal["high"] & mh(spe) & coh["high"] & nov["high"], q["excellent"]),
        # good
        R(sal["high"] & mh(spe) & coh["medium"] & nov["high"], q["good"]),
        R(sal["medium"] & mh(spe) & coh["high"] & nov["high"], q["good"]),
        R(sal["high"] & mh(spe) & coh["high"] & nov["medium"], q["good"]),
        # fair
        R(sal["medium"] & mh(spe) & coh["medium"] & nov["high"], q["fair"]),
        R(sal["high"] & mh(spe) & coh["medium"] & nov["medium"], q["fair"]),
        R(sal["medium"] & mh(spe) & coh["high"] & nov["medium"], q["fair"]),
        R(sal["medium"] & mh(spe) & coh["medium"] & nov["medium"], q["fair"]),
        R(sal["high"] & coh["low"], q["fair"]),         # important terms that don't belong in one query
    ]
    return ctrl.ControlSystem(rules)


_SYSTEM = _build()


def score(salience: float, specificity: float, coherence: float, novelty: float) -> float:
    sim = ctrl.ControlSystemSimulation(_SYSTEM)          # one simulation per call: no shared state
    sim.input["salience"] = float(np.clip(salience, 0, 1))
    sim.input["specificity"] = float(np.clip(specificity, 0, 1))
    sim.input["coherence"] = float(np.clip(coherence, 0, 1))
    sim.input["novelty"] = float(np.clip(novelty, 0, 1))
    try:
        sim.compute()
        return float(sim.output["quality"])
    except Exception:                                    # no rule fired: treat as unusable
        return 0.0
