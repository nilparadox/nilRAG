from __future__ import annotations
import re
from typing import Dict, Tuple
from app.core.config import settings

RE_FIG = re.compile(r"\b(fig\.|figure|graph|plot|chart|diagram|caption|table)\b", re.IGNORECASE)
RE_MATH = re.compile(r"\b(eq\.|equation|derive|derivation|proof)\b|[∑∫∂λμσαβγΔ=<>]|\\frac|\\sum|\\int|\\partial", re.IGNORECASE)
RE_REF = re.compile(r"\b(cite|citation|reference|according to)\b|\bet al\.\b|\[[0-9]+\]|\((19|20)[0-9]{2}\)", re.IGNORECASE)
RE_COMP = re.compile(r"\b(compare|versus|vs\.|difference|contrast)\b", re.IGNORECASE)
RE_METH = re.compile(r"\b(method|approach|pipeline|algorithm|steps|procedure|framework)\b", re.IGNORECASE)
RE_DEF = re.compile(r"\b(define|definition|meaning|what is)\b", re.IGNORECASE)

def query_features(q: str) -> Dict[str, float]:
    q = q.strip()
    f = {}
    f["wants_fig"] = 1.0 if RE_FIG.search(q) else 0.0
    f["wants_math"] = 1.0 if RE_MATH.search(q) else 0.0
    f["wants_ref"] = 1.0 if RE_REF.search(q) else 0.0
    f["wants_comp"] = 1.0 if RE_COMP.search(q) else 0.0
    f["wants_method"] = 1.0 if RE_METH.search(q) else 0.0
    f["wants_def"] = 1.0 if RE_DEF.search(q) else 0.0
    f["exact_need"] = 1.0 if re.search(r"\b(eq\.?\s*\(?\d+\)?|fig\.?\s*\d+|section\s*\d+(\.\d+)*)\b", q, re.IGNORECASE) else 0.0
    digits = sum(ch.isdigit() for ch in q)
    f["numeric_need"] = 1.0 if digits >= 2 else 0.0
    return f

LOCKS = ["L0_MIXED","L1_CONCEPT","L2_METHOD","L3_MATH","L4_FIGTABLE","L5_REFERENCES","L6_COMPARE"]

WEIGHTS = {
    "L1_CONCEPT":     {"wants_def": 0.9, "wants_method": 0.2, "wants_ref": 0.1},
    "L2_METHOD":      {"wants_method": 1.0, "wants_comp": 0.2, "wants_math": 0.2},
    "L3_MATH":        {"wants_math": 1.1, "exact_need": 0.6, "numeric_need": 0.3},
    "L4_FIGTABLE":    {"wants_fig": 1.2, "numeric_need": 0.3},
    "L5_REFERENCES":  {"wants_ref": 1.2, "wants_comp": 0.2},
    "L6_COMPARE":     {"wants_comp": 1.2, "wants_ref": 0.2, "wants_method": 0.2},
}

def choose_lock(q: str) -> Tuple[str, Dict[str, float]]:
    f = query_features(q)
    scores: Dict[str, float] = {}
    for L in LOCKS:
        if L == "L0_MIXED":
            continue
        s = 0.0
        for k, w in WEIGHTS[L].items():
            s += w * f.get(k, 0.0)
        scores[L] = s

    best = max(scores, key=scores.get)
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1 = sorted_scores[0]
    top2 = sorted_scores[1] if len(sorted_scores) > 1 else (best, -1e9)
    margin = top1[1] - top2[1]

    if margin < settings.low_confidence_margin:
        return "L0_MIXED", {"features": f, "scores": scores, "margin": margin}
    return best, {"features": f, "scores": scores, "margin": margin}
