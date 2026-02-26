from __future__ import annotations
import re
import math
from typing import Dict, List, Tuple

def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)

def split_claims(answer: str) -> List[str]:
    parts = re.split(r"(?<=[\.\?\!])\s+", answer.strip())
    return [p.strip() for p in parts if p.strip()]

def extract_bullets(answer: str) -> List[str]:
    bullets = []
    for line in answer.splitlines():
        line = line.strip()
        if line.startswith("- "):
            bullets.append(line[2:].strip())
    return [b for b in bullets if b]

def lexical_support(claim: str, evidence: str) -> float:
    ctoks = set([t.lower() for t in re.findall(r"[A-Za-z0-9_]+", claim)])
    etoks = set([t.lower() for t in re.findall(r"[A-Za-z0-9_]+", evidence)])
    if not ctoks:
        return 0.0
    return len(ctoks & etoks) / max(1, len(ctoks))

def numeric_anchored(claim: str, evidence: str) -> bool:
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", claim)
    if not nums:
        return True
    for n in nums:
        if n not in evidence:
            return False
    return True

def sufficiency_score(reranked: List[Tuple[int, float]]) -> float:
    if not reranked:
        return 0.0
    top1 = float(reranked[0][1])
    top3 = float(reranked[min(2, len(reranked) - 1)][1])
    return float(sigmoid(top1 - top3))

_AXIS_HINT = re.compile(r"\b(year|p\.p\.b\.|ppb|axis|inset|h2)\b", re.IGNORECASE)

def _looks_like_axis_dump(s: str) -> bool:
    tokens = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", s)
    if not tokens:
        return True
    nums = [t for t in tokens if re.fullmatch(r"\d+(?:\.\d+)?", t)]
    words = [t for t in tokens if t.isalpha()]
    # Many numbers + few words -> ticks/axis
    if len(nums) >= 8 and len(words) <= 8:
        return True
    if _AXIS_HINT.search(s) and len(nums) >= 6 and len(words) <= 12:
        return True
    return False

def detect_contradictions(texts: List[str]) -> List[str]:
    """
    Heuristic contradiction detection.
    Suppresses false positives from figure axis/tick label dumps.
    """
    candidates: List[str] = []
    for t in texts:
        for s in re.split(r"(?<=[\.\!\?])\s+", t):
            st = s.strip()
            if len(st) < 40:
                continue
            if not re.search(r"\b\d+(?:\.\d+)?\b", st):
                continue
            if _looks_like_axis_dump(st):
                continue
            candidates.append(st)

    flags = []
    for i in range(min(12, len(candidates))):
        for j in range(i + 1, min(12, len(candidates))):
            a, b = candidates[i], candidates[j]
            ka = set(re.findall(r"[A-Za-z]{4,}", a.lower()))
            kb = set(re.findall(r"[A-Za-z]{4,}", b.lower()))
            if len(ka & kb) >= 2:
                na = set(re.findall(r"\b\d+(?:\.\d+)?\b", a))
                nb = set(re.findall(r"\b\d+(?:\.\d+)?\b", b))
                if na != nb:
                    flags.append(f"Possible numeric conflict between: '{a[:120]}...' AND '{b[:120]}...'")
                    if len(flags) >= 3:
                        return flags
    return flags

def synthesize_answer(query: str, evidence_chunks: List[Dict], mode: str) -> str:
    q_terms = set([t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query)])
    scored_sents = []
    for ch in evidence_chunks:
        for s in re.split(r"(?<=[\.\!\?])\s+", ch["content"]):
            st = s.strip()
            if len(st) < 30:
                continue
            toks = set([t.lower() for t in re.findall(r"[A-Za-z0-9_]+", st)])
            overlap = len(q_terms & toks) / max(1, len(q_terms))
            if overlap > 0:
                scored_sents.append((overlap, st, ch))
    scored_sents.sort(key=lambda x: x[0], reverse=True)

    if not scored_sents:
        return "Not found in the provided corpus."

    lines = ["Answer (evidence-based):"]
    for _, sent, _ch in scored_sents[:8]:
        if mode in ("strict", "audit"):
            sent = sent[:320].rstrip()
        lines.append(f"- {sent}")

    if mode == "audit":
        lines.append("")
        lines.append("Note: Offline extractive synthesis. Plug in a local generator later for more fluent answers.")
    return "\n".join(lines)

def verify_answer(answer: str, evidence_chunks: List[Dict], mode: str) -> Tuple[float, int]:
    if answer.strip().lower().startswith("not found") or "insufficient grounded evidence" in answer.lower():
        return 0.0, 0

    claims = split_claims(answer)
    if not claims:
        return 0.0, 0

    supported = 0
    unsupported = 0

    for c in claims:
        if c.lower().startswith("answer"):
            continue
        best = 0.0
        anchored_ok = True
        for ev in evidence_chunks:
            s = lexical_support(c, ev["content"])
            if s > best:
                best = s
                anchored_ok = numeric_anchored(c, ev["content"])
        if best >= 0.18 and anchored_ok:
            supported += 1
        else:
            unsupported += 1

    total = max(1, supported + unsupported)
    return float(supported / total), int(unsupported)

def build_evidence_map(answer: str, evidence_chunks: List[Dict]) -> List[Dict]:
    """
    Deterministic claim -> evidence mapping.
    Each bullet is treated as a claim. We score each claim against evidence chunks
    and return top supporting chunk_ids with a status.
    """
    bullets = extract_bullets(answer)
    out: List[Dict] = []
    for b in bullets:
        scored = []
        for ev in evidence_chunks:
            s = lexical_support(b, ev["content"])
            if s <= 0:
                continue
            ok = numeric_anchored(b, ev["content"])
            scored.append((s, ok, ev))
        scored.sort(key=lambda x: x[0], reverse=True)

        supported_by = []
        for s, ok, ev in scored[:3]:
            supported_by.append({
                "chunk_id": ev["chunk_id"],
                "page_start": ev["page_start"],
                "page_end": ev["page_end"],
                "content_type": ev.get("content_type", "unknown"),
                "support_score": float(s),
                "numeric_anchored": bool(ok),
            })

        # status rules (simple, deterministic)
        if not supported_by:
            status = "unsupported"
        else:
            top = supported_by[0]
            if top["support_score"] >= 0.22 and top["numeric_anchored"]:
                status = "supported"
            elif top["support_score"] >= 0.14:
                status = "weak"
            else:
                status = "unsupported"

        out.append({
            "claim": b,
            "status": status,
            "supported_by": supported_by
        })
    return out
