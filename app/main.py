from __future__ import annotations
import os
import math
from typing import List, Dict, Tuple
from fastapi import FastAPI, UploadFile, File, HTTPException

from app.core.schemas import (
    CorpusCreateResponse, IngestResponse, BuildResponse,
    QueryRequest, QueryResponse, TraceResponse, Citation
)
from app.core.corpus import create_corpus, assert_corpus
from app.core.ingest import ingest_file, build_chunks_json
from app.core.index import NilRAGIndex
from app.core.router import choose_lock
from app.core.trust import (
    sufficiency_score, synthesize_answer, verify_answer,
    detect_contradictions, build_evidence_map, lexical_support
)
from app.core.trace import write_trace, read_trace
from app.core.config import settings
from app.core.utils import read_json

app = FastAPI(title="nilRAG", version="0.4.0")

INDEX_CACHE: Dict[str, NilRAGIndex] = {}

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)

def _docs_meta(corpus_dir: str) -> Dict:
    p = os.path.join(corpus_dir, "docs_meta.json")
    if os.path.exists(p):
        return read_json(p)
    return {"docs": {}}

def get_index(corpus_id: str) -> NilRAGIndex:
    if corpus_id in INDEX_CACHE:
        return INDEX_CACHE[corpus_id]
    cdir = assert_corpus(corpus_id)
    idx_dir = os.path.join(cdir, "index")
    if not os.path.isdir(idx_dir):
        raise HTTPException(status_code=400, detail="Index not built. Call /build first.")
    idx = NilRAGIndex(cdir)
    idx.load()
    INDEX_CACHE[corpus_id] = idx
    return idx

def _pack_diverse(idx: NilRAGIndex, reranked: List[Tuple[int, float]], max_chunks: int) -> List[int]:
    chosen: List[int] = []
    used_pages: Dict[Tuple[str, int], int] = {}
    used_chunk_ids = set()

    for i, _s in reranked:
        if len(chosen) >= max_chunks:
            break
        ch = idx.chunks[i]
        key = (ch["doc_id"], int(ch["page_start"]))
        if ch["chunk_id"] in used_chunk_ids:
            continue
        if used_pages.get(key, 0) >= 2:
            continue
        chosen.append(i)
        used_pages[key] = used_pages.get(key, 0) + 1
        used_chunk_ids.add(ch["chunk_id"])

    return chosen

def _strict_filter_answer(answer: str, evidence_map: List[Dict], allow_weak: bool = False) -> Tuple[str, List[str]]:
    """
    Deterministically drop bullets whose evidence is weak/unsupported.
    Returns (filtered_answer, dropped_claims)
    """
    lines = answer.splitlines()
    header = []
    bullets = []
    tail = []
    in_bullets = False
    for line in lines:
        if line.startswith("Answer"):
            header.append(line)
            continue
        if line.strip().startswith("- "):
            in_bullets = True
            bullets.append(line)
        else:
            if in_bullets:
                tail.append(line)
            else:
                header.append(line)

    keep_claims = set()
    dropped = []
    for item in evidence_map:
        st = item.get("status", "unsupported")
        claim = item.get("claim", "")
        if st == "supported" or (allow_weak and st == "weak"):
            keep_claims.add(claim)
        else:
            dropped.append(claim)

    filtered_bullets = []
    for b in bullets:
        claim_text = b[2:].strip()
        # evidence_map claim is sometimes truncated; use a containment match
        keep = any((claim_text.startswith(k) or k.startswith(claim_text)) for k in keep_claims)
        if keep:
            filtered_bullets.append(b)

    if not filtered_bullets:
        # if we drop everything, be honest
        new_answer = "Insufficient grounded evidence to answer reliably from the provided corpus."
        return new_answer, dropped

    out = []
    out.extend(header if header else ["Answer (evidence-based):"])
    out.extend(filtered_bullets)
    if tail:
        out.extend(tail)
    return "\n".join(out).strip(), dropped

@app.get("/health")
def health():
    return {"ok": True, "name": "nilRAG"}

@app.post("/corpus", response_model=CorpusCreateResponse)
def corpus_create():
    cid = create_corpus()
    return CorpusCreateResponse(corpus_id=cid)

@app.post("/ingest", response_model=IngestResponse)
async def ingest(corpus_id: str, files: List[UploadFile] = File(...)):
    cdir = assert_corpus(corpus_id)
    tmp_dir = os.path.join(cdir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    ingested = 0
    for uf in files:
        if not uf.filename:
            continue
        raw = await uf.read()
        if not raw:
            continue
        tmp_path = os.path.join(tmp_dir, uf.filename)
        with open(tmp_path, "wb") as f:
            f.write(raw)

        ingest_file(cdir, tmp_path, uf.filename)
        ingested += 1

    return IngestResponse(corpus_id=corpus_id, files_ingested=ingested)

@app.post("/build", response_model=BuildResponse)
def build(corpus_id: str):
    cdir = assert_corpus(corpus_id)
    docs_indexed, chunks_indexed = build_chunks_json(cdir)

    idx = NilRAGIndex(cdir)
    idx.build()

    if corpus_id in INDEX_CACHE:
        del INDEX_CACHE[corpus_id]

    return BuildResponse(corpus_id=corpus_id, docs_indexed=docs_indexed, chunks_indexed=chunks_indexed)

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    idx = get_index(req.corpus_id)
    cdir = assert_corpus(req.corpus_id)
    dmeta = _docs_meta(cdir)["docs"]

    lock, rmeta = choose_lock(req.query)

    candidates = idx.retrieve(req.query, lock, settings.vector_top_k, settings.bm25_top_k)
    reranked = idx.rerank(req.query, candidates, settings.rerank_top_k)
    suff = sufficiency_score(reranked)

    used_lock = lock
    if suff < settings.sufficiency_min_score and lock != "L0_MIXED":
        used_lock = "L0_MIXED"
        candidates = idx.retrieve(req.query, used_lock, settings.vector_top_k, settings.bm25_top_k)
        reranked = idx.rerank(req.query, candidates, settings.rerank_top_k)
        suff = sufficiency_score(reranked)

    citations: List[Citation] = []
    evidence_map = []
    contradictions = []
    dropped_claims: List[str] = []

    if not reranked:
        answer = "Not found in the provided corpus."
        coverage, unsupported = 0.0, 0
    else:
        topn = max(1, min(req.max_context_chunks, len(reranked)))
        chosen_idx = _pack_diverse(idx, reranked, topn)
        evidence_chunks = [idx.meta[idx.chunks[i]["chunk_id"]] for i in chosen_idx]

        if suff < settings.sufficiency_min_score:
            answer = "Not found in the provided corpus."
        else:
            answer = synthesize_answer(req.query, evidence_chunks, req.mode)

        coverage, unsupported = verify_answer(answer, evidence_chunks, req.mode)

        # Evidence-map first (we'll use it for strict filtering)
        if req.mode in ("audit", "strict") and not answer.lower().startswith("not found"):
            evidence_map = build_evidence_map(answer, evidence_chunks)

        # STRICT MODE: drop bullets not supported
        if req.mode == "strict" and evidence_map:
            answer, dropped_claims = _strict_filter_answer(answer, evidence_map, allow_weak=False)
            # recompute coverage after filtering (optional)
            coverage, unsupported = verify_answer(answer, evidence_chunks, req.mode)

        # Contradictions: only compare chunks that have some lexical overlap with query
        # (prevents axis-only chunks from polluting)
        filtered_texts = []
        for ev in evidence_chunks:
            if lexical_support(req.query, ev["content"]) >= 0.12:
                filtered_texts.append(ev["content"])
        contradictions = detect_contradictions(filtered_texts)

        # Normalize citation scores for output
        top1_logit = float(reranked[0][1])
        for (i, logit) in reranked[:topn]:
            ch = idx.chunks[i]
            docname = dmeta.get(ch["doc_id"], {}).get("filename", "unknown")
            norm = _sigmoid(float(logit) - top1_logit)
            snippet = (ch["content"] or "").replace("\n", " ").strip()[:180]
            citations.append(Citation(
                doc_id=ch["doc_id"],
                page_start=ch["page_start"],
                page_end=ch["page_end"],
                chunk_id=ch["chunk_id"],
                content_type=ch.get("content_type", "unknown"),
                score=float(norm),
                doc_name=docname,
                snippet=snippet
            ))

    trace_payload = {
        "corpus_id": req.corpus_id,
        "query": req.query,
        "initial_lock": lock,
        "used_lock": used_lock,
        "router_meta": rmeta,
        "candidates_n": len(candidates),
        "reranked": reranked,
        "sufficiency_score": float(suff),
        "coverage": float(coverage),
        "unsupported_claims": int(unsupported),
        "contradictions": contradictions,
        "dropped_claims": dropped_claims,
        "mode": req.mode,
    }
    trace_id = write_trace(trace_payload)

    return QueryResponse(
        corpus_id=req.corpus_id,
        lock_used=used_lock,  # type: ignore
        answer=answer,
        citations=citations,
        report={
            "sufficiency_score": float(suff),
            "evidence_coverage": float(coverage),
            "unsupported_claims": int(unsupported),
            "contradictions": contradictions,
            "dropped_claims": dropped_claims,
        },
        evidence_map=evidence_map,
        trace_id=trace_id
    )

@app.get("/trace/{trace_id}", response_model=TraceResponse)
def trace_get(trace_id: str):
    try:
        data = read_trace(trace_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return TraceResponse(trace_id=trace_id, data=data)
