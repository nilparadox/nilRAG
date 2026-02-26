from __future__ import annotations
import os, re
from typing import Dict, List, Tuple
import fitz  # PyMuPDF

from app.core.config import settings
from app.core.utils import ensure_dir, sha1, write_json, read_json

RE_FIG = re.compile(r"\b(fig\.|figure|plot|chart|diagram|caption)\b", re.IGNORECASE)
RE_TAB = re.compile(r"\b(table)\b", re.IGNORECASE)
RE_EQ  = re.compile(r"\b(eq\.|equation|derive|derivation|proof)\b", re.IGNORECASE)
RE_CIT = re.compile(r"(\[[0-9]+\])|(\([A-Z][A-Za-z\-]+,\s*(19|20)[0-9]{2}\))|(\bet al\.)", re.IGNORECASE)
RE_MATHSYM = re.compile(r"[∑∫∂λμσαβγΔ×÷=<>]|\\frac|\\sum|\\int|\\partial")

def _content_type(text: str) -> str:
    t = text.strip()
    if not t:
        return "unknown"
    fig = bool(RE_FIG.search(t))
    tab = bool(RE_TAB.search(t))
    eq  = bool(RE_EQ.search(t) or RE_MATHSYM.search(t))
    cit = bool(RE_CIT.search(t))

    if fig and not eq and not tab:
        return "figure_caption"
    if tab:
        return "table"
    if cit and len(t) < 1200:
        return "references"
    if eq and len(t) < 1800:
        return "equation_dense"

    digit_ratio = sum(ch.isdigit() for ch in t) / max(1, len(t))
    sym_ratio = sum((not ch.isalnum()) and (not ch.isspace()) for ch in t) / max(1, len(t))
    if digit_ratio > 0.03 or sym_ratio > 0.18:
        return "technical"
    return "narrative"

def _chunk_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    n = len(text)
    out = []
    i = 0
    while i < n:
        j = min(n, i + chunk_chars)
        window = text[i:j]
        cut = window.rfind("\n\n")
        if cut > 400:
            j = i + cut
        out.append(text[i:j].strip())
        if j >= n:
            break
        i = max(0, j - overlap)
    return [c for c in out if c]

def _docs_meta_path(corpus_dir: str) -> str:
    return os.path.join(corpus_dir, "docs_meta.json")

def _load_docs_meta(corpus_dir: str) -> Dict:
    p = _docs_meta_path(corpus_dir)
    if os.path.exists(p):
        return read_json(p)
    return {"docs": {}}

def _save_docs_meta(corpus_dir: str, meta: Dict) -> None:
    write_json(_docs_meta_path(corpus_dir), meta)

def ingest_file(corpus_dir: str, filepath: str, original_name: str) -> str:
    ensure_dir(os.path.join(corpus_dir, "docs"))
    doc_bytes = open(filepath, "rb").read()
    doc_id = sha1(original_name + ":" + str(len(doc_bytes)))

    outname = f"{doc_id}__{original_name}"
    outpath = os.path.join(corpus_dir, "docs", outname)
    with open(outpath, "wb") as f:
        f.write(doc_bytes)

    meta = _load_docs_meta(corpus_dir)
    meta["docs"][doc_id] = {"filename": original_name, "stored": outname}
    _save_docs_meta(corpus_dir, meta)

    return doc_id

def extract_chunks_from_pdf(corpus_dir: str, doc_id: str, stored_filename: str) -> List[Dict]:
    docpath = os.path.join(corpus_dir, "docs", stored_filename)
    pdf = fitz.open(docpath)
    chunks: List[Dict] = []
    for pno in range(pdf.page_count):
        page = pdf.load_page(pno)
        text = page.get_text("text") or ""
        parts = _chunk_text(text, settings.chunk_chars, settings.chunk_overlap_chars)
        for idx, part in enumerate(parts):
            ctype = _content_type(part)
            chunk_id = f"{doc_id}_p{pno}_c{idx}"
            chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "page_start": pno + 1,
                "page_end": pno + 1,
                "content": part,
                "content_type": ctype,
            })
    return chunks

def extract_chunks_from_text(corpus_dir: str, doc_id: str, stored_filename: str) -> List[Dict]:
    path = os.path.join(corpus_dir, "docs", stored_filename)
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    parts = _chunk_text(txt, settings.chunk_chars, settings.chunk_overlap_chars)
    chunks: List[Dict] = []
    for idx, part in enumerate(parts):
        ctype = _content_type(part)
        chunk_id = f"{doc_id}_t_c{idx}"
        chunks.append({
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "page_start": 1,
            "page_end": 1,
            "content": part,
            "content_type": ctype,
        })
    return chunks

def build_chunks_json(corpus_dir: str) -> Tuple[int, int]:
    docs_dir = os.path.join(corpus_dir, "docs")
    files = sorted(os.listdir(docs_dir)) if os.path.exists(docs_dir) else []
    all_chunks: List[Dict] = []
    docs_indexed = 0

    for fn in files:
        if "__" not in fn:
            continue
        doc_id = fn.split("__", 1)[0]
        ext = fn.lower().split(".")[-1]
        docs_indexed += 1
        if ext == "pdf":
            chunks = extract_chunks_from_pdf(corpus_dir, doc_id, fn)
        else:
            chunks = extract_chunks_from_text(corpus_dir, doc_id, fn)
        all_chunks.extend(chunks)

    out = os.path.join(corpus_dir, "chunks.json")
    write_json(out, {"chunks": all_chunks})
    return docs_indexed, len(all_chunks)
