from __future__ import annotations
import os, uuid, shutil
from app.core.config import settings
from app.core.utils import ensure_dir

def corpus_path(corpus_id: str) -> str:
    return os.path.join(settings.storage_dir, "corpora", corpus_id)

def create_corpus() -> str:
    ensure_dir(settings.storage_dir)
    ensure_dir(os.path.join(settings.storage_dir, "corpora"))
    cid = uuid.uuid4().hex
    ensure_dir(corpus_path(cid))
    ensure_dir(os.path.join(corpus_path(cid), "docs"))
    return cid

def assert_corpus(corpus_id: str) -> str:
    p = corpus_path(corpus_id)
    if not os.path.isdir(p):
        raise FileNotFoundError(f"Corpus not found: {corpus_id}")
    return p

def purge_corpus(corpus_id: str) -> None:
    p = corpus_path(corpus_id)
    if os.path.isdir(p):
        shutil.rmtree(p)
