from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

LockType = Literal["L0_MIXED","L1_CONCEPT","L2_METHOD","L3_MATH","L4_FIGTABLE","L5_REFERENCES","L6_COMPARE"]
ModeType = Literal["default","strict","audit"]

class CorpusCreateResponse(BaseModel):
    corpus_id: str

class IngestResponse(BaseModel):
    corpus_id: str
    files_ingested: int

class BuildResponse(BaseModel):
    corpus_id: str
    docs_indexed: int
    chunks_indexed: int

class QueryRequest(BaseModel):
    corpus_id: str
    query: str
    mode: ModeType = "default"
    max_context_chunks: int = Field(default=8, ge=1, le=24)

class Citation(BaseModel):
    doc_id: str
    page_start: int
    page_end: int
    chunk_id: str
    content_type: str
    score: float
    doc_name: Optional[str] = None
    snippet: Optional[str] = None

class EvidenceRef(BaseModel):
    chunk_id: str
    page_start: int
    page_end: int
    content_type: str
    support_score: float
    numeric_anchored: bool

class EvidenceMapItem(BaseModel):
    claim: str
    status: Literal["supported","weak","unsupported"]
    supported_by: List[EvidenceRef]

class QueryResponse(BaseModel):
    corpus_id: str
    lock_used: LockType
    answer: str
    citations: List[Citation]
    report: Dict[str, Any]
    evidence_map: List[EvidenceMapItem] = []
    trace_id: str

class TraceResponse(BaseModel):
    trace_id: str
    data: Dict[str, Any]
