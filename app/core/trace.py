from __future__ import annotations
import os
from typing import Any, Dict
from app.core.utils import ensure_dir, write_json, read_json, sha1, now_ms
from app.core.config import settings

def trace_dir() -> str:
    d = os.path.join(settings.storage_dir, "traces")
    ensure_dir(d)
    return d

def write_trace(payload: Dict[str, Any]) -> str:
    tid = sha1(str(now_ms()) + "_" + sha1(str(payload.get("query",""))))
    path = os.path.join(trace_dir(), f"{tid}.json")
    write_json(path, payload)
    return tid

def read_trace(trace_id: str) -> Dict[str, Any]:
    path = os.path.join(trace_dir(), f"{trace_id}.json")
    return read_json(path)
