# nilRAG

Industry-grade, offline-first RAG API with a deterministic trust layer:
- offline ingestion + indexing
- hybrid retrieval (vector + BM25) + rerank
- audit mode: evidence_map (claim -> evidence)
- strict mode: drops unsupported claims
- trace logging for observability

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
