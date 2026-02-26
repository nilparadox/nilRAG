from pydantic import BaseModel

class Settings(BaseModel):
    storage_dir: str = "app/storage"

    chunk_chars: int = 1800
    chunk_overlap_chars: int = 250

    vector_top_k: int = 40
    bm25_top_k: int = 40
    rerank_top_k: int = 10

    w_vec: float = 0.55
    w_bm25: float = 0.45

    # Now sufficiency_score is sigmoid(top1 - top3) in [0,1]
    sufficiency_min_score: float = 0.60
    low_confidence_margin: float = 0.06

    min_coverage: float = 0.80

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

settings = Settings()
