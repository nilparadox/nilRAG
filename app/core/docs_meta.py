import os, json

def update_docs_meta(corpus_dir: str, doc_id: str, filename: str, stored_name: str):
    meta_path = os.path.join(corpus_dir, "docs_meta.json")

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        meta = {"docs": {}}

    meta["docs"][doc_id] = {
        "filename": filename,
        "stored": stored_name
    }

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
