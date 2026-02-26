import os
import shutil

def store_document(corpus_dir: str, file_path: str, doc_id: str) -> str:
    docs_dir = os.path.join(corpus_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)

    filename = os.path.basename(file_path)
    stored_name = f"{doc_id}__{filename}"
    dest_path = os.path.join(docs_dir, stored_name)

    shutil.copy(file_path, dest_path)
    return stored_name
