import os, json

def main():
    corpus_id = "82e7ee4ff0824d7389868913e2bae48d"
    cdir = os.path.join("app", "storage", "corpus", corpus_id)
    docs_dir = os.path.join(cdir, "docs")
    meta_path = os.path.join(cdir, "docs_meta.json")

    if not os.path.isdir(docs_dir):
        raise SystemExit(f"docs dir not found: {docs_dir}")

    docs = {}
    for fn in os.listdir(docs_dir):
        if "__" not in fn:
            continue
        doc_id, original = fn.split("__", 1)
        docs[doc_id] = {"filename": original, "stored": fn}

    meta = {"docs": docs}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("Wrote:", meta_path)
    print("Docs:", len(docs))
    for k, v in list(docs.items())[:10]:
        print("-", k, "->", v["filename"])

if __name__ == "__main__":
    main()
