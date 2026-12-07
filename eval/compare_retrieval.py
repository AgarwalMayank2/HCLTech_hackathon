"""Measure top-six retrieval on the supplied corpus in a separate temporary embedded index.

Run from the repository root with python eval/compare_retrieval.py. No generation server needed.
"""
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    with tempfile.TemporaryDirectory(prefix="policy-benchmark-") as directory:
        # Set before importing app modules. Never open or modify the user's production index.
        os.environ.update(DATA_DIR=directory, QDRANT_URL="", QDRANT_COLLECTION="benchmark")
        from app.embeddings import get_embedder
        from app.indexing import ingest_file
        from app.store import vector_store, _con
        from eval.run_eval import _match

        vs = vector_store()
        try:
            for path in sorted((ROOT / "eval/corpus").glob("*")):
                if path.is_file():
                    ingest_file(path, path.name)
            cases = json.loads((ROOT / "eval/eval_set.json").read_text(encoding="utf-8"))
            results = {"dense": [], "hybrid": []}
            print("Encoder", get_embedder().name)
            for case in cases:
                relevant = case.get("relevant", [])
                if not relevant:
                    continue
                question = case["question"]
                vector = get_embedder().embed_query(question)
                for mode in results:
                    hits = vs.search(vector, 20, question=question if mode == "hybrid" else "")[:6]
                    ranks = [i for i, h in enumerate(hits, 1) if any(_match(h.payload, x) for x in relevant)]
                    found = sum(any(_match(h.payload, x) for h in hits) for x in relevant)
                    results[mode].append((bool(ranks), found / len(relevant), 1 / ranks[0] if ranks else 0))
                    print(case["id"], mode, "relevant ranks", ranks)
            print("Mode | Questions | Hit@6 | Recall@6 | MRR@6")
            for mode, rows in results.items():
                print(mode, len(rows), *(f"{statistics.mean(col):.4f}" for col in zip(*rows)), sep=" | ")
        finally:
            vs.client.close()
            _con.close()  # release SQLite before TemporaryDirectory cleanup on Windows


if __name__ == "__main__":
    main()
