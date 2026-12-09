"""Retrieval over past resolved tickets.

- Only APPROVED replies are indexed: rejected ones (wrong facts, rude, over-promising)
  never reach the prompt.
- One index per intent, so a return ticket only ever sees return examples.
- Embeddings: BAAI/bge-small-en-v1.5 via fastembed (local ONNX, no API tokens).
- Index: FAISS inner product on normalized vectors (= cosine). Flat by default;
  HNSW for the large-scale benchmark.
- The index is built once and cached next to the data.
"""

import json
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA_DIR / "index"
MODEL = "BAAI/bge-small-en-v1.5"
NEAR_DUPLICATE = 0.98  # cosine above this: same example twice, keep one


@lru_cache
def embedder() -> TextEmbedding:
    return TextEmbedding(MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vecs = np.array(list(embedder().embed(texts)), dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


class Retriever:
    def __init__(self, history_file: str = "history.json", kind: str = "flat"):
        self.records: dict[str, list[dict]] = {}
        self.indexes: dict[str, faiss.Index] = {}
        self.vectors: dict[str, np.ndarray] = {}
        history = json.loads((DATA_DIR / history_file).read_text())
        approved = [r for r in history if r["status"] == "approved"]
        CACHE_DIR.mkdir(exist_ok=True)
        stem = f"{Path(history_file).stem}_{kind}"
        for intent in sorted({r["intent"] for r in approved}):
            recs = [r for r in approved if r["intent"] == intent]
            vec_path = CACHE_DIR / f"{stem}_{intent}.npy"
            if vec_path.exists() and np.load(vec_path, mmap_mode="r").shape[0] == len(recs):
                vecs = np.load(vec_path)
            else:
                vecs = embed([r["text"] for r in recs])
                np.save(vec_path, vecs)
            index = faiss.IndexHNSWFlat(vecs.shape[1], 32, faiss.METRIC_INNER_PRODUCT) \
                if kind == "hnsw" else faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            self.records[intent], self.indexes[intent], self.vectors[intent] = recs, index, vecs

    def search(self, text: str, intent: str, k: int = 3) -> tuple[list[dict], float]:
        """Top-k approved examples for this intent, near-duplicates removed. Returns (examples, ms)."""
        if intent not in self.indexes:
            return [], 0.0
        start = time.perf_counter()
        query = embed([text])
        scores, ids = self.indexes[intent].search(query, k * 3)
        picked: list[int] = []
        for i in ids[0]:
            if i < 0:
                continue
            vecs = self.vectors[intent]
            # skip near-duplicates of an example we already picked: they add tokens, not information
            if any(float(vecs[i] @ vecs[j]) > NEAR_DUPLICATE for j in picked):
                continue
            picked.append(int(i))
            if len(picked) == k:
                break
        examples = [self.records[intent][i] | {"score": float(scores[0][list(ids[0]).index(i)])}
                    for i in picked]
        return examples, (time.perf_counter() - start) * 1000


@lru_cache
def default_retriever() -> Retriever:
    return Retriever()
