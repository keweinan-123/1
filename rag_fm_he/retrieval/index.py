try:
    import faiss
except Exception:
    faiss = None
import numpy as np
from typing import List, Tuple, Dict
import os
import json


class ImageRetrievalIndex:
    def __init__(self, dim: int):
        self.dim = dim
        if faiss is not None:
            self.index = faiss.IndexFlatIP(dim)
        else:
            # fallback: simple numpy store
            self.index = None
        self.ids: List[str] = []

    def add(self, embeddings: np.ndarray, ids: List[str]):
        # embeddings shape: [N, dim]
        assert embeddings.shape[1] == self.dim, "Embedding dim mismatch"
        if self.index is not None:
            self.index.add(embeddings.astype(np.float32))
        else:
            # fallback: append to simple list
            if not hasattr(self, "embs"):
                self.embs = embeddings.astype(np.float32)
            else:
                self.embs = np.concatenate([self.embs, embeddings.astype(np.float32)], axis=0)
        self.ids.extend(ids)

    def search(self, query: np.ndarray, k: int = 5) -> Tuple[np.ndarray, List[str]]:
        # query shape: [1, dim] or [Nq, dim]
        query = query.astype(np.float32)
        if self.index is not None:
            D, I = self.index.search(query, k)
        else:
            # fallback brute force similarity
            q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-12)
            embs = self.embs / (np.linalg.norm(self.embs, axis=1, keepdims=True) + 1e-12)
            sims = q @ embs.T
            I = np.argsort(-sims, axis=1)[:, :k]
            D = -np.sort(-sims, axis=1)[:, :k]
        # convert ids
        results = []
        for row in I:
            results.append([self.ids[int(i)] if i >= 0 and i < len(self.ids) else None for i in row])
        return D, results

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, path)
        else:
            # save simple numpy embeddings
            np.save(path + ".embs.npy", getattr(self, "embs", np.array([])))
        with open(path + ".ids.json", "w") as f:
            json.dump(self.ids, f)

    def load(self, path: str):
        if faiss is not None:
            self.index = faiss.read_index(path)
        else:
            # load fallback np-based
            self.index = None
            self.embs = np.load(path + ".embs.npy")
        with open(path + ".ids.json", "r") as f:
            self.ids = json.load(f)


if __name__ == "__main__":
    import numpy as np

    idx = ImageRetrievalIndex(dim=768)
    data = np.random.randn(10, 768).astype(np.float32)
    ids = [f"sample_{i}" for i in range(10)]
    idx.add(data, ids)
    D, res = idx.search(np.random.randn(1, 768).astype(np.float32), k=3)
    print(D.shape, res)