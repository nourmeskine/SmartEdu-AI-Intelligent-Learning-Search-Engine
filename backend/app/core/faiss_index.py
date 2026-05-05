#FAISS (index vectoriel)
import faiss
import numpy as np
import pickle

class FAISSIndex:

    def __init__(self, dimension=None):
        self.index = None
        self.metadata = []

    def add(self, embeddings, metadatas):
        self.index = faiss.IndexFlatL2(len(embeddings[0]))
        self.index.add(np.array(embeddings).astype("float32"))
        self.metadata = metadatas

    def search(self, query_embedding, k=5):

        distances, indices = self.index.search(
            np.array(query_embedding).astype("float32"),
            k
        )

        results = []

        for i, idx in enumerate(indices[0]):
            item = self.metadata[idx].copy()
            item["score"] = float(distances[0][i])
            results.append(item)

        return results

    # 🔥 SAVE / LOAD INDEX
    def save(self, path):
        faiss.write_index(self.index, path)

    def load(self, path):
        self.index = faiss.read_index(path)

    # 🔥 METADATA (IMPORTANT FIX)
    @staticmethod
    def save_metadata(metadata, path):
        with open(path, "wb") as f:
            pickle.dump(metadata, f)

    @staticmethod
    def load_metadata(path):
        with open(path, "rb") as f:
            return pickle.load(f)