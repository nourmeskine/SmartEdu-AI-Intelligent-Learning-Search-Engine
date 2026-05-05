#EMBEDDINGS
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

def embed_texts(texts):
    return model.encode(texts, show_progress_bar=False)