from app.utils.pdf_loader import load_all_pdfs
from app.utils.preprocessing import clean_text
from app.utils.chunking import chunk_text
from app.services.embedding import embed_texts
from app.core.faiss_index import FAISSIndex

import os

folder = "C:/Users/nourm/OneDrive/Documents/projet plantes/Agent IA (assistant pédagogique)/data"

# =========================
# 1. LOAD PDF
# =========================

texts, paths = load_all_pdfs(folder)

all_chunks = []
all_metadata = []

print(f" PDFs loaded: {len(texts)}")

# =========================
# 2. PREPROCESS + CHUNK
# =========================

for text, path in zip(texts, paths):

    clean = clean_text(text)

    if not clean.strip():
        continue

    chunks = chunk_text(clean)

    domain = os.path.basename(os.path.dirname(path))  # ✔ FIX

    for i, chunk in enumerate(chunks):

        if not chunk.strip() or len(chunk.split()) < 20:
            continue

        all_chunks.append(chunk)

        all_metadata.append({
            "text": chunk,
            "pdf": os.path.basename(path),
            "domain": domain,
            "chunk_id": i
        })

print(f" Total chunks: {len(all_chunks)}")

# =========================
# 3. EMBEDDINGS
# =========================

embeddings = embed_texts(all_chunks)

print(f" Embeddings: {len(embeddings)}")

#  safety check
if len(embeddings) == 0:
    raise ValueError(" No embeddings generated")

assert len(all_chunks) == len(all_metadata)

# =========================
# 4. FAISS INDEX
# =========================

dim = len(embeddings[0])
index = FAISSIndex(dim)

index.add(embeddings, all_metadata)

print(" FAISS indexing done")

# =========================
# 5. SAVE STORAGE
# =========================

os.makedirs("storage", exist_ok=True)

index.save("storage/faiss.index")
FAISSIndex.save_metadata(all_metadata, "storage/meta.pkl")

print(" Saved successfully")
print(" storage/faiss.index created")
print(" storage/meta.pkl created")
print(f" Final chunks stored: {len(all_metadata)}")
print(" BUILD COMPLETE")