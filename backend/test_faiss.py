from app.utils.pdf_loader import load_all_pdfs
from app.utils.preprocessing import nettoyer_texte
from app.utils.chunking import chunk_text

from app.services.embedding import embed_texts
from app.core.faiss_index import FAISSIndex
from app.services.retrieval import retrieve

#  charger données
folder = "C:/Users/nourm/Downloads/pdf"
textes = load_all_pdfs(folder)

#  preprocessing + chunking
all_chunks = []

for texte in textes:
    texte_clean = nettoyer_texte(texte)
    chunks = chunk_text(texte_clean)
    all_chunks.extend(chunks)

#  embeddings
embeddings = embed_texts(all_chunks)

#  créer index FAISS
dimension = len(embeddings[0])
faiss_index = FAISSIndex(dimension)

#  ajouter données
faiss_index.add(embeddings, all_chunks)

#  TEST requête
query = "expliquer quantum model "

results = retrieve(query, faiss_index)

print("\n Résultats :\n")
for i, res in enumerate(results):
    print(f"{i+1}. {res[:200]}...\n")