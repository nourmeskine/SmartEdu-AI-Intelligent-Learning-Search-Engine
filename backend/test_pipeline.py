from app.core.faiss_index import FAISSIndex
from app.services.retrieval import retrieve
from app.services.embedding import embed_texts
from app.services.reranker import rerank_results
from app.services.llm import generate_answer


# =====================
# LOAD FAISS
# =====================
dim = 768
index = FAISSIndex(dim)

index.load("storage/faiss.index")
index.metadata = FAISSIndex.load_metadata("storage/meta.pkl")

print("RAG LOADED")


# =====================
# TEST QUERY
# =====================
query = "explain machine learning"


# 1. RETRIEVE
results = retrieve(query, index)


# 2. QUERY EMBEDDING
query_emb = embed_texts([query])[0]


# 3. RERANK
final_results = rerank_results(query_emb, results, top_n=3)


# =====================
# PRINT RESULTS
# =====================
print("\nFINAL RESULTS AFTER RERANK:\n")

for i, r in enumerate(final_results):
    print(f"---- RESULT {i+1} ----")
    print("TEXT:", r["text"][:200])
    print("DOMAIN:", r["domain"])




    
# =====================
# LLM STEP
# =====================
answer = generate_answer(query, final_results)

print("\n====================")
print("FINAL ANSWER (LLM)")
print("====================\n")

print(answer)