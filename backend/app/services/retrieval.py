from app.services.embedding import embed_texts
from app.models.clustering import ClusterModel
import numpy as np

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def retrieve(query, faiss_index, k=30):

    #  1. embedding query
    query_embedding = embed_texts([query])

    #  2. FAISS search
    results = faiss_index.search(query_embedding, k)

    if len(results) == 0:
        return []

    #  3. embeddings des résultats
    result_texts = [r["text"] for r in results]
    result_embeddings = embed_texts(result_texts)

    #  4. clustering
    n_clusters = 5
    cluster_model = ClusterModel(n_clusters=n_clusters)

    labels = cluster_model.fit(result_embeddings)

    #  5. regroupement par cluster
    clustered = {}
    for i, label in enumerate(labels):
        clustered.setdefault(label, []).append((results[i], result_embeddings[i]))

    #  6. sélection du meilleur doc par cluster (HYBRID SCORE)
    final_results = []

    α = 0.7
    β = 0.3

    for cluster_id, items in clustered.items():

        scored_docs = []

        cluster_vectors = [emb for _, emb in items]
        cluster_center = np.mean(cluster_vectors, axis=0)

        for doc, emb in items:

            sim_query = cosine_sim(query_embedding, emb)
            sim_cluster = cosine_sim(emb, cluster_center)

            score = α * sim_query + β * sim_cluster

            scored_docs.append((score, doc))

    #  trier par score décroissant
        scored_docs.sort(reverse=True, key=lambda x: x[0])

    #  prendre top 2
        for i in range(min(2, len(scored_docs))):
            final_results.append({
                    "text": doc["text"],
                    "domain": doc["domain"],
                    "embedding": emb
})

    return final_results

#Le NN sert à mesurer la similarité entre la question et chaque document
#ce n’est PAS un classificateur multi-classes classique
#c’est un modèle de scoring binaire (similarité)
#Le rapport parle de :probabilité de similarité  donc forcément :   label = 1 (pertinent) label = 0 (non pertinent) donc entraînement supervisé implicite