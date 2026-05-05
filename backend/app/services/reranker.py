import numpy as np
import torch
import torch.nn as nn

# =====================
# DEVICE
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================
# MODEL ARCHITECTURE
# =====================
class RerankerNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3072, 512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# =====================
# FEATURE BUILDING
# =====================
def build_rerank_vector(q_emb, d_emb):
    return np.concatenate([
        q_emb,
        d_emb,
        np.abs(q_emb - d_emb),
        q_emb * d_emb
    ])


# =====================
# LOAD MODEL (ONCE)
# =====================
reranker = RerankerNN().to(device)
reranker.load_state_dict(
    torch.load("best_reranker (1).pth", map_location=device)
)
reranker.eval()

print(" Reranker loaded")


# =====================
# MAIN FUNCTION
# =====================
def rerank_results(query_emb, results, top_n=5):

    scored_results = []

    for r in results:

        doc_emb = r["embedding"]

        vec = build_rerank_vector(query_emb, doc_emb)

        x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            score = torch.sigmoid(reranker(x)).item()

        scored_results.append((score, r))

    scored_results.sort(key=lambda x: x[0], reverse=True)

    return [r for _, r in scored_results[:top_n]]