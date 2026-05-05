# Routes API (première API)

from fastapi import APIRouter

router = APIRouter()

# 👉 endpoint principal (plus tard : RAG ici)
@router.post("/ask")
def poser_question(question: str):
    """
    Endpoint pour recevoir une question utilisateur
    (on branchera le RAG plus tard)
    """

    return {
        "question_recue": question,
        "reponse": "⚠️ RAG pas encore implémenté (étape suivante)"
    }
