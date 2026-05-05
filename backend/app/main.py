#Création du serveur principal

from fastapi import FastAPI
from app.routes import query

#  création de l'application FastAPI
app = FastAPI(
    title="Agent IA Pédagogique",
    description="Backend RAG + IA pour assistant pédagogique",
    version="1.0"
)

#  inclure les routes (API)
app.include_router(query.router)

#  route test pour vérifier que le serveur fonctionne
@app.get("/")
def home():
    return {"message": "Backend IA est en marche "}

#  endpoint santé du système
@app.get("/health")
def health_check():
    return {"status": "OK", "system": "RAG Agent IA"}