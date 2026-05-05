#PREPROCESSING (nettoyage texte)
import re


"""
     Nettoyage du texte
    
    - minuscules
    - suppression URLs
    - suppression caractères spéciaux
    - suppression espaces inutiles
    """


import re

def clean_text(text):

    text = text.lower()

    #  supprimer headers / table of content
    text = re.sub(r'\bpage\s*\d+\b', ' ', text)
    text = re.sub(r'\.{2,}', ' ', text)

    #  supprimer lignes bruitées (important)
    text = re.sub(r'\n+', ' ', text)

    #  enlever caractères spéciaux inutiles
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    #  supprimer espaces multiples
    text = re.sub(r'\s+', ' ', text)


    return text.strip()