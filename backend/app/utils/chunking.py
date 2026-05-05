#CHUNKING (paragraphes intelligents)

"""
     Découper le texte en chunks
    
    Args:
        texte (str)
        chunk_size (int): nombre de mots par chunk
        
    Returns:
        list: liste de chunks
    """

    
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)

    return chunks