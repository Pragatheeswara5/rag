from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

class Embedder:
    
    def __init__(self):
        print("Loading Embedding Model....")
        
        self.model=SentenceTransformer(
            EMBEDDING_MODEL
        )
        
        print("Embedding model loaded")
        
    def embed(self, text):
        return self.model.encode(
            text
        ).tolist()
        
    def embed_batch(self, texts):
        return self.model.encode(
            texts
        ).tolist()