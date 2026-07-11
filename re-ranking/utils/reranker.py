from sentence_transformers import CrossEncoder
from config import (RERANKER_MODEL, TOP_K_RERANK)

class Reranker:
    
    def __init__(self):
        print("loading cross encoder....")
        
        self.model=CrossEncoder(
            RERANKER_MODEL
        )    
        print("Cross encoder loaded")
        
    def rerank(self, query, chunks):
        pairs=[
            [query, chunk] for chunk in chunks
        ]
        
        scores=self.model.predict(pairs)
        ranked=[]
        
        for chunk, score in zip(chunks, scores):
            ranked.append(
                {
                    "chunk":chunk,
                    "score":float(score)
                }
            )
            
        ranked.sort(
            key=lambda x:x["score"],
            reverse=True
        )
        return ranked
    
    def get_top_k(self, query, chunks):
        ranked=self.rerank(query, chunks)
        return ranked[:TOP_K_RERANK]