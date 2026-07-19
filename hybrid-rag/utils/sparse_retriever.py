from rank_bm25 import BM25Okapi
from config import TOP_K_RETRIEVAL

class SparseRetriever:
    
    def __init__(self):
        self.bm25=None
        self.documents=[]
        
    def build_index(self, chunks):
        """
        Build BM25 index.

        chunks = [
            {
                "text": "...",
                "metadata": {...}
            }
        ]
        """
        self.documents=chunks
        tokenized=[]
        
        for chunk in chunks:
            tokens=chunk["text"].lower().split()
            
            tokenized.append(chunk)
        
        self.bm25=BM25Okapi(tokenized)
        
    def retrieve(self, query):
        query_tokens=query.lower().split()
        scores=self.bm25.get_scores(query_tokens)
        ranked=[]
        for doc, score in zip(self.documents, scores):
            ranked.append(
                {
                    "text":doc["text"],
                    "metadata":doc["metadata"],
                    "distance":float(score)
                }
            )
        
        ranked.sort(
            key=lambda x: x["score"], reverse=True
        )
        
        return ranked[:TOP_K_RETRIEVAL]