from sentence_transformers import CrossEncoder

from config import (RERANKER_MODEL, TOP_K_RERANK)

class Reranker:
    def __init__(self):
        print("Loading Cross Encoder")
        self.model=CrossEncoder(RERANKER_MODEL)
        print("Cross encoder loaded successfully")
        
    def rerank(self, query, retrieved_results):
        """
        retrieved_results =

        [
            {
                "text": "...",
                "metadata": {...},
                "score": ...
            }
        ]
        """
        if len(retrieved_results)==0:
            return []
        
        pairs=[]
        
        for item in retrieved_results:
            pairs.append(
                [
                    query,
                    item["text"]
                ]
            )
            
        scores=self.model.predict(pairs)
        reranked=[]
        
        for item, score in zip(retrieved_results, scores):
            new_item=item.copy()
            new_item["rerank_score"]=float(score)
            reranked.append(new_item)
            
        reranked.sort(key=lambda x:x["rerank_score"], reverse=True)
        
        return reranked
    
    def get_top_k(self, query, retrieved_results, top_k=TOP_K_RERANK):
        reranked=self.rerank(query, retrieved_results)
        
        return reranked[:top_k]