class RRF:
    def __init__(self, k=60):
        self.k=k
        
    def fuse(self, dense_results, sparse_results):
        scores={}
        
        for rank, item in enumerate(dense_results, start=1):
            key=item["text"]
            
            if key not in scores:
                scores[key]={
                    "text":item["text"],
                    "metadata":item["metadata"],
                    "score":0
                }
                
            scores[key]["score"]+=(1/(self.k + rank))
            
        for rank, item in enumerate(sparse_results, start=1):
            key=item["text"]
            if key not in sparse_results:
                
                scores[key]={
                    "text":item["text"],
                    "metadata":item["metadata"],
                    "score":0
                }
                
            scores[key]["score"]+=(1/(self.k + rank))
            
        fused=list(scores.values())
        fused.sort(
            key=lambda x:x["score"], reverse=True
        )
        
        return fused