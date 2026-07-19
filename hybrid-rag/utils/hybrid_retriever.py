from utils.rrf import RRF

class HybridRetriever:
    
    def __init__(self, dense_retriever, sparse_retriever):
        self.dense=dense_retriever
        self.sparse=sparse_retriever
        self.rrf=RRF()
        
    def retrieve(self, question):
        dense_results=self.dense.retrieve(question)
        sparse_results=self.sparse.retrieve(question)
        
        fused=self.rrf.fuse(dense_results, sparse_results)
        return fused