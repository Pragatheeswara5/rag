from config import TOP_K_RETRIEVAL

class Retriever:
    
    def __init__(self, vector_store, embedder):
        self.vector_store=vector_store
        self.embedder=embedder
        
    
    def retrieve(self, question):
        query_embedding=self.embedder.embed(
            question
        )
        
        results=self.vector_store.search(
            query_embedding, TOP_K_RETRIEVAL
        )
        
        retrieved=[]
        documents=results["documents"][0]
        metadatas=results["metadatas"][0]
        distances=results["distances"][0]
        
        for doc, meta, score in zip(documents, metadatas, distances):
            retrieved.append({
                "text":doc,
                "metadata":meta,
                "distance":score
            })
            
        return retrieved