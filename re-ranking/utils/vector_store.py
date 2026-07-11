import chromadb

from config import (
    CHROMA_PATH,
    COLLECTION_NAME
)

class VectorStore:
    
    def __init__(self, embedder):
        self.embedder=embedder
        self.client=chromadb.PersistentClient(
            path=CHROMA_PATH
        )
        self.collection=self.client.get_or_create_collection(
            name=COLLECTION_NAME
        )
        
    def clear(self):
        try:
            existing=self.collection.get()
            
            if existing["ids"]:
                self.collection.delete(
                    ids=existing["ids"]
                )
            
        except:
            pass
        
    def index(self, chunks):
        self.clear()
        
        texts=[
            chunk["text"]
            for chunk in chunks
        ]
        
        embeddings=self.embedder.embed_batch(
            texts
        )
        
        for idx, chunk in enumerate(chunks):
            self.collection.add(
                ids=[
                    f"chunk+{idx}"
                ],
                
                documents=[
                    chunk["text"]
                ],
                
                embeddings=[
                    embeddings[idx]
                ],
                
                metadatas=[
                    chunk["metadata"]
                ]
            )
    
    def search(self, query_embedding, top_k):
        return self.collection.query(
            query_embeddings=[
                query_embedding
            ],
            n_results=top_k
        )