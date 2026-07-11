import os
import chromadb
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="document_chunks"
)

def chunk_text(text, chunk_size=300):
    chunks=[]
    
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        
    return chunks

for filename in os.listdir("data"):

    filepath = os.path.join("data", filename)

    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
        
    chunks=chunk_text(text)
    
    for chunk_num, chunk in enumerate(chunks):
        
        embedding=embedding_model.encode(
            chunk
        ).tolist()

        collection.add(
            ids=[
                f"{filename}_chunk_{chunk_num}"
            ],
            documents=[chunk],
            embeddings=[embedding],
            
            metadatas=[
                {
                    "source":filename,
                    "chunk":chunk_num
                }
            ]
        )
        
print("Chunk indexing completed")