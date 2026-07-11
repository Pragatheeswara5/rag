from groq import Groq
import chromadb
from sentence_transformers import SentenceTransformer
from config import GROQ_API_KEY, EMBEDDING_MODEL


# -----------------------
# Embeddings
# -----------------------

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

# -----------------------
# Chroma
# -----------------------

db = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = db.get_collection(
    name="document_chunks"
)

# -----------------------
# Groq
# -----------------------

client = Groq(
    api_key=GROQ_API_KEY
)

while True:

    query = input("\nQuestion: ")

    if query.lower() == "exit":
        break

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = "\n\n".join(
        results["documents"][0]
    )
    
    print(results["metadatas"][0])

    prompt = f"""
Answer ONLY using the context.

Context:
{context}

Question:
{query}

If the answer is not in the context,
say:
'I could not find that information.'
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    print("\nAnswer:")
    print(answer)