import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
import chromadb
from config import GROQ_API_KEY, EMBEDDING_MODEL

GROQ_API_KEY = GROQ_API_KEY

st.title("PDF RAG")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL
    )
    
@st.cache_resource
def load_chroma():
    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = client.get_or_create_collection(
        name="pdf_documents"
    )

    return collection

embedding_model=load_embedding_model()
collection=load_chroma()

grop_client=Groq(
    api_key=GROQ_API_KEY
)

def extract_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    pages=[]
    for page_num, page in enumerate(reader.pages):
        text=page.extract_text()
        
        pages.append({
            "page":page_num+1,
            "text":text
        })
    return pages

def chunk_text(
    text,
    chunk_size=500,
    overlap=100
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += (
            chunk_size - overlap
        )

    return chunks

def index_pdf(text):
    chunks=chunk_text(text)
    
    embeddings=embedding_model.encode(
        chunks
    )
    
    try:
        existing=collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            
    except:
        pass
    
    for idx, chunk in enumerate(chunks):
        collection.add(
            ids=[f"chunk_{idx}"],
            documents=[chunk],
            embeddings=[embeddings[idx].tolist()],
            metadatas=[
                {
                    "chunk_number":idx
                }
            ]
        )
    return len(chunks)

def retrieve_chunks(question, top_k=3):
    
    query_embedding=(
        embedding_model.encode(question).tolist()
    )
    
    results=collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    return results

def generate_answer(question, retrieved_chunks):
    context="\n\n".join(retrieved_chunks)
    
    prompt = f"""
    You are a helpful assistant.

    Answer ONLY using the context below.

    If the answer is not available
    in the context, say:

    "I could not find that information."

    Context:
    {context}

    Question:
    {question}
    """
    
    response=(
        grop_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role":"user",
                    "content":prompt
                }
            ]
        )
    )
    
    return (
        response.choices[0].message.content
    )
    
st.set_page_config(
    page_title="PDF RAG",
    layout="wide"
)

st.title("📄 PDF RAG with Groq")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:
    text=extract_pdf_text(uploaded_file)
    
    chunk_count=index_pdf(text)
    
    st.success(
        f"PDF indexed successfully. "
        f"Created {chunk_count} chunks."
    )
    
    with st.expander(
        "View Extracted Text"
    ):
        st.write(text[:3000])

    question = st.text_input(
        "Ask a question"
    )
    
    if question:
        results=retrieve_chunks(
            question
        )
        
        retrieved_chunks=(results["documents"][0])
        st.subheader("Retrieved chunks")
        
        for idx, chunk in enumerate(retrieved_chunks):
            st.markdown(
                f"### Chunk {idx+1}"
            )
            st.write(chunk)
            
        answer=generate_answer(question, retrieved_chunks)
        st.subheader("Answer")
        st.write(answer)
    