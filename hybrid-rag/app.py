import streamlit as st

from utils.pdf_loader import PDFLoader
from utils.chunker import Chunker
from utils.embedder import Embedder
from utils.vector_store import VectorStore
from utils.dense_retriever import DenseRetriever
from utils.sparse_retriever import SparseRetriever
from utils.hybrid_retriever import HybridRetriever
from utils.reranker import Reranker
from utils.llm import LLM

st.set_page_config(
    page_title="Production PDF RAG",
    layout="wide"
)

st.title("📄 Production PDF RAG")

pdf_loader=PDFLoader()
chunker=Chunker()
embedder=Embedder()
vector_store=VectorStore(embedder)
dense=DenseRetriever(vector_store, embedder)
sparse=SparseRetriever()
hybrid=HybridRetriever(dense, sparse)
reranker=Reranker()
llm=LLM()

uploaded_pdf = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_pdf:
    pages=pdf_loader.load(uploaded_pdf)
    
    chunks=chunker.chunk_pages(pages)
    vector_store.index(chunks)
    sparse.build_index(chunks)
    
    st.success(f"{len(chunks)} chunks indexed")
    
    question=st.text_input("Ask a question")
    
    if question:
        hybrid_results=hybrid.retrieve(question)
        
        st.subheader("Hybrid Retrieval Results")
        
        for i, item in enumerate(hybrid_results):
            with st.expander(f"Hybrid Results {i+1}"):
                st.write(item["text"])
                st.write(item["metadata"])
                st.write(f"RRF Score : {item['score']:.5f}")
            
        reranked=reranker.get_top_k(question, hybrid_results)
        st.subheader("After reranking")
        
        for i, item in enumerate(reranked):
            with st.expander(f"Rank {i+1}"):
                st.write(item["text"])
                st.write(item["metadata"])
                st.write(f"Cross encoder score : {item['rerank_score']:.4f}")
                
        context="\n\n".join(
            [
                item["text"]
                for item in reranked
            ]
        )
        answer=llm.generate(question, context)
        st.subheader("Answer")
        st.success(answer)