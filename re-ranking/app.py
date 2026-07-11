from utils.chunker import Chunker
from utils.embedder import Embedder
from utils.llm import LLM
from utils.pdf_loader import PDFLoader
from utils.reranker import Reranker
from utils.retriever import Retriever
from utils.vector_store import VectorStore
import streamlit as st

st.set_page_config(
    page_title="PDF RAG with Reranking",
    layout="wide"
)

st.title("RAG Reranking")

pdf_loader=PDFLoader()
chunker=Chunker()
embedder=Embedder()
vector_store=VectorStore(embedder)

retriever=Retriever(
    vector_store,
    embedder
)

reranker=Reranker()

llm=LLM()

uploaded_pdf=st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_pdf:
    with st.spinner("Reading PDF...."):
        pages=pdf_loader.load(uploaded_pdf)
        
    chunks=chunker.chunk_pages(pages)
    vector_store.index(chunks)
    st.success(
        f"Indexed {len(chunks)} chunks."
    )
    st.divider()
    
    question=st.text_input(
        "Ask a question"
    )
    
    if question:
        st.subheader("Step 1:Retrieval")
        retrieved=retriever.retrieve(
            question
        )
        
        for i, item in enumerate(retrieved):
            with st.expander(
                f"Retrieved chunk {i+1}"
            ):
                st.write(item["text"])
                st.write(item["metadata"])
                
        st.divider()
        st.subheader("Step 2:Reranking")
        
        reranked=reranker.get_top_k(
            question,
            [x["text"] for x in retrieved]
        )
        
        for i, item in enumerate(reranked):
            with st.expander(
                f"Rank {i+1}"
            ):
                st.metric(
                    "Score",
                    round(item["score"], 3)
                )
                
                st.write(item["chunk"])
                
        context="\n\n".join(
            [
                x["chunk"] for x in reranked
            ]
        )
        
        st.divider()
        st.subheader("Step 3:LLM Answer")
        answer=llm.generate(
            question,
            context
        )
        
        st.success(answer)
