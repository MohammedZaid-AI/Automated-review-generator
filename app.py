import streamlit as st
from utils import load_pdfs, split_text
from prompts import LITERATURE_REVIEW_PROMPT

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

st.set_page_config(page_title="Literature Review Generator", layout="wide")

st.title("📚 Automated Literature Review Generator")

# Upload PDFs
uploaded_files = st.file_uploader(
    "Upload Research Papers (PDF)", 
    type=["pdf"], 
    accept_multiple_files=True
)
st.caption("Only `.pdf` files are supported right now. `.docx` files will not be processed.")

query = st.text_input("Enter your research topic").strip()

if st.button("Generate Review"):

    if not uploaded_files:
        st.warning("Please upload at least one `.pdf` file. The current app does not support `.docx` uploads.")
        st.stop()

    if not query:
        st.warning("Please enter a research topic.")
        st.stop()

    with st.spinner("Processing..."):

        # 1. Load PDFs
        raw_text = load_pdfs(uploaded_files)

        # 2. Split text
        chunks = split_text(raw_text)

        # 3. Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # 4. Vector Store
        vectorstore = FAISS.from_texts(chunks, embeddings)

        retriever = vectorstore.as_retriever()

        # 5. LLM
        llm = ChatOllama(model="mistral")

        # 6. Prompt
        prompt = ChatPromptTemplate.from_template(LITERATURE_REVIEW_PROMPT)

        # 7. Chains
        doc_chain = create_stuff_documents_chain(llm, prompt)
        retrieval_chain = create_retrieval_chain(retriever, doc_chain)

        # 8. Generate Review
        result = retrieval_chain.invoke({"input": query})

        st.subheader("📄 Literature Review")
        st.write(result["answer"])
