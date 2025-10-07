import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
import tempfile
from transformers import pipeline

# -----------------------------
# Streamlit page config
# -----------------------------
st.set_page_config(page_title="Resume RAG Chatbot", page_icon="🤖", layout="wide")

st.title("🤖 Resume RAG Chatbot")
st.caption("Upload multiple resumes and ask questions about candidates")

# -----------------------------
# Initialize session state
# -----------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# -----------------------------
# Sidebar - Upload PDFs
# -----------------------------
with st.sidebar:
    st.header("📂 Upload Resume PDFs")
    uploaded_files = st.file_uploader(
        "Upload Resumes",
        type=["pdf"],
        accept_multiple_files=True
    )

# -----------------------------
# Process uploaded files
# -----------------------------
if st.button("Process Files"):
    if uploaded_files:
        all_docs = []
        for uploaded_file in uploaded_files:
            # Save each uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            all_docs.extend(docs)

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_docs)

        # Embed using HuggingFace embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)

        st.session_state.vectorstore = vectorstore
        st.success(f"✅ Processed {len(uploaded_files)} resumes successfully!")
    else:
        st.warning("Please upload at least one PDF first!")

# -----------------------------
# Main Chat Interface
# -----------------------------
if st.session_state.vectorstore:
    user_query = st.text_input("🔍 Ask about a candidate or skills:")

    if user_query:
        retriever = st.session_state.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        # Create local HuggingFace text generation pipeline
        # Using small GPT2 model (change to larger model if you have resources)
        pipe = pipeline(
            "text-generation",
            model="gpt2",
            tokenizer="gpt2",
            max_length=512,
            do_sample=True,
            temperature=0.7
        )
        llm = HuggingFacePipeline(pipeline=pipe)

        # Prompt template
        template = """You are an expert HR assistant.
The user has uploaded multiple resumes.
Answer the question based on the resume data.

Question: {question}
Context: {context}

Give relevant candidate names, skills, and summaries.
"""
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])

        # Build the retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": prompt}
        )

        with st.spinner("Searching resumes..."):
            response = qa_chain.run(user_query)

        st.markdown("### 🧾 Answer:")
        st.write(response)
else:
    st.info("👈 Upload resumes in the sidebar to get started.")
