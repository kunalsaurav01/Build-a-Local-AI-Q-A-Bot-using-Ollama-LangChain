import streamlit as st
from ingest import load_pdf, load_txt, split_text_to_docs
# from embedding_store import create_vectorstore, load_vectorstore
from rag_bot import generate_answer
from embedding_store import create_vectorstore, load_vectorstore


st.title("Local AI Document Q&A Bot (Offline)")

uploaded_file = st.file_uploader("Upload PDF or Text file", type=["pdf", "txt", "md"])

if uploaded_file:
    # Save uploaded file locally
    with open(f"temp_doc.{uploaded_file.name.split('.')[-1]}", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load text from uploaded file
    if uploaded_file.name.endswith(".pdf"):
        text = load_pdf(f"temp_doc.pdf")
    else:
        text = load_txt(f"temp_doc.{uploaded_file.name.split('.')[-1]}")

    # Split into chunks & store embeddings
    docs = split_text_to_docs(text)
    st.write(f"Document loaded and split into {len(docs)} chunks.")

    st.write("Creating embeddings and storing vector data (may take some time)...")
    vectorstore = create_vectorstore(docs)

else:
    st.write("Please upload a document to start.")

if "vectorstore" not in st.session_state:
    try:
        st.session_state.vectorstore = load_vectorstore()
    except Exception:
        st.warning("No vector database found. Please upload and process a document first.")

query = st.text_input("Ask a question about the uploaded document:")

if st.button("Get Answer") and query:
    if "vectorstore" in st.session_state:
        answer, context = generate_answer(query, st.session_state.vectorstore.as_retriever())
        st.markdown("### Answer:")
        st.write(answer)
        st.markdown("### Cited Context:")
        st.write(context)
    else:
        st.error("Please upload a document and create vector database first.")
