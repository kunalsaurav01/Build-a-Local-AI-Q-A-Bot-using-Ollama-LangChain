# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import Chroma

# def create_vectorstore(docs, persist_directory="chroma_db"):
#     """
#     Given a list of LangChain Document objects, generate embeddings and store them in ChromaDB.
#     """
#     embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     vectorstore = Chroma.from_documents(docs, embedding_model, persist_directory=persist_directory)
#     vectorstore.persist()  # save to disk
#     return vectorstore

# def load_vectorstore(persist_directory="chroma_db"):
#     """
#     Load persisted vectorstore from disk.
#     """
#     embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding_model)
#     return vectorstore


# embedding_store.py

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def create_vectorstore(docs, persist_directory="chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(docs, embedding_model, persist_directory=persist_directory)
    vectorstore.persist()
    return vectorstore

def load_vectorstore(persist_directory="chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding_model)
    return vectorstore
