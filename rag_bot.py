import requests
from langchain.prompts import PromptTemplate
from langchain.schema import Document

OLLAMA_API_URL = "http://localhost:11434/api"

def query_ollama(prompt, model="mistral"):
    """
    Query Ollama local running model via HTTP API.
    """
    response = requests.post(f"{OLLAMA_API_URL}/chat/completions", json={
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    })
    if response.status_code == 200:
        reply = response.json()
        return reply["choices"][0]["message"]["content"]
    else:
        return "Error: " + response.text

def generate_answer(user_question, retriever, model="mistral"):
    """
    Use the retriever to get relevant docs, then generate answer with Ollama model.
    """
    # Retrieve top 3 relevant documents/chunks
    docs = retriever.get_relevant_documents(user_question)  # List[Document]
    context = "\n\n".join([doc.page_content for doc in docs])

    # Template prompt combining context + question
    prompt = f"""
    Use the following context to answer the question.
    Context:
    {context}

    Question: {user_question}

    Answer:"""

    # Query Ollama model
    answer = query_ollama(prompt, model=model)
    return answer, context



from embedding_store import load_vectorstore

if __name__ == "__main__":
    vectorstore = load_vectorstore()
    user_question = "What is the main topic of the document?"
    answer, context = generate_answer(user_question, vectorstore.as_retriever())
    print("Answer:", answer)
    print("\nContext cited:\n", context)
