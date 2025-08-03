from pypdf import PdfReader

def load_pdf(file_path):
    """
    Read all text from a PDF file and return as a single string.
    """
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def load_txt(file_path):
    """
    Read all text from a txt/md file and return as a string.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text



from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

def split_text_to_docs(text, chunk_size=1000, chunk_overlap=200):
    """
    Split a long text into smaller chunks wrapped as LangChain Document objects.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_text(text)
    
    # Wrap chunks in Document format (LangChain)
    docs = [Document(page_content=chunk) for chunk in chunks]
    return docs



if __name__ == "__main__":
    text = load_pdf("sample_docs/doc1.pdf")  # or load_txt("sample_docs/doc2.txt")
    docs = split_text_to_docs(text)
    print(f"Document split into {len(docs)} chunks")
    print("First chunk:")
    print(docs[0].page_content[:500])  # print first 500 characters
