# Offline Local Q&A Bot using Ollama + LangChain

## Setup
1. Install Ollama, Python 3.9+, and run `pip install -r requirements.txt`.
2. Run `ollama pull mistral` (or llama3/gemma).
3. Start Streamlit: `streamlit run app.py`
4. Upload docs and ask questions!

## Features
- Completely offline local RAG assistant
- PDF/text ingestion, citation of sources
- Model switching, chat memory (optional)

## Sample queries
- "What is the main finding of this report?"
- "Summarize section 2."
