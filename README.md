
# Project Aegis — Enterprise RAG Chatbot

## Features
- Pinecone vector DB
- OpenAI embeddings + GPT response generation
- HuggingFace fallback
- Browser search fallback
- Pydantic schema validation
- Markdown-aware semantic chunking
- Cross encoder reranking
- Streamlit chatbot UI

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Environment Variables

Set:
- OPENAI_API_KEY
- HUGGINGFACE_API_KEY
- PINECONE_API_KEY
