# Project Aegis - Enterprise RAG Chatbot

Project Aegis is a Streamlit chatbot for high-recall retrieval over corporate policy documents.
It follows the project guidelines from the supplied policy bundle:

- Markdown-aware semantic chunking by `#`, `##`, and `###` headers
- Markdown table preservation, with row-wise table splitting only when a table is too large
- 10-15% overlap between sequential chunks
- Pydantic models for settings, metadata, chunks, query plans, retrieval candidates, citations, and answers
- Dense embeddings into Pinecone with metadata filtering
- Query routing, multi-query expansion, and HyDE
- Latest-effective-date post-filtering
- Cross-encoder reranking before final answer generation
- Chatbot UI using `st.chat_input` and `st.chat_message`

## API keys

Keys are read from environment variables or Colab secrets. They are not shown in the Streamlit UI.

Required:

```bash
PINECONE_API_KEY=...
OPENAI_API_KEY=...
```

Fallback:

```bash
HUGGINGFACE_API_KEY=...
```

The code also accepts the project variable names:

```bash
pinecone_api_key=...
openai_api_key=...
api_key_huggingface=...
```

OpenAI is the primary model provider. Hugging Face is used as fallback when OpenAI is unavailable or when no OpenAI key is configured.

## Run the Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use the sidebar button once to build or refresh the Pinecone index from the local `data/` policy folder. If the index is empty, the app also attempts to ingest automatically before answering.

## Colab notebook

Use `Project_Aegis_RAG_Colab_Fixed.ipynb` for a separate Colab workflow. It loads secrets from Colab userdata, imports the same RAG code from `app.py`, indexes the local `data/` folder, and provides notebook chatbot cells.

## Notes on accuracy

The app is designed for precise, source-grounded answers and strong recall over the provided policy documents. It refuses to answer when relevant context is not retrieved, and it cites the policy chunks used for each response.
