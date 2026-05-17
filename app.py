
import os
import streamlit as st
from pydantic import BaseModel
from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from sentence_transformers import CrossEncoder
from langchain.text_splitter import MarkdownHeaderTextSplitter
import tiktoken
from duckduckgo_search import DDGS
from transformers import pipeline

# =========================
# CONFIG
# =========================
INDEX_NAME = "project-aegis-rag"
EMBED_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4o-mini"

openai_api_key = os.getenv("OPENAI_API_KEY", "")
api_key_huggingface = os.getenv("HUGGINGFACE_API_KEY", "")
pinecone_api_key = os.getenv("PINECONE_API_KEY", "")

client = OpenAI(api_key=openai_api_key)

pc = Pinecone(api_key=pinecone_api_key)

if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=3072,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)
reranker = CrossEncoder("BAAI/bge-reranker-base")

# =========================
# Pydantic Models
# =========================
class ChunkMetadata(BaseModel):
    document_id: str
    policy_category: str
    h1_header: str

class SearchResult(BaseModel):
    text: str
    score: float
    metadata: Dict

# =========================
# Chunking
# =========================
tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    return len(tokenizer.encode(text))

def semantic_chunk(text):
    headers = [("#", "Header 1"), ("##", "Header 2")]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    docs = splitter.split_text(text)

    chunks = []
    for d in docs:
        content = d.page_content
        if count_tokens(content) > 400:
            words = content.split()
            step = 320
            overlap = 40
            for i in range(0, len(words), step):
                piece = " ".join(words[max(0, i-overlap): i+step])
                chunks.append(piece)
        else:
            chunks.append(content)

    return chunks

# =========================
# Embedding
# =========================
def embed_text(text):
    return client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    ).data[0].embedding

# =========================
# HyDE Query Expansion
# =========================
def generate_hyde(query):
    try:
        completion = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Generate a hypothetical policy answer."},
                {"role": "user", "content": query}
            ]
        )
        return completion.choices[0].message.content
    except:
        if api_key_huggingface:
            pipe = pipeline("text-generation", model="google/flan-t5-base")
            return pipe(query, max_new_tokens=120)[0]["generated_text"]
        return query

# =========================
# Browser Search Fallback
# =========================
def browser_search(query):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=3):
            results.append(r["body"])
    return "\n".join(results)

# =========================
# Retrieve
# =========================
def retrieve(query):
    hyde = generate_hyde(query)
    query_embedding = embed_text(hyde)

    search = index.query(
        vector=query_embedding,
        top_k=10,
        include_metadata=True
    )

    docs = []
    for m in search["matches"]:
        docs.append({
            "text": m["metadata"].get("text", ""),
            "score": m["score"],
            "metadata": m["metadata"]
        })

    rerank_inputs = [[query, d["text"]] for d in docs]
    scores = reranker.predict(rerank_inputs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:5]

# =========================
# Generate Final Answer
# =========================
def answer_query(query):
    retrieved = retrieve(query)

    context = "\n\n".join([x[0]["text"] for x in retrieved])

    if not context.strip():
        context = browser_search(query)

    prompt = f"""
You are Project Aegis enterprise assistant.

Rules:
- Answer ONLY from context.
- If answer absent, say not found.
- Give concise factual answer.
- Mention policy source if possible.

Question:
{query}

Context:
{context}
"""

    completion = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": "You are a precise enterprise policy chatbot."},
            {"role": "user", "content": prompt}
        ]
    )

    return completion.choices[0].message.content

# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Project Aegis RAG", layout="wide")

st.title("🛡️ Project Aegis — Enterprise RAG Chatbot")

query = st.chat_input("Ask enterprise policy questions...")

if query:
    with st.chat_message("user"):
        st.write(query)

    response = answer_query(query)

    with st.chat_message("assistant"):
        st.write(response)
