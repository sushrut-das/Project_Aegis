import hashlib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, Field

try:
    import streamlit as st
except ModuleNotFoundError:
    st = None

try:
    from openai import OpenAI
except ModuleNotFoundError:
    OpenAI = None

try:
    from pinecone import Pinecone, ServerlessSpec
except ModuleNotFoundError:
    Pinecone = None
    ServerlessSpec = None


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"


def _secret(name: str, fallback: str = "") -> str:
    """Read secrets without ever asking for or rendering keys in the UI."""
    return (
        os.getenv(name)
        or os.getenv(name.upper())
        or os.getenv(name.lower())
        or fallback
    ).strip()


def _model_dump(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _model_copy(model: BaseModel, update: Dict[str, Any]) -> BaseModel:
    if hasattr(model, "model_copy"):
        return model.model_copy(update=update)
    return model.copy(update=update)


def _utcish_date(value: str) -> str:
    value = value.strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return value


class AppSettings(BaseModel):
    openai_api_key: str = Field(default_factory=lambda: _secret("openai_api_key"))
    api_key_huggingface: str = Field(default_factory=lambda: _secret("api_key_huggingface") or _secret("huggingface_api_key") or _secret("hf_token"))
    pinecone_api_key: str = Field(default_factory=lambda: _secret("pinecone_api_key"))
    pinecone_cloud: str = Field(default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws"))
    pinecone_region: str = Field(default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1"))
    index_name: str = Field(default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "project-aegis-rag"))
    namespace: str = Field(default_factory=lambda: os.getenv("PINECONE_NAMESPACE", "policies"))
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("PROJECT_AEGIS_DATA_DIR", str(DEFAULT_DATA_DIR))))
    openai_embedding_model: str = Field(default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"))
    openai_chat_model: str = Field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    hf_embedding_model: str = Field(default_factory=lambda: os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"))
    hf_chat_model: str = Field(default_factory=lambda: os.getenv("HF_CHAT_MODEL", "HuggingFaceH4/zephyr-7b-beta"))
    chunk_token_limit: int = Field(default_factory=lambda: int(os.getenv("CHUNK_TOKEN_LIMIT", "450")))
    chunk_overlap_tokens: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_TOKENS", "60")))
    retrieval_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "25")))
    final_context_chunks: int = Field(default_factory=lambda: int(os.getenv("FINAL_CONTEXT_CHUNKS", "5")))


class DocumentMetadata(BaseModel):
    document_id: str
    policy_category: str
    policy_owner: str = ""
    effective_date: str = ""
    last_revised: str = ""
    applies_to: str = ""
    h1_header: str = ""
    source_file: str = ""


class ChunkMetadata(DocumentMetadata):
    h2_header: str = ""
    h3_header: str = ""
    chunk_index: int


class PolicyChunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class QueryPlan(BaseModel):
    original_query: str
    category_filter: Optional[str] = None
    expansions: List[str] = Field(default_factory=list)
    hyde_answer: str = ""


class RetrievalCandidate(BaseModel):
    chunk_id: str
    text: str
    vector_score: float = 0.0
    rerank_score: float = 0.0
    metadata: ChunkMetadata


class AnswerCitation(BaseModel):
    citation_id: int
    document_id: str
    policy_category: str
    section: str
    effective_date: str
    source_file: str


class ChatAnswer(BaseModel):
    answer: str
    citations: List[AnswerCitation] = Field(default_factory=list)
    retrieval_count: int = 0
    used_fallback: str = ""


def count_tokens(text: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, int(len(text.split()) * 1.3))


def _token_tail(text: str, max_tokens: int) -> str:
    words = text.split()
    if len(words) <= max_tokens:
        return text
    return " ".join(words[-max_tokens:])


def split_long_text(text: str, token_limit: int, overlap_tokens: int) -> List[str]:
    words = text.split()
    if count_tokens(text) <= token_limit:
        return [text.strip()] if text.strip() else []

    approx_words = max(80, int(token_limit / 1.3))
    overlap_words = max(10, int(overlap_tokens / 1.3))
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + approx_words)
        chunks.append(" ".join(words[start:end]).strip())
        if end == len(words):
            break
        start = max(end - overlap_words, start + 1)
    return [chunk for chunk in chunks if chunk]


def _is_table_line(line: str) -> bool:
    return line.strip().startswith("|") and line.strip().endswith("|")


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", stripped))


def extract_markdown_tables(lines: List[str]) -> List[Tuple[str, str]]:
    blocks: List[Tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_table_line(line) and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and _is_table_line(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("table", "\n".join(table_lines)))
            continue

        paragraph = [line]
        i += 1
        while i < len(lines):
            if _is_table_line(lines[i]) and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
                break
            paragraph.append(lines[i])
            i += 1
        text = "\n".join(paragraph).strip()
        if text:
            blocks.append(("text", text))
    return blocks


def split_table(table: str, token_limit: int) -> List[str]:
    lines = [line for line in table.splitlines() if line.strip()]
    if count_tokens(table) <= token_limit or len(lines) <= 3:
        return [table]

    header = lines[:2]
    rows = lines[2:]
    chunks = []
    current = header[:]
    for row in rows:
        candidate = "\n".join(current + [row])
        if count_tokens(candidate) > token_limit and len(current) > 2:
            chunks.append("\n".join(current))
            current = header[:] + [row]
        else:
            current.append(row)
    if len(current) > 2:
        chunks.append("\n".join(current))
    return chunks


def chunk_section(
    header_prefix: str,
    body: str,
    token_limit: int,
    overlap_tokens: int,
) -> List[str]:
    blocks = extract_markdown_tables(body.splitlines())
    chunks: List[str] = []
    current = header_prefix.strip()

    for block_type, block_text in blocks:
        pieces = split_table(block_text, token_limit) if block_type == "table" else split_long_text(block_text, token_limit, overlap_tokens)
        for piece in pieces:
            candidate = f"{current}\n\n{piece}".strip() if current else piece
            if current and count_tokens(candidate) <= token_limit:
                current = candidate
                continue

            if current and current != header_prefix.strip():
                chunks.append(current.strip())
                overlap = _token_tail(current, overlap_tokens)
                current = f"{header_prefix.strip()}\n\nContext overlap: {overlap}\n\n{piece}".strip()
            else:
                current = f"{header_prefix.strip()}\n\n{piece}".strip() if header_prefix.strip() else piece

            if count_tokens(current) > token_limit and block_type != "table":
                chunks.extend(split_long_text(current, token_limit, overlap_tokens))
                current = header_prefix.strip()

    if current and current != header_prefix.strip():
        chunks.append(current.strip())
    return chunks


def infer_policy_category(h1_header: str, source_path: Path) -> str:
    parent = source_path.parent.name.lower()
    header = h1_header.lower()
    if "travel" in parent or "travel" in header or "mileage" in header or "fuel" in header:
        return "Travel"
    if "security" in parent or "security" in header or "privacy" in header:
        return "Security"
    if "training" in parent or "learning" in header or "tuition" in header:
        return "Learning"
    if "work policies" in parent or "human resources" in header or header.startswith("hr "):
        return "HR"
    return source_path.parent.name.title()


def extract_document_metadata(path: Path, text: str) -> DocumentMetadata:
    def find(pattern: str) -> str:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        return match.group(1).strip() if match else ""

    h1 = find(r"^#\s+(.+)$")
    document_id = find(r"\*\*Document ID:\*\*\s*(.+)$") or hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    effective_date = _utcish_date(find(r"\*\*Effective Date:\*\*\s*(.+)$"))
    last_revised = _utcish_date(find(r"\*\*Last Revised:\*\*\s*(.+)$"))
    owner = find(r"\*\*Policy Owner:\*\*\s*(.+)$")
    applies_to = find(r"\*\*Applies To:\*\*\s*(.+)$")

    return DocumentMetadata(
        document_id=document_id,
        policy_category=infer_policy_category(h1, path),
        policy_owner=owner,
        effective_date=effective_date,
        last_revised=last_revised,
        applies_to=applies_to,
        h1_header=h1,
        source_file=str(path.relative_to(BASE_DIR)) if path.is_relative_to(BASE_DIR) else str(path),
    )


def semantic_chunks_from_markdown(path: Path, text: str, settings: AppSettings) -> List[PolicyChunk]:
    document_meta = extract_document_metadata(path, text)
    lines = text.splitlines()
    sections: List[Tuple[str, str, str, str]] = []
    h1 = document_meta.h1_header
    h2 = ""
    h3 = ""
    section_lines: List[str] = []

    def flush() -> None:
        nonlocal section_lines
        body = "\n".join(section_lines).strip()
        if body:
            sections.append((h1, h2, h3, body))
        section_lines = []

    for line in lines:
        header = re.match(r"^(#{1,3})\s+(.+)$", line)
        if header:
            level = len(header.group(1))
            title = header.group(2).strip()
            if level == 1:
                h1 = title
                continue
            flush()
            if level == 2:
                h2 = title
                h3 = ""
            elif level == 3:
                h3 = title
        else:
            section_lines.append(line)
    flush()

    chunks: List[PolicyChunk] = []
    for h1_title, h2_title, h3_title, body in sections:
        header_prefix = "\n".join(
            line
            for line in (
                f"# {h1_title}" if h1_title else "",
                f"## {h2_title}" if h2_title else "",
                f"### {h3_title}" if h3_title else "",
            )
            if line
        )
        for piece in chunk_section(header_prefix, body, settings.chunk_token_limit, settings.chunk_overlap_tokens):
            idx = len(chunks)
            metadata = ChunkMetadata(
                **_model_dump(document_meta),
                h2_header=h2_title,
                h3_header=h3_title,
                chunk_index=idx,
            )
            chunk_id = hashlib.sha1(f"{metadata.document_id}:{idx}:{piece[:120]}".encode("utf-8")).hexdigest()
            chunks.append(PolicyChunk(chunk_id=chunk_id, text=piece, metadata=metadata))
    return chunks


def load_policy_chunks(settings: AppSettings) -> List[PolicyChunk]:
    data_dir = settings.data_dir
    if not data_dir.exists():
        return []

    chunks: List[PolicyChunk] = []
    for path in sorted(data_dir.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks.extend(semantic_chunks_from_markdown(path, text, settings))
    return chunks


def _index_names(pc: Any) -> List[str]:
    indexes = pc.list_indexes()
    if hasattr(indexes, "names"):
        return list(indexes.names())
    return [item["name"] if isinstance(item, dict) else item.name for item in indexes]


def _response_matches(response: Any) -> List[Any]:
    if isinstance(response, dict):
        return response.get("matches", [])
    return getattr(response, "matches", [])


def _metadata_from_match(match: Any) -> Dict[str, Any]:
    if isinstance(match, dict):
        return match.get("metadata") or {}
    return getattr(match, "metadata", {}) or {}


def _match_id(match: Any) -> str:
    return match.get("id", "") if isinstance(match, dict) else getattr(match, "id", "")


def _match_score(match: Any) -> float:
    score = match.get("score", 0.0) if isinstance(match, dict) else getattr(match, "score", 0.0)
    return float(score or 0.0)


class ProjectAegisRAG:
    def __init__(self, settings: Optional[AppSettings] = None):
        self.settings = settings or AppSettings()
        self.embedding_provider = "openai" if self.settings.openai_api_key else "huggingface"
        self.embedding_dimension = 3072 if self.embedding_provider == "openai" else 1024
        self._openai_client: Optional[Any] = None
        self._hf_client: Any = None
        self._pinecone: Optional[Any] = None
        self._index: Any = None
        self._reranker: Any = None

    @property
    def openai_client(self) -> Any:
        if not self.settings.openai_api_key:
            raise RuntimeError("OpenAI key is not configured.")
        if OpenAI is None:
            raise RuntimeError("OpenAI package is not installed. Run `pip install -r requirements.txt` first.")
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self.settings.openai_api_key)
        return self._openai_client

    @property
    def hf_client(self) -> Any:
        if not self.settings.api_key_huggingface:
            raise RuntimeError("Hugging Face key is not configured.")
        if self._hf_client is None:
            from huggingface_hub import InferenceClient

            self._hf_client = InferenceClient(token=self.settings.api_key_huggingface)
        return self._hf_client

    @property
    def pinecone(self) -> Any:
        if not self.settings.pinecone_api_key:
            raise RuntimeError("Pinecone key is not configured.")
        if Pinecone is None:
            raise RuntimeError("Pinecone package is not installed. Run `pip install -r requirements.txt` first.")
        if self._pinecone is None:
            self._pinecone = Pinecone(api_key=self.settings.pinecone_api_key)
        return self._pinecone

    @property
    def index_name(self) -> str:
        if self.embedding_provider == "openai":
            return self.settings.index_name
        return f"{self.settings.index_name}-hf"

    @property
    def index(self) -> Any:
        if self._index is None:
            self.ensure_index()
        return self._index

    def switch_to_huggingface_embeddings(self) -> None:
        if not self.settings.api_key_huggingface:
            raise RuntimeError("OpenAI embedding failed and Hugging Face fallback key is not configured.")
        self.embedding_provider = "huggingface"
        self.embedding_dimension = 1024
        self._index = None
        self.ensure_index()

    def ensure_index(self) -> None:
        pc = self.pinecone
        names = _index_names(pc)
        if self.index_name not in names:
            if ServerlessSpec is None:
                raise RuntimeError("Pinecone package is not installed. Run `pip install -r requirements.txt` first.")
            pc.create_index(
                name=self.index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.settings.pinecone_cloud, region=self.settings.pinecone_region),
            )
            time.sleep(5)
        self._index = pc.Index(self.index_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.embedding_provider == "openai":
            try:
                response = self.openai_client.embeddings.create(
                    model=self.settings.openai_embedding_model,
                    input=texts,
                )
                return [item.embedding for item in response.data]
            except Exception:
                self.switch_to_huggingface_embeddings()
        return [self._embed_with_huggingface(text) for text in texts]

    def _embed_with_huggingface(self, text: str) -> List[float]:
        import numpy as np

        output = self.hf_client.feature_extraction(text, model=self.settings.hf_embedding_model)
        arr = np.asarray(output, dtype=float)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)[0]
        elif arr.ndim == 2:
            arr = arr.mean(axis=0)
        vector = arr.tolist()
        if len(vector) != self.embedding_dimension:
            self.embedding_dimension = len(vector)
            self._index = None
            self.ensure_index()
        return vector

    def index_stats_count(self) -> int:
        stats = self.index.describe_index_stats()
        if isinstance(stats, dict):
            namespaces = stats.get("namespaces", {})
            ns = namespaces.get(self.settings.namespace, {})
            return int(ns.get("vector_count", 0))
        namespaces = getattr(stats, "namespaces", {}) or {}
        ns = namespaces.get(self.settings.namespace, {}) if isinstance(namespaces, dict) else {}
        return int(ns.get("vector_count", 0)) if isinstance(ns, dict) else int(getattr(ns, "vector_count", 0) or 0)

    def ingest_documents(self, force: bool = False) -> int:
        chunks = load_policy_chunks(self.settings)
        if not chunks:
            raise RuntimeError(f"No .txt policy documents found in {self.settings.data_dir}.")
        if not force and self.index_stats_count() >= len(chunks):
            return 0

        batch_size = 48
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embeddings = self.embed_texts([chunk.text for chunk in batch])
            vectors = []
            for chunk, embedding in zip(batch, embeddings):
                metadata = _model_dump(chunk.metadata)
                metadata["chunk_text"] = chunk.text
                metadata["embedding_provider"] = self.embedding_provider
                vectors.append({"id": chunk.chunk_id, "values": embedding, "metadata": metadata})
            self.index.upsert(vectors=vectors, namespace=self.settings.namespace)
        return len(chunks)

    def ensure_ingested(self) -> None:
        if self.index_stats_count() == 0:
            self.ingest_documents(force=True)

    def create_query_plan(self, query: str) -> QueryPlan:
        category = route_policy_category(query)
        fallback_expansions = deterministic_expansions(query, category)
        fallback_hyde = f"Policy guidance related to: {query}"

        if not self.settings.openai_api_key:
            return QueryPlan(original_query=query, category_filter=category, expansions=fallback_expansions, hyde_answer=fallback_hyde)

        try:
            response = self.openai_client.chat.completions.create(
                model=self.settings.openai_chat_model,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Create retrieval queries for an enterprise policy RAG system. "
                            "Return compact JSON with keys expansions and hyde_answer. "
                            "Use 3-4 paraphrases and one short hypothetical policy answer."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
            )
            payload = json.loads(response.choices[0].message.content)
            expansions = [str(item).strip() for item in payload.get("expansions", []) if str(item).strip()]
            hyde = str(payload.get("hyde_answer", "")).strip()
            return QueryPlan(
                original_query=query,
                category_filter=category,
                expansions=list(dict.fromkeys([query] + expansions + fallback_expansions))[:6],
                hyde_answer=hyde or fallback_hyde,
            )
        except Exception:
            return QueryPlan(original_query=query, category_filter=category, expansions=fallback_expansions, hyde_answer=fallback_hyde)

    def retrieve(self, query: str) -> Tuple[QueryPlan, List[RetrievalCandidate]]:
        self.ensure_ingested()
        plan = self.create_query_plan(query)
        retrieval_queries = list(dict.fromkeys([plan.original_query] + plan.expansions + [plan.hyde_answer]))
        embeddings = self.embed_texts(retrieval_queries)
        pinecone_filter = {"policy_category": {"$eq": plan.category_filter}} if plan.category_filter else None
        pooled: Dict[str, RetrievalCandidate] = {}

        for embedding in embeddings:
            response = self.index.query(
                vector=embedding,
                top_k=self.settings.retrieval_top_k,
                namespace=self.settings.namespace,
                include_metadata=True,
                filter=pinecone_filter,
            )
            for match in _response_matches(response):
                raw_metadata = _metadata_from_match(match)
                text = raw_metadata.get("chunk_text") or raw_metadata.get("text") or ""
                if not text.strip():
                    continue
                metadata = ChunkMetadata(
                    document_id=str(raw_metadata.get("document_id", "")),
                    policy_category=str(raw_metadata.get("policy_category", "")),
                    policy_owner=str(raw_metadata.get("policy_owner", "")),
                    effective_date=str(raw_metadata.get("effective_date", "")),
                    last_revised=str(raw_metadata.get("last_revised", "")),
                    applies_to=str(raw_metadata.get("applies_to", "")),
                    h1_header=str(raw_metadata.get("h1_header", "")),
                    source_file=str(raw_metadata.get("source_file", "")),
                    h2_header=str(raw_metadata.get("h2_header", "")),
                    h3_header=str(raw_metadata.get("h3_header", "")),
                    chunk_index=int(raw_metadata.get("chunk_index", 0) or 0),
                )
                candidate = RetrievalCandidate(
                    chunk_id=_match_id(match),
                    text=text,
                    vector_score=_match_score(match),
                    metadata=metadata,
                )
                existing = pooled.get(candidate.chunk_id)
                if existing is None or candidate.vector_score > existing.vector_score:
                    pooled[candidate.chunk_id] = candidate

        candidates = keep_latest_versions(list(pooled.values()))
        return plan, self.rerank(query, candidates)[: self.settings.final_context_chunks]

    def rerank(self, query: str, candidates: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
        if not candidates:
            return []
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder("BAAI/bge-reranker-base")
            scores = self._reranker.predict([[query, candidate.text] for candidate in candidates])
            ranked = []
            for candidate, score in zip(candidates, scores):
                ranked.append(_model_copy(candidate, {"rerank_score": float(score)}))
            return sorted(ranked, key=lambda item: item.rerank_score, reverse=True)
        except Exception:
            return sorted(candidates, key=lambda item: item.vector_score, reverse=True)

    def answer(self, query: str) -> ChatAnswer:
        _plan, candidates = self.retrieve(query)
        if not candidates:
            return ChatAnswer(
                answer="I could not find that in the Project Aegis policy documents.",
                citations=[],
                retrieval_count=0,
            )

        context, citations = build_context(candidates)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Project Aegis, a precise enterprise policy chatbot. "
                    "Answer only from the supplied context. If the context does not contain the answer, say so. "
                    "Preserve numbers, limits, dates, approvals, exceptions, and citations exactly. "
                    "Cite each factual claim with bracket citations like [1]."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nContext:\n{context}\n\nAnswer with concise policy guidance and citations.",
            },
        ]

        try:
            response = self.openai_client.chat.completions.create(
                model=self.settings.openai_chat_model,
                temperature=0,
                messages=messages,
            )
            answer = response.choices[0].message.content.strip()
            return ChatAnswer(answer=answer, citations=citations, retrieval_count=len(candidates), used_fallback="")
        except Exception:
            pass

        try:
            response = self.hf_client.chat_completion(
                model=self.settings.hf_chat_model,
                messages=messages,
                max_tokens=500,
                temperature=0.0,
            )
            answer = response.choices[0].message.content.strip()
            return ChatAnswer(answer=answer, citations=citations, retrieval_count=len(candidates), used_fallback="huggingface")
        except Exception:
            extractive = extractive_answer(query, candidates)
            return ChatAnswer(answer=extractive, citations=citations, retrieval_count=len(candidates), used_fallback="extractive")


def route_policy_category(query: str) -> Optional[str]:
    q = query.lower()
    rules = [
        ("Security", r"\b(security|privacy|pii|password|mfa|vpn|byod|device|incident|breach|data|acceptable use)\b"),
        ("Learning", r"\b(training|learning|tuition|degree|certification|conference|stipend|clawback|course)\b"),
        ("Travel", r"\b(travel|taxi|rideshare|uber|lyft|flight|airfare|hotel|lodging|mileage|fuel|rental|visa|passport|per diem|meal|expense|reimburse)\b"),
        ("HR", r"\b(leave|pto|sick|parental|bereavement|holiday|sabbatical|salary|bonus|promotion|performance|pip|conduct|harassment|disciplinary|termination)\b"),
    ]
    for category, pattern in rules:
        if re.search(pattern, q):
            return category
    return None


def deterministic_expansions(query: str, category: Optional[str]) -> List[str]:
    expansions = [query]
    if category == "Travel":
        expansions.extend([
            f"{query} corporate travel reimbursement approval limits receipts",
            f"{query} ground transportation lodging airfare per diem policy",
        ])
    elif category == "HR":
        expansions.extend([
            f"{query} human resources employee eligibility approval policy",
            f"{query} paid time off compensation conduct performance policy",
        ])
    elif category == "Learning":
        expansions.extend([
            f"{query} learning development tuition reimbursement stipend approval",
            f"{query} training certification conference education policy",
        ])
    elif category == "Security":
        expansions.extend([
            f"{query} information security privacy data handling acceptable use",
            f"{query} incident reporting device access password policy",
        ])
    else:
        expansions.append(f"{query} enterprise policy requirement approval limit")
    return list(dict.fromkeys(expansions))


def version_key(document_id: str) -> str:
    return re.sub(r"-V\d+$", "", document_id.upper())


def keep_latest_versions(candidates: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
    latest_by_policy: Dict[str, str] = {}
    for candidate in candidates:
        key = version_key(candidate.metadata.document_id)
        current = latest_by_policy.get(key, "")
        if candidate.metadata.effective_date > current:
            latest_by_policy[key] = candidate.metadata.effective_date
    return [
        candidate
        for candidate in candidates
        if candidate.metadata.effective_date == latest_by_policy.get(version_key(candidate.metadata.document_id), candidate.metadata.effective_date)
    ]


def build_context(candidates: List[RetrievalCandidate]) -> Tuple[str, List[AnswerCitation]]:
    parts = []
    citations = []
    for idx, candidate in enumerate(candidates, start=1):
        metadata = candidate.metadata
        section = " > ".join(part for part in [metadata.h1_header, metadata.h2_header, metadata.h3_header] if part)
        citations.append(
            AnswerCitation(
                citation_id=idx,
                document_id=metadata.document_id,
                policy_category=metadata.policy_category,
                section=section,
                effective_date=metadata.effective_date,
                source_file=metadata.source_file,
            )
        )
        parts.append(
            "\n".join(
                [
                    f"[{idx}] {section}",
                    f"Document ID: {metadata.document_id}",
                    f"Category: {metadata.policy_category}",
                    f"Effective Date: {metadata.effective_date}",
                    f"Source File: {metadata.source_file}",
                    candidate.text,
                ]
            )
        )
    return "\n\n---\n\n".join(parts), citations


def extractive_answer(query: str, candidates: List[RetrievalCandidate]) -> str:
    best = candidates[0]
    lines = [line.strip() for line in best.text.splitlines() if line.strip()]
    useful = [line for line in lines if not line.startswith("#")][:8]
    section = " > ".join(part for part in [best.metadata.h1_header, best.metadata.h2_header, best.metadata.h3_header] if part)
    return (
        f"OpenAI and Hugging Face generation were unavailable, so here is the most relevant policy extract from {section} [1]:\n\n"
        + "\n".join(useful)
    )


def _cache_resource(**kwargs: Any):
    if st is not None:
        return st.cache_resource(**kwargs)

    def decorator(func: Any) -> Any:
        return func

    return decorator


@_cache_resource(show_spinner=False)
def get_rag() -> ProjectAegisRAG:
    return ProjectAegisRAG()


def render_citations(citations: List[Any]) -> None:
    if not citations:
        return
    with st.expander("Sources", expanded=False):
        for item in citations:
            citation = AnswerCitation(**item) if isinstance(item, dict) else item
            st.markdown(
                f"**[{citation.citation_id}] {citation.document_id}**  \n"
                f"{citation.section}  \n"
                f"Category: {citation.policy_category} | Effective: {citation.effective_date}  \n"
                f"`{citation.source_file}`"
            )


def main() -> None:
    if st is None:
        raise RuntimeError("Streamlit is not installed. Run `pip install -r requirements.txt` first.")

    st.set_page_config(page_title="Project Aegis RAG", page_icon="A", layout="wide")
    st.title("Project Aegis Enterprise RAG Chatbot")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        rag = get_rag()
        with st.sidebar:
            st.subheader("Knowledge Base")
            st.caption("API keys are read from environment variables or Colab secrets and are never shown here.")
            if st.button("Build or refresh Pinecone index", use_container_width=True):
                with st.spinner("Indexing policy documents..."):
                    count = rag.ingest_documents(force=True)
                st.success(f"Indexed {count} policy chunks.")
            try:
                st.metric("Indexed vectors", rag.index_stats_count())
            except Exception:
                st.info("Configure Pinecone before indexing.")
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_citations(message.get("citations", []))

    query = st.chat_input("Ask a Project Aegis policy question")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving the most relevant policy sections..."):
            try:
                result = rag.answer(query)
                st.markdown(result.answer)
                render_citations(result.citations)
                if result.used_fallback:
                    st.caption(f"Generation fallback used: {result.used_fallback}.")
            except Exception as exc:
                result = ChatAnswer(answer=f"Unable to answer yet: {exc}")
                st.error(result.answer)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": [_model_dump(citation) for citation in result.citations],
            }
        )


def answer_query(query: str) -> str:
    """Compatibility helper for notebooks and simple tests."""
    return ProjectAegisRAG().answer(query).answer


if __name__ == "__main__":
    main()
