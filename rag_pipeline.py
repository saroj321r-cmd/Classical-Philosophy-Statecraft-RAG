
"""PDF ingestion, hybrid retrieval, and strictly grounded answering."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List

import chromadb
import fitz
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).resolve().parent
PDF_PATH = Path(os.getenv(
    "PDF_PATH",
    ROOT / "data" / "arthashastra_and_gita_compendium_50p.pdf"
))
DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "classical_philosophy")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Chunk size and overlap are now measured in characters.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
TOP_K = int(os.getenv("TOP_K", "5"))

_model = None
_client = None
_collection = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(DB_PATH))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection


def _split_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """Split text into overlapping character-based chunks."""
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def _extract_pages(pdf_path: Path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_index, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append((page_index + 1, text))

    total_pages = len(doc)
    doc.close()

    return pages, total_pages


def ingest_pdf(force: bool = False) -> Dict:
    """Extract, chunk, embed, and persist PDF content in ChromaDB."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    collection = _get_collection()

    if collection.count() and not force:
        return {
            "pages": None,
            "chunks": collection.count(),
            "status": "already_ingested"
        }

    if force and collection.count():
        existing = collection.get()
        if existing.get("ids"):
            collection.delete(ids=existing["ids"])

    pages, total_pages = _extract_pages(PDF_PATH)
    records = []

    for page_no, page_text in pages:
        for chunk_no, chunk in enumerate(_split_text(page_text), start=1):
            chunk_id = f"page-{page_no}-chunk-{chunk_no}"
            records.append((chunk_id, chunk, page_no))

    if not records:
        raise ValueError(
            "No extractable text found. The PDF may require OCR."
        )

    model = _get_model()
    batch_size = 64

    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]

        ids = [record[0] for record in batch]
        documents = [record[1] for record in batch]
        embeddings = model.encode(
            documents,
            normalize_embeddings=True
        ).tolist()

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {"page": record[2], "chunk_id": record[0]}
                for record in batch
            ]
        )

    return {
        "pages": total_pages,
        "chunks": len(records),
        "status": "ingested"
    }


def _tokens(text: str) -> set:
    """Normalize text into searchable words."""
    stopwords = {
        "what", "which", "who", "when", "where", "why", "how",
        "the", "a", "an", "is", "are", "was", "were", "of",
        "in", "on", "for", "to", "and", "or", "with", "by",
        "from", "that", "this", "it", "its", "their", "they",
        "explain", "describe", "identify", "give", "tell",
        "according", "mentioned", "discussed", "pdf", "document"
    }

    words = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    return {word for word in words if word not in stopwords}


def _expanded_query(question: str) -> set:
    """
    Add closely related terms for the specific concepts in this PDF.
    These terms help retrieval; answers must still come from PDF passages.
    """
    words = _tokens(question)
    expanded = set(words)

    if words.intersection({"saptanga", "prakriti", "prakritis"}):
        expanded.update({
            "saptanga", "prakriti", "swamin", "amatya",
            "janapada", "durga", "kosha", "danda", "bala", "mitra"
        })

    if "duta" in words or "dutas" in words:
        expanded.update({
            "duta", "nisrishtarthah", "parimitarthah",
            "shasanaharah", "envoy", "ambassador", "messenger"
        })

    if "sthitaprajna" in words or "kurma" in words:
        expanded.update({
            "sthitaprajna", "kurma", "tortoise",
            "senses", "withdraw", "withdrawal"
        })

    return expanded


def _retrieve(question: str):
    """Retrieve passages using semantic similarity and keyword evidence."""
    collection = _get_collection()

    if collection.count() == 0:
        raise RuntimeError(
            "ChromaDB is empty. Run `python3 app.py --ingest` first."
        )

    query_embedding = _get_model().encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    # Retrieve semantic candidates.
    semantic_result = collection.query(
        query_embeddings=query_embedding,
        n_results=min(collection.count(), max(TOP_K * 6, 30)),
        include=["documents", "metadatas", "distances"]
    )

    semantic_hits = {}

    for doc, meta, distance in zip(
        semantic_result["documents"][0],
        semantic_result["metadatas"][0],
        semantic_result["distances"][0]
    ):
        chunk_id = meta["chunk_id"]
        semantic_hits[chunk_id] = float(distance)

    # Read the indexed passages so keyword evidence can also be checked.
    all_records = collection.get(
        include=["documents", "metadatas"]
    )

    query_words = _expanded_query(question)
    hits = []

    for doc, meta, chunk_id in zip(
        all_records["documents"],
        all_records["metadatas"],
        all_records["ids"]
    ):
        document_words = _tokens(doc)
        matching_words = query_words.intersection(document_words)

        if not matching_words:
            continue

        distance = semantic_hits.get(chunk_id, 1.0)

        hits.append({
            "text": doc,
            "page": int(meta["page"]),
            "chunk_id": chunk_id,
            "distance": distance,
            "keyword_matches": len(matching_words)
        })

    # Require at least two matching evidence terms.
    # This helps reject unrelated semantic matches.
    hits = [
        hit for hit in hits
        if hit["keyword_matches"] >= 2
    ]

    # Prefer passages with more matching terms, then better similarity.
    hits.sort(
        key=lambda hit: (
            -hit["keyword_matches"],
            hit["distance"]
        )
    )

    return hits[:TOP_K]


def _openai_grounded_answer(
    question: str,
    hits: List[Dict]
):
    """Optional LLM answer, restricted to retrieved PDF passages."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    context = "\n\n".join(
        f"[PDF page {hit['page']} | {hit['chunk_id']}]\n{hit['text']}"
        for hit in hits
    )

    prompt = f"""
You are answering questions using a closed-book PDF.

STRICT RULES:
1. Use ONLY the supplied PDF passages.
2. Do not use outside knowledge or assumptions.
3. If the passages do not explicitly support the answer,
   return exactly: [not found]
4. Answer the question directly and concisely.
5. Preserve names and designations as written in the PDF.
6. Do not invent facts or citations.

PDF PASSAGES:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict PDF-grounded question-answering system."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content.strip()


def _extractive_fallback(hits: List[Dict]) -> str:
    """Return retrieved evidence when no OpenAI API key is configured."""
    if not hits:
        return "[not found]"

    # Return the best matching passage, not the longest passage.
    return hits[0]["text"].strip()


def answer(question: str) -> dict:
    """
    Required interface:
    answer(question: str) -> {"answer": str, "sources": list}
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": "[not found]", "sources": []}

    hits = _retrieve(question.strip())

    if not hits:
        return {"answer": "[not found]", "sources": []}

    generated = _openai_grounded_answer(question.strip(), hits)

    if generated is None:
        generated = _extractive_fallback(hits)

    if not generated or generated.strip().lower() in {
        "[not found]", "not found"
    }:
        return {"answer": "[not found]", "sources": []}

    sources = list(dict.fromkeys(
        f"page {hit['page']} ({hit['chunk_id']})"
        for hit in hits
    ))

    return {
        "answer": generated,
        "sources": sources
    }
