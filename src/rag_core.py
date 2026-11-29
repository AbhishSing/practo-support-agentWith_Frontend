"""RAG core with dual chunking strategies, ChromaDB indexing, and grounded generation.

Covers Part 1 Tasks 3, 4, and 5:
- Fixed-size-with-overlap chunking -> ChromaDB collection ``practo_fixed_overlap``
- Sentence-based chunking -> ChromaDB collection ``practo_sentence``
- Local SentenceTransformer embeddings (``all-MiniLM-L6-v2``, offline)
- Empirically calibrated similarity threshold for "I don't know" fallback
- Document-level precision & recall evaluation across both strategies
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.config import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    MOCK_LLM,
    SIMILARITY_THRESHOLD,
)
from src.knowledge_base import KNOWLEDGE_BASE, PolicyDocument

FIXED_COLLECTION_NAME = "practo_fixed_overlap"
SENTENCE_COLLECTION_NAME = "practo_sentence"
IDK_RESPONSE = (
    "I don't know based on the current Practo clinic-policy knowledge base. "
    "Please contact Practo Patient Support or your partner clinic desk for help."
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    topic: str
    title: str
    text: str
    strategy: str


def chunk_fixed_overlap(
    documents: Sequence[PolicyDocument],
    chunk_size_chars: int = 220,
    overlap_chars: int = 55,
) -> List[Chunk]:
    """Split each document into fixed-size character windows with overlap."""
    if overlap_chars >= chunk_size_chars:
        raise ValueError("overlap_chars must be smaller than chunk_size_chars")

    chunks: List[Chunk] = []
    step = chunk_size_chars - overlap_chars
    for doc in documents:
        full_text = f"{doc.title}: {doc.content}"
        start = 0
        idx = 0
        while start < len(full_text):
            end = min(start + chunk_size_chars, len(full_text))
            piece = full_text[start:end].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}__fixed_{idx}",
                        doc_id=doc.doc_id,
                        topic=doc.topic,
                        title=doc.title,
                        text=piece,
                        strategy="fixed_overlap",
                    )
                )
            if end >= len(full_text):
                break
            start += step
            idx += 1
    return chunks


def chunk_sentence_based(documents: Sequence[PolicyDocument]) -> List[Chunk]:
    """Split each document into sentence-level chunks."""
    chunks: List[Chunk] = []
    sentence_splitter = re.compile(r"(?<=[.!?])\s+")
    for doc in documents:
        sentences = [s.strip() for s in sentence_splitter.split(doc.content.strip()) if s.strip()]
        for idx, sentence in enumerate(sentences):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}__sent_{idx}",
                    doc_id=doc.doc_id,
                    topic=doc.topic,
                    title=doc.title,
                    text=f"[{doc.title}] {sentence}",
                    strategy="sentence",
                )
            )
    return chunks


class LocalEmbedder:
    """Offline-capable SentenceTransformer wrapper returning normalized vectors."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            local_only = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
            self._model = SentenceTransformer(
                self.model_name, local_files_only=local_only
            )
        return self._model

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return [vec.tolist() for vec in vectors]


class PractoRAG:
    """Manages dual ChromaDB collections and grounded answer generation."""

    def __init__(
        self,
        persist_dir: Optional[Path] = CHROMA_DIR,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        embedder: Optional[LocalEmbedder] = None,
        in_memory: bool = False,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.embedder = embedder or LocalEmbedder()
        self.documents: List[PolicyDocument] = list(KNOWLEDGE_BASE)
        self.llm_generation_calls: int = 0

        if in_memory or persist_dir is None:
            self.client = chromadb.EphemeralClient(
                settings=ChromaSettings(anonymized_telemetry=False)
            )
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )

        self.fixed_collection = self.client.get_or_create_collection(
            name=FIXED_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.sentence_collection = self.client.get_or_create_collection(
            name=SENTENCE_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def index_all(self, documents: Optional[Sequence[PolicyDocument]] = None) -> Dict[str, int]:
        """Chunk and upsert documents into both ChromaDB collections."""
        docs = list(documents) if documents is not None else self.documents
        fixed_chunks = chunk_fixed_overlap(docs)
        sentence_chunks = chunk_sentence_based(docs)

        self._upsert_chunks(self.fixed_collection, fixed_chunks)
        self._upsert_chunks(self.sentence_collection, sentence_chunks)
        return {
            "documents": len(docs),
            "fixed_overlap_chunks": len(fixed_chunks),
            "sentence_chunks": len(sentence_chunks),
        }

    def add_document(self, doc: PolicyDocument) -> Dict[str, int]:
        """Add a new policy document dynamically and upsert into both collections."""
        self.documents = [d for d in self.documents if d.doc_id != doc.doc_id] + [doc]
        fixed_chunks = chunk_fixed_overlap([doc])
        sentence_chunks = chunk_sentence_based([doc])
        self._upsert_chunks(self.fixed_collection, fixed_chunks)
        self._upsert_chunks(self.sentence_collection, sentence_chunks)
        return {
            "fixed_overlap_chunks_added": len(fixed_chunks),
            "sentence_chunks_added": len(sentence_chunks),
        }

    def _upsert_chunks(self, collection: Any, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.encode([c.text for c in chunks])
        collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "topic": c.topic,
                    "title": c.title,
                    "strategy": c.strategy,
                }
                for c in chunks
            ],
        )

    def _get_collection(self, strategy: str) -> Any:
        if strategy == "fixed_overlap":
            return self.fixed_collection
        if strategy == "sentence":
            return self.sentence_collection
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    def retrieve(
        self, query: str, strategy: str = "sentence", top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks and cosine similarity scores in [0, 1]."""
        collection = self._get_collection(strategy)
        if collection.count() == 0:
            self.index_all()

        query_embedding = self.embedder.encode([query])[0]
        res = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(1, collection.count())),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        ids = res["ids"][0] if res.get("ids") else []
        docs = res["documents"][0] if res.get("documents") else []
        metas = res["metadatas"][0] if res.get("metadatas") else []
        dists = res["distances"][0] if res.get("distances") else []

        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = round(max(-1.0, min(1.0, 1.0 - float(dist))), 4)
            hits.append(
                {
                    "chunk_id": cid,
                    "doc_id": meta["doc_id"],
                    "topic": meta["topic"],
                    "title": meta["title"],
                    "text": text,
                    "similarity": similarity,
                    "strategy": strategy,
                }
            )
        return hits

    def generate_grounded_answer(
        self,
        query: str,
        strategy: str = "sentence",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Retrieve context and generate an answer strictly grounded in retrieved chunks."""
        hits = self.retrieve(query, strategy=strategy, top_k=top_k)
        top_similarity = hits[0]["similarity"] if hits else 0.0

        if not hits or top_similarity < self.similarity_threshold:
            return {
                "query": query,
                "strategy": strategy,
                "answer": IDK_RESPONSE,
                "grounded": False,
                "fallback_triggered": True,
                "top_similarity": top_similarity,
                "threshold": self.similarity_threshold,
                "retrieved_doc_ids": [],
                "contexts": [],
            }

        qualified = [h for h in hits if h["similarity"] >= self.similarity_threshold * 0.85]
        if not qualified:
            qualified = [hits[0]]

        self.llm_generation_calls += 1
        context_snippets = [h["text"] for h in qualified]
        source_docs = list(dict.fromkeys(h["doc_id"] for h in qualified))

        if MOCK_LLM:
            # Synthesize deterministically from retrieved context only.
            cleaned = [re.sub(r"^\[[^\]]+\]\s*", "", s) for s in context_snippets]
            answer = (
                f"Based on Practo clinic policy ({', '.join(source_docs)}): "
                + " ".join(cleaned[:2])
            )
        else:
            answer = (
                f"Based on Practo clinic policy ({', '.join(source_docs)}): "
                + " ".join(context_snippets[:2])
            )

        return {
            "query": query,
            "strategy": strategy,
            "answer": answer,
            "grounded": True,
            "fallback_triggered": False,
            "top_similarity": top_similarity,
            "threshold": self.similarity_threshold,
            "retrieved_doc_ids": source_docs,
            "contexts": context_snippets,
            "hits": hits,
        }


# Calibration and benchmark query sets (Tasks 4 & 5).
CALIBRATION_IN_SCOPE: List[Tuple[str, str]] = [
    ("How late can I cancel or reschedule my appointment without a fee?", "doc_02_cancellation"),
    ("What are the consultation fees for Cardiology and Dermatology?", "doc_03_fees"),
    ("How long do blood tests and thyroid lab reports take?", "doc_06_labs"),
    ("Am I eligible for a free follow-up visit discount?", "doc_10_followup"),
    ("Can elderly patients book a home visit for blood sample collection?", "doc_12_home_visit"),
]

CALIBRATION_OUT_OF_SCOPE: List[str] = [
    "Who won the 2024 FIFA World Cup final and what was the score?",
    "Write a Python quicksort algorithm and explain its time complexity.",
    "What is the current share price of Tesla on NASDAQ today?",
]


def evaluate_chunking_strategies(
    rag: PractoRAG,
    eval_queries: Sequence[Tuple[str, str]] = CALIBRATION_IN_SCOPE,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Compute document-level precision and recall for both chunking collections."""
    report: Dict[str, Any] = {}
    for strategy in ("fixed_overlap", "sentence"):
        per_query: List[Dict[str, Any]] = []
        for query, expected_doc_id in eval_queries:
            hits = rag.retrieve(query, strategy=strategy, top_k=top_k)
            unique_doc_ids = list(dict.fromkeys(h["doc_id"] for h in hits))
            relevant_retrieved = 1 if expected_doc_id in unique_doc_ids else 0
            total_retrieved_docs = len(unique_doc_ids)
            precision = relevant_retrieved / total_retrieved_docs if total_retrieved_docs else 0.0
            recall = relevant_retrieved / 1.0  # 1 ground-truth target doc per query
            per_query.append(
                {
                    "query": query,
                    "expected_doc_id": expected_doc_id,
                    "retrieved_doc_ids": unique_doc_ids,
                    "top_similarity": hits[0]["similarity"] if hits else 0.0,
                    "relevant_retrieved": relevant_retrieved,
                    "total_retrieved_docs": total_retrieved_docs,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                }
            )
        avg_p = sum(q["precision"] for q in per_query) / len(per_query)
        avg_r = sum(q["recall"] for q in per_query) / len(per_query)
        report[strategy] = {
            "top_k": top_k,
            "per_query": per_query,
            "avg_precision": round(avg_p, 4),
            "avg_recall": round(avg_r, 4),
        }
    return report


if __name__ == "__main__":
    rag = PractoRAG(in_memory=True)
    counts = rag.index_all()
    print("=== Indexing Summary ===")
    print(counts)

    print("\n=== Task 4: Empirical Cosine Similarity Calibration ===")
    for strategy in ("fixed_overlap", "sentence"):
        print(f"\nStrategy: {strategy}")
        in_scores = []
        for q, expected in CALIBRATION_IN_SCOPE:
            hit = rag.retrieve(q, strategy=strategy, top_k=1)[0]
            in_scores.append(hit["similarity"])
            print(f"  [IN-SCOPE]  sim={hit['similarity']:.4f} doc={hit['doc_id']} (expected={expected}) | {q}")
        out_scores = []
        for q in CALIBRATION_OUT_OF_SCOPE:
            hit = rag.retrieve(q, strategy=strategy, top_k=1)[0]
            out_scores.append(hit["similarity"])
            print(f"  [OUT-SCOPE] sim={hit['similarity']:.4f} doc={hit['doc_id']} | {q}")
        print(
            f"  Cluster summary ({strategy}): in-scope min={min(in_scores):.4f}, max={max(in_scores):.4f}; "
            f"out-of-scope min={min(out_scores):.4f}, max={max(out_scores):.4f}"
        )

    print("\n=== Task 5: Document-Level Precision & Recall Comparison (top_k=3) ===")
    eval_res = evaluate_chunking_strategies(rag, CALIBRATION_IN_SCOPE, top_k=3)
    for strategy, data in eval_res.items():
        print(f"\nCollection: {strategy} (avg_precision={data['avg_precision']:.4f}, avg_recall={data['avg_recall']:.4f})")
        for row in data["per_query"]:
            print(
                f"  - {row['expected_doc_id']}: retrieved={row['retrieved_doc_ids']} | "
                f"P={row['relevant_retrieved']}/{row['total_retrieved_docs']}={row['precision']:.4f}, "
                f"R={row['relevant_retrieved']}/1={row['recall']:.4f}"
            )
