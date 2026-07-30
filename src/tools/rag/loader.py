"""RAG document loader — loads nutrition documents and indexes into BM25 + Milvus.

Provides a single entry point `init_rag()` that:
  1. Loads processed documents from data/rag_nutrition_docs.json
  2. Indexes into the BM25 retriever
  3. Optionally indexes into Milvus vector store (if enabled)
  4. Returns the initialized retriever
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.config import CONFIG
from src.logging_config import get_logger

logger = get_logger("nutrition.rag.loader")

# Project root for resolving relative paths
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CORPUS_PATH = _PROJECT_ROOT / "data" / "rag_nutrition_docs.json"


def load_documents(corpus_path: Optional[Path] = None) -> list[dict]:
    """Load RAG documents from a JSON corpus file.

    Args:
        corpus_path: Path to the JSON corpus file. Defaults to data/rag_nutrition_docs.json.

    Returns:
        List of document dicts, each with "text" and "metadata" keys.

    Raises:
        FileNotFoundError: If the corpus file doesn't exist.
    """
    path = corpus_path or _DEFAULT_CORPUS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"RAG corpus not found at {path}. "
            f"Run 'python scripts/build_rag_corpus.py' to generate it."
        )

    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    logger.info(
        "Loaded RAG documents from corpus",
        extra={"payload": {"path": str(path), "doc_count": len(docs)}},
    )
    return docs


def init_rag(corpus_path: Optional[Path] = None) -> "RAGRetriever":
    """Initialize the RAG retriever with loaded documents.

    This is the main entry point called during application startup.
    It loads documents from the corpus JSON file and indexes them into
    the BM25 (and optionally Milvus) search index.

    Args:
        corpus_path: Optional path to the corpus JSON file.

    Returns:
        An initialized RAGRetriever ready for searching.
    """
    from src.tools.rag.retriever import RAGRetriever

    docs = load_documents(corpus_path)
    retriever = RAGRetriever()

    # Index into BM25
    retriever.index_corpus(docs)
    logger.info(
        "RAG BM25 index built",
        extra={"payload": {"doc_count": len(docs), "method": "bm25"}},
    )

    # Optionally index into Milvus
    if CONFIG.milvus.enabled:
        try:
            from src.tools.rag.indexer import RAGIndexer

            indexer = RAGIndexer()
            result = indexer.index(docs)
            if result.get("success"):
                logger.info(
                    "RAG Milvus index built",
                    extra={"payload": result},
                )
            else:
                logger.warning(
                    "RAG Milvus indexing failed, only BM25 available",
                    extra={"payload": result},
                )
        except Exception as exc:
            logger.warning(
                "RAG Milvus indexing error, only BM25 available",
                extra={"payload": {"error": str(exc)}},
            )

    return retriever


# Singleton retriever instance, initialized lazily on first use
_retriever: Optional["RAGRetriever"] = None


def get_rag_retriever(corpus_path: Optional[Path] = None) -> "RAGRetriever":
    """Get or create the singleton RAG retriever instance.

    On first call, initializes the retriever by loading and indexing the corpus.
    Subsequent calls return the same instance.

    Args:
        corpus_path: Optional path override (only used on first call).

    Returns:
        The initialized RAGRetriever singleton.
    """
    global _retriever
    if _retriever is not None:
        return _retriever

    _retriever = init_rag(corpus_path)
    return _retriever


def reset_rag() -> None:
    """Reset the RAG retriever singleton (useful for testing)."""
    global _retriever
    _retriever = None
