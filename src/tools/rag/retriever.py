"""RAG retriever with hybrid BM25 + embedding search (milvus-lite)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import bm25s

try:
    import jieba

    _JIEBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _JIEBA_AVAILABLE = False

from src.cache import get_cache
from src.config import CONFIG
from src.logging_config import get_logger

logger = get_logger("nutrition.rag")


def _segment_chinese(text: str) -> str:
    """Segment Chinese text with jieba, joining words with spaces for BM25."""
    if not _JIEBA_AVAILABLE or not text:
        return text
    if not any("一" <= ch <= "鿿" for ch in text):
        return text
    words = jieba.cut(text)
    return " ".join(words)


def _add_food_names_to_jieba(corpus: list[dict]) -> None:
    """Add food names from the corpus to jieba's dictionary."""
    if not _JIEBA_AVAILABLE or not corpus:
        return

    import re

    food_names: set[str] = set()
    for doc in corpus:
        name = (doc.get("metadata", {}).get("name") or "").strip()
        if not name or len(name) < 2:
            continue
        cleaned = re.sub(r"[（(][^)）]*[)）]", "", name).strip()
        if cleaned and len(cleaned) >= 2:
            food_names.add(cleaned)
        if name != cleaned and len(name) >= 2:
            food_names.add(name)

    for name in food_names:
        jieba.add_word(name, freq=100)
        jieba.suggest_freq(name, tune=True)

    logger.debug(
        "Added food names to jieba dictionary",
        extra={"payload": {"count": len(food_names)}},
    )


class RAGRetriever:
    """Retrieves documents using hybrid BM25 + Milvus embedding search."""

    def __init__(self, collection_name: str = "nutrition_docs"):
        self.collection_name = collection_name
        self._bm25_corpus: List[Dict[str, Any]] = []
        self._bm25_index = None
        self._milvus_client = None
        self._embedding_model = None
        self._embedding_model_load_attempted = False
        self._embedding_model_dim = 384
        self.cache = get_cache()

    # ── Milvus connection ──────────────────────────────────────────

    def _get_milvus_client(self):
        """Lazily connect to Milvus (lite or server)."""
        if self._milvus_client is not None:
            return self._milvus_client

        if not CONFIG.milvus.enabled:
            return None

        try:
            from pymilvus import MilvusClient

            if CONFIG.milvus.use_lite:
                uri = CONFIG.milvus.lite_db_path
                self._milvus_client = MilvusClient(uri)
                logger.debug("Connected to milvus-lite", extra={"payload": {"uri": uri}})
            else:
                uri = f"http://{CONFIG.milvus.host}:{CONFIG.milvus.port}"
                self._milvus_client = MilvusClient(uri=uri)
                logger.debug("Connected to Milvus server", extra={"payload": {"uri": uri}})
        except ImportError:
            logger.warning("pymilvus not installed, vector search disabled")
            self._milvus_client = None
        except Exception as exc:
            logger.warning(
                "Failed to connect to Milvus",
                extra={"payload": {"error": str(exc)}},
            )
            self._milvus_client = None

        return self._milvus_client

    @property
    def milvus_available(self) -> bool:
        return self._get_milvus_client() is not None

    # ── Embedding model ────────────────────────────────────────────

    def _get_embedding_model(self):
        """Lazily load the sentence-transformers model."""
        if self._embedding_model is not None:
            return self._embedding_model
        if self._embedding_model_load_attempted:
            return None
        self._embedding_model_load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            if hasattr(self._embedding_model, "get_embedding_dimension"):
                self._embedding_model_dim = self._embedding_model.get_embedding_dimension()
            else:
                self._embedding_model_dim = self._embedding_model.get_sentence_embedding_dimension()
            logger.debug(
                "Loaded embedding model",
                extra={"payload": {"dim": self._embedding_model_dim}},
            )
        except ImportError:
            logger.warning("sentence-transformers not installed, embedding search disabled")
        except TypeError:
            logger.warning("sentence-transformers local cache loading is unavailable, embedding search disabled")
        except Exception as exc:
            logger.warning(
                "Failed to load embedding model",
                extra={"payload": {"error": str(exc)}},
            )
        return self._embedding_model

    def _encode_query(self, query: str) -> Optional[List[float]]:
        """Encode a single query string into a vector."""
        model = self._get_embedding_model()
        if model is None:
            return None
        try:
            embedding = model.encode([query])
            return embedding[0].tolist()
        except Exception as exc:
            logger.warning(
                "Failed to encode query",
                extra={"payload": {"error": str(exc)}},
            )
            return None

    # ── Public API ─────────────────────────────────────────────────

    def retrieve(
        self, query: str, top_k: int = 10, use_hybrid: bool = True
    ) -> Dict[str, Any]:
        """Retrieve relevant documents using hybrid BM25 + embedding search."""
        cache_key = self.cache.build_key("rag_retriever", f"{query}:{top_k}:{use_hybrid}")
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        try:
            result = (
                self._hybrid_retrieve(query, top_k)
                if use_hybrid and self.milvus_available
                else self._bm25_only_retrieve(query, top_k)
            )
            self.cache.set(cache_key, result, ttl_seconds=30 * 60)
            return result
        except Exception as exc:
            return {"success": False, "error": str(exc), "results": []}

    async def aretrieve(
        self, query: str, top_k: int = 10, use_hybrid: bool = True
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(self.retrieve, query, top_k, use_hybrid)

    # ── BM25 search ────────────────────────────────────────────────

    def _bm25_only_retrieve(self, query: str, top_k: int) -> Dict[str, Any]:
        results = self._bm25_search(query, top_k)
        return {
            "success": True,
            "query": query,
            "results": results,
            "method": "bm25",
        }

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self._bm25_index or not self._bm25_corpus:
            return []
        segmented_query = _segment_chinese(query)
        query_tokens = bm25s.tokenize(segmented_query)
        doc_indices, scores = self._bm25_index.retrieve(
            query_tokens, k=min(top_k, len(self._bm25_corpus))
        )

        results = []
        for i in range(doc_indices.shape[1]):
            doc_idx = int(doc_indices[0, i])
            score = float(scores[0, i])
            if doc_idx < len(self._bm25_corpus):
                results.append({
                    "text": self._bm25_corpus[doc_idx]["text"],
                    "score": score,
                    "metadata": self._bm25_corpus[doc_idx].get("metadata", {}),
                    "method": "bm25",
                })
        return results

    # ── Embedding / Milvus search ──────────────────────────────────

    def _embedding_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Search Milvus using semantic embedding similarity."""
        client = self._get_milvus_client()
        if client is None:
            return []

        query_vector = self._encode_query(query)
        if query_vector is None:
            return []

        try:
            if not client.has_collection(self.collection_name):
                return []

            # Ensure collection is loaded (milvus-lite releases on disconnect)
            try:
                client.load_collection(self.collection_name)
            except Exception:
                pass  # May already be loaded

            search_results = client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                output_fields=["text", "name", "category", "source", "doc_type"],
            )

            results = []
            for hits in search_results:
                for hit in hits:
                    # pymilvus returns entity fields at hit level, not nested
                    entity = hit.get("entity", hit)
                    results.append({
                        "text": entity.get("text", "") or hit.get("text", ""),
                        "score": float(hit.get("distance", 0)),
                        "metadata": {
                            "name": entity.get("name", ""),
                            "category": entity.get("category", ""),
                            "source": entity.get("source", ""),
                            "doc_type": entity.get("doc_type", ""),
                        },
                        "method": "embedding",
                    })
            return results
        except Exception as exc:
            logger.warning(
                "Milvus search failed, falling back to BM25 only",
                extra={"payload": {"error": str(exc)}},
            )
            return []

    def _hybrid_retrieve(self, query: str, top_k: int) -> Dict[str, Any]:
        """Combine BM25 keyword results with Milvus embedding results via RRF."""
        bm25_results = self._bm25_search(query, top_k * 2)
        embedding_results = self._embedding_search(query, top_k * 2)
        fused = self._reciprocal_rank_fusion([bm25_results, embedding_results], k=60)

        method = "hybrid" if embedding_results else "bm25"
        return {
            "success": True,
            "query": query,
            "results": fused[:top_k],
            "method": method,
        }

    # ── Reciprocal Rank Fusion ─────────────────────────────────────

    def _reciprocal_rank_fusion(
        self, result_lists: List[List[Dict[str, Any]]], k: int = 60
    ) -> List[Dict[str, Any]]:
        """Fuse multiple ranked result lists using RRF."""
        score_map: Dict[str, Dict[str, Any]] = {}
        for results in result_lists:
            if isinstance(results, dict):
                results = results.get("results", [])
            for rank, item in enumerate(results):
                text_key = item.get("text", "")
                if text_key not in score_map:
                    score_map[text_key] = {
                        "text": text_key,
                        "metadata": item.get("metadata", {}),
                    }
                score_map[text_key]["score"] = score_map[text_key].get("score", 0) + 1 / (
                    k + rank + 1
                )
        fused = list(score_map.values())
        fused.sort(key=lambda entry: entry.get("score", 0), reverse=True)
        return fused

    # ── Index building ─────────────────────────────────────────────

    def index_corpus(self, chunks: List[Dict[str, Any]]) -> None:
        """Build BM25 index from document chunks."""
        if not chunks:
            return
        self._bm25_corpus = chunks
        _add_food_names_to_jieba(chunks)
        texts = [_segment_chinese(chunk["text"]) for chunk in chunks]
        tokenized_texts = bm25s.tokenize(texts)
        self._bm25_index = bm25s.BM25()
        self._bm25_index.index(tokenized_texts)
