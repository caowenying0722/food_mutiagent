"""Cross-encoder reranker for improving Top-K accuracy."""

from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
from src.config import CONFIG


class RAGReranker:
    """Reranks retrieval results using Cross-encoder model."""

    def __init__(self):
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._model

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Rerank results using cross-encoder model."""
        if not results:
            return []

        try:
            doc_texts = [r.get("text", "") for r in results]
            pairs = [[query, doc] for doc in doc_texts]

            scores = self.model.predict(pairs)

            reranked = []
            for i, (result, score) in enumerate(zip(results, scores)):
                reranked.append({
                    "text": result.get("text", ""),
                    "score": float(score),
                    "metadata": result.get("metadata", {}),
                    "original_rank": i
                })

            reranked.sort(key=lambda x: x["score"], reverse=True)
            return reranked[:top_k]
        except Exception as e:
            return results[:top_k]