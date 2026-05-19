"""RAG retriever with hybrid BM25 + embedding search."""

from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import bm25s
from src.config import CONFIG


class RAGRetriever:
    """Retrieves documents using hybrid BM25 + embedding search."""

    def __init__(self, collection_name: str = "nutrition_docs"):
        self.collection_name = collection_name
        self._embedding_model = None
        self._bm25_corpus = []
        self._bm25_index = None

    @property
    def embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedding_model

    def retrieve(self, query: str, top_k: int = 10, use_hybrid: bool = True) -> Dict[str, Any]:
        """Retrieve relevant documents for a query."""
        try:
            if use_hybrid:
                return self._hybrid_retrieve(query, top_k)
            else:
                return self._embedding_retrieve(query, top_k)
        except Exception as e:
            return {"success": False, "error": str(e), "results": []}

    def _hybrid_retrieve(self, query: str, top_k: int) -> Dict[str, Any]:
        """Hybrid retrieval combining BM25 and embedding similarity."""
        bm25_scores = self._bm25_search(query, top_k * 2)
        embedding_results = self._embedding_search(query, top_k * 2)

        fused_results = self._reciprocal_rank_fusion([bm25_scores, embedding_results], k=60)

        return {
            "success": True,
            "query": query,
            "results": fused_results[:top_k],
            "method": "hybrid"
        }

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """BM25 keyword search."""
        if not self._bm25_index or not self._bm25_corpus:
            return []

        query_tokens = bm25s.tokenize(query)
        scores = self._bm25_index.rank(query_tokens)
        score_list = scores[0].cpu().numpy()

        results = []
        for i, score in enumerate(score_list[:top_k]):
            if i < len(self._bm25_corpus):
                results.append({
                    "text": self._bm25_corpus[i]["text"],
                    "score": float(score),
                    "metadata": self._bm25_corpus[i].get("metadata", {}),
                    "method": "bm25"
                })
        return results

    def _embedding_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Embedding-based semantic search."""
        try:
            from pymilvus import Milvus

            milvus = Milvus(host=CONFIG.milvus.host, port=CONFIG.milvus.port)
            query_embedding = self.embedding_model.encode([query])

            results = milvus.search(
                collection_name=self.collection_name,
                vectors=query_embedding.tolist(),
                top_k=top_k
            )

            return [
                {
                    "text": r.get("text", ""),
                    "score": r.get("score", 0.0),
                    "metadata": r.get("metadata", {}),
                    "method": "embedding"
                }
                for r in results
            ]
        except Exception:
            return []

    def _reciprocal_rank_fusion(self, result_lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion for combining multiple retrieval results."""
        score_map = {}
        for results in result_lists:
            for rank, item in enumerate(results):
                text_key = item.get("text", "")
                if text_key not in score_map:
                    score_map[text_key] = {"text": text_key, "metadata": item.get("metadata", {})}
                score_map[text_key]["score"] = score_map[text_key].get("score", 0) + 1 / (k + rank + 1)
        fused = list(score_map.values())
        fused.sort(key=lambda x: x.get("score", 0), reverse=True)
        return fused

    def index_corpus(self, chunks: List[Dict[str, Any]]):
        """Index corpus for BM25 search."""
        if not chunks:
            return
        self._bm25_corpus = chunks
        texts = [chunk["text"] for chunk in chunks]
        tokenized_texts = bm25s.tokenize(texts)
        self._bm25_index = bm25s.BM25()
        self._bm25_index.index(tokenized_texts)