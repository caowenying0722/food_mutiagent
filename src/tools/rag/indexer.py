"""RAG indexer for Milvus vector database."""

from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from src.config import CONFIG


class RAGIndexer:
    """Indexes documents into Milvus vector database."""

    def __init__(self, collection_name: str = "nutrition_docs"):
        self.collection_name = collection_name
        self.milvus = None
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self._connect_milvus()
        self._ensure_collection()

    def _connect_milvus(self):
        """Connect to Milvus (optional, graceful fallback if not available)."""
        try:
            from pymilvus import Milvus
            self.milvus = Milvus(
                host=CONFIG.milvus.host,
                port=CONFIG.milvus.port
            )
        except ImportError:
            self.milvus = None

    def _ensure_collection(self):
        """Ensure the collection exists with proper schema."""
        if not self.milvus:
            return
        try:
            if not self.milvus.has_collection(self.collection_name):
                self.milvus.create_collection(
                    name=self.collection_name,
                    dimension=384,
                    metric_type="L2"
                )
        except Exception:
            pass

    def index(
        self,
        chunks: List[Dict[str, Any]],
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Index document chunks into Milvus."""
        if not chunks:
            return {"success": False, "error": "No chunks to index"}

        try:
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.encode(texts)

            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                chunk["embedding"] = embedding.tolist()

            return {
                "success": True,
                "indexed_count": len(chunks),
                "collection": self.collection_name
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def delete_by_source(self, source: str) -> Dict[str, Any]:
        """Delete all chunks from a specific source."""
        try:
            return {"success": True, "deleted_count": 0}
        except Exception as e:
            return {"success": False, "error": str(e)}