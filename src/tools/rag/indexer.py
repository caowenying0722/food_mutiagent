"""RAG indexer for Milvus vector database (supports embedded milvus-lite)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config import CONFIG
from src.logging_config import get_logger

logger = get_logger("nutrition.rag.indexer")

# all-MiniLM-L6-v2 embedding dimension
EMBEDDING_DIM = 384


class RAGIndexer:
    """Indexes documents into Milvus vector database.

    When CONFIG.milvus.use_lite is True (default), uses embedded milvus-lite
    which stores data in a local file. No external server needed.
    """

    def __init__(self, collection_name: str = "nutrition_docs"):
        self.collection_name = collection_name
        self._client = self._connect()

    def _connect(self):
        """Connect to Milvus (lite embedded or external server)."""
        try:
            from pymilvus import MilvusClient

            if CONFIG.milvus.use_lite:
                uri = CONFIG.milvus.lite_db_path
                logger.info(
                    "Connecting to milvus-lite",
                    extra={"payload": {"uri": uri}},
                )
                return MilvusClient(uri)
            else:
                logger.info(
                    "Connecting to Milvus server",
                    extra={"payload": {"host": CONFIG.milvus.host, "port": CONFIG.milvus.port}},
                )
                return MilvusClient(uri=f"http://{CONFIG.milvus.host}:{CONFIG.milvus.port}")
        except ImportError:
            logger.warning("pymilvus not installed, vector search disabled")
            return None
        except Exception as exc:
            logger.warning(
                "Failed to connect to Milvus",
                extra={"payload": {"error": str(exc)}},
            )
            return None

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def collection_exists(self) -> bool:
        if not self._client:
            return False
        try:
            return self._client.has_collection(self.collection_name)
        except Exception:
            return False

    def index(
        self,
        chunks: List[Dict[str, Any]],
        force_rebuild: bool = False,
    ) -> Dict[str, Any]:
        """Index documents into Milvus with embeddings.

        On the first call, creates the collection and inserts all documents.
        On subsequent calls, skips if the collection already exists (unless
        force_rebuild=True).

        Args:
            chunks: List of document dicts with "text" and optional "metadata".
            force_rebuild: If True, drop and recreate the collection.

        Returns:
            Dict with success status and indexing stats.
        """
        if not self._client:
            return {"success": False, "error": "Milvus client not available"}

        if not chunks:
            return {"success": False, "error": "No chunks to index"}

        try:
            # Drop and recreate if forced
            if force_rebuild and self.collection_exists():
                self._client.drop_collection(self.collection_name)
                logger.info(
                    "Dropped existing Milvus collection for rebuild",
                    extra={"payload": {"collection": self.collection_name}},
                )

            # Create collection if needed
            if not self.collection_exists():
                self._client.create_collection(
                    collection_name=self.collection_name,
                    dimension=EMBEDDING_DIM,
                )

            # Get existing count to skip already-indexed docs
            try:
                stats = self._client.get_collection_stats(self.collection_name)
                existing_count = stats.get("row_count", 0)
            except Exception:
                existing_count = 0

            if existing_count >= len(chunks) and not force_rebuild:
                logger.info(
                    "Milvus collection already indexed, skipping",
                    extra={"payload": {"existing": existing_count, "total": len(chunks)}},
                )
                return {
                    "success": True,
                    "indexed_count": existing_count,
                    "skipped": True,
                    "collection": self.collection_name,
                }

            # Only index new documents
            new_chunks = chunks[existing_count:] if existing_count < len(chunks) else []
            if not new_chunks and not force_rebuild:
                return {
                    "success": True,
                    "indexed_count": existing_count,
                    "skipped": True,
                    "collection": self.collection_name,
                }

            # Compute embeddings and insert
            embeddings = self._encode_texts([chunk["text"] for chunk in new_chunks])

            data = []
            for i, (chunk, embedding) in enumerate(zip(new_chunks, embeddings)):
                data.append({
                    "id": existing_count + i,
                    "vector": embedding.tolist(),
                    "text": chunk["text"],
                    "name": chunk.get("metadata", {}).get("name", ""),
                    "category": chunk.get("metadata", {}).get("category", ""),
                    "source": chunk.get("metadata", {}).get("source", ""),
                    "doc_type": chunk.get("metadata", {}).get("doc_type", ""),
                })

            insert_result = self._client.insert(
                collection_name=self.collection_name,
                data=data,
            )

            total = existing_count + len(new_chunks)
            logger.info(
                "Milvus indexing complete",
                extra={
                    "payload": {
                        "new": len(new_chunks),
                        "total": total,
                        "collection": self.collection_name,
                    }
                },
            )

            return {
                "success": True,
                "indexed_count": total,
                "new_count": len(new_chunks),
                "collection": self.collection_name,
            }

        except Exception as exc:
            logger.error(
                "Milvus indexing failed",
                extra={"payload": {"error": str(exc)}},
            )
            return {"success": False, "error": str(exc)}

        finally:
            # Ensure collection is loaded for query (milvus-lite releases on close)
            if self._client and self.collection_exists():
                try:
                    self._client.load_collection(self.collection_name)
                except Exception:
                    pass

    def _encode_texts(self, texts: List[str]) -> "numpy.ndarray":
        """Encode texts into embeddings using sentence-transformers."""
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("all-MiniLM-L6-v2")
            return model.encode(texts, show_progress_bar=True)
        except ImportError:
            raise RuntimeError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to encode texts: {exc}") from exc
