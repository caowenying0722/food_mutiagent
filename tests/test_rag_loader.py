"""Test RAG loader and retrieval functionality."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add project root
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


class TestRAGLoader:
    """Verify that the RAG loader can load and index documents."""

    def test_load_documents(self):
        """Corpus file exists and contains valid documents."""
        from src.tools.rag.loader import load_documents, reset_rag

        reset_rag()  # Start clean

        docs = load_documents()
        assert len(docs) > 0, "Corpus should contain documents"
        assert all("text" in d for d in docs), "Every doc must have 'text'"
        assert all("metadata" in d for d in docs), "Every doc must have 'metadata'"
        print(f"Loaded {len(docs)} documents")

        # Spot-check content
        samples_with_text = [d for d in docs if len(d["text"]) > 50]
        assert len(samples_with_text) > 100, "Most docs should have useful text content"

    def test_corpus_has_variety(self):
        """Documents cover multiple categories."""
        from src.tools.rag.loader import load_documents, reset_rag

        reset_rag()
        docs = load_documents()

        categories = set()
        for d in docs:
            cat = d["metadata"].get("category", "")
            if cat:
                categories.add(cat)
        print(f"Categories: {sorted(categories)[:20]}...")
        assert len(categories) > 5, "Should cover multiple food categories"


class TestRAGRetrieval:
    """Verify search returns useful results."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from src.tools.rag.loader import init_rag, reset_rag

        reset_rag()
        self.retriever = init_rag()

    def test_search_finds_relevant_docs(self):
        """BM25 search returns documents relevant to the query."""
        result = self.retriever.retrieve("鸡胸肉", top_k=5)

        assert result["success"], "Search should succeed"
        results = result["results"]
        assert len(results) > 0, "Should find docs about 鸡胸肉"

        # Check that results contain relevant text
        combined_text = " ".join(r.get("text", "") for r in results[:3])
        assert len(combined_text) > 50, "Results should have meaningful content"
        print(f"Query: 鸡胸肉 → {len(results)} results")
        for i, r in enumerate(results[:3]):
            print(f"  {i+1}. score={r['score']:.4f} | {r['text'][:100]}...")

    def test_search_nutrition_knowledge(self):
        """RAG can answer conceptual nutrition questions."""
        result = self.retriever.retrieve("减脂饮食应该怎么吃", top_k=3)

        assert result["success"]
        results = result["results"]
        assert len(results) > 0, "Should find nutrition knowledge docs"
        print(f"Query: 减脂饮食应该怎么吃 → {len(results)} results")
        for i, r in enumerate(results[:3]):
            print(f"  {i+1}. score={r['score']:.4f} | {r['text'][:120]}...")

    def test_search_chinese_food(self):
        """RAG handles Chinese food names."""
        result = self.retriever.retrieve("白菜的营养价值", top_k=5)

        assert result["success"]
        results = result["results"]
        assert len(results) > 0, "Should find docs about 白菜"
        print(f"Query: 白菜的营养价值 → {len(results)} results")
        for i, r in enumerate(results[:3]):
            print(f"  {i+1}. score={r['score']:.4f} | {r['text'][:120]}...")

    def test_hardcoded_knowledge_works(self):
        """General nutrition knowledge is findable."""
        result = self.retriever.retrieve("碳水化合物", top_k=3)

        assert result["success"]
        results = result["results"]
        assert len(results) > 0
        texts = [r["text"] for r in results]
        has_carb_info = any("碳水" in t for t in texts)
        assert has_carb_info, "Should find carbohydrate-related docs"
        print(f"Query: 碳水化合物 → {len(results)} results with relevant info: {has_carb_info}")

    def test_empty_query_graceful(self):
        """Empty queries don't crash."""
        result = self.retriever.retrieve("xyz_not_a_food_999", top_k=3)
        assert result["success"]
        # May return results (BM25 with no match) or empty, both are fine
        print(f"Query: nonsense → success={result['success']}, results={len(result['results'])}")


class TestRAGIntegration:
    """Integration: RAG works through the orchestrator path."""

    def test_simple_query_fallback_reaches_rag(self):
        """When Text2SQL fails, RAG should be tried."""
        from src.tools.rag.loader import get_rag_retriever, reset_rag

        reset_rag()
        retriever = get_rag_retriever()

        # Simulate a query that won't match any database food
        result = retriever.retrieve("藜麦的营养成分是什么", top_k=5)

        assert result["success"]
        results = result["results"]
        assert len(results) > 0, "RAG should have nutrition info even for foods not in DB"
        print(f"Query: 藜麦的营养成分 → {len(results)} results")

    def test_singleton_behavior(self):
        """get_rag_retriever returns the same instance."""
        from src.tools.rag.loader import get_rag_retriever, reset_rag

        reset_rag()
        r1 = get_rag_retriever()
        r2 = get_rag_retriever()
        assert r1 is r2, "Should return the same singleton instance"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
