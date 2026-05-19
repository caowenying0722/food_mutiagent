"""Document parser using Docling for PDF/image/table extraction."""

from typing import List, Dict, Any
from pathlib import Path
from langchain_openai import ChatOpenAI
from src.config import CONFIG


class DocumentParser:
    """Parses documents (PDF, images, tables) using Docling."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    async def parse(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse a document and extract text chunks with metadata."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        chunks = []

        if path.suffix.lower() == ".pdf":
            chunks = await self._parse_pdf(path)
        elif path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            chunks = await self._parse_image(path)
        elif path.suffix.lower() in [".txt", ".md"]:
            chunks = await self._parse_text(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        return chunks

    async def _parse_pdf(self, path: Path) -> List[Dict[str, Any]]:
        """Parse PDF using Docling."""
        try:
            from docling.document import Document
            from docling.datamodel.base_models import InputFormat

            doc = Document(input_format=InputFormat.PDF)
            result = await doc.process(path)

            chunks = []
            for item in result.items:
                if hasattr(item, "text") and item.text:
                    chunks.append({
                        "text": item.text,
                        "metadata": {
                            "source": str(path),
                            "page": getattr(item, "page", None),
                            "type": "pdf_text"
                        }
                    })
                if hasattr(item, "table") and item.table:
                    table_text = self._table_to_text(item.table)
                    chunks.append({
                        "text": table_text,
                        "metadata": {
                            "source": str(path),
                            "page": getattr(item, "page", None),
                            "type": "pdf_table"
                        }
                    })

            return chunks if chunks else await self._fallback_parse(path)
        except ImportError:
            return await self._fallback_parse(path)

    async def _parse_image(self, path: Path) -> List[Dict[str, Any]]:
        """Parse image using Docling OCR."""
        try:
            from docling.document import Document
            from docling.datamodel.base_models import InputFormat

            doc = Document(input_format=InputFormat.IMAGE)
            result = await doc.process(path)

            chunks = []
            for item in result.items:
                if hasattr(item, "text") and item.text:
                    chunks.append({
                        "text": item.text,
                        "metadata": {
                            "source": str(path),
                            "type": "image_text"
                        }
                    })

            return chunks if chunks else [{"text": "", "metadata": {"source": str(path), "type": "image_empty"}}]
        except ImportError:
            return [{"text": "", "metadata": {"source": str(path), "type": "image_import_error"}}]

    async def _parse_text(self, path: Path) -> List[Dict[str, Any]]:
        """Parse plain text/markdown files."""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = await self._recursive_semantic_split(content)
        return [
            {
                "text": chunk,
                "metadata": {"source": str(path), "type": "text"}
            }
            for chunk in chunks
        ]

    async def _recursive_semantic_split(self, text: str, max_chunk_size: int = 512) -> List[str]:
        """Split text into semantically coherent chunks."""
        prompt = f"""Split the following text into semantic chunks for RAG indexing.
Each chunk should be 2-3 sentences long and represent a coherent topic.

Text:
{text}

Respond with JSON array of chunks (strings). Maximum {max_chunk_size} characters per chunk.
"""
        response = await self.llm.ainvoke(prompt)
        content = response.content

        if isinstance(content, str):
            import json
            try:
                chunks = json.loads(content)
                if isinstance(chunks, list):
                    return [str(c) for c in chunks]
            except json.JSONDecodeError:
                pass

        return [text] if text else []

    def _table_to_text(self, table) -> str:
        """Convert table to text representation."""
        try:
            from docling.datamodel.table import Table

            if isinstance(table, Table):
                return str(table.to_dataframe())
        except Exception:
            pass
        return str(table)

    async def _fallback_parse(self, path: Path) -> List[Dict[str, Any]]:
        """Fallback parsing when Docling is not available."""
        import pypdf

        chunks = []
        reader = pypdf.PdfReader(path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                semantic_chunks = await self._recursive_semantic_split(text)
                for chunk in semantic_chunks:
                    chunks.append({
                        "text": chunk,
                        "metadata": {
                            "source": str(path),
                            "page": page_num + 1,
                            "type": "pdf_fallback"
                        }
                    })
        return chunks