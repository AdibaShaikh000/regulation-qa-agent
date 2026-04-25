"""ChromaDB semantic cache for regulation text — stores chunked CFR sections with local embeddings."""

import asyncio
from typing import Any

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 100

_chroma_store: "ChromaStore | None" = None


def _chunk_text(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks of approximately chunk_size characters."""
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class ChromaStore:
    """Semantic cache backed by ChromaDB and sentence-transformers embeddings."""

    def __init__(self) -> None:
        """Prepare settings; ChromaDB collection is created lazily on first use."""
        self._settings = get_settings()
        self._collection: Any = None
        self._embedding_fn: Any = None

    def _get_collection(self) -> Any:
        """Return the ChromaDB collection, initialising client and embeddings on first call."""
        if self._collection is not None:
            return self._collection

        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=self._settings.chroma_persist_dir)
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self._collection = client.get_or_create_collection(
            name=self._settings.chroma_collection,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s' ready at %s",
            self._settings.chroma_collection,
            self._settings.chroma_persist_dir,
        )
        return self._collection

    async def add_section(self, section_id: str, text: str, metadata: dict) -> None:
        """Chunk text and add all chunks to the collection with section metadata."""
        chunks = _chunk_text(text)
        collection = await asyncio.to_thread(self._get_collection)

        ids = [f"{section_id}::chunk::{i}" for i in range(len(chunks))]
        metadatas = [
            {**metadata, "section_id": section_id, "chunk_index": i}
            for i in range(len(chunks))
        ]

        await asyncio.to_thread(
            collection.add,
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
        )
        logger.debug("Cached %d chunks for section %s", len(chunks), section_id)

    async def search(
        self, query: str, top_k: int = 5, filter_part: str | None = None
    ) -> list[Document]:
        """Semantic similarity search; optionally filter by CFR part number."""
        collection = await asyncio.to_thread(self._get_collection)

        where: dict | None = {"part": {"$eq": filter_part}} if filter_part else None

        try:
            results = await asyncio.to_thread(
                collection.query,
                query_texts=[query],
                n_results=min(top_k, collection.count() or 1),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning("ChromaDB search error: %s", exc)
            return []

        docs: list[Document] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        for content, meta in zip(documents, metadatas):
            docs.append(Document(page_content=content, metadata=meta or {}))
        return docs

    async def section_cached(self, section_id: str) -> bool:
        """Return True if at least one chunk exists for this section_id."""
        try:
            collection = await asyncio.to_thread(self._get_collection)
            result = await asyncio.to_thread(
                collection.get,
                where={"section_id": {"$eq": section_id}},
                limit=1,
                include=[],
            )
            return bool(result and result.get("ids"))
        except Exception as exc:
            logger.warning("section_cached check failed for %s: %s", section_id, exc)
            return False

    async def invalidate_section(self, section_id: str) -> None:
        """Delete all chunks associated with a section_id."""
        try:
            collection = await asyncio.to_thread(self._get_collection)
            result = await asyncio.to_thread(
                collection.get,
                where={"section_id": {"$eq": section_id}},
                include=[],
            )
            ids_to_delete = result.get("ids", [])
            if ids_to_delete:
                await asyncio.to_thread(collection.delete, ids=ids_to_delete)
                logger.info("Invalidated %d chunks for section %s", len(ids_to_delete), section_id)
        except Exception as exc:
            logger.error("invalidate_section failed for %s: %s", section_id, exc)

    async def get_stats(self) -> dict:
        """Return basic statistics about the collection."""
        try:
            collection = await asyncio.to_thread(self._get_collection)
            count = await asyncio.to_thread(collection.count)
            return {"total_chunks": count, "collection_name": self._settings.chroma_collection}
        except Exception as exc:
            logger.error("get_stats failed: %s", exc)
            return {"total_chunks": 0, "collection_name": self._settings.chroma_collection}


def get_chroma_store() -> ChromaStore:
    """Return the shared ChromaStore singleton, creating it on first call."""
    global _chroma_store
    if _chroma_store is None:
        _chroma_store = ChromaStore()
    return _chroma_store
