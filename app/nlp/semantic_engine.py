"""
Semantic Engine — Wellbeing Detective NLP Pipeline

Generates 384-dimensional dense vector embeddings using `all-MiniLM-L6-v2`.
Manages cosine similarity calculations, SHA-256 cache validation, compressed .npz
persistence, and top-k semantic retrieval across past journal entries.

═══════════════════════════════════════════════════════════════════════════════
 DESIGN & PERSISTENCE
═══════════════════════════════════════════════════════════════════════════════
- Embeddings are persisted in `data/embeddings/entry_{id}_sent_{idx}.npz`.
- Metadata (file path, sentence text, SHA256 hash) is tracked in SQLite.
- Vector comparison uses unit-normalized dot products for maximum speed.
- Corrupted or missing .npz files trigger automated regeneration without pipeline crashes.
"""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
DEFAULT_SIMILARITY_THRESHOLD = 0.50
STORAGE_DIR = Path("data/embeddings")


@dataclass
class SimilarMatch:
    """A semantic similarity result."""
    entry_id: int
    sentence_index: int
    sentence_text: str
    similarity_score: float
    aspect: Optional[str] = None


class SemanticEngine:
    """
    Sentence transformer embedding generation, cache management, and vector search.
    """

    def __init__(self, storage_dir: Union[str, Path] = STORAGE_DIR) -> None:
        from app.nlp.model_registry import ModelRegistry
        self._registry = ModelRegistry
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Embedding Generation
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate a normalized 384-dimensional dense vector for a text string.
        Returns a float32 array of shape (384,).
        Empty or whitespace-only inputs return a zero vector.
        """
        if not text or not text.strip():
            return np.zeros(EMBEDDING_DIM, dtype=np.float32)

        model = self._registry.get_sentence_transformer()
        vector = model.encode(text.strip(), convert_to_numpy=True, show_progress_bar=False)

        # Normalize to unit length for fast dot-product cosine similarity
        norm = np.linalg.norm(vector)
        if norm > 1e-9:
            vector = vector / norm
        return vector.astype(np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Batch embed a list of sentences.
        Returns float32 array of shape (len(texts), 384).
        """
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        cleaned_texts = [t.strip() if t and t.strip() else "" for t in texts]
        non_empty = [t for t in cleaned_texts if t]

        if not non_empty:
            return np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)

        model = self._registry.get_sentence_transformer()
        encoded = model.encode(cleaned_texts, convert_to_numpy=True, show_progress_bar=False)

        # Unit-normalize row-wise
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        normalized = encoded / norms
        return normalized.astype(np.float32)

    # ------------------------------------------------------------------
    # Hashing & Cache Validation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_hash(text: str) -> str:
        """Generate SHA-256 hash of normalized text for cache invalidation."""
        norm_text = text.strip().lower().encode("utf-8")
        return hashlib.sha256(norm_text).hexdigest()

    def get_embedding_path(self, entry_id: int, sentence_index: int) -> Path:
        """Determine canonical .npz file path on disk."""
        return self.storage_dir / f"entry_{entry_id}_sent_{sentence_index}.npz"

    def save_embedding(
        self,
        entry_id: int,
        sentence_index: int,
        text: str,
        embedding: np.ndarray,
    ) -> str:
        """
        Save embedding array to compressed .npz archive.
        Returns the string path to the saved file.
        """
        file_path = self.get_embedding_path(entry_id, sentence_index)
        text_hash = self.compute_hash(text)

        np.savez_compressed(
            file_path,
            embedding=embedding.astype(np.float32),
            text_hash=text_hash,
            entry_id=entry_id,
            sentence_index=sentence_index,
        )
        return str(file_path)

    def load_embedding(
        self,
        file_path: Union[str, Path],
        expected_hash: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Load an embedding from disk.
        Returns None if file does not exist, is corrupted, or hash does not match.
        """
        path = Path(file_path)
        if not path.is_file():
            return None

        try:
            with np.load(path) as data:
                if "embedding" not in data:
                    logger.warning(f"Corrupted embedding file {path}: missing 'embedding' key.")
                    return None

                if expected_hash is not None and "text_hash" in data:
                    stored_hash = str(data["text_hash"])
                    if stored_hash != expected_hash:
                        logger.debug(f"Cache miss: hash mismatch in {path}.")
                        return None

                vec = data["embedding"]
                if vec.shape != (EMBEDDING_DIM,):
                    logger.warning(f"Embedding shape mismatch in {path}: expected ({EMBEDDING_DIM},), got {vec.shape}.")
                    return None

                return vec.astype(np.float32)

        except Exception as exc:
            logger.warning(f"Failed to load embedding from {path}: {exc}")
            return None

    # ------------------------------------------------------------------
    # Cosine Similarity & Search
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two 1D vectors.
        Returns float between -1.0 and 1.0 (typically 0.0 to 1.0 for sentence vectors).
        """
        if vec_a is None or vec_b is None:
            return 0.0

        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        if norm_a < 1e-9 or norm_b < 1e-9:
            return 0.0

        dot = np.dot(vec_a, vec_b)
        sim = dot / (norm_a * norm_b)
        return float(np.clip(sim, -1.0, 1.0))

    def find_similar(
        self,
        query: Union[str, np.ndarray],
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> List[SimilarMatch]:
        """
        Find top-k most similar sentences from candidate records.

        Each candidate dict must contain:
          - entry_id: int
          - sentence_index: int
          - sentence_text: str
          - embedding: np.ndarray (or embedding_path / text_hash to load)

        Returns sorted list of SimilarMatch (highest similarity first).
        """
        if isinstance(query, str):
            query_vec = self.embed_text(query)
        else:
            query_vec = query

        if query_vec is None or np.linalg.norm(query_vec) < 1e-9:
            return []

        results: List[SimilarMatch] = []

        for cand in candidates:
            cand_vec = cand.get("embedding")
            if cand_vec is None and "embedding_path" in cand:
                cand_vec = self.load_embedding(
                    cand["embedding_path"], expected_hash=cand.get("text_hash")
                )

            if cand_vec is None:
                continue

            sim = self.cosine_similarity(query_vec, cand_vec)
            if sim >= threshold:
                results.append(
                    SimilarMatch(
                        entry_id=cand["entry_id"],
                        sentence_index=cand["sentence_index"],
                        sentence_text=cand["sentence_text"],
                        similarity_score=round(sim, 4),
                        aspect=cand.get("aspect"),
                    )
                )

        # Sort descending by similarity score
        results.sort(key=lambda m: m.similarity_score, reverse=True)
        return results[:top_k]


# Global singleton instance
semantic_engine = SemanticEngine()
