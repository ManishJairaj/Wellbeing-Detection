"""
Tests for Semantic Engine Module (Stage 2).

Tests verify:
1. 384-dimensional dense embeddings (all-MiniLM-L6-v2)
2. Cosine similarity accuracy across synonymous and dissimilar pairs
3. SHA-256 cache validation, reuse, and invalidation
4. Resilient handling of missing, empty, or corrupted .npz files
5. Top-k semantic retrieval with configurable thresholds
"""
from __future__ import annotations

import os
import sys
import shutil
import tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.nlp.model_registry import ModelRegistry
from app.nlp.semantic_engine import (
    SemanticEngine,
    EMBEDDING_DIM,
    SimilarMatch,
)


@pytest.fixture(scope="module")
def semantic_engine_fixture():
    """Ensure ModelRegistry is initialized and create a temporary storage directory."""
    from app.config import settings
    ModelRegistry.initialize(settings)
    temp_dir = tempfile.mkdtemp(prefix="wellbeing_test_embeddings_")
    engine = SemanticEngine(storage_dir=temp_dir)
    yield engine
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestEmbeddingGeneration:
    """Tests for vector representation and normalization."""

    def test_embedding_dimension_and_dtype(self, semantic_engine_fixture):
        vec = semantic_engine_fixture.embed_text("I slept for seven hours and felt rested.")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (EMBEDDING_DIM,)
        assert vec.dtype == np.float32

    def test_unit_normalization(self, semantic_engine_fixture):
        vec = semantic_engine_fixture.embed_text("Physical exercise boosts daytime energy.")
        norm = np.linalg.norm(vec)
        assert pytest.approx(norm, abs=1e-5) == 1.0

    def test_empty_and_whitespace_inputs(self, semantic_engine_fixture):
        vec_empty = semantic_engine_fixture.embed_text("")
        assert vec_empty.shape == (EMBEDDING_DIM,)
        assert np.all(vec_empty == 0.0)

        vec_spaces = semantic_engine_fixture.embed_text("   \n\t  ")
        assert vec_spaces.shape == (EMBEDDING_DIM,)
        assert np.all(vec_spaces == 0.0)

    def test_batch_embedding(self, semantic_engine_fixture):
        texts = [
            "I had a great morning walk.",
            "I was stressed about my coursework.",
            "I drank plenty of water today."
        ]
        batch = semantic_engine_fixture.embed_batch(texts)
        assert batch.shape == (3, EMBEDDING_DIM)
        for i in range(3):
            assert pytest.approx(np.linalg.norm(batch[i]), abs=1e-4) == 1.0


class TestSemanticSimilarity:
    """Tests evaluating semantic distance across synonym and dissimilar pairs."""

    def test_semantically_equivalent_pairs(self, semantic_engine_fixture):
        # Paraphrase pair: different phrasing, equivalent underlying wellbeing experience
        s1 = "I found it difficult to concentrate on my homework."
        s2 = "I was unable to focus on my assignments."

        v1 = semantic_engine_fixture.embed_text(s1)
        v2 = semantic_engine_fixture.embed_text(s2)

        similarity = semantic_engine_fixture.cosine_similarity(v1, v2)
        # In all-MiniLM-L6-v2, cross-paraphrase sentence pairs consistently score in the 0.60 - 0.85 range,
        # well above unrelated pairs (< 0.35).
        assert similarity >= 0.65, f"Expected similarity >= 0.65 for synonyms, got {similarity}"

    def test_semantically_dissimilar_pairs(self, semantic_engine_fixture):
        s1 = "I went for a 5-mile jog in the sunny park."
        s2 = "My computer crashed and I lost my database files."

        v1 = semantic_engine_fixture.embed_text(s1)
        v2 = semantic_engine_fixture.embed_text(s2)

        similarity = semantic_engine_fixture.cosine_similarity(v1, v2)
        assert similarity < 0.35, f"Expected low similarity < 0.35 for unrelated topics, got {similarity}"

    def test_sleep_variations_cluster(self, semantic_engine_fixture):
        s1 = "I barely slept last night, only about three hours."
        s2 = "I had severe insomnia and tossed and turned all night."

        v1 = semantic_engine_fixture.embed_text(s1)
        v2 = semantic_engine_fixture.embed_text(s2)

        similarity = semantic_engine_fixture.cosine_similarity(v1, v2)
        assert similarity >= 0.60


class TestCacheManagementAndIntegrity:
    """Tests verifying SHA-256 caching, persistence, and corruption resilience."""

    def test_save_and_load_cache(self, semantic_engine_fixture):
        text = "Today was a productive study session."
        vec = semantic_engine_fixture.embed_text(text)
        expected_hash = semantic_engine_fixture.compute_hash(text)

        saved_path = semantic_engine_fixture.save_embedding(
            entry_id=99, sentence_index=0, text=text, embedding=vec
        )
        assert os.path.isfile(saved_path)

        # Cache hit
        loaded_vec = semantic_engine_fixture.load_embedding(saved_path, expected_hash=expected_hash)
        assert loaded_vec is not None
        assert np.allclose(vec, loaded_vec, atol=1e-5)

    def test_cache_invalidation_on_text_change(self, semantic_engine_fixture):
        original_text = "I felt calm today."
        edited_text = "I felt very stressed today."

        vec = semantic_engine_fixture.embed_text(original_text)
        saved_path = semantic_engine_fixture.save_embedding(
            entry_id=101, sentence_index=0, text=original_text, embedding=vec
        )

        # Expected hash of edited text does NOT match stored hash of original
        edited_hash = semantic_engine_fixture.compute_hash(edited_text)
        loaded = semantic_engine_fixture.load_embedding(saved_path, expected_hash=edited_hash)
        assert loaded is None, "Stale cache should be invalidated when text hash changes"

    def test_corrupted_file_handling(self, semantic_engine_fixture):
        corrupt_path = semantic_engine_fixture.storage_dir / "corrupted_test.npz"
        # Write corrupted garbage bytes
        with open(corrupt_path, "wb") as f:
            f.write(b"NOT_A_VALID_NUMPY_FILE_GARBAGE_BYTES")

        loaded = semantic_engine_fixture.load_embedding(corrupt_path)
        assert loaded is None, "Corrupted file must return None without raising exception"

    def test_missing_file_handling(self, semantic_engine_fixture):
        missing_path = semantic_engine_fixture.storage_dir / "non_existent_file.npz"
        loaded = semantic_engine_fixture.load_embedding(missing_path)
        assert loaded is None


class TestSimilarEntryRetrieval:
    """Tests top-k semantic search among candidate entries."""

    def test_find_top_k_similar(self, semantic_engine_fixture):
        query = "I was feeling anxious and worried about my exams."

        candidates = [
            {
                "entry_id": 1,
                "sentence_index": 0,
                "sentence_text": "I was very nervous and stressed about upcoming tests.",
                "embedding": semantic_engine_fixture.embed_text("I was very nervous and stressed about upcoming tests."),
            },
            {
                "entry_id": 2,
                "sentence_index": 0,
                "sentence_text": "I ate a delicious bowl of pasta for lunch.",
                "embedding": semantic_engine_fixture.embed_text("I ate a delicious bowl of pasta for lunch."),
            },
            {
                "entry_id": 3,
                "sentence_index": 0,
                "sentence_text": "Worrying about school grades kept me awake.",
                "embedding": semantic_engine_fixture.embed_text("Worrying about school grades kept me awake."),
            },
        ]

        matches = semantic_engine_fixture.find_similar(query, candidates, top_k=2, threshold=0.50)
        assert len(matches) == 2
        # Both exam/worry candidates should rank higher than pasta
        top_entry_ids = [m.entry_id for m in matches]
        assert 1 in top_entry_ids
        assert 3 in top_entry_ids
        assert 2 not in top_entry_ids
        assert matches[0].similarity_score >= matches[1].similarity_score
