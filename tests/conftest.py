"""
Pytest configuration and shared fixtures for Wellbeing Detective tests.
"""
from __future__ import annotations

import os
import sys
from typing import Generator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.config import settings
from app.models.database import Base, create_all_tables
from app.nlp.llm_client import gemini_client
from app.nlp.model_registry import ModelRegistry
from tests.mock_gemini import mock_analyze_journal


@pytest.fixture(scope="session", autouse=True)
def initialize_nlp_models():
    """Ensure NLP models in ModelRegistry are loaded for all tests."""
    if not ModelRegistry._initialized:
        ModelRegistry.initialize(settings)


@pytest.fixture(autouse=True)
def mock_gemini_by_default(monkeypatch, request):
    """
    Mock GeminiClient.analyze_journal in all non-integration tests so normal
    pytest runs never make real paid Gemini API calls.
    """
    if request.node.get_closest_marker("integration"):
        return
    monkeypatch.setattr(gemini_client, "analyze_journal", mock_analyze_journal)


@pytest.fixture(scope="session")
def test_db_engine():
    """In-memory SQLite database engine for testing."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def db_session(test_db_engine) -> Generator[Session, None, None]:
    """Provide a transactional database session rolled back after each test."""
    connection = test_db_engine.connect()
    transaction = connection.begin()
    session = sessionmaker(bind=connection)()

    yield session

    session.close()
    transaction.rollback()
    connection.close()
