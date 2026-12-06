"""Shared pytest fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _llm_model_env(monkeypatch):
    """LLM backends need an explicit model; tests use a neutral placeholder name."""
    monkeypatch.setenv("LLM_MODEL", "test-model")
