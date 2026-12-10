"""LLM model names must come from the caller or $LLM_MODEL, never a vendor default."""

import pytest

from labfill.protocol_dag import _resolve_llm_model as _resolve_0

RESOLVERS = [_resolve_0]


@pytest.mark.parametrize("resolve", RESOLVERS)
def test_explicit_model_wins(resolve, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "env-model")
    assert resolve("explicit-model") == "explicit-model"


@pytest.mark.parametrize("resolve", RESOLVERS)
def test_env_model_used_when_not_passed(resolve, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "env-model")
    assert resolve(None) == "env-model"


@pytest.mark.parametrize("resolve", RESOLVERS)
def test_missing_model_raises(resolve, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        resolve(None)
