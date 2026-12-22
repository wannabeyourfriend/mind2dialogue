"""Shared pytest fixtures for the Mind2Dialogue test suite."""

from __future__ import annotations

import pytest

from tests.fakes import FakeLLM


@pytest.fixture
def fake_llm() -> FakeLLM:
    """Empty FakeLLM. Tests queue responses via `fake_llm.queue(call_type, content)`."""
    return FakeLLM()
