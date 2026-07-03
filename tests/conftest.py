"""Shared test setup.

Every test runs with sockets disabled and COHERE_API_KEY removed from the
environment, which makes the replay-only guarantee a hard property of the
suite rather than a convention: any code path that tries to reach the
network fails loudly.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network_no_key(monkeypatch):
    def guard(*args, **kwargs):
        raise RuntimeError("network access attempted during tests")

    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
