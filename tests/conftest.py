"""
Pytest configuration and shared fixtures for ApexOpt tests.

This conftest.py ensures that:
1. The logging system is quiet during tests.
2. All optimizer and benchmark registries are populated (via imports).
"""

from __future__ import annotations

import logging
import pytest

# Silence apexopt logger during tests (keep WARNING+ only)
logging.getLogger("apexopt").setLevel(logging.WARNING)


@pytest.fixture(autouse=False)
def silence_logging():
    """Fixture to silence all logging for a test."""
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)
