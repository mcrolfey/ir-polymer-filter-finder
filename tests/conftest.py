import pytest

from ir_filter import tools


@pytest.fixture(autouse=True)
def _demo_library(monkeypatch):
    """Tests use the synthetic library with known answers, never the built real one."""
    monkeypatch.setenv("IRFF_LIBRARY", "demo")
    tools.get_library.cache_clear()
    yield
    tools.get_library.cache_clear()
