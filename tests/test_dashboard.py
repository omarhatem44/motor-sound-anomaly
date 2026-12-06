"""Smoke test: the dashboard script runs top to bottom without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "src" / "motorsound" / "dashboard.py"


def test_dashboard_renders_demo():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert any("Motor Sound Monitor" in t.value for t in at.title)
