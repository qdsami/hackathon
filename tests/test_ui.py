"""Web interface smoke tests (Streamlit AppTest: no browser, no tokens)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from reqmind.analysis.pipeline import run_pipeline  # noqa: E402
from reqmind.llm.fake import FakeProvider  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "reqmind" / "ui" / "app.py")


def test_ui_starts_without_key():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("не задан" in e.value for e in at.error)  # key status shown, value never printed


def test_ui_shows_existing_report(demo_path):
    res = run_pipeline(str(demo_path), FakeProvider(), "fake-model", "fake")
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["result_json"] = res.model_dump_json()
    at.session_state["md_path"] = ""
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
    labels = [m.label for m in at.metric]
    assert "Требований" in labels and "Нарушений" in labels
    assert any(f.finding_id in e.label for e in at.expander for f in res.confirmed)


def test_ui_offline_run_on_example():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio[1].set_value("Синтетический демо-документ (examples/demo_requirements.md)").run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["result_json"]
    assert any("INCOMPLETE ANALYSIS" in m.value for m in at.markdown)
