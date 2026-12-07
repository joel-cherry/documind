"""Smoke test of the whole Streamlit app, run headlessly with Streamlit's AppTest.

Uses the real embedding model (skipped if unavailable) and a mocked Gemini.
"""

from pathlib import Path

import pytest

from src.rag_pipeline import GeminiLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def fake_generate(self, prompt: str) -> str:
    if "fact-checker" in prompt:  # the faithfulness judge prompt
        return '{"claims": [{"claim": "x", "supported": true}]}'
    return "A family membership costs EUR 95 per year. [Source 1]"


@pytest.fixture
def app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    try:
        from src.embeddings import Embedder

        Embedder()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Embedding model unavailable: {exc}")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-tests")
    monkeypatch.setenv("DOCUMIND_RESULTS_DIR", str(tmp_path))  # never touch real results
    monkeypatch.setattr(GeminiLLM, "generate", fake_generate)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def go_to(at, page_label: str):
    at.sidebar.radio[0].set_value(page_label).run()


def test_dashboard_renders(app):
    assert not app.exception
    assert app.title[0].value == "DocuMind"


def test_load_sample_and_chat(app):
    go_to(app, "📄 Documents")
    [b for b in app.button if "Load sample" in b.label][0].click().run()
    assert not app.exception
    assert any("greenleaf_handbook.pdf" in s.value for s in app.success)

    go_to(app, "💬 Chat")
    app.chat_input[0].set_value("How much does a family membership cost?").run()
    assert not app.exception
    assert len(app.chat_message) == 2  # user + assistant
    assert "EUR 95" in app.chat_message[1].markdown[0].value

    go_to(app, "🏠 Dashboard")
    assert not app.exception
    questions_asked = [m for m in app.metric if m.label == "Questions asked"][0]
    assert questions_asked.value == "1"


def test_evaluation_page_runs_both_modes(app, tmp_path):
    go_to(app, "📊 Evaluation")
    assert not app.exception
    assert app.title[0].value == "📊 Evaluation"

    [b for b in app.button if "retrieval evaluation" in b.label][0].click().run()
    assert not app.exception
    assert (tmp_path / "retrieval_latest.json").exists()

    app.number_input[0].set_value(0.0).run()  # no pause between mocked calls
    [b for b in app.button if "full evaluation" in b.label][0].click().run()
    assert not app.exception
    assert (tmp_path / "full_latest.json").exists()
    assert any(m.label == "Faithfulness" for m in app.metric)
