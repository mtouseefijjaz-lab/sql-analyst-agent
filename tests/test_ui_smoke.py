"""Headless UI smoke test: loads the real Streamlit script and drives it with a scripted LLM."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

import agent
from agent import AnalysisResult, SQLGeneration, SchemaSelection
from fake_llm import FakeLLM

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def fake_llm(monkeypatch):
    llm = FakeLLM({
        "SchemaSelection": [SchemaSelection(intent="revenue by category", relevant_tables=["products"])],
        "SQLGeneration": [SQLGeneration(reasoning="r", sql="SELECT category, SUM(unit_price) AS total FROM products GROUP BY category")],
        "AnalysisResult": [AnalysisResult(chart_type="bar", x_axis="category", y_axis="total",
                                          executive_summary="Electronics leads.", key_insights=["Insight one"])],
    })
    monkeypatch.setattr(agent, "get_llm", lambda provider, key: llm)
    return llm


def test_empty_state_then_question_flow(fake_llm, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-test-not-real")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.button(key="cta_sample").click().run()           # one-click sample dataset
    assert not at.exception and len(at.metric) >= 3
    at.chat_input[0].set_value("revenue by category").run()
    assert not at.exception, [e.value for e in at.exception]
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    assert at.session_state["messages"][1]["error"] is None
    assert any("Electronics leads." in md.value for md in at.markdown)
    assert len(at.get("plotly_chart")) == 1


def test_missing_key_surfaces_friendly_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button(key="cta_sample").click().run()
    at.chat_input[0].set_value("anything").run()
    assert not at.exception
    assert at.session_state["messages"][1]["fatal"] is True
