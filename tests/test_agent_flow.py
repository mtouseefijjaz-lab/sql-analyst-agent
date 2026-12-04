import pytest

from agent import (AnalysisResult, FatalAgentError, MAX_RETRIES, SQLGeneration, SchemaSelection,
                   build_graph, stream_agent)
from database import DatabaseManager
from fake_llm import FakeLLM
from sample_data import generate_sample_data


@pytest.fixture()
def db():
    d = DatabaseManager()
    d.load_dataframes(generate_sample_data())
    return d


SEL = SchemaSelection(intent="top products", relevant_tables=["products", "nonexistent"], relevant_columns=[])
GOOD = SQLGeneration(reasoning="ok", sql="```sql\nSELECT category, SUM(unit_price) AS total FROM products GROUP BY category;\n```")
ANALYSIS = AnalysisResult(chart_type="bar", x_axis="category", y_axis="total",
                          executive_summary="Electronics leads.", key_insights=["a", "b", "c"])


def run(db, llm, question="q", history=None):
    final = {}
    for update in stream_agent(build_graph(db, llm), question, history):
        for _, out in update.items():
            final.update({k: v for k, v in out.items() if k != "steps"})
    return final


def test_happy_path(db):
    final = run(db, FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [GOOD], "AnalysisResult": [ANALYSIS]}))
    assert final["error"] is None and final["retries"] == 0
    assert final["analysis"].chart_type == "bar" and len(final["df"]) == 5


def test_self_correction_repairs_bad_column(db):
    bad = SQLGeneration(reasoning="x", sql="SELECT nope FROM products")
    llm = FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [bad, GOOD], "AnalysisResult": [ANALYSIS]})
    final = run(db, llm)
    assert final["error"] is None and final["retries"] == 1
    repair_prompt = [p for name, p in llm.prompts if name == "SQLGeneration"][1]
    assert "previous query FAILED" in repair_prompt and "no such column" in repair_prompt


def test_destructive_sql_is_blocked_then_run_fails_after_retries(db):
    evil = SQLGeneration(reasoning="x", sql="DROP TABLE products")
    final = run(db, FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [evil], "AnalysisResult": [ANALYSIS]}))
    assert final["error"] and "GUARDRAIL" in final["error"]
    assert final["retries"] == MAX_RETRIES + 1
    assert "products" in db.list_tables()


def test_hallucinated_chart_columns_are_dropped(db):
    wrong = AnalysisResult(chart_type="bar", x_axis="made_up", y_axis="total", executive_summary="s")
    final = run(db, FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [GOOD], "AnalysisResult": [wrong]}))
    assert final["analysis"].chart_type == "none"


def test_summary_failure_falls_back_instead_of_losing_the_result(db):
    llm = FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [GOOD], "AnalysisResult": [RuntimeError("boom")]})
    final = run(db, llm)
    assert final["error"] is None and final["analysis"].chart_type == "bar"  # auto-chart heuristic
    assert "automatic written summary was unavailable" in final["analysis"].executive_summary


def test_schema_selection_failure_degrades_to_full_schema(db):
    llm = FakeLLM({"SchemaSelection": [RuntimeError("boom")], "SQLGeneration": [GOOD], "AnalysisResult": [ANALYSIS]})
    assert run(db, llm)["error"] is None


def test_auth_errors_abort_immediately(db):
    llm = FakeLLM({"SchemaSelection": [RuntimeError("Error code: 401 - invalid_api_key")]})
    with pytest.raises(FatalAgentError):
        run(db, llm)


def test_follow_up_history_reaches_the_prompt(db):
    llm = FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [GOOD], "AnalysisResult": [ANALYSIS]})
    run(db, llm, "and now by month?", history=[{"question": "revenue by category", "sql": "SELECT 1"}])
    assert any("revenue by category" in p for name, p in llm.prompts if name == "SQLGeneration")


def test_retired_model_aborts_immediately_with_clear_error(db):
    err = RuntimeError("Error code: 404 - {'error': {'message': 'The model `x` does not exist or you do not have access to it.', 'code': 'model_not_found'}}")
    with pytest.raises(FatalAgentError):
        run(db, FakeLLM({"SchemaSelection": [SEL], "SQLGeneration": [err]}))


def test_model_names_are_overridable(monkeypatch):
    from agent import get_llm
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.6-27b")
    assert get_llm("groq", "k" * 20).model_name == "qwen/qwen3.6-27b"
    monkeypatch.delenv("GROQ_MODEL")
    assert get_llm("groq", "k" * 20).model_name == "openai/gpt-oss-120b"


def test_tool_use_failed_falls_back_to_json_schema_mode(db):
    from agent import _structured

    class Flaky:
        def __init__(self):
            self.methods = []

        def with_structured_output(self, model, method=None, **kw):
            self.methods.append(method)
            outer = self

            class R:
                def invoke(self, messages):
                    if method == "function_calling":
                        raise RuntimeError("GroqException: tool_use_failed: attempted to call tool 'json'")
                    return GOOD
            return R()

    llm = Flaky()
    assert _structured(llm, SQLGeneration, "s", "h") is GOOD
    assert llm.methods == ["function_calling", "json_schema"]
