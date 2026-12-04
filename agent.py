"""agent.py - LangGraph self-correcting Text-to-SQL agent.

Flow:  schema_analyzer -> sql_generator -> sql_guardrail -> sql_executor -> analyst_and_visualizer
Errors from the guardrail or the database loop back to sql_generator (up to MAX_RETRIES times)
with the failed SQL and error message, so the LLM can repair its own query.
"""

from __future__ import annotations

import operator
import os
import re
from typing import Annotated, Iterator, Literal, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from database import DatabaseManager

MAX_RETRIES = 3
HISTORY_TURNS = 3
FORBIDDEN_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE", "REPLACE",
    "ATTACH", "DETACH", "PRAGMA", "VACUUM", "LOAD_EXTENSION", "REINDEX",
]

PROVIDERS = {
    "Groq · gpt-oss-120b": "groq",
}


class FatalAgentError(Exception):
    """Errors retrying cannot fix (bad API key, no quota). Aborts the run immediately."""


# ============================================================ Pydantic models
class SchemaSelection(BaseModel):
    intent: str = Field(description="One-sentence restatement of what the user wants")
    relevant_tables: list[str] = Field(description="Exact table names needed to answer")
    relevant_columns: list[str] = Field(default_factory=list, description="Columns needed, as table.column")


class SQLGeneration(BaseModel):
    reasoning: str = Field(description="Brief explanation of the query logic")
    sql: str = Field(description="A single valid SQLite SELECT query")

    @field_validator("sql")
    @classmethod
    def clean_sql(cls, v: str) -> str:
        v = re.sub(r"^```(?:sql)?|```$", "", v.strip(), flags=re.I | re.M).strip()
        return v.rstrip(";").strip()


class AnalysisResult(BaseModel):
    chart_type: Literal["bar", "line", "pie", "scatter", "none"] = Field(
        description="Best chart type, or 'none' if a chart adds no value")
    x_axis: Optional[str] = Field(default=None, description="Exact result column for X / categories")
    y_axis: Optional[str] = Field(default=None, description="Exact result column for Y / values (numeric)")
    chart_title: str = Field(default="", description="Short chart title")
    executive_summary: str = Field(description="Clear 2-4 sentence business summary")
    key_insights: list[str] = Field(default_factory=list, description="3-5 concise data-backed insights")


# ================================================================== state
class AgentState(TypedDict, total=False):
    question: str
    history: list
    intent: str
    relevant_schema: str
    sql: str
    reasoning: str
    error: Optional[str]
    retries: int
    df: Optional[pd.DataFrame]
    analysis: Optional[AnalysisResult]
    steps: Annotated[list, operator.add]  # reducer: node outputs are appended, not overwritten


# ============================================================ guardrail
def validate_sql(sql: str) -> tuple[bool, str]:
    """Return (is_safe, message). Only a single read-only SELECT / WITH query is allowed."""
    s = re.sub(r"--[^\n]*", " ", sql)
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"'(?:[^']|'')*'", "''", s)   # ignore words inside string literals
    s = re.sub(r'"[^"]*"', '""', s)          # ignore quoted identifiers
    s = s.strip().rstrip(";").strip()
    if not s:
        return False, "Empty query."
    if ";" in s:
        return False, "Multiple statements are not allowed."
    if not re.match(r"^(SELECT|WITH)\b", s, flags=re.I):
        return False, "Only SELECT queries are allowed."
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", s, flags=re.I):
            return False, f"Blocked keyword detected: {kw}."
    return True, "OK"


# ============================================================ LLM helpers
def get_llm(provider: str, api_key: str):
    """Build the Groq chat model. `provider` is kept for future providers; only 'groq' is supported."""
    if not api_key:
        raise FatalAgentError("Missing Groq API key. Add GROQ_API_KEY to .env or paste it in the sidebar.")
    from langchain_groq import ChatGroq
    # Groq retires models regularly (llama-3.3-70b-versatile was shut down on 2026-08-16).
    # Override with GROQ_MODEL in .env if this default is ever deprecated.
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), api_key=api_key,
                    temperature=0, timeout=60, max_retries=2)


def _is_fatal(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("authenticationerror", "invalid_api_key", "incorrect api key",
                                   "401", "permissiondenied", "insufficient_quota",
                                   "model_not_found", "does not exist or you do not have access",
                                   "decommissioned"))


def _structured(llm, model: type[BaseModel], system: str, human: str):
    """Structured output via function calling; falls back to JSON-schema mode.

    Some models (notably gpt-oss on Groq) occasionally emit a malformed tool call and the
    provider answers 'tool_use_failed'. JSON-schema mode avoids tool calling entirely.
    """
    messages = [("system", system), ("human", human)]
    try:
        return llm.with_structured_output(model, method="function_calling").invoke(messages)
    except Exception as e:  # noqa: BLE001
        text = str(e).lower()
        if "tool_use_failed" in text or "tool call validation" in text:
            return llm.with_structured_output(model, method="json_schema").invoke(messages)
        raise


def _history_text(history: Optional[list]) -> str:
    if not history:
        return ""
    lines = [f"- Q: {h['question']}\n  SQL: {h.get('sql', '')}" for h in history[-HISTORY_TURNS:]]
    return "PREVIOUS QUESTIONS IN THIS CONVERSATION (resolve follow-ups like 'now by month' against these):\n" \
           + "\n".join(lines) + "\n\n"


# ============================================================ chart helpers
def sanitize_chart(res: AnalysisResult, df: pd.DataFrame) -> AnalysisResult:
    """Drop charts that reference hallucinated columns or non-numeric value axes."""
    if res.chart_type == "none":
        return res
    cols = set(df.columns)
    if res.x_axis not in cols or res.y_axis not in cols or not pd.api.types.is_numeric_dtype(df[res.y_axis]):
        res.chart_type = "none"
    return res


def auto_chart(df: pd.DataFrame) -> tuple[str, Optional[str], Optional[str]]:
    """Heuristic chart for fallbacks: one category column + one numeric column."""
    if df.shape[1] == 2 and 2 <= len(df) <= 30:
        a, b = df.columns
        if not pd.api.types.is_numeric_dtype(df[a]) and pd.api.types.is_numeric_dtype(df[b]):
            return "bar", a, b
    return "none", None, None


def _fallback_analysis(df: pd.DataFrame) -> AnalysisResult:
    chart, x, y = auto_chart(df)
    return AnalysisResult(
        chart_type=chart, x_axis=x, y_axis=y,
        executive_summary=(f"The query returned {len(df)} row(s) across {df.shape[1]} column(s). "
                           "An automatic written summary was unavailable, so the raw data is shown below."),
        key_insights=[])


# ============================================================ graph builder
def build_graph(db: DatabaseManager, llm):
    full_schema = db.schema_text()
    all_tables = db.list_tables()

    # ---- Node 1 ----
    def schema_analyzer(state: AgentState) -> dict:
        try:
            sel: SchemaSelection = _structured(
                llm, SchemaSelection,
                "You are a data analyst. Pick the tables and columns needed to answer the question.",
                f"DATABASE SCHEMA:\n{full_schema}\n\n{_history_text(state.get('history'))}"
                f"QUESTION: {state['question']}")
            intent = sel.intent
            tables = [t for t in sel.relevant_tables if t in all_tables] or all_tables
        except Exception as e:  # noqa: BLE001
            if _is_fatal(e):
                raise FatalAgentError(str(e)) from e
            intent, tables = state["question"], all_tables  # degrade gracefully: use full schema
        return {"intent": intent, "relevant_schema": db.schema_text(tables), "retries": 0, "error": None,
                "steps": [f"Schema analysis: tables={tables}; intent={intent}"]}

    # ---- Node 2 ----
    def sql_generator(state: AgentState) -> dict:
        human = (f"SCHEMA:\n{state['relevant_schema']}\n\n{_history_text(state.get('history'))}"
                 f"USER INTENT: {state['intent']}\nQUESTION: {state['question']}")
        if state.get("error"):
            human += (f"\n\nYour previous query FAILED.\nPrevious SQL:\n{state.get('sql', '')}\n"
                      f"Error:\n{state['error']}\nFix the query.")
        attempt = state.get("retries", 0) + 1
        try:
            out: SQLGeneration = _structured(
                llm, SQLGeneration,
                "You write SQLite SELECT queries. Use only tables/columns in the schema. "
                "Return exactly one read-only SELECT statement. Use SQLite date functions "
                "(strftime) for dates. Alias computed columns clearly. Prefer aggregation and add "
                "ORDER BY / LIMIT when the user asks for 'top' or 'best'.", human)
        except Exception as e:  # noqa: BLE001
            if _is_fatal(e):
                raise FatalAgentError(str(e)) from e
            # empty SQL is caught by the guardrail, which counts the retry
            return {"sql": "", "reasoning": "", "error": f"LLM_ERROR: {e}",
                    "steps": [f"SQL generation (attempt {attempt}): LLM error - {e}"]}
        return {"sql": out.sql, "reasoning": out.reasoning, "error": None,
                "steps": [f"SQL generation (attempt {attempt}): {out.sql}"]}

    # ---- Node 3 ----
    def sql_guardrail(state: AgentState) -> dict:
        ok, msg = validate_sql(state.get("sql", ""))
        if ok:
            return {"error": None, "steps": ["Guardrail: query passed read-only validation"]}
        return {"error": f"GUARDRAIL BLOCKED: {msg} Rewrite as a single read-only SELECT.",
                "retries": state.get("retries", 0) + 1,
                "steps": [f"Guardrail: BLOCKED - {msg}"]}

    # ---- Node 4 ----
    def sql_executor(state: AgentState) -> dict:
        try:
            df = db.execute_readonly(state["sql"])
            note = " (truncated)" if df.attrs.get("truncated") else ""
            return {"df": df, "error": None, "steps": [f"Execution: success ({len(df)} rows{note})"]}
        except Exception as e:  # noqa: BLE001 - any DB error is fed back to the LLM
            return {"error": f"{type(e).__name__}: {e}", "retries": state.get("retries", 0) + 1,
                    "steps": [f"Execution: ERROR - {type(e).__name__}: {e}"]}

    # ---- Node 5 ----
    def analyst_and_visualizer(state: AgentState) -> dict:
        df: pd.DataFrame = state["df"]
        if df.empty:
            res = AnalysisResult(chart_type="none", executive_summary=(
                "The query ran successfully but returned no rows. Try rephrasing or broadening the filters."))
            return {"analysis": res, "steps": ["Analysis: empty result"]}
        try:
            res = _structured(
                llm, AnalysisResult,
                "You are a senior business analyst. Summarize results for executives using ONLY the "
                "data shown. Choose a chart only if it clarifies the data; x_axis and y_axis must be "
                "exact column names from the result and y_axis must be numeric.",
                f"QUESTION: {state['question']}\nSQL: {state['sql']}\nROWS: {len(df)}\n"
                f"COLUMNS: {list(df.columns)}\nDATA (first 25 rows):\n{df.head(25).to_csv(index=False)}")
        except Exception as e:  # noqa: BLE001
            if _is_fatal(e):
                raise FatalAgentError(str(e)) from e
            res = _fallback_analysis(df)
        res = sanitize_chart(res, df)
        return {"analysis": res, "steps": [f"Analysis: chart={res.chart_type}"]}

    # ---- Conditional edges ----
    def route_after_guardrail(state: AgentState) -> str:
        if not state.get("error"):
            return "execute"
        return "fail" if state.get("retries", 0) > MAX_RETRIES else "retry"

    def error_router(state: AgentState) -> str:
        if not state.get("error"):
            return "analyze"
        return "fail" if state.get("retries", 0) > MAX_RETRIES else "retry"

    g = StateGraph(AgentState)
    g.add_node("schema_analyzer", schema_analyzer)
    g.add_node("sql_generator", sql_generator)
    g.add_node("sql_guardrail", sql_guardrail)
    g.add_node("sql_executor", sql_executor)
    g.add_node("analyst_and_visualizer", analyst_and_visualizer)

    g.add_edge(START, "schema_analyzer")
    g.add_edge("schema_analyzer", "sql_generator")
    g.add_edge("sql_generator", "sql_guardrail")
    g.add_conditional_edges("sql_guardrail", route_after_guardrail,
                            {"execute": "sql_executor", "retry": "sql_generator", "fail": END})
    g.add_conditional_edges("sql_executor", error_router,
                            {"analyze": "analyst_and_visualizer", "retry": "sql_generator", "fail": END})
    g.add_edge("analyst_and_visualizer", END)
    return g.compile()


def stream_agent(graph, question: str, history: Optional[list] = None) -> Iterator[dict]:
    """Yield {node_name: state_update} dicts as each node finishes."""
    yield from graph.stream({"question": question, "history": history or [], "steps": []},
                            stream_mode="updates")
