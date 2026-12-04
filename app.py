"""app.py - Streamlit UI for the Autonomous Text-to-SQL & AI Data Analyst Agent.

Run:  streamlit run app.py
"""

from __future__ import annotations

import io
import os
import time

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from agent import MAX_RETRIES, FatalAgentError, build_graph, get_llm, stream_agent
from database import DatabaseManager
from sample_data import generate_sample_data

load_dotenv()
st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")

SAMPLE_QUESTIONS = [
    "Show top 5 products by revenue with a bar chart",
    "Monthly revenue trend for 2024 as a line chart",
    "Revenue share by product category",
    "Which countries have the most customers?",
    "Average order value by customer segment",
]
STEP_LABELS = {
    "schema_analyzer": "🔎 Understanding your question & the schema",
    "sql_generator": "🧠 Writing SQL",
    "sql_guardrail": "🛡️ Validating query (read-only guardrail)",
    "sql_executor": "⚡ Executing query",
    "analyst_and_visualizer": "📊 Summarizing & choosing a chart",
}
PALETTE = ["#6366f1", "#06b6d4", "#f59e0b", "#ec4899", "#10b981", "#8b5cf6", "#ef4444", "#14b8a6"]

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#4338ca 0%,#7c3aed 50%,#0891b2 100%);
       border-radius: 20px; padding: 1.8rem 2.1rem; color: #fff; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {margin: 0 0 .35rem 0; font-size: 2rem; color: #fff; letter-spacing: -.5px;}
.hero p {margin: 0; opacity: .93; font-size: 1.02rem; max-width: 780px;}
.chips span {display:inline-block; background: rgba(255,255,255,.17); border-radius: 999px;
             padding: .22rem .8rem; margin: .9rem .4rem 0 0; font-size: .8rem; font-weight: 500;}
.feature {border: 1px solid rgba(128,128,128,.25); border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%;
          background: rgba(99,102,241,.05);}
.feature .icon {font-size: 1.6rem;}
.feature h4 {margin: .4rem 0 .25rem 0;}
.feature p {margin: 0; opacity: .8; font-size: .92rem;}
.step {display:flex; gap:.7rem; align-items:flex-start; margin:.35rem 0;}
.step b {background:#6366f1; color:#fff; border-radius:50%; min-width:1.6rem; height:1.6rem;
         display:inline-flex; align-items:center; justify-content:center; font-size:.8rem;}
.badge {display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.75rem; font-weight:600;
        background: rgba(16,185,129,.15); color:#059669;}
.badge.warn {background: rgba(245,158,11,.18); color:#b45309;}
.insight {border-left: 3px solid #6366f1; padding:.25rem .8rem; margin:.3rem 0;
          background: rgba(99,102,241,.06); border-radius: 0 8px 8px 0;}
div[data-testid="stMetric"] {border-radius: 14px;}
section[data-testid="stSidebar"] h3 {margin-top: .6rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- state
if "db" not in st.session_state:
    st.session_state.db = DatabaseManager()
    st.session_state.messages = []
    st.session_state.pending = None
db: DatabaseManager = st.session_state.db


def load_sample() -> None:
    db.load_dataframes(generate_sample_data())
    st.session_state.messages = []
    st.toast("Sample e-commerce data loaded: customers, products, orders", icon="🛒")


def ask(question: str) -> None:
    st.session_state.pending = question


def reset_db() -> None:
    db.reset()
    st.session_state.messages = []


def clear_chat() -> None:
    st.session_state.messages = []


# ---------------------------------------------------------------- helpers
def to_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Result")
    return buf.getvalue()


def conversation_history() -> list[dict]:
    """(question, sql) pairs from successful turns, so follow-up questions have context."""
    hist, msgs = [], st.session_state.messages
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and not m.get("error") and m.get("sql") and i > 0:
            hist.append({"question": msgs[i - 1]["content"], "sql": m["sql"]})
    return hist


def render_chart(df: pd.DataFrame, analysis: dict, key: str) -> None:
    ct, x, y = analysis["chart_type"], analysis["x_axis"], analysis["y_axis"]
    if ct == "none" or not x or not y or x not in df.columns or y not in df.columns:
        return
    title = analysis.get("chart_title") or None
    try:
        if ct == "bar":
            many = df[x].nunique() > 8 or df[x].astype(str).str.len().max() > 14
            if many:  # horizontal bars read better with many / long labels
                d = df.sort_values(y)
                fig = px.bar(d, x=y, y=x, orientation="h", title=title, color_discrete_sequence=PALETTE,
                             text_auto=".3s" if len(d) <= 25 else False)
            else:
                fig = px.bar(df, x=x, y=y, title=title, color_discrete_sequence=PALETTE, text_auto=".3s")
        elif ct == "line":
            fig = px.line(df.sort_values(x), x=x, y=y, markers=True, title=title, color_discrete_sequence=PALETTE)
        elif ct == "pie":
            fig = px.pie(df, names=x, values=y, title=title, hole=0.45, color_discrete_sequence=PALETTE)
        else:
            fig = px.scatter(df, x=x, y=y, title=title, color_discrete_sequence=PALETTE)
        fig.update_layout(margin=dict(l=10, r=10, t=50 if title else 20, b=10), font=dict(size=13),
                          legend_title_text="", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        if ct in ("bar", "line", "scatter"):
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
        st.plotly_chart(fig, width="stretch", key=f"chart_{key}")
    except Exception:  # Matplotlib fallback
        fig, ax = plt.subplots()
        if ct == "bar":
            ax.bar(df[x].astype(str), df[y])
        elif ct == "line":
            ax.plot(df[x].astype(str), df[y], marker="o")
        elif ct == "pie":
            ax.pie(df[y], labels=df[x].astype(str), autopct="%1.1f%%")
        else:
            ax.scatter(df[x], df[y])
        ax.set_title(title or "")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)
        plt.close(fig)


def render_message(msg: dict, idx: int) -> None:
    if msg["role"] == "user":
        st.markdown(msg["content"])
        return

    if msg.get("error"):
        if msg.get("fatal"):
            st.error(f"**The language model could not be reached.**\n\n{msg['error']}\n\n"
                     "Check your API key, billing/quota and provider in the sidebar. If it says the model "
                     "does not exist, the provider retired it: set `GROQ_MODEL` in `.env`.")
        else:
            st.error(f"**I couldn't produce a working query after {MAX_RETRIES} retries.**\n\n"
                     "Try rephrasing, or name the table/column you mean.")
        with st.expander("Technical details"):
            st.code(msg["error"], language=None, wrap_lines=True)
            if msg.get("sql"):
                st.code(msg["sql"], language="sql")
            for s in msg.get("trace", []):
                st.text(f"• {s}")
        return

    a, df = msg["analysis"], msg["df"]
    with st.container(border=True):
        st.markdown("#### 📌 Executive Summary")
        st.write(a["executive_summary"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows returned", f"{len(df):,}")
        c2.metric("Self-corrections", msg["retries"])
        c3.metric("Response time", f"{msg.get('elapsed', 0):.1f}s")
        if a["key_insights"]:
            st.markdown("**Key insights**")
            for ins in a["key_insights"]:
                st.markdown(f'<div class="insight">{ins}</div>', unsafe_allow_html=True)
    render_chart(df, a, str(idx))
    if df.attrs.get("truncated"):
        st.warning("Result truncated to the first 5,000 rows. Add filters or aggregation for the full picture.")

    retry_note = f" · self-corrected {msg['retries']}×" if msg["retries"] else ""
    with st.expander(f"🔧 Generated SQL & execution steps{retry_note}"):
        st.code(msg.get("sql", ""), language="sql")
        if msg.get("reasoning"):
            st.caption(f"Reasoning: {msg['reasoning']}")
        for s in msg["trace"]:
            st.text(f"• {s}")
    with st.expander("🗂️ Raw data"):
        st.dataframe(df, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ CSV", df.to_csv(index=False).encode(), file_name="query_result.csv",
                           mime="text/csv", key=f"csv_{idx}", width="stretch")
        d2.download_button("⬇️ Excel", to_excel(df), file_name="query_result.xlsx", key=f"xlsx_{idx}",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 📊 AI Data Analyst")
    st.caption("LangGraph · Pydantic v2 · SQLite · Plotly")

    st.markdown("### 🤖 Model")
    provider = "groq"
    st.caption(f"Groq · {os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')}")
    env_key = os.getenv("GROQ_API_KEY", "")
    typed_key = st.text_input("Groq API key", type="password", placeholder="gsk_... (or set it in .env)")
    api_key = typed_key.strip() or env_key
    if api_key:
        st.markdown('<span class="badge">● API key ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge warn">● API key missing</span>', unsafe_allow_html=True)

    st.markdown("### 📁 Data")
    st.button("🛒 Load sample e-commerce data", on_click=load_sample, width="stretch")
    files = st.file_uploader("Upload CSV / Excel / SQLite", accept_multiple_files=True,
                             type=["csv", "xlsx", "xls", "db", "sqlite", "sqlite3"])
    if files and st.button("⬆️ Import uploaded files", width="stretch"):
        for f in files:
            try:
                created = db.ingest_upload(f.name, f.getvalue())
                st.success(f"{f.name} → {', '.join(created)}")
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")

    if not db.is_empty():
        st.markdown("### 🗄️ Schema")
        for t, meta in db.schema_info().items():
            with st.expander(f"{t} · {meta['row_count']:,} rows"):
                st.caption(", ".join(f"{c} ({ty})" for c, ty in meta["columns"]))
        s1, s2 = st.columns(2)
        s1.button("🧹 Clear chat", on_click=clear_chat, width="stretch")
        s2.button("🗑️ Reset data", on_click=reset_db, width="stretch")

# ---------------------------------------------------------------- hero
st.markdown(
    """
<div class="hero">
  <h1>Autonomous AI Data Analyst</h1>
  <p>Ask questions in plain English. A LangGraph agent writes, validates, runs and self-corrects
  SQL, then explains the answer with an executive summary and an interactive chart.</p>
  <div class="chips"><span>🛡️ Read-only by design</span><span>🔁 Self-correcting</span>
  <span>📈 Auto charts</span><span>💬 Follow-up questions</span></div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- empty state
if db.is_empty():
    f1, f2, f3 = st.columns(3)
    f1.markdown('<div class="feature"><div class="icon">💬</div><h4>Ask in plain English</h4>'
                "<p>No SQL needed. Ask about revenue, trends, segments or anything in your data.</p></div>",
                unsafe_allow_html=True)
    f2.markdown('<div class="feature"><div class="icon">🛡️</div><h4>Safe by design</h4>'
                "<p>Only single SELECT queries run, against a read-only in-memory database with a timeout.</p></div>",
                unsafe_allow_html=True)
    f3.markdown('<div class="feature"><div class="icon">🔁</div><h4>Fixes its own mistakes</h4>'
                "<p>If a query fails, the agent reads the error and rewrites it, up to 3 times.</p></div>",
                unsafe_allow_html=True)
    st.markdown("&nbsp;")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### How it works")
        for n, text in enumerate(["Load the sample dataset or upload your own CSV / Excel / SQLite files.",
                                  "Ask a question in the chat box.",
                                  "The agent picks tables, writes and validates SQL, and runs it.",
                                  "You get a summary, key insights, a chart, the SQL and the raw data."], 1):
            st.markdown(f'<div class="step"><b>{n}</b><span>{text}</span></div>', unsafe_allow_html=True)
    with right:
        st.markdown("##### Start in one click")
        st.button("🛒 Load sample e-commerce data", on_click=load_sample, type="primary",
                  width="stretch", key="cta_sample")
        st.caption("250 customers · 29 products · 2,000 orders")
    st.stop()

# ---------------------------------------------------------------- dataset overview
info = db.schema_info()
k1, k2, k3 = st.columns(3)
k1.metric("Tables", len(info), border=True)
k2.metric("Total rows", f"{sum(m['row_count'] for m in info.values()):,}", border=True)
k3.metric("Columns", sum(len(m["columns"]) for m in info.values()), border=True)

with st.expander("🗄️ Explore your data"):
    for t, meta in info.items():
        st.markdown(f"**{t}** · {meta['row_count']:,} rows")
        st.dataframe(meta["sample"], width="stretch", hide_index=True)

# ---------------------------------------------------------------- suggestions
first_table = next(iter(info))
suggestions = SAMPLE_QUESTIONS if {"orders", "products", "customers"} <= set(info) else [
    f"How many rows are in each table?",
    f"Show the first 10 rows of {first_table}",
    f"Summarize the {first_table} table: counts, averages and totals",
]
st.markdown("**Try a suggested question**")
cols = st.columns(len(suggestions))
for i, q in enumerate(suggestions):
    cols[i].button(q, key=f"sq_{i}", on_click=ask, args=(q,), width="stretch")

# ---------------------------------------------------------------- chat history
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "📊"):
        render_message(m, i)

question = st.chat_input("Ask a question about your data…") or st.session_state.pending
st.session_state.pending = None

# ---------------------------------------------------------------- run agent
if question:
    history = conversation_history()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="📊"):
        result = {"role": "assistant", "error": None, "analysis": None, "df": None, "sql": "",
                  "reasoning": "", "retries": 0, "trace": [], "fatal": False}
        started = time.perf_counter()
        try:
            graph = build_graph(db, get_llm(provider, api_key))
            final: dict = {}
            with st.status("Analyzing your question…", expanded=True) as status:
                for update in stream_agent(graph, question, history):
                    for node, out in update.items():
                        result["trace"].extend(out.get("steps", []))
                        final.update({k: v for k, v in out.items() if k != "steps"})
                        label = STEP_LABELS.get(node, node)
                        if out.get("error"):
                            label += f" — problem found, retrying ({out.get('retries', 0)}/{MAX_RETRIES})"
                        st.write(label)
                failed = bool(final.get("error")) or final.get("analysis") is None
                status.update(label="Something went wrong" if failed else "Done ✅",
                              state="error" if failed else "complete", expanded=False)
            analysis = final.get("analysis")
            result.update({
                "error": (final.get("error") or "The agent finished without producing an answer.") if failed else None,
                "analysis": analysis.model_dump() if analysis else None,
                "df": final.get("df"), "sql": final.get("sql", ""),
                "reasoning": final.get("reasoning", ""), "retries": final.get("retries", 0),
            })
        except FatalAgentError as e:
            result.update({"error": str(e), "fatal": True})
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            result.update({"error": f"{type(e).__name__}: {msg}",
                           "fatal": any(k in msg.lower() for k in ("401", "api key", "authentication", "model_not_found", "does not exist"))})
        result["elapsed"] = time.perf_counter() - started
        st.session_state.messages.append(result)
    st.rerun()
