# 📊 Autonomous Text-to-SQL & AI Data Analyst Agent

Ask questions about your data in plain English. A **LangGraph** agent picks the relevant tables, writes
SQLite, blocks anything unsafe, runs it, **repairs its own mistakes**, and answers with an executive
summary, key insights and an interactive chart.

**Stack:** LangGraph · Pydantic v2 · SQLite · Pandas · Plotly · Streamlit · Groq (gpt-oss-120b)

🚀 **Live Interactive Demo:** https://sql-analyst-agentt.streamlit.app/


## ✨ Features

- **Bring any data:** upload CSV, Excel (multi-sheet) or SQLite files, or load a one-click sample e-commerce dataset
- **Self-correcting loop:** SQL or database errors are fed back to the model, up to 3 retries
- **Defence in depth:** keyword/statement guardrail → single `SELECT`/`WITH` only → read-only SQLite (`PRAGMA query_only`) → 10-second query timeout → 5,000-row cap
- **Follow-up questions:** the agent sees your recent questions and SQL ("now break that down by month")
- **Structured outputs:** every LLM step returns a validated Pydantic v2 model; hallucinated chart columns are dropped
- **Graceful degradation:** if the summary step fails, you still get the data and an automatic chart
- **Polished dashboard:** live agent steps, KPI cards, Plotly charts, SQL + trace inspector, CSV/Excel download
- **Fast, free-tier friendly:** runs on Groq `openai/gpt-oss-120b` (key from `.env` or the sidebar; change the model with `GROQ_MODEL`)

## 🧩 Architecture

```mermaid
flowchart TD
    U[User question + chat history] --> A[schema_analyzer]
    A --> B[sql_generator]
    B --> C[sql_guardrail]
    C -- blocked --> R1{retries <= 3?}
    R1 -- yes --> B
    R1 -- no --> F[Fail with explanation]
    C -- safe --> D[sql_executor]
    D -- SQL error --> R2{retries <= 3?}
    R2 -- yes --> B
    R2 -- no --> F
    D -- success --> E[analyst_and_visualizer]
    E --> O[Summary · insights · chart · SQL · data]
```

## 🚀 Quick start

```bash
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env  → add your key
streamlit run app.py
```

Run the tests (no API key needed — they use a scripted fake LLM): `pytest -q`

## 📁 Project structure

| File | Purpose |
|---|---|
| `agent.py` | LangGraph workflow, Pydantic models, SQL guardrail, retry loop |
| `database.py` | Ingestion, cached schema profiling, read-only execution with timeout/row cap |
| `sample_data.py` | Synthetic customers / products / orders generator |
| `app.py` | Streamlit dashboard |
| `tests/` | Guardrail, database, agent-flow and UI smoke tests |

## 💬 Example questions

- Show top 5 products by revenue with a bar chart
- Monthly revenue trend for 2024
- Which customer segment has the highest average order value?
- *(follow-up)* Now split that by region

## 🔐 Security notes

Queries run against an in-memory copy of your data, never your original database. Keep API keys in `.env`
or the sidebar; never commit them.

## 👨‍💻 Author
**Muhammad Touseef** — *Agentic AI & Automation Engineer*  
🔗 [LinkedIn](https://www.linkedin.com/in/muhammad-touseeeef-ai/)
🌐 [Portfolio](https://portfolio-ys1.pages.dev/)
📧 mtouseefijazz@gmail.com
