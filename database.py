"""database.py - Data ingestion, schema profiling and safe read-only SQL execution."""

from __future__ import annotations

import io
import os
import re
import sqlite3
import tempfile
import time
from typing import Optional

import pandas as pd

MAX_ROWS = 5000           # rows returned to the UI per query
MAX_UPLOAD_MB = 50        # reject oversized uploads early
QUERY_TIMEOUT_S = 10      # abort runaway queries (e.g. accidental cross joins)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


class DatabaseManager:
    """Wraps an in-memory SQLite database that the agent can only query read-only."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute("PRAGMA query_only = ON")  # defense in depth against writes
        self._schema_cache: Optional[dict] = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def clean_name(name: str) -> str:
        s = re.sub(r"\W+", "_", str(name).strip().lower()).strip("_")
        if not s or s[0].isdigit():
            s = "t_" + s
        return s

    def _clean_df(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.dropna(how="all").dropna(axis=1, how="all").copy()
        seen: dict[str, int] = {}
        cols = []
        for c in df.columns:
            base = self.clean_name(c)
            seen[base] = seen.get(base, 0) + 1
            cols.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        df.columns = cols
        for c in df.columns:  # ISO strings so SQLite date functions work
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        return df.reset_index(drop=True)

    # --------------------------------------------------------------- ingestion
    def add_dataframe(self, name: str, df: pd.DataFrame) -> str:
        table = self.clean_name(name)
        df = self._clean_df(df)
        if df.empty:
            raise ValueError(f"'{name}' has no data rows.")
        self.conn.execute("PRAGMA query_only = OFF")
        try:
            df.to_sql(table, self.conn, if_exists="replace", index=False)
            self.conn.commit()
        finally:
            self.conn.execute("PRAGMA query_only = ON")
        self._schema_cache = None
        return table

    def load_dataframes(self, frames: dict) -> list:
        return [self.add_dataframe(n, d) for n, d in frames.items()]

    def reset(self) -> None:
        """Drop every table (used by the 'Reset database' button)."""
        self.conn.execute("PRAGMA query_only = OFF")
        try:
            for t in self.list_tables():
                self.conn.execute(f'DROP TABLE IF EXISTS "{t}"')
            self.conn.commit()
        finally:
            self.conn.execute("PRAGMA query_only = ON")
        self._schema_cache = None

    def ingest_upload(self, filename: str, data: bytes) -> list:
        """Handle CSV / XLSX / SQLite uploads. Returns the created table names."""
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
        base, ext = os.path.splitext(filename)
        ext = ext.lower()
        if ext == ".csv":
            try:
                df = pd.read_csv(io.BytesIO(data))
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(data), encoding="latin-1")
            return [self.add_dataframe(base, df)]
        if ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
            names = []
            for sheet, df in sheets.items():
                if df.dropna(how="all").empty:
                    continue
                tname = base if len(sheets) == 1 else f"{base}_{sheet}"
                names.append(self.add_dataframe(tname, df))
            if not names:
                raise ValueError("The workbook contains no data.")
            return names
        if ext in (".db", ".sqlite", ".sqlite3"):
            return self._import_sqlite(data)
        raise ValueError(f"Unsupported file type: {ext or 'unknown'}")

    def _import_sqlite(self, data: bytes) -> list:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        names: list[str] = []
        src = None
        try:
            src = sqlite3.connect(path)
            tables = [r[0] for r in src.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            if not tables:
                raise ValueError("The SQLite file contains no tables.")
            for t in tables:
                df = pd.read_sql_query(f'SELECT * FROM "{t}"', src)
                names.append(self.add_dataframe(t, df))
        finally:
            if src is not None:
                src.close()
            os.unlink(path)
        return names

    # ---------------------------------------------------------- schema inspection
    def list_tables(self) -> list:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [r[0] for r in rows]

    def is_empty(self) -> bool:
        return len(self.list_tables()) == 0

    def _profile_column(self, s: pd.Series) -> str:
        """One-line, LLM-friendly profile of a column (range, categories, date span)."""
        if s.dropna().empty:
            return " [all NULL]"
        if pd.api.types.is_bool_dtype(s):
            return " [boolean]"
        if pd.api.types.is_numeric_dtype(s):
            return f" [min={s.min():.4g}, max={s.max():.4g}, mean={s.mean():.4g}]"
        values = s.dropna().astype(str)
        if values.str.match(_ISO_DATE).all():
            return f" [ISO date text {values.min()[:10]} to {values.max()[:10]}; use strftime/date()]"
        n = values.nunique()
        if n <= 10:
            return f" [values: {', '.join(values.unique()[:10])}]"
        return f" [{n} distinct, e.g. {values.iloc[0]}]"

    def schema_info(self) -> dict:
        """Cached per-table metadata: columns, row_count, sample, per-column notes."""
        if self._schema_cache is not None:
            return self._schema_cache
        info: dict = {}
        for t in self.list_tables():
            cols = self.conn.execute(f'PRAGMA table_info("{t}")').fetchall()
            full = pd.read_sql_query(f'SELECT * FROM "{t}"', self.conn)
            info[t] = {
                "columns": [(c[1], c[2] or "TEXT") for c in cols],
                "row_count": len(full),
                "sample": full.head(3),
                "notes": {c: self._profile_column(full[c]) for c in full.columns},
            }
        self._schema_cache = info
        return info

    def schema_text(self, tables: Optional[list] = None) -> str:
        """Compact description for the LLM: columns, ranges, categories and samples."""
        parts = []
        for t, meta in self.schema_info().items():
            if tables and t not in tables:
                continue
            lines = [f"TABLE {t} ({meta['row_count']} rows)"]
            for col, typ in meta["columns"]:
                lines.append(f"  - {col} {typ}{meta['notes'].get(col, '')}")
            lines.append("  sample rows: " + repr(meta["sample"].to_dict("records"))[:600])
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    # -------------------------------------------------------------- execution
    def execute_readonly(self, sql: str) -> pd.DataFrame:
        """Run a query with a row cap and timeout.

        Raises sqlite3 errors so the agent can self-correct. `df.attrs['truncated']`
        is True when more than MAX_ROWS rows were available.
        """
        self.conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + QUERY_TIMEOUT_S
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 100_000)
        try:
            cur = self.conn.execute(sql)
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(MAX_ROWS + 1)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                raise TimeoutError(
                    f"Query exceeded {QUERY_TIMEOUT_S}s. Simplify joins or add filters/aggregation."
                ) from exc
            raise
        finally:
            self.conn.set_progress_handler(None, 0)
        df = pd.DataFrame(rows[:MAX_ROWS], columns=cols)
        df.attrs["truncated"] = len(rows) > MAX_ROWS
        return df
