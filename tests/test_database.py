import sqlite3

import pandas as pd
import pytest

import database
from database import DatabaseManager
from sample_data import generate_sample_data


@pytest.fixture()
def db():
    d = DatabaseManager()
    d.load_dataframes(generate_sample_data())
    return d


def test_sample_loads_three_tables(db):
    assert db.list_tables() == ["customers", "orders", "products"]
    assert "ISO date text" in db.schema_text(["orders"])


def test_schema_is_cached_and_invalidated(db):
    first = db.schema_info()
    assert db.schema_info() is first
    db.add_dataframe("extra", pd.DataFrame({"a": [1, 2]}))
    assert "extra" in db.schema_info()


def test_select_works(db):
    df = db.execute_readonly("SELECT category, COUNT(*) AS n FROM products GROUP BY category")
    assert len(df) == 5 and df["n"].sum() == 29


def test_writes_are_rejected_by_the_database_itself(db):
    with pytest.raises(sqlite3.Error):
        db.execute_readonly("DROP TABLE products")  # bypasses the regex guardrail on purpose


def test_row_cap_sets_truncated_flag(db, monkeypatch):
    monkeypatch.setattr(database, "MAX_ROWS", 100)
    df = db.execute_readonly("SELECT * FROM orders")
    assert len(df) == 100 and df.attrs["truncated"] is True


def test_runaway_query_times_out(db, monkeypatch):
    monkeypatch.setattr(database, "QUERY_TIMEOUT_S", 0.3)
    with pytest.raises(TimeoutError):
        db.execute_readonly("SELECT COUNT(*) FROM orders a, orders b, orders c, orders d")


def test_csv_upload_and_name_cleaning():
    d = DatabaseManager()
    names = d.ingest_upload("My Sales (2024).csv", b"Order ID,Total $\n1,10\n2,20\n")
    assert names == ["my_sales_2024"]
    assert [c for c, _ in d.schema_info()["my_sales_2024"]["columns"]] == ["order_id", "total"]


def test_bad_uploads_raise():
    d = DatabaseManager()
    with pytest.raises(ValueError):
        d.ingest_upload("notes.txt", b"hi")
    with pytest.raises(ValueError):
        d.ingest_upload("empty.csv", b"a,b\n")


def test_reset_clears_everything(db):
    db.reset()
    assert db.is_empty()
