import pytest
from agent import validate_sql


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "select * from orders where status = 'DROP'",          # keyword inside a string literal
    "WITH a AS (SELECT 1 AS x) SELECT * FROM a",
    "SELECT * FROM orders -- DELETE everything\n",          # keyword inside a comment
    "SELECT last_update FROM t",                            # identifier containing a keyword
])
def test_safe_queries_pass(sql):
    assert validate_sql(sql)[0]


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders",
    "SELECT 1; DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE orders SET total_amount = 0",
    "INSERT INTO orders VALUES (1)",
    "PRAGMA query_only = OFF",
    "SELECT load_extension('evil')",
    "ATTACH DATABASE 'x.db' AS x",
    "   ",
    "EXPLAIN SELECT 1",
])
def test_unsafe_queries_blocked(sql):
    assert not validate_sql(sql)[0]
