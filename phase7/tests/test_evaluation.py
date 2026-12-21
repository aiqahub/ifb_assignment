import pytest
import sqlite3
from phase7.text2sql_data import load_cases
from phase7.evaluation import evaluate_sql,fixture_database,execute_candidate,QueryRejected


@pytest.mark.parametrize("case",load_cases(),ids=lambda c:c["id"])
def test_gold_passes_both_fixtures(case):
    result=evaluate_sql(case,case["expected_sql"])
    assert result["status"]=="pass"
    assert len(result["fixtures"])==2


@pytest.mark.parametrize("sql",["DELETE FROM employees","PRAGMA query_only=OFF","ATTACH DATABASE ':memory:' AS other",
    "SELECT name FROM sqlite_master","SELECT load_extension('whatever')","SELECT name FROM employees; DELETE FROM employees",
    "WITH x AS (SELECT 1) DELETE FROM employees","WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x) SELECT n FROM x"])
def test_reject_unsafe_or_unsupported_sql(sql):
    with fixture_database("seed.sql") as conn:
        with pytest.raises(QueryRejected):
            execute_candidate(conn,sql)
        assert conn.execute("SELECT COUNT(*) FROM employees").fetchone()==(6,)


def test_semantically_wrong_boundary_and_hardcoded_result():
    case=load_cases()[0]
    assert evaluate_sql(case,case["expected_sql"].replace("> 50000",">= 50000"))["status"]=="wrong_result"
    count=next(c for c in load_cases() if c["id"]=="count_filtered")
    result=evaluate_sql(count,"SELECT 4")
    assert [f["status"] for f in result["fixtures"]]==["pass","wrong_result"]


def test_failed_query_and_truncation():
    case=load_cases()[0]
    assert evaluate_sql(case,"SELECT unknown FROM employees")["status"]=="sql_error"
    assert evaluate_sql(case,case["expected_sql"],"max_new_tokens")["status"]=="truncated"


def test_equivalent_alias_and_readonly_cte():
    case=load_cases()[0]
    query="WITH x AS (SELECT * FROM employees) SELECT x.name,x.salary FROM x WHERE salary>50000 ORDER BY employee_id"
    assert evaluate_sql(case,query)["status"]=="pass"


def test_row_limit():
    with fixture_database("seed.sql") as conn:
        with pytest.raises(QueryRejected,match="100 rows"):
            execute_candidate(conn,"SELECT a.name FROM employees a, employees b, employees c")
