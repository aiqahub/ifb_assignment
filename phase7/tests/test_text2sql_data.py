import sqlite3
import pytest

from phase7.text2sql_data import build_prompt, demo_database, load_cases, load_schema, verify_reference


@pytest.mark.parametrize("case",load_cases(),ids=lambda c:c["id"])
def test_reference_and_prompt(case):
    with demo_database() as conn:
        rows, ok = verify_reference(case, conn)
    assert ok, rows
    prompt = build_prompt(case["question"])
    assert load_schema() in prompt
    assert case["question"] in prompt
    assert case["expected_sql"] not in prompt
    assert prompt.endswith("SQL:\n")


def test_demo_database_read_only():
    with demo_database() as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM employees")
        assert conn.execute("SELECT COUNT(*) FROM employees").fetchone() == (6,)


def test_empty_question_or_schema():
    with pytest.raises(ValueError):
        build_prompt(" ")
    with pytest.raises(ValueError):
        build_prompt("List employees",schema=" ")


def test_custom_schema_does_not_inherit_employee_metadata():
    prompt = build_prompt("List products", schema="CREATE TABLE products (name TEXT);")
    assert "CREATE TABLE products" in prompt
    assert "employees.salary" not in prompt
