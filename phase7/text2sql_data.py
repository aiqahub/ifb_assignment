"""Lesson 7.6: schema-aware prompts and reproducible SQLite reference cases."""
from contextlib import contextmanager
from pathlib import Path
import json
import sqlite3


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_schema():
    return (DATA_DIR / "schema.sql").read_text(encoding="utf-8").strip()


def load_cases():
    return json.loads((DATA_DIR / "questions.json").read_text(encoding="utf-8"))


def build_prompt(question, schema=None):
    """Plain instruction text; a trained model may require a different template."""
    question = question.strip()
    if not question:
        raise ValueError("A nonempty natural-language question is required")
    default_schema = load_schema()
    schema = default_schema if schema is None else schema.strip()
    if not schema:
        raise ValueError("A nonempty database schema is required")
    notes = "Column meaning: employees.salary is monthly salary in INR.\n\n" if schema == default_schema else ""
    return (
        "Write one read-only SQLite SELECT query that answers the question. "
        "Use only columns and tables in the database schema. Return SQL only.\n\n"
        f"Database schema:\n{schema}\n\n"
        f"{notes}"
        f"Question:\n{question}\n\nSQL:\n"
    )


@contextmanager
def demo_database():
    """A fresh synthetic database; the connection is read-only after setup."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(load_schema())
        conn.executescript((DATA_DIR / "seed.sql").read_text(encoding="utf-8"))
        conn.execute("PRAGMA query_only = ON")
        yield conn
    finally:
        conn.close()


def verify_reference(case, conn):
    """Execute trusted reference SQL only, not arbitrary model-generated SQL."""
    rows = [list(row) for row in conn.execute(case["expected_sql"]).fetchall()]
    return rows, rows == case["expected_rows"]


def main():
    """Display the prepared input, seeded tables and trusted query results."""
    cases = load_cases()
    print("=== MODEL INPUT ===")
    print(build_prompt(cases[0]["question"]))
    print("=== SEEDED TABLES (temporary SQLite database in RAM) ===")
    with demo_database() as conn:
        for table, order_by in (("departments", "department_id"), ("employees", "employee_id")):
            cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
            print(f"\n{table}")
            print(" | ".join(column[0] for column in cursor.description))
            for row in cursor:
                print(" | ".join(str(value) for value in row))

        print("\n=== TRUSTED REFERENCE QUERIES (not model-generated) ===")
        passed = 0
        for case in cases:
            rows, ok = verify_reference(case, conn)
            print(f"\n{case['id']}: {'PASS' if ok else 'FAIL'}")
            print(f"Question: {case['question']}")
            print(f"SQL: {case['expected_sql']}")
            print(f"Result: {rows}")
            passed += int(ok)

    print(f"\n{passed}/{len(cases)} reference queries matched expected results.")
    print("Temporary database closed; no database file was created.")
    if passed != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
