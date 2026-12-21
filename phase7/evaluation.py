"""Lesson 7.9: bounded, allowlisted execution on synthetic SQLite fixtures.

Not a general sandbox for untrusted SQL or a production database connector.
Only the two public synthetic tables are available in a fresh in-memory DB.
"""
from contextlib import contextmanager
import re
import sqlite3
import time

from .text2sql_data import DATA_DIR,load_schema


FIXTURES=("seed.sql","validation_seed.sql")
ALLOWED_TABLES={"employees","departments"}
ALLOWED_FUNCTIONS={"count","avg","sum","min","max","total","round","abs","coalesce","ifnull","nullif","lower","upper","length","trim","ltrim","rtrim","substr","typeof"}


class QueryRejected(ValueError):
    pass


def authorize(action,arg1,arg2,database,source):
    if action==sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_READ and (database=="main" or (database is None and arg2=="")) and (arg1 or "").lower() in ALLOWED_TABLES:
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@contextmanager
def fixture_database(fixture):
    if fixture not in FIXTURES:
        raise ValueError("Unknown fixture")
    # Disable prepared statement caching so authorization is always applied.
    conn=sqlite3.connect(":memory:",cached_statements=0)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(load_schema())
        conn.executescript((DATA_DIR/fixture).read_text(encoding="utf-8"))
        conn.execute("PRAGMA query_only = ON")
        yield conn
    finally:
        conn.close()


def execute_candidate(conn,sql):
    """Accept one SELECT or read-only WITH; deny all other SQLite actions."""
    sql=sql.strip()
    if not sql or len(sql.encode("utf-8"))>4096 or "\x00" in sql:
        raise QueryRejected("Empty, oversized or invalid SQL")
    if not re.match(r"^(SELECT|WITH)\b",sql,re.IGNORECASE):
        raise QueryRejected("Expected a SELECT or read-only WITH query")
    # Bound result size and SQL complexity, not a general-purpose sandbox.
    conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH,4096)
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,100_000)
    conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN,32)
    deadline=time.monotonic()+0.5
    callbacks=0
    def progress():
        nonlocal callbacks
        callbacks+=1
        return int(callbacks>=200 or time.monotonic()>deadline)
    conn.set_progress_handler(progress,1000)
    denied=False
    def tracked_authorizer(*args):
        nonlocal denied
        decision=authorize(*args)
        denied=denied or decision==sqlite3.SQLITE_DENY
        return decision
    conn.set_authorizer(tracked_authorizer)
    try:
        cursor=conn.execute(sql)  # one statement; unlike executescript
        if cursor.description is None:
            raise QueryRejected("Expected a result set")
        rows=cursor.fetchmany(101)
        if len(rows)>100:
            raise QueryRejected("Result exceeds 100 rows")
        if any(isinstance(v,bytes) for row in rows for v in row):
            raise QueryRejected("Binary output is not supported")
        return [list(row) for row in rows]
    except sqlite3.Error as e:
        if denied or getattr(e,"sqlite_errorcode",None) in (sqlite3.SQLITE_AUTH,sqlite3.SQLITE_INTERRUPT,sqlite3.SQLITE_READONLY) or isinstance(e, sqlite3.ProgrammingError):
            raise QueryRejected(str(e)) from e
        raise
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None,0)


def evaluate_sql(case,sql,stop_reason="eos"):
    """Score both fixtures, using trusted gold SQL as oracle for variant data."""
    if stop_reason!="eos":
        return {"status":"truncated","fixtures":[],"error":"Generation did not reach EOS"}
    details=[]
    for fixture in FIXTURES:
        with fixture_database(fixture) as conn:
            expected=[list(row) for row in conn.execute(case["expected_sql"]).fetchall()]
            if fixture=="seed.sql" and expected!=case["expected_rows"]:
                raise AssertionError("Gold query disagrees with independently recorded expected rows")
            try:
                actual=execute_candidate(conn,sql)
                status="pass" if actual==expected else "wrong_result"
                details.append({"fixture":fixture,"status":status,"actual":actual,"expected":expected})
            except (QueryRejected,sqlite3.Error) as exc:
                status="rejected" if isinstance(exc,QueryRejected) else "sql_error"
                details.append({"fixture":fixture,"status":status,"error":str(exc),"expected":expected})
    priority=("rejected","sql_error","wrong_result")
    status=next((s for s in priority if any(d["status"]==s for d in details)),"pass")
    return {"status":status,"fixtures":details}
