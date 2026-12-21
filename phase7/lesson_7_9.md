# Lesson 7.9 - Executing and evaluating generated SQL

## Objective

In Lesson 7.8 we generated SQL from a schema and question. This lesson measures whether the generated query actually answers the question, instead of merely resembling the expected SQL. The pretrained Qwen model, prompt, greedy generation settings and forward-only attention kernel remain unchanged.

```text
Question + schema -> tokenizer -> Qwen (SDPA or Triton)
-> greedy token generation -> SQL candidate
-> restricted execution on two synthetic SQLite fixtures
-> compare actual rows with gold rows -> per-case status -> accuracy
```

An equivalent query can use a join or a subquery, aliases or different whitespace. Exact string matching would penalize these legitimate differences. Execution accuracy compares ordered result rows; one question counts as correct only if it reaches EOS and matches both fixtures. The second fixture has different names, department IDs, salaries at the boundary, an empty department and a highest-salary tie. Trusted gold SQL is checked against independently recorded rows on the original fixture, then serves as oracle on the second fixture. The second dataset reduces accidental matches, but cannot establish equivalence for all data.

## Example: salary filter

Question: Show the name and salary of employees whose salary is greater than 50000, ordered by employee ID.

```sql
SELECT name, salary FROM employees
WHERE salary > 50000 ORDER BY employee_id;
```

Expected and observed original rows: Asha 75000, Meera 62000, Neha 90000, Arjun 55000. A query using `>=` includes Ravi (50000), so it fails. The unit tests also show that a hardcoded `SELECT 4` can accidentally pass the original count question but fails on the second fixture (five employees match).

## Implementation

- `data/validation_seed.sql`: second synthetic dataset.
- `evaluation.py`: opens fresh SQLite in-memory fixtures, turns on query-only mode, validates one SELECT or read-only WITH statement, installs a default-deny authorizer allowing the two fixture tables and selected functions; bounds query length, result rows, and VM progress. Candidate statements never execute against a real database. These are exercise-specific safeguards, not a general hostile-SQL sandbox.
- `demo_evaluate_sql.py`: generates all eight questions separately for SDPA and Triton, verifies the custom call count against layer count times generation steps, and saves each completed record to JSON.
- `tests/test_evaluation.py`: 20 tests for trusted queries, invalid/unsafe queries, boundary values, hardcoded answers, equivalent CTEs, truncated output and row limits.

The statuses are `pass`, `wrong_result`, `sql_error`, `rejected`, and `truncated`. An incomplete generation is not executed. SQL errors and wrong results are scored as failures, not silently repaired. Ordered rows, rather than headers, are compared exactly using Python value equality. No arbitrary databases, recursive CTEs, or arbitrary SQLite functions are supported.

## Live results - RTX 2050, 19 December 2026

Model: Qwen/Qwen2.5-Coder-0.5B-Instruct; FP16, 24 layers; PyTorch 2.9.1+cu128, Triton 3.5.1. Both modes use the same fixed 256-position causal buffer, no KV cache, greedy generation and maximum 80 new tokens.

| Question | SDPA | Triton | Exact SQL/token agreement |
|---|---|---|---|
| Salary > 50000 | Pass | Pass | Yes |
| Engineering employees | Pass | Pass | Yes |
| Count filtered employees | Pass | Pass | Yes |
| Average Finance salary | Pass | Pass | Yes |
| All department counts | Wrong result | Wrong result | No |
| Highest-paid employee | Pass | Pass | Yes |
| Departments with at least two employees | Pass | Pass | Yes |
| Inclusive salary range | Pass | Pass | Yes |

Both backends: original fixture 7/8, both fixtures 7/8 = 87.5%. Exact generated token and SQL agreement: 7/8. All 16 generations reached EOS. Triton ran 6,168 custom attention calls = 257 generation steps x 24 layers. Phase 7 tests: 52 passed in 12.63 seconds.

## Investigating the failed case

The question requires *every* department, even those with zero employees. Both candidates use an inner JOIN, which eliminates empty departments. SDPA groups by department ID and Triton groups by department name; neither includes the missing Sales row on the original fixture or Support row on the second fixture. The trusted query uses LEFT JOIN:

```sql
SELECT d.department_name, COUNT(e.employee_id)
FROM departments AS d
LEFT JOIN employees AS e ON e.department_id = d.department_id
GROUP BY d.department_id, d.department_name
ORDER BY d.department_id;
```

Original expected rows: Engineering 3; Finance 2; HR 1; Sales 0. Both models omitted Sales. This is an observed model-generation failure shared by both backends; it does not isolate a FlashAttention defect. The different GROUP BY tokens show that approximate floating-point differences may change generations even when measured execution accuracy is equal. We do not repair the outputs in this evaluation.

Another limitation: both models omitted the explicit smallest-employee-ID tie-breaker in `ORDER BY salary DESC LIMIT 1` for the highest salary case. SQLite happened to choose the correct row even on our tied fixture. This counts as an execution pass but does not prove the required deterministic tie semantics. A static semantic check or different query plans/data would be useful additions. Report 87.5% as execution accuracy on this small suite, not correctness on arbitrary questions or proof of identical model logits.

## Run on Windows

From the existing `flash-attention-forward` project with its virtual environment active:

```powershell
python -m pytest phase7/tests -q
python -m phase7.demo_evaluate_sql --backend both --local-files-only --out results/text2sql_evaluation.json
```

To reproduce only the shared failure:

```powershell
python -m phase7.demo_evaluate_sql --backend both --case all_department_counts --local-files-only --out results/text2sql_department_counts.json
```

The full run writes 16 records. Earlier generation and attention demos remain intact. No model weights or core kernel changes are needed. Lesson 7.10 will measure full-model inference latency and distinguish it from the standalone kernel speedup; this lesson does not measure end-to-end performance.
