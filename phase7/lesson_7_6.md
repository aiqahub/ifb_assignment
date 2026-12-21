# Lesson 7.6 — Natural-language questions and database schemas

The in-memory SQLite fixture uses two related tables, six synthetic employees and four synthetic departments. `data/schema.sql` is the model-visible schema. `data/seed.sql` is execution-only test data. `data/questions.json` holds eight natural-language questions, independently specified expected result rows and trusted reference SQL. Do not insert those expected answers into an evaluation prompt.

`text2sql_data.build_prompt` formats a request for SQLite SELECT SQL, schema DDL, salary semantics and the natural-language question. The template is generic plain text; adapt it to the actual pretrained model in Lesson 7.7. The schema identifies the primary and foreign keys that enable joins.

The demo runs only the trusted SQL in the fixture, not arbitrary generated queries. Its SQLite connection is read-only after setup; this alone is not a complete sandbox for untrusted SQL. The eight cases are a small functional validation fixture, not a representative benchmark or an independent training/evaluation split.

```powershell
python -m phase7.demo_text2sql_inputs
python -m pytest phase7/tests/test_text2sql_data.py -q
```

No tokenizer, model weights, generated SQL or FlashAttention invocation is required for this data-preparation lesson. Existing demonstrations and the final kernel assignment remain unchanged.
