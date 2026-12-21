"""Lesson 7.6: display a real schema-aware prompt and verify the gold queries."""
from .text2sql_data import build_prompt, demo_database, load_cases, verify_reference


def main():
    cases = load_cases()
    print("=== MODEL INPUT (expected SQL is deliberately excluded) ===")
    print(build_prompt(cases[0]["question"]))
    print("=== TRUSTED REFERENCE SQL (evaluation only) ===")
    print(cases[0]["expected_sql"])
    print("\n=== VERIFY ALL REFERENCE CASES ===")
    with demo_database() as conn:
        passed = 0
        for case in cases:
            rows, ok = verify_reference(case, conn)
            print(f"{case['id']}: {'PASS' if ok else 'FAIL'} | {rows}")
            passed += int(ok)
    print(f"\n{passed}/{len(cases)} reference queries matched expected results.")
    if passed != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
