# Benchmarks

Saved runs of `python -m eval.run_all` (each folder: per-variant results with every reply, COMPARISON.md, log).

- `run1_llama3.2_buggy/`: local llama3.2:3b, 2026-12-09 17:58. Invalid for A2-A6: event-loop errors in the runner and false "angry" escalations; kept for the before/after.
- `run2_llama3.2_fixed/`: local llama3.2:3b, 2026-12-09 18:40, after fixing those (A0/A1 rows from run 1, unaffected).
- `run3_llama3.2_partial/`: local llama3.2:3b, 2026-12-09 19:25, after the product-match / safety-metric / rounds fixes. Stopped at 19:50 by choice: has learning rounds, A0, A1, A2 (both sets) and A4 main. Still to run: A4 held-out, A3, A5, A6.
