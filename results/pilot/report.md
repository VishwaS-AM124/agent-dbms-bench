# Agent–DBMS interface benchmark: results

- **pilot**: model `nvidia/nemotron-3.5-super-vl-120b-a12b` (effort default), 40 tasks x 1 repeat(s), variant `plain`, hints on, max 15 turns

## Summary

| Interface | n | Accuracy | 95% CI | Turns | Tool calls | SQL errors | Input tok | Output tok | Tokens/task | Tokens/correct | Median time (s) | LLM share | Submitted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sql | 40 | **70.0%** | 54.6–81.9 | 8.4 | 10.8 | 0.17 | 18,390 | 2,683 | 21,073 | 30,105 | 30.0 | 99% | 100% |
| full | 40 | **75.0%** | 59.8–85.8 | 6.7 | 7.2 | 0.15 | 23,297 | 2,523 | 25,820 | 34,427 | 26.5 | 99% | 100% |

The model was served free, so tokens per task stand in for cost.

## Paired comparison (same tasks, repeat 0)

Tasks solved by one interface but not the other; p from an exact McNemar test.

| Pair | Tasks | Only first | Only second | p |
|---|---|---|---|---|
| sql vs full | 40 | 4 | 6 | 0.754 |

## Outcomes

| Interface | correct | final_sql_error | wrong_columns | wrong_rows |
|---|---|---|---|---|
| sql | 28 | 0 | 2 | 10 |
| full | 30 | 1 | 2 | 7 |

## Accuracy by difficulty

| Interface | challenging | moderate |
|---|---|---|
| sql | 73% (n=37) | 33% (n=3) |
| full | 78% (n=37) | 33% (n=3) |

## Tool usage (mean calls per episode)

- **sql**: run_sql 10.75
- **full**: run_sql 3.90, describe_table 1.95, list_tables 1.00, search_values 0.28, search_schema 0.05

## Plots

![accuracy.png](accuracy.png)
![cost_vs_accuracy.png](cost_vs_accuracy.png)
