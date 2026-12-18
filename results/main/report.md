# Agent–DBMS interface benchmark: results

- **main**: model `nvidia/nemotron-3.5-super-vl-120b-a12b` (effort default), 102 tasks x 1 repeat(s), variant `plain`, hints on, max 15 turns

## Summary

| Interface | n | Accuracy | 95% CI | Turns | Tool calls | SQL errors | Input tok | Output tok | Tokens/task | Tokens/correct | Median time (s) | LLM share | Submitted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sql | 102 | **67.6%** | 58.1–75.9 | 8.8 | 11.6 | 0.17 | 18,565 | 3,015 | 21,579 | 31,900 | 35.4 | 100% | 97% |
| discovery | 102 | **74.5%** | 65.3–82.0 | 6.6 | 7.3 | 0.06 | 23,054 | 2,793 | 25,848 | 34,690 | 30.9 | 100% | 100% |
| feedback | 102 | **72.5%** | 63.2–80.3 | 8.5 | 11.4 | 0.19 | 20,803 | 2,844 | 23,648 | 32,595 | 39.0 | 99% | 98% |
| full | 102 | **77.5%** | 68.4–84.5 | 6.1 | 6.8 | 0.05 | 21,173 | 2,100 | 23,273 | 30,049 | 30.1 | 100% | 100% |

The model was served free, so tokens per task stand in for cost.

## Paired comparison (same tasks, repeat 0)

Tasks solved by one interface but not the other; p from an exact McNemar test.

| Pair | Tasks | Only first | Only second | p |
|---|---|---|---|---|
| sql vs discovery | 102 | 11 | 18 | 0.265 |
| sql vs feedback | 102 | 10 | 15 | 0.424 |
| sql vs full | 102 | 10 | 20 | 0.099 |
| discovery vs feedback | 102 | 13 | 11 | 0.839 |
| discovery vs full | 102 | 6 | 9 | 0.607 |
| feedback vs full | 102 | 8 | 13 | 0.383 |

## Outcomes

| Interface | correct | final_sql_error | no_answer | wrong_columns | wrong_rows |
|---|---|---|---|---|---|
| sql | 69 | 3 | 3 | 2 | 25 |
| discovery | 76 | 2 | 0 | 2 | 22 |
| feedback | 74 | 1 | 2 | 2 | 23 |
| full | 79 | 0 | 0 | 2 | 21 |

## Accuracy by difficulty

| Interface | challenging | moderate | simple |
|---|---|---|---|
| sql | 68% (n=97) | 50% (n=4) | 100% (n=1) |
| discovery | 75% (n=97) | 50% (n=4) | 100% (n=1) |
| feedback | 73% (n=97) | 50% (n=4) | 100% (n=1) |
| full | 77% (n=97) | 75% (n=4) | 100% (n=1) |

## Tool usage (mean calls per episode)

- **sql**: run_sql 11.63
- **discovery**: run_sql 3.99, describe_table 2.09, list_tables 1.00, search_values 0.20, search_schema 0.03
- **feedback**: run_sql 11.35
- **full**: run_sql 3.43, describe_table 2.13, list_tables 1.00, search_values 0.23, search_schema 0.01

## Plots

![accuracy.png](accuracy.png)
![cost_vs_accuracy.png](cost_vs_accuracy.png)
