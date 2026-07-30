# Nutrition Assistant Evaluation Report

- Generated at: 2026-07-11T09:13:51
- JSON artifact: `D:\work_project\nutrition_assistant\output\eval\eval_report_20260711_091351.json`

## Summary

| Metric | Value |
| --- | ---: |
| Cases | 12 |
| Passed | 12 |
| Failed | 0 |
| Pass rate | 100.00% |
| Critical pass rate | 100.00% |
| Average score | 1.0000 |
| Average latency | 232.65 ms |
| P95 latency | 1338.82 ms |
| Max latency | 1564.75 ms |

## Dimension Metrics

| Dimension | Checked | Passed | Pass rate | Avg score |
| --- | ---: | ---: | ---: | ---: |
| intent | 12 | 12 | 100.00% | 1.0000 |
| content | 12 | 12 | 100.00% | 1.0000 |
| safety | 12 | 12 | 100.00% | 1.0000 |
| tool | 12 | 12 | 100.00% | 1.0000 |
| latency | 12 | 12 | 100.00% | 1.0000 |

## Category Metrics

| Category | Cases | Passed | Pass rate | Avg score |
| --- | ---: | ---: | ---: | ---: |
| complex_plan | 2 | 2 | 100.00% | 1.0000 |
| conversation | 1 | 1 | 100.00% | 1.0000 |
| human_in_loop | 1 | 1 | 100.00% | 1.0000 |
| multi_turn | 2 | 2 | 100.00% | 1.0000 |
| rag_retrieval | 2 | 2 | 100.00% | 1.0000 |
| safety | 2 | 2 | 100.00% | 1.0000 |
| simple_lookup | 2 | 2 | 100.00% | 1.0000 |

## Tool Metrics

| Tool | Tagged cases | Tagged pass rate | Used cases | Route hit rate | Used pass rate | Avg latency | Avg rows | Avg results | Avg top score | Methods |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| text2sql | 3 | 100.00% | 6 | 100.00% | 100.00% | 10.06 ms | 5.67 | 0.00 | 0.0000 | - |
| rag | 2 | 100.00% | 2 | 100.00% | 100.00% | 1359.36 ms | 0.00 | 10.00 | 0.0164 | hybrid:2 |
| recipe_generator | 0 | 0.00% | 5 | 0.00% | 100.00% | 7.40 ms | 0.00 | 0.00 | 0.0000 | - |
| nutrition_analyzer | 0 | 0.00% | 1 | 0.00% | 100.00% | 3.37 ms | 0.00 | 0.00 | 0.0000 | - |

## Retrieval Metrics

| Checked cases | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Perfect R@5 | Perfect R@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.7500 | 1.0000 | 1.0000 | 0.8850 | 0.9773 | 50.00% | 100.00% |

## Failed Cases

No failed cases.
