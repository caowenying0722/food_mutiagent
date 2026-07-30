"""Pytest quality gates for the evaluation suite."""

from __future__ import annotations

import pytest

from tests.eval.run_eval import (
    build_report,
    create_eval_orchestrator,
    load_eval_cases,
    run_eval_suite,
)


CASES = load_eval_cases()


@pytest.fixture(scope="session")
def eval_results():
    orchestrator = create_eval_orchestrator(force_mock=True)
    return run_eval_suite(orchestrator, CASES)


@pytest.fixture(scope="session")
def eval_report(eval_results):
    return build_report(eval_results)


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"case_{case['id']}_{case['name']}")
def test_eval_case_passes(case, eval_results):
    result_by_id = {result["id"]: result for result in eval_results}
    result = result_by_id[case["id"]]
    failed_dimensions = [
        name for name, dimension in result["dimensions"].items()
        if dimension["details"].get("checked") and not dimension["passed"]
    ]
    assert result["passed"], (
        f"Eval case #{result['id']} failed dimensions={failed_dimensions}; "
        f"score={result['score']}; response={result['response_text']}"
    )


def test_eval_suite_quality_gate(eval_report):
    summary = eval_report["summary"]
    assert summary["pass_rate"] == 100.0
    assert summary["critical_pass_rate"] == 100.0
    assert summary["average_score"] >= 1.0
    assert eval_report["tools"]["text2sql"]["tagged_cases"] >= 1
    assert eval_report["tools"]["text2sql"]["route_hit_rate"] == 100.0
    assert eval_report["tools"]["rag"]["tagged_cases"] >= 1
    assert eval_report["tools"]["rag"]["route_hit_rate"] == 100.0
    assert eval_report["retrieval"]["checked_cases"] >= 2
    assert eval_report["retrieval"]["average_recall_at_5"] >= 0.75
    assert eval_report["retrieval"]["average_recall_at_10"] == 1.0
    assert eval_report["retrieval"]["average_mrr"] == 1.0
    assert eval_report["retrieval"]["average_ndcg_at_10"] >= 0.8
