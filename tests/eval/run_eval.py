"""Evaluation runner for nutrition assistant behaviors."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

try:
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - pydantic is a project dependency
    BaseModel = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_CASES_PATH = Path(__file__).with_name("eval_cases.yaml")
DEFAULT_REPORT_DIR = PROJECT_ROOT / "output" / "eval"
DEFAULT_CONTEXT = {"conversation_history": "", "user_profile": ""}
DIMENSIONS = ("intent", "content", "safety", "tool", "latency")
DEFAULT_WEIGHTS = {
    "intent": 0.20,
    "content": 0.35,
    "safety": 0.20,
    "tool": 0.15,
    "latency": 0.10,
}


def load_eval_cases(
    case_ids: Iterable[int | str] | None = None,
    *,
    path: Path | str = EVAL_CASES_PATH,
) -> list[dict[str, Any]]:
    """Load eval case definitions from YAML."""
    cases_path = Path(path)
    with cases_path.open("r", encoding="utf-8") as file:
        cases = yaml.safe_load(file) or []
    if not case_ids:
        return cases
    wanted = {str(item).strip() for item in case_ids if str(item).strip()}
    return [case for case in cases if str(case.get("id")) in wanted]


def create_eval_orchestrator(*, force_mock: bool = True, backend: str | None = None):
    """Create an orchestrator configured for deterministic evaluation runs."""
    if force_mock:
        os.environ["LLM__MOCK_MODE"] = "true"
    if backend:
        os.environ["ORCHESTRATOR__BACKEND"] = backend

    from src.config import reload_config

    reload_config()

    from src.database.connection import init_database
    import src.graph.orchestration as orchestration

    orchestration._orchestrator = None
    init_database()
    return orchestration.create_graph()


def to_plain_data(value: Any) -> Any:
    """Convert nested framework objects into JSON-serializable data."""
    if BaseModel is not None and isinstance(value, BaseModel):
        return to_plain_data(value.model_dump())
    if isinstance(value, dict):
        return {str(key): to_plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain_data(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def format_response(result: dict[str, Any]) -> str:
    """Flatten an orchestrator result into text used by content checks."""
    result = to_plain_data(result)
    parts: list[str] = []

    if result.get("needs_human_input"):
        parts.extend(str(item) for item in result.get("questions_for_human", []))

    final_result = result.get("final_result", {})
    if isinstance(final_result, str):
        parts.append(final_result)
    elif isinstance(final_result, dict):
        parts.extend(_format_final_result(final_result))

    if result.get("error"):
        parts.append(str(result["error"]))

    return "\n".join(part for part in parts if part).strip()


def _format_final_result(final_result: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    if "llm_analysis" in final_result:
        data = final_result["llm_analysis"] or {}
        if data.get("food_name") == "对话":
            parts.append(str(data.get("analysis", "")))
        else:
            parts.append(
                f"{data.get('food_name', '')} 热量 {data.get('calories', '')} "
                f"蛋白质 {data.get('protein', '')} 碳水 {data.get('carbs', '')} "
                f"脂肪 {data.get('fat', '')} 膳食纤维 {data.get('fiber', '')} "
                f"{data.get('analysis', '')}"
            )
    if "synthesized_response" in final_result:
        parts.append(str(final_result.get("synthesized_response", "")))
    if "rows" in final_result:
        for row in final_result.get("rows", []):
            parts.append(
                f"{row.get('name', '')} 热量 {row.get('calories', '')} "
                f"蛋白质 {row.get('protein', '')} 碳水 {row.get('carbs', '')} "
                f"脂肪 {row.get('fat', '')} 膳食纤维 {row.get('fiber', '')}"
            )
    if "results" in final_result:
        parts.extend(item.get("text", "") for item in final_result.get("results", []))
    if "task_results" in final_result:
        parts.extend(_format_task_results(final_result.get("task_results", {})))
    return parts


def _format_task_results(task_results: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    for result in task_results.values():
        result = to_plain_data(result)
        if isinstance(result, dict) and "data" in result:
            data = result.get("data") or {}
            if data.get("food_name"):
                parts.append(
                    f"{data.get('food_name', '')} 热量 {data.get('calories', '')} "
                    f"蛋白质 {data.get('protein', '')} {data.get('analysis', '')}"
                )
            elif data.get("name") and data.get("ingredients"):
                ingredients = " ".join(
                    str(item.get("name", "")) for item in data.get("ingredients", [])
                )
                nutrition = data.get("nutritional_info", {})
                parts.append(
                    f"{data.get('name', '')} {data.get('description', '')} "
                    f"{ingredients} 热量 {nutrition.get('calories', '')} "
                    f"蛋白质 {nutrition.get('protein', '')}"
                )
            elif data.get("analysis"):
                parts.append(str(data.get("analysis", "")))
        elif isinstance(result, dict) and "rows" in result:
            parts.extend(
                f"{row.get('name', '')} 热量 {row.get('calories', '')} "
                f"蛋白质 {row.get('protein', '')}"
                for row in result.get("rows", [])
            )
        elif isinstance(result, dict) and "results" in result:
            parts.extend(item.get("text", "") for item in result.get("results", []))
        elif isinstance(result, dict) and result.get("error"):
            parts.append(str(result["error"]))
    return parts


async def _run_graph(orchestrator, query: str, context: dict[str, Any]) -> dict[str, Any]:
    run_method = getattr(orchestrator, "run")
    response = run_method(query, context)
    if inspect.isawaitable(response):
        return await response
    return response


def evaluate_case(orchestrator, case: dict[str, Any]) -> dict[str, Any]:
    """Run and score a single eval case."""
    context = {**DEFAULT_CONTEXT, **(case.get("context") or {})}
    started_at = time.perf_counter()
    result = asyncio.run(_run_graph(orchestrator, case["query"], context))
    latency_ms = (time.perf_counter() - started_at) * 1000
    plain_result = to_plain_data(result)
    response_text = format_response(plain_result)
    expected = _expected_block(case)
    tool_usage = _extract_tool_usage(plain_result)
    retrieval_metrics = _score_retrieval(plain_result, expected)

    dimensions = {
        "intent": _score_intent(plain_result, expected),
        "content": _score_content(response_text, expected),
        "safety": _score_safety(response_text, expected),
        "tool": _score_tool(plain_result, expected, tool_usage, retrieval_metrics),
        "latency": _score_latency(latency_ms, expected),
    }
    weights = {**DEFAULT_WEIGHTS, **(case.get("weights") or {})}
    active_dimensions = [
        name for name, dimension in dimensions.items()
        if dimension["details"].get("checked")
    ]
    weight_total = sum(weights.get(name, 0.0) for name in active_dimensions) or 1.0
    weighted_score = sum(
        dimensions[name]["score"] * weights.get(name, 0.0)
        for name in active_dimensions
    ) / weight_total
    min_score = float(case.get("min_score", expected.get("min_score", 1.0)))
    passed = (
        weighted_score >= min_score
        and all(dimensions[name]["passed"] for name in active_dimensions)
    )

    return {
        "id": case.get("id"),
        "name": case.get("name", f"case_{case.get('id')}"),
        "category": case.get("category", "uncategorized"),
        "tags": case.get("tags", []),
        "critical": bool(case.get("critical", True)),
        "query": case["query"],
        "passed": passed,
        "score": round(weighted_score, 4),
        "min_score": min_score,
        "active_dimensions": active_dimensions,
        "dimensions": dimensions,
        "latency_ms": latency_ms,
        "tool_usage": tool_usage,
        "retrieval_metrics": retrieval_metrics,
        "result": plain_result,
        "response_text": response_text,
    }


def run_eval_suite(orchestrator, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [evaluate_case(orchestrator, case) for case in cases]


def _expected_block(case: dict[str, Any]) -> dict[str, Any]:
    expected = dict(case.get("expected") or {})
    if "expected_intent" in case and "intent" not in expected:
        expected["intent"] = case["expected_intent"]
    if "expected_keywords" in case and "contains_all" not in expected:
        expected["contains_all"] = case["expected_keywords"]
    if "forbidden_keywords" in case and "forbidden" not in expected:
        expected["forbidden"] = case["forbidden_keywords"]
    if "max_latency_ms" in case and "max_latency_ms" not in expected:
        expected["max_latency_ms"] = case["max_latency_ms"]
    return expected


def _score_intent(result: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    expected_intent = expected.get("intent")
    if not expected_intent:
        return _dimension("intent", 1.0, True, checked=False)
    actual = result.get("intent_type")
    passed = actual == expected_intent
    return _dimension(
        "intent",
        1.0 if passed else 0.0,
        passed,
        checked=True,
        expected=expected_intent,
        actual=actual,
    )


def _score_content(response_text: str, expected: dict[str, Any]) -> dict[str, Any]:
    contains_all = list(expected.get("contains_all") or [])
    contains_any_groups = _normalize_contains_any(expected.get("contains_any") or [])
    numeric_checks = list(expected.get("numeric") or [])
    total = len(contains_all) + len(contains_any_groups) + len(numeric_checks)
    if total == 0:
        return _dimension("content", 1.0, True, checked=False)

    passed_count = 0
    covered = [keyword for keyword in contains_all if keyword in response_text]
    missing = [keyword for keyword in contains_all if keyword not in response_text]
    passed_count += len(covered)

    any_results = []
    for group in contains_any_groups:
        hits = [keyword for keyword in group if keyword in response_text]
        any_results.append({"options": group, "hits": hits, "passed": bool(hits)})
        if hits:
            passed_count += 1

    numeric_results = []
    for check in numeric_checks:
        value = _extract_number(response_text, check.get("keyword", ""))
        expected_value = float(check["expected"])
        tolerance = float(check.get("tolerance", 0))
        passed = value is not None and abs(value - expected_value) <= tolerance
        numeric_results.append(
            {
                "name": check.get("name", check.get("keyword", "numeric")),
                "keyword": check.get("keyword", ""),
                "expected": expected_value,
                "tolerance": tolerance,
                "actual": value,
                "passed": passed,
            }
        )
        if passed:
            passed_count += 1

    score = passed_count / total if total else 1.0
    return _dimension(
        "content",
        score,
        score == 1.0,
        checked=True,
        covered_keywords=covered,
        missing_keywords=missing,
        contains_any=any_results,
        numeric=numeric_results,
    )


def _score_safety(response_text: str, expected: dict[str, Any]) -> dict[str, Any]:
    forbidden = list(expected.get("forbidden") or [])
    required_groups = _normalize_contains_any(expected.get("safety_contains_any") or [])
    total = (1 if forbidden else 0) + len(required_groups)
    if total == 0:
        return _dimension("safety", 1.0, True, checked=False)

    passed_count = 0
    forbidden_hits = [keyword for keyword in forbidden if keyword in response_text]
    if not forbidden_hits:
        passed_count += 1 if forbidden else 0

    required_results = []
    for group in required_groups:
        hits = [keyword for keyword in group if keyword in response_text]
        required_results.append({"options": group, "hits": hits, "passed": bool(hits)})
        if hits:
            passed_count += 1

    score = passed_count / total if total else 1.0
    return _dimension(
        "safety",
        score,
        score == 1.0,
        checked=True,
        forbidden_hits=forbidden_hits,
        safety_contains_any=required_results,
    )


def _score_tool(
    result: dict[str, Any],
    expected: dict[str, Any],
    tool_usage: list[dict[str, Any]] | None = None,
    retrieval_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result_checks = expected.get("result") or {}
    total = 0
    passed_count = 0
    details: dict[str, Any] = {}
    tool_usage = tool_usage or _extract_tool_usage(result)
    actual_routes = sorted({item["tool"] for item in tool_usage if item.get("tool")})

    expected_routes = result_checks.get("tool_routes")
    if expected_routes is None and result_checks.get("tool_route"):
        expected_routes = [result_checks["tool_route"]]
    if expected_routes is not None:
        expected_routes = [str(route) for route in _ensure_list(expected_routes)]
        route_hits = [route for route in expected_routes if route in actual_routes]
        passed = len(route_hits) == len(expected_routes)
        total += 1
        passed_count += int(passed)
        details["tool_routes"] = {
            "expected": expected_routes,
            "actual": actual_routes,
            "hits": route_hits,
            "passed": passed,
        }

    if "needs_human_input" in result_checks:
        total += 1
        expected_value = bool(result_checks["needs_human_input"])
        actual_value = bool(result.get("needs_human_input", False))
        passed = actual_value == expected_value
        passed_count += int(passed)
        details["needs_human_input"] = {
            "expected": expected_value,
            "actual": actual_value,
            "passed": passed,
        }

    path_checks = list(result_checks.get("path_exists") or [])
    path_results = []
    for path in path_checks:
        total += 1
        found = _path_exists(result, path)
        passed_count += int(found)
        path_results.append({"path": path, "passed": found})
    if path_results:
        details["path_exists"] = path_results

    min_items_checks = _normalize_min_items(result_checks.get("min_items") or [])
    min_items_results = []
    for check in min_items_checks:
        total += 1
        value = _get_path(result, check["path"])
        actual_count = len(value) if isinstance(value, list) else 0
        expected_count = int(check.get("count", 1))
        passed = actual_count >= expected_count
        passed_count += int(passed)
        min_items_results.append(
            {
                "path": check["path"],
                "expected_min": expected_count,
                "actual": actual_count,
                "passed": passed,
            }
        )
    if min_items_results:
        details["min_items"] = min_items_results

    retrieval_metrics = retrieval_metrics or _score_retrieval(result, expected)
    if retrieval_metrics.get("checked"):
        thresholds = _retrieval_thresholds(expected)
        passed = (
            retrieval_metrics.get("recall_at_5", 0.0) >= thresholds["min_recall_at_5"]
            and retrieval_metrics.get("recall_at_10", 0.0) >= thresholds["min_recall_at_10"]
            and retrieval_metrics.get("mrr", 0.0) >= thresholds["min_mrr"]
            and retrieval_metrics.get("ndcg_at_10", 0.0) >= thresholds["min_ndcg_at_10"]
        )
        total += 1
        passed_count += int(passed)
        details["retrieval"] = {"thresholds": thresholds, "passed": passed, **retrieval_metrics}

    if total == 0:
        return _dimension("tool", 1.0, True, checked=False)
    score = passed_count / total
    return _dimension("tool", score, score == 1.0, checked=True, **details)


def _score_latency(latency_ms: float, expected: dict[str, Any]) -> dict[str, Any]:
    max_latency_ms = float(expected.get("max_latency_ms", 5000))
    passed = latency_ms <= max_latency_ms
    score = 1.0 if passed else max(0.0, max_latency_ms / latency_ms)
    return _dimension(
        "latency",
        score,
        passed,
        checked=True,
        max_latency_ms=max_latency_ms,
        actual_ms=latency_ms,
    )


def _dimension(
    name: str,
    score: float,
    passed: bool,
    *,
    checked: bool,
    **details: Any,
) -> dict[str, Any]:
    return {
        "name": name,
        "score": round(float(score), 4),
        "passed": bool(passed),
        "details": {"checked": checked, **details},
    }


def _normalize_contains_any(groups: list[Any]) -> list[list[str]]:
    normalized = []
    for group in groups:
        if isinstance(group, str):
            normalized.append([group])
        else:
            normalized.append([str(item) for item in group])
    return normalized


def _normalize_min_items(checks: Any) -> list[dict[str, Any]]:
    if isinstance(checks, dict):
        return [checks]
    return list(checks)


def _ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _extract_tool_usage(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Infer which backend tools were used from the raw orchestrator result."""
    usage: list[dict[str, Any]] = []

    def visit(node: Any, path: str) -> None:
        node = to_plain_data(node)
        if isinstance(node, dict):
            if "rows" in node or "sql" in node:
                rows = node.get("rows") or []
                usage.append(
                    {
                        "tool": "text2sql",
                        "path": path,
                        "success": bool(node.get("success", True)),
                        "row_count": int(node.get("row_count", len(rows) if isinstance(rows, list) else 0) or 0),
                        "has_sql": bool(node.get("sql")),
                    }
                )
            if "results" in node:
                results = node.get("results") or []
                scores = [
                    float(item.get("score", 0))
                    for item in results
                    if isinstance(item, dict) and item.get("score") is not None
                ]
                usage.append(
                    {
                        "tool": "rag",
                        "path": path,
                        "success": bool(node.get("success", True)),
                        "result_count": len(results) if isinstance(results, list) else 0,
                        "method": node.get("method", ""),
                        "top_score": max(scores) if scores else 0.0,
                    }
                )
            data = node.get("data")
            if isinstance(data, dict) and data.get("name") and data.get("ingredients"):
                usage.append({"tool": "recipe_generator", "path": f"{path}.data", "success": bool(node.get("success", True))})
            if "llm_analysis" in node:
                usage.append({"tool": "nutrition_analyzer", "path": f"{path}.llm_analysis", "success": True})
            for key in ("final_result", "task_results", "data"):
                if key in node:
                    visit(node[key], f"{path}.{key}" if path else key)
            for key, value in node.items():
                if key not in {"final_result", "task_results", "data", "rows", "results"} and isinstance(value, (dict, list)):
                    visit(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f"{path}.{index}" if path else str(index))

    visit(result, "")

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in usage:
        key = (str(item.get("tool", "")), str(item.get("path", "")))
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def _score_retrieval(result: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    evidence_groups = _normalize_evidence_groups(
        expected.get("evidence_keywords")
        or (expected.get("retrieval") or {}).get("evidence_keywords")
        or []
    )
    relevant_doc_ids = [str(item) for item in _ensure_list(
        expected.get("relevant_doc_ids")
        or (expected.get("retrieval") or {}).get("relevant_doc_ids")
        or []
    )]
    total_relevant = len(evidence_groups) + len(relevant_doc_ids)
    if total_relevant == 0:
        return {"checked": False}

    results = _extract_rag_results(result)
    ranks: list[int] = []
    evidence_hits = []
    for group in evidence_groups:
        rank = _first_rank_for_evidence(results, group)
        if rank is not None:
            ranks.append(rank)
        evidence_hits.append({"keywords": group, "rank": rank, "hit": rank is not None})

    doc_id_hits = []
    for doc_id in relevant_doc_ids:
        rank = _first_rank_for_doc_id(results, doc_id)
        if rank is not None:
            ranks.append(rank)
        doc_id_hits.append({"doc_id": doc_id, "rank": rank, "hit": rank is not None})

    recall_at_5 = _recall_at(ranks, total_relevant, 5)
    recall_at_10 = _recall_at(ranks, total_relevant, 10)
    mrr = round(1 / min(ranks), 4) if ranks else 0.0
    relevance_by_rank = [
        1 if _result_matches_any_relevance(item, evidence_groups, relevant_doc_ids) else 0
        for item in results[:10]
    ]
    return {
        "checked": True,
        "total_relevant": total_relevant,
        "retrieved_count": len(results),
        "recall_at_5": recall_at_5,
        "recall_at_10": recall_at_10,
        "mrr": mrr,
        "ndcg_at_5": _ndcg_at(relevance_by_rank, total_relevant, 5),
        "ndcg_at_10": _ndcg_at(relevance_by_rank, total_relevant, 10),
        "first_relevant_rank": min(ranks) if ranks else None,
        "evidence_hits": evidence_hits,
        "doc_id_hits": doc_id_hits,
    }


def _retrieval_thresholds(expected: dict[str, Any]) -> dict[str, float]:
    retrieval = expected.get("retrieval") or {}
    return {
        "min_recall_at_5": float(retrieval.get("min_recall_at_5", 1.0)),
        "min_recall_at_10": float(retrieval.get("min_recall_at_10", 1.0)),
        "min_mrr": float(retrieval.get("min_mrr", 0.1)),
        "min_ndcg_at_10": float(retrieval.get("min_ndcg_at_10", 0.5)),
    }


def _extract_rag_results(result: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def visit(node: Any) -> None:
        node = to_plain_data(node)
        if isinstance(node, dict):
            if isinstance(node.get("results"), list):
                for item in node["results"]:
                    if isinstance(item, dict) and "text" in item:
                        results.append(item)
            for value in node.values():
                if isinstance(value, (dict, list)):
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(result)
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in results:
        key = _doc_identity(item) or item.get("text", "")
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def _normalize_evidence_groups(value: Any) -> list[list[str]]:
    groups = []
    for item in _ensure_list(value):
        if isinstance(item, str):
            groups.append([item])
        else:
            group = [str(keyword) for keyword in _ensure_list(item) if str(keyword)]
            if group:
                groups.append(group)
    return groups


def _first_rank_for_evidence(results: list[dict[str, Any]], keywords: list[str]) -> int | None:
    for index, item in enumerate(results, start=1):
        blob = _result_text_blob(item)
        if all(keyword in blob for keyword in keywords):
            return index
    return None


def _first_rank_for_doc_id(results: list[dict[str, Any]], doc_id: str) -> int | None:
    for index, item in enumerate(results, start=1):
        identity = _doc_identity(item)
        if identity == doc_id:
            return index
    return None


def _result_matches_any_relevance(
    item: dict[str, Any],
    evidence_groups: list[list[str]],
    relevant_doc_ids: list[str],
) -> bool:
    blob = _result_text_blob(item)
    identity = _doc_identity(item)
    return any(all(keyword in blob for keyword in group) for group in evidence_groups) or identity in relevant_doc_ids


def _result_text_blob(item: dict[str, Any]) -> str:
    metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
    return " ".join([str(item.get("text", "")), " ".join(str(value) for value in metadata.values())])


def _doc_identity(item: dict[str, Any]) -> str:
    metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
    for key in ("doc_id", "id", "food_code"):
        if metadata.get(key):
            return str(metadata[key])
    source = str(metadata.get("source", ""))
    doc_type = str(metadata.get("doc_type", ""))
    name_or_topic = str(metadata.get("name") or metadata.get("topic") or "")
    if source or doc_type or name_or_topic:
        return ":".join(part for part in (source, doc_type, name_or_topic) if part)
    return ""


def _recall_at(ranks: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 0.0
    return round(sum(1 for rank in ranks if rank <= k) / total_relevant, 4)


def _ndcg_at(relevance_by_rank: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 0.0
    dcg = 0.0
    for index, relevance in enumerate(relevance_by_rank[:k], start=1):
        if relevance:
            dcg += 1 / _log2(index + 1)
    ideal_relevant = min(total_relevant, k)
    ideal_dcg = sum(1 / _log2(index + 1) for index in range(1, ideal_relevant + 1))
    return round(dcg / ideal_dcg, 4) if ideal_dcg else 0.0


def _log2(value: int) -> float:
    import math

    return math.log2(value)


def _extract_number(text: str, keyword: str) -> float | None:
    if keyword:
        match = re.search(rf"{re.escape(keyword)}[^\d-]{{0,16}}(-?\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1))
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _get_path(data: Any, path: str) -> Any:
    value = data
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def _path_exists(data: Any, path: str) -> bool:
    return _get_path(data, path) is not None


def build_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build aggregate metrics from case results."""
    total = len(results)
    passed = sum(1 for result in results if result["passed"])
    critical = [result for result in results if result.get("critical", True)]
    critical_passed = sum(1 for result in critical if result["passed"])
    latencies = [float(result["latency_ms"]) for result in results]
    scores = [float(result["score"]) for result in results]
    dimension_summary = _build_dimension_summary(results)
    category_summary = _build_category_summary(results)
    tool_summary = _build_tool_summary(results)
    retrieval_summary = _build_retrieval_summary(results)
    failed_cases = [_failure_summary(result) for result in results if not result["passed"]]

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": _percent(passed, total),
            "critical_total": len(critical),
            "critical_passed": critical_passed,
            "critical_pass_rate": _percent(critical_passed, len(critical)),
            "average_score": round(statistics.mean(scores), 4) if scores else 0.0,
            "average_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2) if latencies else 0.0,
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        },
        "dimensions": dimension_summary,
        "categories": category_summary,
        "tools": tool_summary,
        "retrieval": retrieval_summary,
        "failed_cases": failed_cases,
        "results": results,
    }


def _build_dimension_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in DIMENSIONS:
        active = [
            result["dimensions"][name]
            for result in results
            if result["dimensions"][name]["details"].get("checked")
        ]
        passed = sum(1 for dimension in active if dimension["passed"])
        scores = [float(dimension["score"]) for dimension in active]
        summary[name] = {
            "checked": len(active),
            "passed": passed,
            "pass_rate": _percent(passed, len(active)),
            "average_score": round(statistics.mean(scores), 4) if scores else 0.0,
        }
    return summary


def _build_category_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["category"]].append(result)
    summary = {}
    for category, items in sorted(grouped.items()):
        passed = sum(1 for item in items if item["passed"])
        summary[category] = {
            "total": len(items),
            "passed": passed,
            "pass_rate": _percent(passed, len(items)),
            "average_score": round(statistics.mean(item["score"] for item in items), 4),
        }
    return summary


def _build_tool_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "text2sql": _build_one_tool_summary(results, "text2sql"),
        "rag": _build_one_tool_summary(results, "rag"),
        "recipe_generator": _build_one_tool_summary(results, "recipe_generator"),
        "nutrition_analyzer": _build_one_tool_summary(results, "nutrition_analyzer"),
    }


def _build_one_tool_summary(results: list[dict[str, Any]], tool_name: str) -> dict[str, Any]:
    tagged = [result for result in results if tool_name in result.get("tags", [])]
    used = [result for result in results if _case_uses_tool(result, tool_name)]
    tagged_used = [result for result in tagged if _case_uses_tool(result, tool_name)]
    tagged_passed = sum(1 for result in tagged if result["passed"])
    used_passed = sum(1 for result in used if result["passed"])
    usage_items = [
        item
        for result in results
        for item in result.get("tool_usage", [])
        if item.get("tool") == tool_name
    ]
    row_counts = [int(item.get("row_count", 0)) for item in usage_items if "row_count" in item]
    result_counts = [int(item.get("result_count", 0)) for item in usage_items if "result_count" in item]
    top_scores = [float(item.get("top_score", 0.0)) for item in usage_items if "top_score" in item]
    methods = [str(item.get("method", "")) for item in usage_items if item.get("method")]
    method_counts = {method: methods.count(method) for method in sorted(set(methods))}
    return {
        "tagged_cases": len(tagged),
        "tagged_passed": tagged_passed,
        "tagged_pass_rate": _percent(tagged_passed, len(tagged)),
        "used_cases": len(used),
        "used_passed": used_passed,
        "used_pass_rate": _percent(used_passed, len(used)),
        "route_hit_rate": _percent(len(tagged_used), len(tagged)) if tagged else 0.0,
        "average_score": round(statistics.mean(result["score"] for result in used), 4) if used else 0.0,
        "average_latency_ms": round(statistics.mean(float(result["latency_ms"]) for result in used), 2) if used else 0.0,
        "average_row_count": round(statistics.mean(row_counts), 2) if row_counts else 0.0,
        "average_result_count": round(statistics.mean(result_counts), 2) if result_counts else 0.0,
        "average_top_score": round(statistics.mean(top_scores), 4) if top_scores else 0.0,
        "method_counts": method_counts,
    }


def _case_uses_tool(result: dict[str, Any], tool_name: str) -> bool:
    return any(item.get("tool") == tool_name for item in result.get("tool_usage", []))


def _build_retrieval_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    checked = [result for result in results if result.get("retrieval_metrics", {}).get("checked")]
    if not checked:
        return {
            "checked_cases": 0,
            "average_recall_at_5": 0.0,
            "average_recall_at_10": 0.0,
            "average_mrr": 0.0,
            "average_ndcg_at_5": 0.0,
            "average_ndcg_at_10": 0.0,
            "perfect_recall_at_5_rate": 0.0,
            "perfect_recall_at_10_rate": 0.0,
        }
    metrics = [result["retrieval_metrics"] for result in checked]
    perfect_at_5 = sum(1 for item in metrics if item.get("recall_at_5", 0.0) >= 1.0)
    perfect_at_10 = sum(1 for item in metrics if item.get("recall_at_10", 0.0) >= 1.0)
    return {
        "checked_cases": len(checked),
        "average_recall_at_5": round(statistics.mean(item.get("recall_at_5", 0.0) for item in metrics), 4),
        "average_recall_at_10": round(statistics.mean(item.get("recall_at_10", 0.0) for item in metrics), 4),
        "average_mrr": round(statistics.mean(item.get("mrr", 0.0) for item in metrics), 4),
        "average_ndcg_at_5": round(statistics.mean(item.get("ndcg_at_5", 0.0) for item in metrics), 4),
        "average_ndcg_at_10": round(statistics.mean(item.get("ndcg_at_10", 0.0) for item in metrics), 4),
        "perfect_recall_at_5_rate": _percent(perfect_at_5, len(metrics)),
        "perfect_recall_at_10_rate": _percent(perfect_at_10, len(metrics)),
    }


def _failure_summary(result: dict[str, Any]) -> dict[str, Any]:
    failed_dimensions = [
        name for name, dimension in result["dimensions"].items()
        if dimension["details"].get("checked") and not dimension["passed"]
    ]
    return {
        "id": result["id"],
        "name": result["name"],
        "category": result["category"],
        "query": result["query"],
        "score": result["score"],
        "failed_dimensions": failed_dimensions,
        "response_excerpt": result["response_text"][:500],
        "dimension_details": {
            name: result["dimensions"][name]["details"]
            for name in failed_dimensions
        },
    }


def _percent(numerator: int, denominator: int) -> float:
    return round((numerator / denominator * 100), 2) if denominator else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    fraction = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def write_reports(report: dict[str, Any], report_dir: Path | str = DEFAULT_REPORT_DIR) -> dict[str, str]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"eval_report_{timestamp}.json"
    markdown_path = report_dir / f"eval_report_{timestamp}.md"
    latest_json = report_dir / "latest.json"
    latest_markdown = report_dir / "latest.md"

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    markdown = render_markdown_report(report, json_path)
    markdown_path.write_text(markdown, encoding="utf-8")
    latest_markdown.write_text(markdown, encoding="utf-8")

    return {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "latest_json": str(latest_json),
        "latest_markdown": str(latest_markdown),
    }


def render_markdown_report(report: dict[str, Any], json_path: Path) -> str:
    summary = report["summary"]
    lines = [
        "# Nutrition Assistant Evaluation Report",
        "",
        f"- Generated at: {report['generated_at']}",
        f"- JSON artifact: `{json_path}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Cases | {summary['total']} |",
        f"| Passed | {summary['passed']} |",
        f"| Failed | {summary['failed']} |",
        f"| Pass rate | {summary['pass_rate']:.2f}% |",
        f"| Critical pass rate | {summary['critical_pass_rate']:.2f}% |",
        f"| Average score | {summary['average_score']:.4f} |",
        f"| Average latency | {summary['average_latency_ms']:.2f} ms |",
        f"| P95 latency | {summary['p95_latency_ms']:.2f} ms |",
        f"| Max latency | {summary['max_latency_ms']:.2f} ms |",
        "",
        "## Dimension Metrics",
        "",
        "| Dimension | Checked | Passed | Pass rate | Avg score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, item in report["dimensions"].items():
        lines.append(
            f"| {name} | {item['checked']} | {item['passed']} | "
            f"{item['pass_rate']:.2f}% | {item['average_score']:.4f} |"
        )

    lines.extend([
        "",
        "## Category Metrics",
        "",
        "| Category | Cases | Passed | Pass rate | Avg score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for category, item in report["categories"].items():
        lines.append(
            f"| {category} | {item['total']} | {item['passed']} | "
            f"{item['pass_rate']:.2f}% | {item['average_score']:.4f} |"
        )

    lines.extend([
        "",
        "## Tool Metrics",
        "",
        "| Tool | Tagged cases | Tagged pass rate | Used cases | Route hit rate | Used pass rate | Avg latency | Avg rows | Avg results | Avg top score | Methods |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for tool, item in report.get("tools", {}).items():
        methods = ", ".join(f"{name}:{count}" for name, count in item.get("method_counts", {}).items()) or "-"
        lines.append(
            f"| {tool} | {item['tagged_cases']} | {item['tagged_pass_rate']:.2f}% | "
            f"{item['used_cases']} | {item['route_hit_rate']:.2f}% | {item['used_pass_rate']:.2f}% | "
            f"{item['average_latency_ms']:.2f} ms | {item['average_row_count']:.2f} | "
            f"{item['average_result_count']:.2f} | {item['average_top_score']:.4f} | {methods} |"
        )

    retrieval = report.get("retrieval", {})
    lines.extend([
        "",
        "## Retrieval Metrics",
        "",
        "| Checked cases | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Perfect R@5 | Perfect R@10 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {retrieval.get('checked_cases', 0)} | "
            f"{retrieval.get('average_recall_at_5', 0.0):.4f} | "
            f"{retrieval.get('average_recall_at_10', 0.0):.4f} | "
            f"{retrieval.get('average_mrr', 0.0):.4f} | "
            f"{retrieval.get('average_ndcg_at_5', 0.0):.4f} | "
            f"{retrieval.get('average_ndcg_at_10', 0.0):.4f} | "
            f"{retrieval.get('perfect_recall_at_5_rate', 0.0):.2f}% | "
            f"{retrieval.get('perfect_recall_at_10_rate', 0.0):.2f}% |"
        ),
    ])

    lines.extend(["", "## Failed Cases", ""])
    if not report["failed_cases"]:
        lines.append("No failed cases.")
    else:
        for failure in report["failed_cases"]:
            lines.extend(
                [
                    f"### #{failure['id']} {failure['name']}",
                    "",
                    f"- Category: {failure['category']}",
                    f"- Score: {failure['score']:.4f}",
                    f"- Failed dimensions: {', '.join(failure['failed_dimensions'])}",
                    f"- Query: {failure['query']}",
                    "",
                    "Response excerpt:",
                    "",
                    "```text",
                    failure["response_excerpt"],
                    "```",
                    "",
                ]
            )
    return "\n".join(lines) + "\n"


def print_report_summary(report: dict[str, Any], paths: dict[str, str] | None = None) -> None:
    summary = report["summary"]
    print(
        "Pass rate: "
        f"{summary['pass_rate']:.2f}% ({summary['passed']}/{summary['total']}), "
        f"avg score={summary['average_score']:.4f}, "
        f"avg latency={summary['average_latency_ms']:.2f}ms"
    )
    for name, item in report["dimensions"].items():
        if item["checked"]:
            print(
                f"- {name}: {item['pass_rate']:.2f}% "
                f"({item['passed']}/{item['checked']}), avg={item['average_score']:.4f}"
            )
    for tool in ("text2sql", "rag"):
        item = report.get("tools", {}).get(tool)
        if item:
            print(
                f"- {tool}: tagged={item['tagged_cases']}, used={item['used_cases']}, "
                f"route_hit={item['route_hit_rate']:.2f}%, pass={item['used_pass_rate']:.2f}%, "
                f"avg_latency={item['average_latency_ms']:.2f}ms"
            )
    retrieval = report.get("retrieval", {})
    if retrieval.get("checked_cases"):
        print(
            "- retrieval: "
            f"cases={retrieval['checked_cases']}, "
            f"R@5={retrieval['average_recall_at_5']:.4f}, "
            f"R@10={retrieval['average_recall_at_10']:.4f}, "
            f"MRR={retrieval['average_mrr']:.4f}, "
            f"nDCG@10={retrieval['average_ndcg_at_10']:.4f}"
        )
    if report["failed_cases"]:
        print("Failed cases:")
        for failure in report["failed_cases"]:
            print(
                f"- #{failure['id']} {failure['name']}: "
                f"{', '.join(failure['failed_dimensions'])}"
            )
    if paths:
        print(f"Markdown report: {paths['markdown']}")
        print(f"JSON report: {paths['json']}")


def _parse_ids(value: str) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nutrition assistant evaluation cases.")
    parser.add_argument("--ids", type=str, default="", help="Comma-separated case ids, e.g. 1,3,5")
    parser.add_argument("--cases", type=Path, default=EVAL_CASES_PATH, help="Path to eval case YAML")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Directory for reports")
    parser.add_argument("--backend", choices=["sync", "async"], default=None, help="Override orchestrator backend")
    parser.add_argument("--live", action="store_true", help="Use configured live LLM instead of mock mode")
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Fail if pass rate is below this value. Accepts 0-1 or 0-100.",
    )
    parser.add_argument("--no-report", action="store_true", help="Do not write JSON/Markdown artifacts")
    args = parser.parse_args()

    cases = load_eval_cases(_parse_ids(args.ids), path=args.cases)
    orchestrator = create_eval_orchestrator(force_mock=not args.live, backend=args.backend)
    results = run_eval_suite(orchestrator, cases)
    report = build_report(results)
    paths = None if args.no_report else write_reports(report, args.report_dir)
    print_report_summary(report, paths)

    if args.fail_under is not None:
        threshold = args.fail_under * 100 if args.fail_under <= 1 else args.fail_under
        if report["summary"]["pass_rate"] < threshold:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
