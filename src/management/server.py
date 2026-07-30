"""FastAPI management server for health checks and metrics."""

from __future__ import annotations

import threading
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
import uvicorn

from src.config import CONFIG
from src.database.connection import check_database_health
from src.llm import LLMClient, get_llm_circuit_breaker
from src.logging_config import get_logger

logger = get_logger("nutrition.management")

_server_started = False


def create_management_app() -> FastAPI:
    app = FastAPI(title="Nutrition Assistant Management")

    @app.get("/health")
    async def health() -> JSONResponse:
        checks = {
            "database": check_database_health(),
            "milvus": await _check_milvus_health(),
            "deepseek_api": await _check_llm_health(),
        }
        overall_status = _aggregate_health_status(checks)
        status_code = 200 if overall_status == "healthy" else 503
        return JSONResponse({"status": overall_status, "checks": checks}, status_code=status_code)

    @app.get("/health/circuit")
    async def circuit() -> Dict[str, Any]:
        return get_llm_circuit_breaker().snapshot()

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


async def _check_milvus_health() -> Dict[str, str]:
    if not CONFIG.milvus.enabled:
        return {"status": "healthy", "detail": "Milvus disabled"}

    try:
        from pymilvus import MilvusClient

        if CONFIG.milvus.use_lite:
            client = MilvusClient(CONFIG.milvus.lite_db_path)
            client.close()
            return {"status": "healthy", "detail": "milvus-lite reachable"}

        uri = f"http://{CONFIG.milvus.host}:{CONFIG.milvus.port}"
        client = MilvusClient(uri=uri)
        try:
            client.list_collections()
        finally:
            client.close()
        return {"status": "healthy", "detail": "Milvus reachable"}
    except Exception as exc:
        return {"status": "degraded", "detail": str(exc)}


async def _check_llm_health() -> Dict[str, str]:
    if CONFIG.llm.mock_mode or not CONFIG.llm.api_key:
        return {"status": "healthy", "detail": "Mock LLM mode enabled"}

    try:
        client = LLMClient("healthcheck")
        response = await client.ainvoke("test connectivity", method_name="healthcheck", metadata={})
        return {"status": "healthy", "detail": response.content[:60] or "reachable"}
    except Exception as exc:
        return {"status": "degraded", "detail": str(exc)}


def _aggregate_health_status(checks: Dict[str, Dict[str, str]]) -> str:
    statuses = [item.get("status", "healthy") for item in checks.values()]
    if any(status == "unhealthy" for status in statuses):
        return "unhealthy"
    if any(status == "degraded" for status in statuses):
        return "degraded"
    return "healthy"


def start_management_server() -> None:
    global _server_started
    if _server_started or not CONFIG.management.enabled:
        return

    app = create_management_app()

    def _run() -> None:
        try:
            uvicorn.run(
                app,
                host=CONFIG.management.host,
                port=CONFIG.management.port,
                log_level="info",
            )
        except Exception as exc:
            logger.warning("Management server stopped", extra={"payload": {"error": str(exc)}})

    thread = threading.Thread(target=_run, daemon=True, name="nutrition-management-server")
    thread.start()
    _server_started = True
