"""Tests for management endpoints."""

from fastapi.testclient import TestClient

from src.management.server import create_management_app
from src.metrics import record_tool_call


def test_health_endpoint_returns_expected_shape():
    client = TestClient(create_management_app())
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert "database" in payload["checks"]
    assert "deepseek_api" in payload["checks"]


def test_circuit_endpoint_returns_state():
    client = TestClient(create_management_app())
    response = client.get("/health/circuit")
    assert response.status_code == 200
    payload = response.json()
    assert "state" in payload


def test_metrics_endpoint_exposes_prometheus_payload():
    client = TestClient(create_management_app())
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text


def test_metrics_endpoint_exposes_tool_metrics():
    record_tool_call("nutrition.rag.search", "success", 0.01)
    client = TestClient(create_management_app())
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "tool_calls_total" in response.text
    assert "nutrition.rag.search" in response.text
