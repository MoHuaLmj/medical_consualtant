# tests/test_api_consult.py
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def mock_graph():
    graph = MagicMock()
    compiled = MagicMock()
    compiled.invoke.return_value = {
        "intent": "初步诊断",
        "entities": [{"name": "头痛", "type": "symptom"}],
        "guidelines_docs": ["指南内容"],
        "cmekg_subgraph": {"nodes": [], "relations": []},
        "severity_level": "medium",
        "severity_reason": "moderate",
        "need_emergency_alert": False,
        "final_response": "根据分析，您可能患有紧张性头痛。",
    }
    graph.compile.return_value = compiled
    return graph


@pytest.fixture
def test_client(mock_graph):
    with patch("backend.api.consult.build_graph", return_value=mock_graph):
        from backend.main import app
        yield TestClient(app)


class TestConsultAPI:
    def test_health_check_returns_ok(self, test_client):
        response = test_client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_consult_returns_analysis(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "头痛三天",
            "age": 30,
            "gender": "male",
        })
        assert response.status_code == 200
        data = response.json()
        assert "analysis" in data
        assert "severity" in data
        assert "session_id" in data

    def test_consult_severity_in_response(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "剧烈头痛加呕吐",
            "age": 45,
            "gender": "female",
            "medical_history": ["高血压"],
        })
        assert response.status_code == 200
        data = response.json()
        assert data["severity"]["level"] in ("low", "medium", "high", "critical")

    def test_consult_empty_symptoms_returns_422(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "",
            "age": 30,
            "gender": "male",
        })
        assert response.status_code == 422
