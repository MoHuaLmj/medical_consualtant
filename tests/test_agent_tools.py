# tests/test_agent_tools.py
import pytest
from unittest.mock import MagicMock, patch
from backend.agent.tools import (
    create_search_guidelines_tool,
    create_query_cmekg_tool,
    create_check_severity_tool,
)


class TestAgentTools:
    def test_search_guidelines_tool_returns_documents(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {
            "guidelines": [{"content": "test doc", "metadata": {}}],
            "kg_subgraph": {},
        }
        tool = create_search_guidelines_tool(mock_retriever)
        result = tool(query="头痛", top_k=3)
        assert len(result) > 0

    def test_query_cmekg_tool_returns_subgraph(self):
        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [{"name": "头痛"}], "relations": []}
        tool = create_query_cmekg_tool(mock_kg)
        result = tool(symptoms=["头痛", "发热"])
        assert "nodes" in result

    def test_query_cmekg_returns_empty_for_no_entities(self):
        mock_kg = MagicMock()
        tool = create_query_cmekg_tool(mock_kg)
        result = tool(symptoms=[])
        assert result == {"nodes": [], "relations": []}

    def test_check_severity_tool_returns_assessment(self):
        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "medium",
            "reason": "moderate symptoms",
            "emergency_alert": False,
        }
        tool = create_check_severity_tool(mock_detector)
        result = tool(
            symptoms="头痛",
            entities=[{"name": "头痛"}],
            guidelines_context="",
            kg_context={},
        )
        assert result["level"] == "medium"
