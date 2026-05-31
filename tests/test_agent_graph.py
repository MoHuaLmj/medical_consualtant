import pytest
from unittest.mock import MagicMock
from backend.agent.state import AgentState
from backend.agent.graph import MedicalConsultantGraph


class TestMedicalConsultantGraph:
    def test_graph_compiles(self, mock_llm_service):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {"guidelines": [], "kg_subgraph": {}}

        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [], "relations": []}

        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "low", "reason": "no risk", "emergency_alert": False
        }

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=mock_retriever,
            kg_connector=mock_kg,
            severity_detector=mock_detector,
        )
        compiled = graph.compile()
        assert compiled is not None

    def test_analyze_symptoms_node(self, mock_llm_service):
        mock_llm_service.chat.return_value = '{"intent": "初步诊断", "entities": [{"name": "头痛", "type": "symptom"}]}'

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(symptoms="头痛三天")
        result = graph._analyze_symptoms(state)
        assert result["intent"] == "初步诊断"
        assert len(result["entities"]) >= 1

    def test_analyze_symptoms_handles_llm_failure(self, mock_llm_service):
        mock_llm_service.chat.side_effect = Exception("API error")

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(symptoms="头痛")
        result = graph._analyze_symptoms(state)
        assert result["entities"] == []

    def test_synthesize_node_produces_response(self, mock_llm_service):
        mock_llm_service.chat.return_value = "根据分析，您可能患有..."

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(
            symptoms="头痛",
            guidelines_docs=["头痛诊疗指南内容"],
            severity_level="medium",
        )
        result = graph._synthesize(state)
        assert result["final_response"] != ""

    def test_full_graph_invoke(self, mock_llm_service):
        mock_llm_service.chat.side_effect = [
            '{"intent": "初步诊断", "entities": [{"name": "头痛", "type": "symptom"}]}',
            "根据分析，您的情况属于轻度头痛，建议休息并多喝水。",
        ]

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {
            "guidelines": [{"content": "头痛指南内容", "metadata": {}}],
            "kg_subgraph": {},
        }

        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [], "relations": []}

        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "low", "reason": "mild", "emergency_alert": False
        }

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=mock_retriever,
            kg_connector=mock_kg,
            severity_detector=mock_detector,
        )
        compiled = graph.compile()
        result = compiled.invoke({"symptoms": "轻微头痛"})

        assert result["severity_level"] == "low"
        assert result["need_emergency_alert"] is False
        assert result["final_response"] != ""
