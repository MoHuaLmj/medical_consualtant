import pytest
from unittest.mock import MagicMock
from backend.severity.detector import SeverityDetector


class TestSeverityDetector:
    def test_init_creates_components(self):
        mock_llm = MagicMock()
        detector = SeverityDetector(llm_service=mock_llm)
        assert detector.rules_engine is not None
        assert detector.llm_service is not None

    def test_detect_rule_critical_overrides_llm(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "low", "reason": "no issues", "emergency": false, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="我突然剧烈头痛，还咳血",
            entities=[{"name": "剧烈头痛", "type": "symptom"}, {"name": "咳血", "type": "symptom"}],
            guidelines_context="",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert result["emergency_alert"] is True

    def test_detect_safety_first_chooses_higher_level(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "high", "reason": "suspicious", "emergency": true, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="头痛两天",
            entities=[{"name": "头痛", "type": "symptom"}],
            guidelines_context="头痛可能提示严重疾病",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] in ("high", "critical")

    def test_merge_prefers_higher_severity(self):
        detector = SeverityDetector(llm_service=MagicMock())
        assert detector._merge_levels("critical", "low") == "critical"
        assert detector._merge_levels("low", "high") == "high"
        assert detector._merge_levels("medium", "high") == "high"
        assert detector._merge_levels("low", "low") == "low"

    def test_rule_immediate_cannot_be_downgraded(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "low", "reason": "benign", "emergency": false, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="胸痛持续超过15分钟",
            entities=[{"name": "胸痛", "type": "symptom"}],
            guidelines_context="",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] == "critical"
