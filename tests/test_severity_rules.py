import pytest
from backend.severity.rules import RuleEngine, CRITICAL_SIGNALS


class TestCriticalSignals:
    def test_immediate_signals_not_empty(self):
        assert len(CRITICAL_SIGNALS["immediate"]) > 0

    def test_combinations_not_empty(self):
        assert len(CRITICAL_SIGNALS["combinations"]) > 0


class TestRuleEngine:
    def test_detect_immediate_critical(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="我突然剧烈头痛，还咳血",
            entities=[{"name": "剧烈头痛", "type": "symptom"}, {"name": "咳血", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert result["reason"] != ""

    def test_detect_combination_meningitis(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="高热39.5度，颈部僵硬疼痛",
            entities=[{"name": "高热", "type": "symptom"}, {"name": "颈部僵硬", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert "脑膜炎" in result["reason"]

    def test_normal_symptoms_return_low(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="偶尔轻微头痛",
            entities=[{"name": "头痛", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "low"

    def test_threshold_high_fever(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="发烧40.2度",
            entities=[{"name": "发热", "type": "symptom"}],
            vital_signs={"体温": "40.2°C"},
        )
        assert result["level"] in ("critical", "high")

    def test_match_keyword_returns_true_for_immediate(self):
        engine = RuleEngine()
        assert engine._match_keywords("我突然胸痛持续超过15分钟") is True
        assert engine._match_keywords("我只是有点感冒") is False

    def test_match_combinations_returns_true_for_pairs(self):
        engine = RuleEngine()
        assert engine._match_combinations("高热，颈部僵硬") is True
        assert engine._match_combinations("轻微头痛") is False
