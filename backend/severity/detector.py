import json
from typing import Dict, List, Optional
from backend.severity.rules import RuleEngine
from backend.llm.base import LLMService

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class SeverityDetector:
    def __init__(self, llm_service: LLMService):
        self.rules_engine = RuleEngine()
        self.llm_service = llm_service

    def detect(
        self,
        symptoms: str,
        entities: List[Dict],
        guidelines_context: str,
        kg_context: Dict,
        vital_signs: Optional[Dict] = None,
    ) -> Dict:
        if vital_signs is None:
            vital_signs = {}

        rule_result = self.rules_engine.evaluate(symptoms, entities, vital_signs)

        llm_result = self._llm_assess(
            symptoms=symptoms,
            entities=entities,
            guidelines=guidelines_context,
            kg=kg_context,
            rule_result=rule_result,
        )

        level = self._merge_levels(rule_result["level"], llm_result.get("level", "low"))
        emergency = level in ("critical", "high") or llm_result.get("emergency", False)

        return {
            "level": level,
            "reason": llm_result.get("reason", rule_result["reason"]),
            "emergency_alert": emergency,
            "rule_result": rule_result,
            "llm_result": llm_result,
            "first_aid": llm_result.get("first_aid", ""),
        }

    def _llm_assess(
        self,
        symptoms: str,
        entities: List[Dict],
        guidelines: str,
        kg: Dict,
        rule_result: Dict,
    ) -> Dict:
        prompt = f"""你是急诊分诊专家。评估以下患者严重程度。

患者症状: {symptoms}
医学实体: {entities}
诊疗指南参考: {guidelines or "无"}
知识图谱关联: {kg or "无"}
规则引擎初判: {rule_result}

请输出JSON:
{{"level": "critical|high|medium|low", "reason": "判断依据", "emergency": true/false, "first_aid": "应急建议或空字符串"}}"""

        try:
            response = self.llm_service.chat([{"role": "user", "content": prompt}])
            return json.loads(response)
        except (json.JSONDecodeError, Exception):
            return {
                "level": rule_result["level"],
                "reason": rule_result["reason"],
                "emergency": False,
                "first_aid": "",
            }

    def _merge_levels(self, rule_level: str, llm_level: str) -> str:
        rule_score = SEVERITY_ORDER.get(rule_level, 0)
        llm_score = SEVERITY_ORDER.get(llm_level, 0)
        higher = max(rule_score, llm_score)
        for k, v in SEVERITY_ORDER.items():
            if v == higher:
                return k
        return rule_level
