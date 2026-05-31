from typing import Dict, List, Tuple


CRITICAL_SIGNALS = {
    "immediate": [
        "胸痛持续超过15分钟",
        "呼吸困难",
        "大出血",
        "意识丧失",
        "严重过敏反应",
        "休克",
        "突然剧烈头痛",
        "咳血",
        "便血",
    ],
    "combinations": [
        (["高热", "颈部僵硬"], "脑膜炎"),
        (["胸痛", "冷汗", "呼吸困难"], "心梗"),
        (["腹痛", "发热", "黄疸"], "胆管炎"),
        (["头痛", "呕吐", "视力模糊"], "颅内高压"),
    ],
}

VITAL_THRESHOLDS = {
    "体温": {"critical_min": 40.0, "high_min": 39.0},
    "收缩压": {"critical_min": 200, "critical_max": 80},
    "心率": {"critical_min": 130, "critical_max": 40},
}


class RuleEngine:
    def evaluate(self, symptoms: str, entities: List[Dict], vital_signs: Dict) -> Dict:
        level = "low"
        reasons = []

        has_immediate = self._match_keywords(symptoms)
        if has_immediate:
            return {
                "level": "critical",
                "reason": "检测到高危信号，可能危及生命",
                "matched_rules": ["immediate_keywords"],
            }

        combo_disease = self._match_combinations_get_disease(symptoms)
        if combo_disease:
            reasons.append(f"症状组合高度提示{combo_disease}")

        threshold_level, threshold_reason = self._check_thresholds(vital_signs)
        if threshold_level == "critical":
            reasons.append(threshold_reason)

        if reasons:
            level = "critical" if any("危及" in r or "高度提示" in r for r in reasons) else "high"

        return {
            "level": level,
            "reason": "；".join(reasons) if reasons else "未发现高危信号",
            "matched_rules": reasons,
        }

    def _match_keywords(self, text: str) -> bool:
        for signal in CRITICAL_SIGNALS["immediate"]:
            if any(kw in text for kw in signal.split()):
                return True
        return False

    def _match_combinations(self, text: str) -> bool:
        """Return True if any dangerous combination is matched."""
        for keywords, _disease in CRITICAL_SIGNALS["combinations"]:
            matches = sum(1 for kw in keywords if kw in text)
            threshold = max(2, len(keywords) - 1)
            if matches >= threshold:
                return True
        return False

    def _match_combinations_get_disease(self, text: str) -> str:
        """Return the disease name if a combination is matched, else empty string."""
        for keywords, disease in CRITICAL_SIGNALS["combinations"]:
            matches = sum(1 for kw in keywords if kw in text)
            threshold = max(2, len(keywords) - 1)
            if matches >= threshold:
                return disease
        return ""

    def _check_thresholds(self, vital_signs: Dict) -> Tuple[str, str]:
        for vital, thresholds in VITAL_THRESHOLDS.items():
            value_str = vital_signs.get(vital, "")
            if not value_str:
                continue
            try:
                value = float(
                    value_str.replace("°C", "")
                    .replace("℃", "")
                    .replace("mmHg", "")
                    .replace("bpm", "")
                    .strip()
                )
            except (ValueError, AttributeError):
                continue
            if "critical_min" in thresholds and value >= thresholds["critical_min"]:
                return ("critical", f"{vital}达到危险值{value}")
            if "critical_max" in thresholds and value <= thresholds["critical_max"]:
                return ("critical", f"{vital}过低({value})，存在危险")
            if "high_min" in thresholds and value >= thresholds["high_min"]:
                return ("high", f"{vital}偏高({value})")
        return ("low", "")
