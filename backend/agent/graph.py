import json
from typing import Dict, List
from langgraph.graph import StateGraph, END
from backend.agent.state import AgentState
from backend.llm.base import LLMService
from backend.rag.retriever import HybridRetriever
from backend.rag.kg_connector import KGConnector
from backend.severity.detector import SeverityDetector
from backend.agent.tools import (
    create_search_guidelines_tool,
    create_query_cmekg_tool,
    create_check_severity_tool,
)


class MedicalConsultantGraph:
    def __init__(
        self,
        llm_service: LLMService,
        retriever: HybridRetriever,
        kg_connector: KGConnector,
        severity_detector: SeverityDetector,
    ):
        self.llm = llm_service
        self.retriever = retriever
        self.kg = kg_connector
        self.detector = severity_detector

        self.search_guidelines = create_search_guidelines_tool(retriever)
        self.query_cmekg = create_query_cmekg_tool(kg_connector)
        self.check_severity = create_check_severity_tool(severity_detector)

    def compile(self):
        builder = StateGraph(AgentState)

        builder.add_node("analyze_symptoms", self._analyze_symptoms)
        builder.add_node("search_guidelines", self._search_guidelines)
        builder.add_node("query_cmekg", self._query_cmekg)
        builder.add_node("check_severity", self._check_severity)
        builder.add_node("synthesize", self._synthesize)

        builder.set_entry_point("analyze_symptoms")
        builder.add_edge("analyze_symptoms", "search_guidelines")
        builder.add_edge("analyze_symptoms", "query_cmekg")
        builder.add_edge("search_guidelines", "check_severity")
        builder.add_edge("query_cmekg", "check_severity")
        builder.add_edge("check_severity", "synthesize")
        builder.add_edge("synthesize", END)

        return builder.compile()

    def _analyze_symptoms(self, state: AgentState) -> Dict:
        prompt = f"""分析以下症状描述，提取医学实体和意图。

症状: {state.symptoms}

输出JSON格式:
{{"intent": "初步诊断|用药咨询|急救|健康建议", "entities": [{{"name": "...", "type": "symptom|disease|drug|measurement|duration"}}]}}"""

        try:
            response = self.llm.chat([{"role": "user", "content": prompt}])
            result = json.loads(response)
            return {"intent": result["intent"], "entities": result["entities"]}
        except Exception:
            return {"intent": "初步诊断", "entities": []}

    def _search_guidelines(self, state: AgentState) -> Dict:
        result = self.search_guidelines(
            query=state.symptoms,
            top_k=5,
        )
        return {"guidelines_docs": result.split("\n\n") if result else []}

    def _query_cmekg(self, state: AgentState) -> Dict:
        symptoms = [e["name"] for e in state.entities if e.get("type") == "symptom"]
        subgraph = self.query_cmekg(symptoms=symptoms)
        return {"cmekg_subgraph": subgraph}

    def _check_severity(self, state: AgentState) -> Dict:
        result = self.check_severity(
            symptoms=state.symptoms,
            entities=state.entities,
            guidelines_context="\n".join(state.guidelines_docs),
            kg_context=state.cmekg_subgraph,
        )
        return {
            "severity_level": result["level"],
            "severity_reason": result["reason"],
            "need_emergency_alert": result["emergency_alert"],
        }

    def _synthesize(self, state: AgentState) -> Dict:
        history_text = self._format_history(state.messages)

        prompt = f"""你是医疗问诊助手。根据以下信息综合分析并给出个性化健康建议。

**患者症状**: {state.symptoms}
**医学实体**: {state.entities}
**诊疗指南参考**: {chr(10).join(state.guidelines_docs) if state.guidelines_docs else "暂无相关指南"}
**知识图谱关联**: {state.cmekg_subgraph}
**严重度**: {state.severity_level} — {state.severity_reason}
{history_text}
请给出:
1. 可能的疾病方向 (列出2-3种可能性)
2. 健康建议 (生活/饮食/用药提醒)
3. 就医指导 (是否需要就医, 看哪个科室)

{self._get_emergency_note(state)}

请用通俗易懂的中文回答, 分段清晰。"""
        response = self.llm.chat([{"role": "user", "content": prompt}])
        return {"final_response": response}

    def _format_history(self, messages: list) -> str:
        if not messages or len(messages) <= 2:
            return ""
        # Take only the Last 10 messages to keep context manageable
        recent = messages[-10:]
        lines = []
        for m in recent[:-1]:  # Exclude current message
            role_label = "用户" if m["role"] == "user" else "助手"
            content = m["content"][:200]
            lines.append(f"{role_label}: {content}")
        if lines:
            return "\n**对话历史**:\n" + "\n".join(lines)
        return ""

    def _get_emergency_note(self, state: AgentState) -> str:
        if state.need_emergency_alert:
            return "\n【重要】需要紧急提醒用户立即就医！"
        return ""
