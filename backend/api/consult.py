# backend/api/consult.py
from typing import List, Optional
from pydantic import BaseModel, Field
from backend.agent.state import AgentState


class ConsultRequest(BaseModel):
    symptoms: str = Field(..., min_length=1, description="症状描述")
    age: Optional[int] = Field(None, ge=0, le=150, description="年龄")
    gender: Optional[str] = Field(None, pattern="^(male|female|other)$")
    medical_history: List[str] = Field(default_factory=list, description="既往病史")
    session_id: Optional[str] = Field(None, description="会话ID")


class ConsultResponse(BaseModel):
    session_id: str
    analysis: dict
    severity: dict
    sources: list


def build_graph():
    from backend.agent.graph import MedicalConsultantGraph
    from backend.llm.deepseek import DeepSeekService
    from backend.rag.retriever import HybridRetriever
    from backend.rag.kg_connector import KGConnector
    from backend.severity.detector import SeverityDetector
    from backend.config import config

    llm = DeepSeekService(config.llm)
    retriever = HybridRetriever(
        vector_store_dir=config.rag.vector_store_dir,
        embedding_model=config.rag.embedding_model,
    )
    kg = KGConnector(
        uri=config.kg.neo4j_uri,
        user=config.kg.neo4j_user,
        password=config.kg.neo4j_password,
    )
    detector = SeverityDetector(llm_service=llm)
    return MedicalConsultantGraph(
        llm_service=llm,
        retriever=retriever,
        kg_connector=kg,
        severity_detector=detector,
    )


async def handle_consult(request: ConsultRequest, graph):
    import uuid
    session_id = request.session_id or str(uuid.uuid4())[:8]

    symptoms_text = request.symptoms
    if request.age:
        symptoms_text += f"，年龄{request.age}岁"
    if request.gender:
        symptoms_text += f"，性别{'男' if request.gender == 'male' else '女'}"
    if request.medical_history:
        symptoms_text += f"，既往病史: {', '.join(request.medical_history)}"

    state = AgentState(symptoms=symptoms_text)
    compiled = graph.compile()
    result = compiled.invoke(state.__dict__)

    return ConsultResponse(
        session_id=session_id,
        analysis={
            "entities": result.get("entities", []),
            "intent": result.get("intent", ""),
            "health_advice": result.get("final_response", ""),
        },
        severity={
            "level": result.get("severity_level", "low"),
            "reason": result.get("severity_reason", ""),
            "emergency_alert": result.get("need_emergency_alert", False),
        },
        sources=[
            {"type": "guideline", "count": len(result.get("guidelines_docs", []))},
            {"type": "cmekg", "count": len(result.get("cmekg_subgraph", {}).get("nodes", []))},
        ],
    )
