from typing import List, Optional
from pydantic import BaseModel, Field
from backend.agent.state import AgentState
from backend.api.session_store import session_store


class ConsultRequest(BaseModel):
    symptoms: str = Field(..., min_length=1, description="症状或问题描述")
    age: Optional[int] = Field(None, ge=0, le=150, description="年龄")
    gender: Optional[str] = Field(None, pattern="^(male|female|other)$")
    medical_history: List[str] = Field(default_factory=list, description="既往病史")
    session_id: Optional[str] = Field(None, description="会话ID，不传则新建")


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
        config=config.rag,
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
    session = session_store.get_or_create(
        session_id=session_id,
        age=request.age,
        gender=request.gender,
        medical_history=[h for h in request.medical_history if h != "无"],
    )
    session.add_message("user", request.symptoms)

    symptoms_text = request.symptoms
    if request.age:
        symptoms_text += f"，年龄{request.age}岁"
    if request.gender:
        symptoms_text += f"，性别{'男' if request.gender == 'male' else '女'}"
    if request.medical_history:
        symptoms_text += f"，既往病史: {', '.join(request.medical_history)}"

    state = AgentState(
        symptoms=symptoms_text,
        messages=list(session.messages),  # Pass full conversation history
    )
    compiled = graph.compile()
    result = compiled.invoke(state.__dict__)

    final_response = result.get("final_response", "")
    session.add_message("assistant", final_response)

    return ConsultResponse(
        session_id=session_id,
        analysis={
            "entities": result.get("entities", []),
            "intent": result.get("intent", ""),
            "health_advice": final_response,
            "conversation_length": len(session.messages),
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
