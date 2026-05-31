from typing import List, Dict, Callable
from backend.rag.retriever import HybridRetriever
from backend.rag.kg_connector import KGConnector
from backend.severity.detector import SeverityDetector


def create_search_guidelines_tool(retriever: HybridRetriever) -> Callable:
    def search_guidelines(query: str, top_k: int = 5) -> str:
        result = retriever.retrieve(query, top_k=top_k)
        docs = result.get("guidelines", [])
        return "\n\n".join(d["content"] for d in docs)
    return search_guidelines


def create_query_cmekg_tool(kg_connector: KGConnector) -> Callable:
    def query_cmekg(symptoms: List[str]) -> Dict:
        if not symptoms:
            return {"nodes": [], "relations": []}
        return kg_connector.query(symptoms)
    return query_cmekg


def create_check_severity_tool(detector: SeverityDetector) -> Callable:
    def check_severity(
        symptoms: str,
        entities: List[Dict],
        guidelines_context: str,
        kg_context: Dict,
    ) -> Dict:
        return detector.detect(
            symptoms=symptoms,
            entities=entities,
            guidelines_context=guidelines_context,
            kg_context=kg_context,
        )
    return check_severity
