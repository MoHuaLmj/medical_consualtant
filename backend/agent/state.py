from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class AgentState:
    messages: List[Dict[str, str]] = field(default_factory=list)
    symptoms: str = ""
    intent: str = ""
    entities: List[Dict[str, str]] = field(default_factory=list)
    guidelines_docs: List[str] = field(default_factory=list)
    cmekg_subgraph: Dict = field(default_factory=dict)
    severity_level: str = ""
    severity_reason: str = ""
    need_emergency_alert: bool = False
    final_response: str = ""
