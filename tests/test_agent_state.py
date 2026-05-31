# tests/test_agent_state.py
from backend.agent.state import AgentState


class TestAgentState:
    def test_default_agent_state_empty(self):
        state = AgentState()
        assert state.messages == []
        assert state.symptoms == ""
        assert state.intent == ""
        assert state.entities == []
        assert state.severity_level == ""
        assert state.need_emergency_alert is False
        assert state.final_response == ""

    def test_agent_state_sets_fields(self):
        state = AgentState(
            symptoms="头痛",
            intent="初步诊断",
            entities=[{"name": "头痛", "type": "symptom"}],
            severity_level="medium",
            need_emergency_alert=True,
        )
        assert state.symptoms == "头痛"
        assert state.severity_level == "medium"
        assert state.need_emergency_alert is True
