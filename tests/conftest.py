import pytest
from unittest.mock import MagicMock


@pytest.fixture
def sample_symptoms():
    return "头痛发烧三天，体温38.5度"


@pytest.fixture
def sample_entities():
    return [
        {"name": "头痛", "type": "symptom"},
        {"name": "发热", "type": "symptom"},
        {"name": "38.5°C", "type": "measurement"},
        {"name": "三天", "type": "duration"},
    ]


@pytest.fixture
def sample_guideline_docs():
    return [
        "头痛的常见原因包括紧张性头痛、偏头痛和感染。伴有发热时需警惕颅内感染。",
        "成人发热超过38.5°C持续三天以上，建议进行血常规检查。",
    ]


@pytest.fixture
def sample_kg_subgraph():
    return {
        "nodes": [
            {"name": "头痛", "type": "Symptom"},
            {"name": "发热", "type": "Symptom"},
            {"name": "脑膜炎", "type": "Disease"},
            {"name": "布洛芬", "type": "Drug"},
        ],
        "relations": [
            {"from": "头痛", "to": "脑膜炎", "type": "has_symptom"},
            {"from": "发热", "to": "脑膜炎", "type": "has_symptom"},
            {"from": "脑膜炎", "to": "布洛芬", "type": "treated_by"},
        ],
    }


@pytest.fixture
def mock_llm_service():
    service = MagicMock()
    service.chat.return_value = "这是一个测试回复"
    service.chat_with_tools.return_value = [{"name": "search_guidelines", "args": {"query": "test"}}]
    return service
