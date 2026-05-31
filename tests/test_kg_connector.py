import pytest
from unittest.mock import MagicMock, patch
from backend.rag.kg_connector import KGConnector


class TestKGConnector:
    def test_init_stores_config(self):
        connector = KGConnector(
            uri="bolt://test:7687",
            user="test_user",
            password="test_pass",
        )
        assert connector.uri == "bolt://test:7687"
        assert connector.user == "test_user"

    def test_query_builds_cypher_with_entities(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        connector._driver = MagicMock()

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.data.return_value = [
            {"s": {"name": "头痛"}, "r": "has_symptom", "d": {"name": "偏头痛"}}
        ]
        mock_session.run.return_value = mock_result
        connector._driver.session.return_value = mock_session

        result = connector.query(["头痛", "发热"], max_depth=2)
        assert "nodes" in result
        assert "relations" in result

    @patch("backend.rag.kg_connector.GraphDatabase")
    def test_connect_creates_driver(self, mock_db):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        connector.connect()
        mock_db.driver.assert_called_once_with("bolt://test:7687", auth=("u", "p"))

    def test_query_empty_entities_returns_empty(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        result = connector.query([])
        assert result == {"nodes": [], "relations": []}

    def test_health_check_when_disconnected_returns_false(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        assert connector.health_check() is False
