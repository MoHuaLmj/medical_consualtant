import pytest
from unittest.mock import MagicMock, patch
from backend.config import RAGConfig


def make_config(provider="local", model="test-model"):
    return RAGConfig(
        embedding_provider=provider,
        embedding_model=model,
        embedding_api_key="sk-test",
        embedding_api_base_url="https://test.api.com/v1",
    )


class TestHybridRetrieverAPI:
    @patch("chromadb.PersistentClient")
    def test_init_creates_chromadb_client(self, mock_client_cls):
        from backend.rag.retriever import HybridRetriever
        HybridRetriever(vector_store_dir="/tmp/test_vs", config=make_config("api"))
        mock_client_cls.assert_called_once()

    @patch("chromadb.PersistentClient")
    @patch("backend.rag.retriever.APIEmbeddingFunction.embed_query")
    def test_retrieve_returns_guidelines(self, mock_embed_query, mock_client_cls):
        from backend.rag.retriever import HybridRetriever
        mock_embed_query.return_value = [0.1, 0.2, 0.3]
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["doc1 content", "doc2 content"]],
            "metadatas": [[{"chapter": "1"}, {"chapter": "2"}]],
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", config=make_config("api"))
        result = retriever.retrieve("头痛发烧", top_k=3)

        assert "guidelines" in result
        assert len(result["guidelines"]) == 2

    @patch("chromadb.PersistentClient")
    @patch("backend.rag.retriever.APIEmbeddingFunction.embed_query")
    def test_retrieve_empty_store_returns_empty(self, mock_embed_query, mock_client_cls):
        from backend.rag.retriever import HybridRetriever
        mock_embed_query.return_value = [0.1, 0.2, 0.3]
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", config=make_config("api"))
        result = retriever.retrieve("query")
        assert result == {"guidelines": [], "kg_subgraph": {}}

    @patch("chromadb.PersistentClient")
    @patch("backend.rag.retriever.APIEmbeddingFunction.embed_query")
    def test_retrieve_with_kg_data_merges_results(self, mock_embed_query, mock_client_cls):
        from backend.rag.retriever import HybridRetriever
        mock_embed_query.return_value = [0.1, 0.2, 0.3]
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [["doc1"]], "metadatas": [[{"ch": "1"}]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", config=make_config("api"))
        kg_data = {"nodes": [{"name": "头痛"}], "relations": []}
        result = retriever.retrieve("头痛", top_k=3, kg_data=kg_data)

        assert "guidelines" in result
        assert "kg_subgraph" in result
