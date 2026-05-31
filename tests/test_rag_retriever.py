import pytest
from unittest.mock import MagicMock, patch

from backend.rag.retriever import HybridRetriever


class TestHybridRetriever:
    @patch("chromadb.PersistentClient")
    @patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction")
    def test_init_creates_chromadb_client(self, mock_emb_fn, mock_client_cls):
        HybridRetriever(
            vector_store_dir="/tmp/test_vs",
            embedding_model="test-model",
        )
        mock_client_cls.assert_called_once()

    @patch("chromadb.PersistentClient")
    @patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction")
    def test_retrieve_returns_guidelines(self, mock_emb_fn, mock_client_cls):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["doc1 content", "doc2 content"]],
            "metadatas": [[{"chapter": "1"}, {"chapter": "2"}]],
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        result = retriever.retrieve("头痛发烧", top_k=3)

        assert "guidelines" in result
        assert len(result["guidelines"]) == 2

    @patch("chromadb.PersistentClient")
    @patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction")
    def test_retrieve_empty_store_returns_empty(self, mock_emb_fn, mock_client_cls):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        result = retriever.retrieve("query")
        assert result == {"guidelines": [], "kg_subgraph": {}}

    @patch("chromadb.PersistentClient")
    @patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction")
    def test_retrieve_with_kg_data_merges_results(self, mock_emb_fn, mock_client_cls):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [["doc1"]], "metadatas": [[{"ch": "1"}]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        kg_data = {
            "nodes": [{"name": "头痛"}],
            "relations": [],
        }
        result = retriever.retrieve("头痛", top_k=3, kg_data=kg_data)

        assert "guidelines" in result
        assert "kg_subgraph" in result
