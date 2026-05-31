from typing import Dict, Optional


class APIEmbeddingFunction:
    """OpenAI-compatible embedding API wrapper (SiliconFlow, etc.)
    Compatible with ChromaDB >= 0.5.x (embed_query/embed_documents interface).
    """

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def name(self):
        return self.model

    def __call__(self, input):
        """Legacy ChromaDB 0.4.x interface."""
        return self._embed(input)

    def embed_query(self, input):
        """ChromaDB 0.5.x interface for query embedding. Accepts str or List[str]."""
        return self._embed(input)

    def embed_documents(self, input):
        """ChromaDB 0.5.x interface for document embedding."""
        return self._embed(input)

    def _embed(self, input):
        import json
        import urllib.request

        if isinstance(input, str):
            input = [input]

        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"model": self.model, "input": input, "encoding_format": "float"})
        req = urllib.request.Request(
            url,
            data=payload.encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        return [item["embedding"] for item in result["data"]]


class HybridRetriever:
    def __init__(self, vector_store_dir: str, config):
        import chromadb

        self.client = chromadb.PersistentClient(path=vector_store_dir)

        if config.embedding_provider == "api":
            self.embedding_fn = APIEmbeddingFunction(
                api_key=config.embedding_api_key,
                base_url=config.embedding_api_base_url,
                model=config.embedding_model,
            )
        else:
            from chromadb.utils import embedding_functions

            self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.embedding_model
            )

        self.collection = self.client.get_or_create_collection(
            name="medical_guidelines",
            embedding_function=self.embedding_fn,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        kg_data: Optional[Dict] = None,
    ) -> Dict:
        result = self.collection.query(query_texts=[query], n_results=top_k)
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]

        guidelines = [
            {"content": doc, "metadata": meta}
            for doc, meta in zip(documents, metadatas)
        ]

        return {
            "guidelines": guidelines,
            "kg_subgraph": kg_data or {},
        }
