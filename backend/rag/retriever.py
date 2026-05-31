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
        """ChromaDB 0.5.x interface for query embedding. Returns single vector."""
        if isinstance(input, str):
            input = [input]
        return self._embed(input)[0]

    def embed_documents(self, input):
        """ChromaDB 0.5.x interface for document embedding. Returns list of vectors."""
        if isinstance(input, str):
            input = [input]
        return self._embed(input)

    def _embed(self, input):

        # Truncate long texts to avoid API payload limits
        max_chars = 800
        input = [t[:max_chars] for t in input]

        # Split into sub-batches if too large
        max_batch = 5
        results = []
        for i in range(0, len(input), max_batch):
            sub = input[i:i + max_batch]
            results.extend(self._embed_batch(sub))
        return results

    def _embed_batch(self, input):
        import json
        import urllib.request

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
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            return [item["embedding"] for item in result["data"]]
        except urllib.request.HTTPError as e:
            if e.code == 413 and len(input) > 1:
                # Retry one at a time
                results = []
                for t in input:
                    results.extend(self._embed_batch([t]))
                return results
            raise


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
        query_emb = self.embedding_fn.embed_query(query)
        result = self.collection.query(query_embeddings=query_emb, n_results=top_k)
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
