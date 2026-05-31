from typing import Dict, Optional


class HybridRetriever:
    def __init__(self, vector_store_dir: str, embedding_model: str):
        import chromadb
        from chromadb.utils import embedding_functions

        self.client = chromadb.PersistentClient(path=vector_store_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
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
