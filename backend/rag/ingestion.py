import os
from typing import List
from backend.rag.splitter import MedicalSectionSplitter


class DocumentIngestion:
    def __init__(self, guidelines_dir: str, vector_store_dir: str, embedding_model: str = "BAAI/bge-m3"):
        self.guidelines_dir = guidelines_dir
        self.vector_store_dir = vector_store_dir
        self.embedding_model = embedding_model
        self.splitter = MedicalSectionSplitter()
        self.chunk_count = 0

        os.makedirs(vector_store_dir, exist_ok=True)

    def list_pdfs(self) -> List[str]:
        if not os.path.exists(self.guidelines_dir):
            return []
        return sorted([
            os.path.join(self.guidelines_dir, f)
            for f in os.listdir(self.guidelines_dir)
            if f.lower().endswith(".pdf")
        ])

    def ingest(self) -> int:
        import chromadb
        from backend.config import config

        client = chromadb.PersistentClient(path=self.vector_store_dir)

        if config.rag.embedding_provider == "api":
            from backend.rag.retriever import APIEmbeddingFunction
            embedding_fn = APIEmbeddingFunction(
                api_key=config.rag.embedding_api_key,
                base_url=config.rag.embedding_api_base_url,
                model=config.rag.embedding_model,
            )
        else:
            from chromadb.utils import embedding_functions
            embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model,
            )

        collection = client.get_or_create_collection(
            name="medical_guidelines",
            embedding_function=embedding_fn,
        )

        pdfs = self.list_pdfs()
        total_chunks = 0
        batch_size = 10

        for pdf_path in pdfs:
            filename = os.path.basename(pdf_path)
            print(f"Processing: {filename} ...")
            text = self._extract_text(pdf_path)
            sections = self.splitter.split(text)

            batch_docs = []
            batch_metas = []
            batch_ids = []

            for parent, children in sections:
                for child_text in children:
                    if not child_text.strip():
                        continue
                    meta = dict(parent.metadata)
                    meta["source"] = filename
                    batch_docs.append(child_text)
                    batch_metas.append(meta)
                    batch_ids.append(f"{filename}_{total_chunks}")
                    total_chunks += 1

                    if len(batch_docs) >= batch_size:
                        collection.add(
                            documents=batch_docs,
                            metadatas=batch_metas,
                            ids=batch_ids,
                        )
                        print(f"  {total_chunks} chunks indexed...")
                        batch_docs = []
                        batch_metas = []
                        batch_ids = []

            if batch_docs:
                collection.add(
                    documents=batch_docs,
                    metadatas=batch_metas,
                    ids=batch_ids,
                )

        self.chunk_count = total_chunks
        return total_chunks

    def _extract_text(self, pdf_path: str) -> str:
        try:
            import fitz
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except ImportError:
            return ""
