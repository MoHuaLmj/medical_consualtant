# backend/rag/ingestion.py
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
        self._collection = None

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
        pdfs = self.list_pdfs()
        total_chunks = 0

        for pdf_path in pdfs:
            text = self._extract_text(pdf_path)
            sections = self.splitter.split(text)
            for _, children in sections:
                total_chunks += len(children)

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
