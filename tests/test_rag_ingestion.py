# tests/test_rag_ingestion.py
import os
import tempfile
import pytest
from backend.rag.ingestion import DocumentIngestion


@pytest.fixture
def temp_guidelines_dir():
    with tempfile.TemporaryDirectory() as d:
        pdf_dir = os.path.join(d, "pdfs")
        os.makedirs(pdf_dir, exist_ok=True)
        yield d, pdf_dir


class TestDocumentIngestion:
    def test_init_creates_vector_store_dir(self, temp_guidelines_dir):
        d, pdf_dir = temp_guidelines_dir
        vector_dir = os.path.join(d, "vectors")
        ingestion = DocumentIngestion(
            guidelines_dir=pdf_dir,
            vector_store_dir=vector_dir,
        )
        assert os.path.exists(vector_dir)

    def test_list_pdfs_returns_pdf_files(self, temp_guidelines_dir):
        d, pdf_dir = temp_guidelines_dir
        open(os.path.join(pdf_dir, "guide1.pdf"), "w").close()
        open(os.path.join(pdf_dir, "guide2.pdf"), "w").close()
        open(os.path.join(pdf_dir, "notes.txt"), "w").close()

        ingestion = DocumentIngestion(
            guidelines_dir=pdf_dir,
            vector_store_dir=os.path.join(d, "vectors"),
        )
        pdfs = ingestion.list_pdfs()
        assert len(pdfs) == 2
        assert all(p.endswith(".pdf") for p in pdfs)

    def test_ingest_empty_dir_returns_zero_chunks(self, temp_guidelines_dir):
        d, pdf_dir = temp_guidelines_dir
        ingestion = DocumentIngestion(
            guidelines_dir=pdf_dir,
            vector_store_dir=os.path.join(d, "vectors"),
        )
        count = ingestion.ingest()
        assert count == 0

    def test_chunk_count_attribute(self, temp_guidelines_dir):
        d, pdf_dir = temp_guidelines_dir
        ingestion = DocumentIngestion(
            guidelines_dir=pdf_dir,
            vector_store_dir=os.path.join(d, "vectors"),
        )
        assert ingestion.chunk_count == 0
