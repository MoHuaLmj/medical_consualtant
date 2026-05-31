#!/bin/bash
set -e

echo "Medical Knowledge Ingestion Pipeline"
echo "======================================"

cd "$(dirname "$0")/.."

echo "[1/2] Ingesting clinical guidelines..."
PYTHONPATH=. python -c "
from backend.rag.ingestion import DocumentIngestion
from backend.config import config

ingestion = DocumentIngestion(
    guidelines_dir=config.rag.guidelines_dir,
    vector_store_dir=config.rag.vector_store_dir,
    embedding_model=config.rag.embedding_model,
)
count = ingestion.ingest()
print(f'Ingested {count} document chunks into ChromaDB')
"

echo "[2/2] Ingestion complete!"
echo "Run 'python -m pytest tests/ -v' to verify everything works."
