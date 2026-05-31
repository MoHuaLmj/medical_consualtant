import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv
load_dotenv()


@dataclass
class LLMConfig:
    provider: Literal["deepseek", "ollama"] = "deepseek"
    deepseek_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen-medical:1.6b"
    temperature: float = 0.3


@dataclass
class RAGConfig:
    guidelines_dir: str = "data/guidelines"
    vector_store_dir: str = "data/vector_store"
    embedding_provider: Literal["local", "api"] = "api"
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY", ""))
    embedding_api_base_url: str = field(default_factory=lambda: os.getenv("EMBEDDING_API_BASE_URL", "https://api.siliconflow.cn/v1"))
    chunk_size: int = 200
    chunk_overlap_sentences: int = 2
    retrieval_top_k: int = 5


@dataclass
class KGConfig:
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "neo4j"))
    max_depth: int = 2


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    kg: KGConfig = field(default_factory=KGConfig)
    fastapi_port: int = 8000
    streamlit_port: int = 8501


config = AppConfig()
