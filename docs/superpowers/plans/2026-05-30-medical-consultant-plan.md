# 智能医疗问诊助手 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建基于 LangGraph + Agentic RAG 的智能问诊系统，FastAPI 引擎 + Streamlit 前端双进程架构。

**Architecture:** 分层服务架构，每层通过明确定义的接口通信。LLM 适配器模式支持 DeepSeek/Ollama 一键切换。Agentic RAG 通过 Parent Document Retriever 检索诊疗指南，Neo4j 查询 CMeKG 知识图谱，规则引擎+LLM 双重严重度检测。

**Tech Stack:** Python 3.10+, LangGraph, LangChain, FastAPI, Streamlit, ChromaDB, Neo4j, DeepSeek API, Ollama, PyMuPDF, BGE-M3, pytest

---

## 文件结构

```
medical_consualtant/
├── backend/
│   ├── __init__.py
│   ├── main.py                    # FastAPI 入口
│   ├── config.py                  # 全局配置
│   ├── api/
│   │   ├── __init__.py
│   │   └── consult.py             # POST /api/consult
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py               # AgentState
│   │   ├── tools.py               # Tool definitions
│   │   └── graph.py               # StateGraph
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── splitter.py            # MedicalSectionSplitter
│   │   ├── ingestion.py           # Document ingestion pipeline
│   │   ├── retriever.py           # HybridRetriever
│   │   └── kg_connector.py        # Neo4j CMeKG connector
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py                # LLMService ABC
│   │   ├── deepseek.py            # DeepSeekService
│   │   └── ollama.py              # OllamaService
│   └── severity/
│       ├── __init__.py
│       ├── rules.py               # Rule engine
│       └── detector.py            # SeverityDetector
├── frontend/
│   ├── app.py                     # Streamlit entry
│   ├── api_client.py              # FastAPI HTTP client
│   └── components/
│       ├── __init__.py
│       ├── chat.py                # Chat input component
│       ├── result.py              # Result display component
│       └── alert.py               # Emergency alert component
├── tests/
│   ├── __init__.py
│   ├── conftest.py                # Shared fixtures
│   ├── test_llm_adapter.py
│   ├── test_rag_splitter.py
│   ├── test_rag_ingestion.py
│   ├── test_rag_retriever.py
│   ├── test_kg_connector.py
│   ├── test_severity_rules.py
│   ├── test_severity_detector.py
│   ├── test_agent_state.py
│   ├── test_agent_tools.py
│   ├── test_agent_graph.py
│   └── test_api_consult.py
├── data/
│   ├── guidelines/                # PDF files placeholder
│   ├── vector_store/              # ChromaDB persistence
│   └── cmekg/                     # CMeKG import scripts
├── scripts/
│   ├── start.sh
│   └── ingest.sh
└── requirements.txt
```

---

### Task 1: 项目初始化

**Files:**
- Create: `requirements.txt`
- Create: `backend/__init__.py` (empty)
- Create: `backend/config.py`
- Create: `tests/__init__.py` (empty)
- Create: `tests/conftest.py`
- Create: `backend/api/__init__.py` (empty)
- Create: `backend/agent/__init__.py` (empty)
- Create: `backend/rag/__init__.py` (empty)
- Create: `backend/llm/__init__.py` (empty)
- Create: `backend/severity/__init__.py` (empty)
- Create: `frontend/components/__init__.py` (empty)

- [ ] **Step 1: Create requirements.txt**

```txt
# LLM & Agent
langgraph>=0.2.0
langchain>=0.3.0
langchain-community>=0.3.0
openai>=1.50.0

# Web Framework
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
pydantic>=2.0.0

# Frontend
streamlit>=1.35.0
requests>=2.32.0

# RAG & Vector Store
chromadb>=0.5.0
sentence-transformers>=3.0.0
pymupdf>=1.24.0
pymupdf4llm>=0.0.10

# Knowledge Graph
neo4j>=5.20.0

# Testing
pytest>=8.0.0
pytest-asyncio>=0.24.0
pytest-mock>=3.14.0
httpx>=0.27.0
```

- [ ] **Step 2: Create backend/config.py**

```python
import os
from dataclasses import dataclass, field
from typing import Literal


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
    embedding_model: str = "BAAI/bge-m3"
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
```

- [ ] **Step 3: Create tests/conftest.py**

```python
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def sample_symptoms():
    return "头痛发烧三天，体温38.5度"


@pytest.fixture
def sample_entities():
    return [
        {"name": "头痛", "type": "symptom"},
        {"name": "发热", "type": "symptom"},
        {"name": "38.5°C", "type": "measurement"},
        {"name": "三天", "type": "duration"},
    ]


@pytest.fixture
def sample_guideline_docs():
    return [
        "头痛的常见原因包括紧张性头痛、偏头痛和感染。伴有发热时需警惕颅内感染。",
        "成人发热超过38.5°C持续三天以上，建议进行血常规检查。",
    ]


@pytest.fixture
def sample_kg_subgraph():
    return {
        "nodes": [
            {"name": "头痛", "type": "Symptom"},
            {"name": "发热", "type": "Symptom"},
            {"name": "脑膜炎", "type": "Disease"},
            {"name": "布洛芬", "type": "Drug"},
        ],
        "relations": [
            {"from": "头痛", "to": "脑膜炎", "type": "has_symptom"},
            {"from": "发热", "to": "脑膜炎", "type": "has_symptom"},
            {"from": "脑膜炎", "to": "布洛芬", "type": "treated_by"},
        ],
    }


@pytest.fixture
def mock_llm_service():
    service = MagicMock()
    service.chat.return_value = "这是一个测试回复"
    service.chat_with_tools.return_value = [{"name": "search_guidelines", "args": {"query": "test"}}]
    return service
```

- [ ] **Step 4: Create empty __init__.py files**

Run:
```bash
touch backend/__init__.py \
      backend/api/__init__.py \
      backend/agent/__init__.py \
      backend/rag/__init__.py \
      backend/llm/__init__.py \
      backend/severity/__init__.py \
      frontend/components/__init__.py \
      tests/__init__.py
```

- [ ] **Step 5: Commit**

```bash
git add requirements.txt backend/config.py backend/__init__.py backend/api/__init__.py backend/agent/__init__.py backend/rag/__init__.py backend/llm/__init__.py backend/severity/__init__.py frontend/components/__init__.py tests/__init__.py tests/conftest.py
git commit -m "chore: initialize project structure, config, and test fixtures"
```

---

### Task 2: LLM 服务适配层

**Files:**
- Create: `backend/llm/base.py`
- Create: `backend/llm/deepseek.py`
- Create: `backend/llm/ollama.py`
- Create: `tests/test_llm_adapter.py`

- [ ] **Step 1: Write failing tests for LLMService ABC**

```python
# tests/test_llm_adapter.py
import pytest
from backend.llm.base import LLMService
from backend.llm.deepseek import DeepSeekService
from backend.llm.ollama import OllamaService
from backend.config import LLMConfig


class TestLLMServiceABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            LLMService()

    def test_subclass_must_implement_chat(self):
        class BadService(LLMService):
            pass
        with pytest.raises(TypeError):
            BadService()

    def test_subclass_must_implement_chat_with_tools(self):
        class PartialService(LLMService):
            def chat(self, messages):
                pass
        with pytest.raises(TypeError):
            PartialService()


class TestDeepSeekService:
    def test_init_stores_config(self):
        cfg = LLMConfig(
            deepseek_api_key="sk-test",
            deepseek_base_url="https://test.api.com/v1",
            deepseek_model="test-model",
            temperature=0.5,
        )
        svc = DeepSeekService(cfg)
        assert svc.api_key == "sk-test"
        assert svc.base_url == "https://test.api.com/v1"
        assert svc.model == "test-model"
        assert svc.temperature == 0.5

    def test_chat_formats_messages(self, mocker):
        mock_openai = mocker.patch("backend.llm.deepseek.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_response.choices = [mocker.MagicMock()]
        mock_response.choices[0].message.content = "你好，请问有什么症状？"
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(deepseek_api_key="sk-test")
        svc = DeepSeekService(cfg)
        result = svc.chat([{"role": "user", "content": "我头痛"}])

        assert result == "你好，请问有什么症状？"
        mock_client.chat.completions.create.assert_called_once()
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args["model"] == "deepseek-chat"
        assert call_args["messages"][0]["content"] == "我头痛"

    def test_chat_with_tools_includes_tool_definitions(self, mocker):
        mock_openai = mocker.patch("backend.llm.deepseek.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_choice = mocker.MagicMock()
        mock_choice.message.content = None
        mock_choice.message.tool_calls = [
            mocker.MagicMock(
                id="call_1",
                function=mocker.MagicMock(
                    name="search_guidelines",
                    arguments='{"query": "头痛发热"}'
                )
            )
        ]
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(deepseek_api_key="sk-test")
        svc = DeepSeekService(cfg)
        tools = [{"type": "function", "function": {"name": "search_guidelines", "description": "search guidelines"}}]
        result = svc.chat_with_tools([{"role": "user", "content": "头痛"}], tools)

        assert len(result) == 1
        assert result[0]["name"] == "search_guidelines"
        assert result[0]["args"] == {"query": "头痛发热"}


class TestOllamaService:
    def test_init_stores_config(self):
        cfg = LLMConfig(
            provider="ollama",
            ollama_base_url="http://localhost:11434/v1",
            ollama_model="custom-model",
            temperature=0.1,
        )
        svc = OllamaService(cfg)
        assert svc.base_url == "http://localhost:11434/v1"
        assert svc.model == "custom-model"

    def test_chat_formats_messages(self, mocker):
        mock_openai = mocker.patch("backend.llm.ollama.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_response.choices = [mocker.MagicMock()]
        mock_response.choices[0].message.content = "回答"
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(provider="ollama")
        svc = OllamaService(cfg)
        result = svc.chat([{"role": "user", "content": "test"}])

        assert result == "回答"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args["model"] == "qwen-medical:1.6b"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_llm_adapter.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: Write LLMService ABC**

```python
# backend/llm/base.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any


class LLMService(ABC):
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """Send messages and get a text completion."""
        ...

    @abstractmethod
    def chat_with_tools(self, messages: List[Dict[str, str]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Send messages with tool definitions, return tool call results."""
        ...
```

- [ ] **Step 4: Write DeepSeekService**

```python
# backend/llm/deepseek.py
from typing import List, Dict, Any
from openai import OpenAI
from backend.llm.base import LLMService
from backend.config import LLMConfig


class DeepSeekService(LLMService):
    def __init__(self, config: LLMConfig):
        self.api_key = config.deepseek_api_key
        self.base_url = config.deepseek_base_url
        self.model = config.deepseek_model
        self.temperature = config.temperature
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""

    def chat_with_tools(self, messages: List[Dict[str, str]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
        )
        choice = response.choices[0]
        if choice.message.tool_calls:
            return [
                {
                    "name": tc.function.name,
                    "args": __import__("json").loads(tc.function.arguments),
                    "id": tc.id,
                }
                for tc in choice.message.tool_calls
            ]
        return []
```

- [ ] **Step 5: Write OllamaService**

```python
# backend/llm/ollama.py
from typing import List, Dict, Any
from openai import OpenAI
from backend.llm.base import LLMService
from backend.config import LLMConfig


class OllamaService(LLMService):
    def __init__(self, config: LLMConfig):
        self.base_url = config.ollama_base_url
        self.model = config.ollama_model
        self.temperature = config.temperature
        self.client = OpenAI(api_key="ollama", base_url=self.base_url)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""

    def chat_with_tools(self, messages: List[Dict[str, str]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
        )
        choice = response.choices[0]
        if choice.message.tool_calls:
            return [
                {
                    "name": tc.function.name,
                    "args": __import__("json").loads(tc.function.arguments),
                    "id": tc.id,
                }
                for tc in choice.message.tool_calls
            ]
        return []
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/test_llm_adapter.py -v`
Expected: PASS (all 7 tests)

- [ ] **Step 7: Commit**

```bash
git add backend/llm/base.py backend/llm/deepseek.py backend/llm/ollama.py tests/test_llm_adapter.py
git commit -m "feat: add LLM service adapter layer with DeepSeek and Ollama support"
```

---

### Task 3: RAG — MedicalSectionSplitter

**Files:**
- Create: `backend/rag/splitter.py`
- Create: `tests/test_rag_splitter.py`

- [ ] **Step 1: Write failing tests for MedicalSectionSplitter**

```python
# tests/test_rag_splitter.py
import pytest
from backend.rag.splitter import MedicalSectionSplitter, ParentChunk


SAMPLE_GUIDELINE = """# 第一章 高血压诊疗指南

## 1.1 定义与分类

高血压定义为诊室收缩压>=140mmHg和/或舒张压>=90mmHg。

## 1.2 药物治疗

### 1.2.1 一线用药

ACEI类药物如依那普利，起始剂量5mg每日一次。

禁忌症：双侧肾动脉狭窄患者禁用ACEI类药物。

### 1.2.2 联合用药

对于单药控制不佳者，可联合CCB类药物如氨氯地平。
"""


class TestParentChunk:
    def test_parent_chunk_has_content_and_metadata(self):
        chunk = ParentChunk(
            content="高血压定义",
            metadata={"chapter": "第一章", "section": "1.1"}
        )
        assert chunk.content == "高血压定义"
        assert chunk.metadata["chapter"] == "第一章"

    def test_split_children_returns_smaller_chunks(self):
        content = "第一句话。第二句话。第三句话。第四句话。第五句话。第六句话。"
        chunk = ParentChunk(content=content, metadata={})
        children = chunk.split_children(max_tokens=10, overlap_sentences=1)
        assert len(children) > 1
        for child in children:
            assert len(child) < len(content)


class TestMedicalSectionSplitter:
    def test_parses_heading_structure(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        assert len(results) >= 3  # at least 3 sections

    def test_each_result_has_parent_and_children(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        for parent, children in results:
            assert isinstance(parent, ParentChunk)
            assert len(children) >= 1
            assert parent.content != ""

    def test_preserves_section_hierarchy_in_metadata(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_section = [p for p in parents if "ACEI" in p.content]
        assert len(acei_section) == 1
        assert "1.2.1" in acei_section[0].metadata.get("section_number", "")

    def test_drug_contraindication_in_same_parent(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_parent = [p for p in parents if "ACEI" in p.content and "禁忌" in p.content]
        assert len(acei_parent) == 1, "ACEI and its contraindication must be in the same parent chunk"

    def test_empty_text_returns_empty_list(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split("")
        assert results == []

    def test_extracts_drug_names_as_metadata(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_parent = [p for p in parents if "ACEI" in p.content][0]
        # metadata should contain drug names found in the section
        assert "drugs" in acei_parent.metadata or "依那普利" in str(acei_parent.metadata)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rag_splitter.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: Implement MedicalSectionSplitter**

```python
# backend/rag/splitter.py
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import re


@dataclass
class ParentChunk:
    content: str
    metadata: Dict[str, str] = field(default_factory=dict)

    def split_children(self, max_tokens: int, overlap_sentences: int) -> List[str]:
        sentences = re.split(r'(?<=[。！？.!?])\s*', self.content)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return [self.content]

        children = []
        i = 0
        while i < len(sentences):
            chunk = ""
            token_count = 0
            j = i
            while j < len(sentences) and token_count < max_tokens:
                sentence_tokens = len(sentences[j]) // 2
                if token_count + sentence_tokens > max_tokens and chunk:
                    break
                chunk += sentences[j]
                token_count += sentence_tokens
                j += 1
            children.append(chunk)
            i = max(i + 1, j - overlap_sentences) if j - overlap_sentences > i else j
            if j >= len(sentences):
                break

        return children


class MedicalSectionSplitter:
    DRUG_PATTERN = re.compile(
        r'(?:阿司匹林|布洛芬|对乙酰氨基酚|依那普利|氨氯地平|'
        r'硝苯地平|美托洛尔|氢氯噻嗪|二甲双胍|胰岛素|阿卡波糖|'
        r'头孢[曲松克洛氨苄呋辛]|阿莫西林|左氧氟沙星|甲硝唑|'
        r'奥美拉唑|雷贝拉唑|ACEI|ARB|CCB)'
    )
    DISEASE_PATTERN = re.compile(
        r'(?:高血压|糖尿病|冠心病|脑卒中|肺炎|支气管炎|'
        r'胃炎|胃溃疡|肝炎|肾炎|贫血|甲亢|甲减|'
        r'心梗|脑膜炎|胆管炎|颅内高压)'
    )

    def split(self, text: str) -> List[Tuple[ParentChunk, List[str]]]:
        if not text.strip():
            return []

        sections = self._parse_sections(text)
        results = []
        for section_text, metadata in sections:
            parent = ParentChunk(
                content=section_text.strip(),
                metadata=self._enrich_metadata(section_text, metadata),
            )
            children = parent.split_children(max_tokens=200, overlap_sentences=2)
            results.append((parent, children))
        return results

    def _parse_sections(self, text: str) -> List[Tuple[str, Dict]]:
        lines = text.split("\n")
        sections = []
        current_lines = []
        current_meta = {"section_number": "", "section_title": "", "chapter": ""}
        chapter = ""

        for line in lines:
            if line.startswith("# ") and not line.startswith("## "):
                if current_lines:
                    sections.append(("\n".join(current_lines), dict(current_meta)))
                    current_lines = []
                chapter = line.replace("# ", "").strip()
                continue

            if line.startswith("## ") and not line.startswith("### "):
                if current_lines:
                    sections.append(("\n".join(current_lines), dict(current_meta)))
                    current_lines = []
                section_title = line.replace("## ", "").strip()
                current_meta = {
                    "section_number": section_title.split(" ")[0],
                    "section_title": section_title,
                    "chapter": chapter,
                }
                continue

            if line.startswith("### "):
                if current_lines:
                    sections.append(("\n".join(current_lines), dict(current_meta)))
                    current_lines = []
                subsection = line.replace("### ", "").strip()
                current_meta = {
                    "section_number": subsection.split(" ")[0],
                    "section_title": subsection,
                    "chapter": chapter,
                }
                continue

            current_lines.append(line)

        if current_lines:
            sections.append(("\n".join(current_lines), dict(current_meta)))

        return sections

    def _enrich_metadata(self, text: str, base_meta: Dict) -> Dict:
        meta = dict(base_meta)
        drugs = self.DRUG_PATTERN.findall(text)
        diseases = self.DISEASE_PATTERN.findall(text)
        if drugs:
            meta["drugs"] = list(set(drugs))
        if diseases:
            meta["diseases"] = list(set(diseases))
        return meta
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_rag_splitter.py -v`
Expected: PASS (all 7 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/rag/splitter.py tests/test_rag_splitter.py
git commit -m "feat: add MedicalSectionSplitter with Parent Document chunking"
```

---

### Task 4: RAG — Document Ingestion Pipeline

**Files:**
- Create: `backend/rag/ingestion.py`
- Create: `tests/test_rag_ingestion.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_rag_ingestion.py
import os
import tempfile
import pytest
from backend.rag.ingestion import DocumentIngestion


@pytest.fixture
def temp_guidelines_dir():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "pdfs"), exist_ok=True)
        pdf_path = os.path.join(d, "pdfs", "test_guideline.pdf")
        yield d


class TestDocumentIngestion:
    def test_init_creates_vector_store_dir(self, temp_guidelines_dir):
        vector_dir = os.path.join(temp_guidelines_dir, "vectors")
        ingestion = DocumentIngestion(
            guidelines_dir=os.path.join(temp_guidelines_dir, "pdfs"),
            vector_store_dir=vector_dir,
        )
        assert os.path.exists(vector_dir)

    def test_list_pdfs_returns_pdf_files(self, temp_guidelines_dir):
        pdf_dir = os.path.join(temp_guidelines_dir, "pdfs")
        open(os.path.join(pdf_dir, "guide1.pdf"), "w").close()
        open(os.path.join(pdf_dir, "guide2.pdf"), "w").close()
        open(os.path.join(pdf_dir, "notes.txt"), "w").close()

        ingestion = DocumentIngestion(
            guidelines_dir=pdf_dir,
            vector_store_dir=os.path.join(temp_guidelines_dir, "vectors"),
        )
        pdfs = ingestion.list_pdfs()
        assert len(pdfs) == 2
        assert all(p.endswith(".pdf") for p in pdfs)

    def test_ingest_empty_dir_returns_zero_chunks(self, temp_guidelines_dir):
        ingestion = DocumentIngestion(
            guidelines_dir=os.path.join(temp_guidelines_dir, "pdfs"),
            vector_store_dir=os.path.join(temp_guidelines_dir, "vectors"),
        )
        count = ingestion.ingest()
        assert count == 0

    def test_chunk_count_attribute(self, temp_guidelines_dir):
        ingestion = DocumentIngestion(
            guidelines_dir=os.path.join(temp_guidelines_dir, "pdfs"),
            vector_store_dir=os.path.join(temp_guidelines_dir, "vectors"),
        )
        assert ingestion.chunk_count == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rag_ingestion.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: Implement DocumentIngestion**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_rag_ingestion.py -v`
Expected: PASS (all 4 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/rag/ingestion.py tests/test_rag_ingestion.py
git commit -m "feat: add document ingestion pipeline for clinical guidelines"
```

---

### Task 5: RAG — HybridRetriever

**Files:**
- Create: `backend/rag/retriever.py`
- Create: `tests/test_rag_retriever.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_rag_retriever.py
import pytest
from unittest.mock import MagicMock, patch
from backend.rag.retriever import HybridRetriever


class TestHybridRetriever:
    @patch("backend.rag.retriever.chromadb")
    def test_init_creates_chromadb_client(self, mock_chroma):
        HybridRetriever(
            vector_store_dir="/tmp/test_vs",
            embedding_model="test-model",
        )
        mock_chroma.PersistentClient.assert_called_once()

    @patch("backend.rag.retriever.chromadb")
    def test_retrieve_returns_guidelines(self, mock_chroma):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["doc1 content", "doc2 content"]],
            "metadatas": [[{"chapter": "1"}, {"chapter": "2"}]],
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chroma.PersistentClient.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        result = retriever.retrieve("头痛发烧", top_k=3)

        assert "guidelines" in result
        assert len(result["guidelines"]) == 2

    @patch("backend.rag.retriever.chromadb")
    def test_retrieve_empty_store_returns_empty(self, mock_chroma):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chroma.PersistentClient.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        result = retriever.retrieve("query")
        assert result == {"guidelines": []}

    @patch("backend.rag.retriever.chromadb")
    def test_retrieve_with_kg_data_merges_results(self, mock_chroma):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [["doc1"]], "metadatas": [[{"ch": "1"}]]}
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chroma.PersistentClient.return_value = mock_client

        retriever = HybridRetriever(vector_store_dir="/tmp/test", embedding_model="test")
        kg_data = {
            "nodes": [{"name": "头痛"}],
            "relations": [],
        }
        result = retriever.retrieve("头痛", top_k=3, kg_data=kg_data)

        assert "guidelines" in result
        assert "kg_subgraph" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rag_retriever.py -v`
Expected: FAIL

- [ ] **Step 3: Implement HybridRetriever**

```python
# backend/rag/retriever.py
from typing import Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions


class HybridRetriever:
    def __init__(self, vector_store_dir: str, embedding_model: str):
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_rag_retriever.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/rag/retriever.py tests/test_rag_retriever.py
git commit -m "feat: add HybridRetriever with ChromaDB vector search"
```

---

### Task 6: RAG — KG Connector (Neo4j CMeKG)

**Files:**
- Create: `backend/rag/kg_connector.py`
- Create: `tests/test_kg_connector.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_kg_connector.py
import pytest
from unittest.mock import MagicMock, patch
from backend.rag.kg_connector import KGConnector


class TestKGConnector:
    def test_init_stores_config(self):
        connector = KGConnector(
            uri="bolt://test:7687",
            user="test_user",
            password="test_pass",
        )
        assert connector.uri == "bolt://test:7687"
        assert connector.user == "test_user"

    def test_query_builds_cypher_with_entities(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        connector._driver = MagicMock()

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.data.return_value = [
            {"s": {"name": "头痛"}, "r": "has_symptom", "d": {"name": "偏头痛"}}
        ]
        mock_session.run.return_value = mock_result
        connector._driver.session.return_value = mock_session

        result = connector.query(["头痛", "发热"], max_depth=2)
        assert "nodes" in result
        assert "relations" in result

    @patch("backend.rag.kg_connector.GraphDatabase")
    def test_connect_creates_driver(self, mock_db):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        connector.connect()
        mock_db.driver.assert_called_once_with("bolt://test:7687", auth=("u", "p"))

    def test_query_empty_entities_returns_empty(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        result = connector.query([])
        assert result == {"nodes": [], "relations": []}

    def test_health_check_when_disconnected_returns_false(self):
        connector = KGConnector(uri="bolt://test:7687", user="u", password="p")
        assert connector.health_check() is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_kg_connector.py -v`
Expected: FAIL

- [ ] **Step 3: Implement KGConnector**

```python
# backend/rag/kg_connector.py
from typing import List, Dict, Optional
from neo4j import GraphDatabase


class KGConnector:
    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self._driver: Optional[GraphDatabase.driver] = None

    def connect(self):
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None

    def health_check(self) -> bool:
        if not self._driver:
            return False
        try:
            with self._driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False

    def query(self, symptoms: List[str], max_depth: int = 2) -> Dict:
        if not symptoms:
            return {"nodes": [], "relations": []}
        if not self._driver:
            return {"nodes": [], "relations": []}

        query_str = """
        MATCH (s:Symptom)
        WHERE s.name IN $symptoms
        MATCH path = (s)-[*1..%d]-(related)
        RETURN s, path, related
        LIMIT 50
        """ % max_depth

        nodes = set()
        relations = []

        try:
            with self._driver.session() as session:
                results = session.run(query_str, symptoms=symptoms)
                for record in results:
                    symptom_node = record["s"]
                    nodes.add((symptom_node.get("name", ""), "Symptom"))
                    related_node = record["related"]
                    nodes.add((related_node.get("name", ""), list(related_node.labels)[0] if related_node.labels else "Unknown"))
        except Exception:
            pass

        return {
            "nodes": [{"name": n, "type": t} for n, t in nodes],
            "relations": relations,
        }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_kg_connector.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/rag/kg_connector.py tests/test_kg_connector.py
git commit -m "feat: add Neo4j KGConnector for CMeKG knowledge graph queries"
```

---

### Task 7: Severity — Rule Engine

**Files:**
- Create: `backend/severity/rules.py`
- Create: `tests/test_severity_rules.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_severity_rules.py
import pytest
from backend.severity.rules import RuleEngine, CRITICAL_SIGNALS


class TestCriticalSignals:
    def test_immediate_signals_not_empty(self):
        assert len(CRITICAL_SIGNALS["immediate"]) > 0

    def test_combinations_not_empty(self):
        assert len(CRITICAL_SIGNALS["combinations"]) > 0


class TestRuleEngine:
    def test_detect_immediate_critical(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="我突然剧烈头痛，还咳血",
            entities=[{"name": "剧烈头痛", "type": "symptom"}, {"name": "咳血", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert result["reason"] != ""

    def test_detect_combination_meningitis(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="高热39.5度，颈部僵硬疼痛",
            entities=[{"name": "高热", "type": "symptom"}, {"name": "颈部僵硬", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert "脑膜炎" in result["reason"]

    def test_normal_symptoms_return_low(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="偶尔轻微头痛",
            entities=[{"name": "头痛", "type": "symptom"}],
            vital_signs={},
        )
        assert result["level"] == "low"

    def test_threshold_high_fever(self):
        engine = RuleEngine()
        result = engine.evaluate(
            symptoms="发烧40.2度",
            entities=[{"name": "发热", "type": "symptom"}],
            vital_signs={"体温": "40.2°C"},
        )
        assert result["level"] in ("critical", "high")

    def test_match_keyword_returns_true_for_immediate(self):
        engine = RuleEngine()
        assert engine._match_keywords("我突然胸痛持续超过15分钟") is True
        assert engine._match_keywords("我只是有点感冒") is False

    def test_match_combinations_returns_true_for_pairs(self):
        engine = RuleEngine()
        assert engine._match_combinations("高热，颈部僵硬") is True
        assert engine._match_combinations("轻微头痛") is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_severity_rules.py -v`
Expected: FAIL

- [ ] **Step 3: Implement RuleEngine**

```python
# backend/severity/rules.py
from typing import Dict, List


CRITICAL_SIGNALS = {
    "immediate": [
        "胸痛持续超过15分钟", "呼吸困难", "大出血",
        "意识丧失", "严重过敏反应", "休克",
        "突然剧烈头痛", "咳血", "便血",
    ],
    "combinations": [
        (["高热", "颈部僵硬"], "脑膜炎"),
        (["胸痛", "冷汗", "呼吸困难"], "心梗"),
        (["腹痛", "发热", "黄疸"], "胆管炎"),
        (["头痛", "呕吐", "视力模糊"], "颅内高压"),
    ],
}

VITAL_THRESHOLDS = {
    "体温": {"critical_min": 40.0, "high_min": 39.0},
    "收缩压": {"critical_min": 200, "critical_max": 80},
    "心率": {"critical_min": 130, "critical_max": 40},
}


class RuleEngine:
    def evaluate(self, symptoms: str, entities: List[Dict], vital_signs: Dict) -> Dict:
        level = "low"
        reasons = []

        has_immediate = self._match_keywords(symptoms)
        if has_immediate:
            return {
                "level": "critical",
                "reason": "检测到高危信号，可能危及生命",
                "matched_rules": ["immediate_keywords"],
            }

        combo_name = self._match_combinations(symptoms)
        if combo_name:
            reasons.append(f"症状组合高度提示{combo_name}")

        threshold_level, threshold_reason = self._check_thresholds(vital_signs)
        if threshold_level == "critical":
            reasons.append(threshold_reason)

        if reasons:
            level = "critical" if any("危及" in r or "高度提示" in r for r in reasons) else "high"

        return {
            "level": level,
            "reason": "；".join(reasons) if reasons else "未发现高危信号",
            "matched_rules": reasons,
        }

    def _match_keywords(self, text: str) -> bool:
        for signal in CRITICAL_SIGNALS["immediate"]:
            if any(kw in text for kw in signal.split()):
                return True
        return False

    def _match_combinations(self, text: str) -> str:
        for keywords, disease in CRITICAL_SIGNALS["combinations"]:
            matches = sum(1 for kw in keywords if kw in text)
            threshold = max(2, len(keywords) - 1)
            if matches >= threshold:
                return disease
        return ""

    def _check_thresholds(self, vital_signs: Dict) -> tuple:
        for vital, thresholds in VITAL_THRESHOLDS.items():
            value_str = vital_signs.get(vital, "")
            if not value_str:
                continue
            try:
                value = float(value_str.replace("°C", "").replace("℃", "").replace("mmHg", "").replace("bpm", "").strip())
            except (ValueError, AttributeError):
                continue
            if "critical_min" in thresholds and value >= thresholds["critical_min"]:
                return ("critical", f"{vital}达到危险值{value}")
            if "critical_max" in thresholds and value <= thresholds["critical_max"]:
                return ("critical", f"{vital}过低({value})，存在危险")
            if "high_min" in thresholds and value >= thresholds["high_min"]:
                return ("high", f"{vital}偏高({value})")
        return ("low", "")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_severity_rules.py -v`
Expected: PASS (all 7 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/severity/rules.py tests/test_severity_rules.py
git commit -m "feat: add severity rule engine with keyword and combination detection"
```

---

### Task 8: Severity — Detector (Rule + LLM Dual Pipeline)

**Files:**
- Create: `backend/severity/detector.py`
- Create: `tests/test_severity_detector.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_severity_detector.py
import pytest
from unittest.mock import MagicMock
from backend.severity.detector import SeverityDetector


class TestSeverityDetector:
    def test_init_creates_components(self):
        mock_llm = MagicMock()
        detector = SeverityDetector(llm_service=mock_llm)
        assert detector.rules_engine is not None
        assert detector.llm_service is not None

    def test_detect_rule_critical_overrides_llm(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "low", "reason": "no issues", "emergency": false, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="我突然剧烈头痛，还咳血",
            entities=[{"name": "剧烈头痛", "type": "symptom"}, {"name": "咳血", "type": "symptom"}],
            guidelines_context="",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] == "critical"
        assert result["emergency_alert"] is True

    def test_detect_safety_first_chooses_higher_level(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "high", "reason": "suspicious", "emergency": true, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="头痛两天",
            entities=[{"name": "头痛", "type": "symptom"}],
            guidelines_context="头痛可能提示严重疾病",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] in ("high", "critical")

    def test_merge_prefers_higher_severity(self):
        detector = SeverityDetector(llm_service=MagicMock())
        assert detector._merge_levels("critical", "low") == "critical"
        assert detector._merge_levels("low", "high") == "high"
        assert detector._merge_levels("medium", "high") == "high"
        assert detector._merge_levels("low", "low") == "low"

    def test_rule_immediate_cannot_be_downgraded(self):
        mock_llm = MagicMock()
        mock_llm.chat.return_value = '{"level": "low", "reason": "benign", "emergency": false, "first_aid": ""}'

        detector = SeverityDetector(llm_service=mock_llm)
        result = detector.detect(
            symptoms="胸痛持续超过15分钟",
            entities=[{"name": "胸痛", "type": "symptom"}],
            guidelines_context="",
            kg_context={},
            vital_signs={},
        )
        assert result["level"] == "critical"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_severity_detector.py -v`
Expected: FAIL

- [ ] **Step 3: Implement SeverityDetector**

```python
# backend/severity/detector.py
import json
from typing import Dict, List
from backend.severity.rules import RuleEngine
from backend.llm.base import LLMService

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class SeverityDetector:
    def __init__(self, llm_service: LLMService):
        self.rules_engine = RuleEngine()
        self.llm_service = llm_service

    def detect(
        self,
        symptoms: str,
        entities: List[Dict],
        guidelines_context: str,
        kg_context: Dict,
        vital_signs: Dict = None,
    ) -> Dict:
        if vital_signs is None:
            vital_signs = {}

        rule_result = self.rules_engine.evaluate(symptoms, entities, vital_signs)

        llm_result = self._llm_assess(
            symptoms=symptoms,
            entities=entities,
            guidelines=guidelines_context,
            kg=kg_context,
            rule_result=rule_result,
        )

        level = self._merge_levels(rule_result["level"], llm_result.get("level", "low"))
        emergency = level in ("critical", "high") or llm_result.get("emergency", False)

        return {
            "level": level,
            "reason": llm_result.get("reason", rule_result["reason"]),
            "emergency_alert": emergency,
            "rule_result": rule_result,
            "llm_result": llm_result,
            "first_aid": llm_result.get("first_aid", ""),
        }

    def _llm_assess(self, symptoms, entities, guidelines, kg, rule_result) -> Dict:
        prompt = f"""你是急诊分诊专家。评估以下患者严重程度。

患者症状: {symptoms}
医学实体: {entities}
诊疗指南参考: {guidelines or "无"}
知识图谱关联: {kg or "无"}
规则引擎初判: {rule_result}

请输出JSON:
{{"level": "critical|high|medium|low", "reason": "判断依据", "emergency": true/false, "first_aid": "应急建议或空字符串"}}"""

        try:
            response = self.llm_service.chat([{"role": "user", "content": prompt}])
            return json.loads(response)
        except (json.JSONDecodeError, Exception):
            return {"level": rule_result["level"], "reason": rule_result["reason"], "emergency": False, "first_aid": ""}

    def _merge_levels(self, rule_level: str, llm_level: str) -> str:
        rule_score = SEVERITY_ORDER.get(rule_level, 0)
        llm_score = SEVERITY_ORDER.get(llm_level, 0)
        higher = max(rule_score, llm_score)
        for k, v in SEVERITY_ORDER.items():
            if v == higher:
                return k
        return rule_level
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_severity_detector.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/severity/detector.py tests/test_severity_detector.py
git commit -m "feat: add SeverityDetector with rule engine + LLM dual pipeline"
```

---

### Task 9: Agent — State & Tools

**Files:**
- Create: `backend/agent/state.py`
- Create: `backend/agent/tools.py`
- Create: `tests/test_agent_state.py`
- Create: `tests/test_agent_tools.py`

- [ ] **Step 1: Write failing tests for AgentState**

```python
# tests/test_agent_state.py
from backend.agent.state import AgentState


class TestAgentState:
    def test_default_agent_state_empty(self):
        state = AgentState()
        assert state.messages == []
        assert state.symptoms == ""
        assert state.intent == ""
        assert state.entities == []
        assert state.severity_level == ""
        assert state.need_emergency_alert is False
        assert state.final_response == ""

    def test_agent_state_sets_fields(self):
        state = AgentState(
            symptoms="头痛",
            intent="初步诊断",
            entities=[{"name": "头痛", "type": "symptom"}],
            severity_level="medium",
            need_emergency_alert=True,
        )
        assert state.symptoms == "头痛"
        assert state.severity_level == "medium"
        assert state.need_emergency_alert is True
```

- [ ] **Step 2: Write failing tests for Agent Tools**

```python
# tests/test_agent_tools.py
import pytest
from unittest.mock import MagicMock, patch
from backend.agent.tools import (
    create_search_guidelines_tool,
    create_query_cmekg_tool,
    create_check_severity_tool,
)


class TestAgentTools:
    def test_search_guidelines_tool_returns_documents(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {
            "guidelines": [{"content": "test doc", "metadata": {}}],
            "kg_subgraph": {},
        }
        tool = create_search_guidelines_tool(mock_retriever)
        result = tool(query="头痛", top_k=3)
        assert len(result) > 0

    def test_query_cmekg_tool_returns_subgraph(self):
        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [{"name": "头痛"}], "relations": []}
        tool = create_query_cmekg_tool(mock_kg)
        result = tool(symptoms=["头痛", "发热"])
        assert "nodes" in result

    def test_query_cmekg_returns_empty_for_no_entities(self):
        mock_kg = MagicMock()
        tool = create_query_cmekg_tool(mock_kg)
        result = tool(symptoms=[])
        assert result == {"nodes": [], "relations": []}

    def test_check_severity_tool_returns_assessment(self):
        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "medium",
            "reason": "moderate symptoms",
            "emergency_alert": False,
        }
        tool = create_check_severity_tool(mock_detector)
        result = tool(
            symptoms="头痛",
            entities=[{"name": "头痛"}],
            guidelines_context="",
            kg_context={},
        )
        assert result["level"] == "medium"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/test_agent_state.py tests/test_agent_tools.py -v`
Expected: FAIL

- [ ] **Step 4: Implement AgentState**

```python
# backend/agent/state.py
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class AgentState:
    messages: List[Dict[str, str]] = field(default_factory=list)
    symptoms: str = ""
    intent: str = ""
    entities: List[Dict[str, str]] = field(default_factory=list)
    guidelines_docs: List[str] = field(default_factory=list)
    cmekg_subgraph: Dict = field(default_factory=dict)
    severity_level: str = ""
    severity_reason: str = ""
    need_emergency_alert: bool = False
    final_response: str = ""
```

- [ ] **Step 5: Implement Agent Tools**

```python
# backend/agent/tools.py
from typing import List, Dict, Callable
from backend.rag.retriever import HybridRetriever
from backend.rag.kg_connector import KGConnector
from backend.severity.detector import SeverityDetector


def create_search_guidelines_tool(retriever: HybridRetriever) -> Callable:
    def search_guidelines(query: str, top_k: int = 5) -> str:
        result = retriever.retrieve(query, top_k=top_k)
        docs = result.get("guidelines", [])
        return "\n\n".join(d["content"] for d in docs)
    return search_guidelines


def create_query_cmekg_tool(kg_connector: KGConnector) -> Callable:
    def query_cmekg(symptoms: List[str]) -> Dict:
        if not symptoms:
            return {"nodes": [], "relations": []}
        return kg_connector.query(symptoms)
    return query_cmekg


def create_check_severity_tool(detector: SeverityDetector) -> Callable:
    def check_severity(
        symptoms: str,
        entities: List[Dict],
        guidelines_context: str,
        kg_context: Dict,
    ) -> Dict:
        return detector.detect(
            symptoms=symptoms,
            entities=entities,
            guidelines_context=guidelines_context,
            kg_context=kg_context,
        )
    return check_severity
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/test_agent_state.py tests/test_agent_tools.py -v`
Expected: PASS (all 6 tests)

- [ ] **Step 7: Commit**

```bash
git add backend/agent/state.py backend/agent/tools.py tests/test_agent_state.py tests/test_agent_tools.py
git commit -m "feat: add AgentState dataclass and tool factory functions"
```

---

### Task 10: Agent — LangGraph

**Files:**
- Create: `backend/agent/graph.py`
- Create: `tests/test_agent_graph.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agent_graph.py
import pytest
from unittest.mock import MagicMock
from backend.agent.state import AgentState
from backend.agent.graph import MedicalConsultantGraph


class TestMedicalConsultantGraph:
    def test_graph_compiles(self, mock_llm_service):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {"guidelines": [], "kg_subgraph": {}}

        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [], "relations": []}

        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "low", "reason": "no risk", "emergency_alert": False
        }

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=mock_retriever,
            kg_connector=mock_kg,
            severity_detector=mock_detector,
        )
        compiled = graph.compile()
        assert compiled is not None

    def test_analyze_symptoms_node(self, mock_llm_service):
        mock_llm_service.chat.return_value = '{"intent": "初步诊断", "entities": [{"name": "头痛", "type": "symptom"}]}'

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(symptoms="头痛三天")
        result = graph._analyze_symptoms(state)
        assert result["intent"] == "初步诊断"
        assert len(result["entities"]) >= 1

    def test_analyze_symptoms_handles_llm_failure(self, mock_llm_service):
        mock_llm_service.chat.side_effect = Exception("API error")

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(symptoms="头痛")
        result = graph._analyze_symptoms(state)
        assert "headache" in result["intent"].lower() or result["entities"] == []

    def test_synthesize_node_produces_response(self, mock_llm_service):
        mock_llm_service.chat.return_value = "根据分析，您可能患有..."

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=MagicMock(),
            kg_connector=MagicMock(),
            severity_detector=MagicMock(),
        )
        state = AgentState(
            symptoms="头痛",
            guidelines_docs=["头痛诊疗指南内容"],
            severity_level="medium",
        )
        result = graph._synthesize(state)
        assert result["final_response"] != ""

    def test_full_graph_invoke(self, mock_llm_service):
        mock_llm_service.chat.side_effect = [
            '{"intent": "初步诊断", "entities": [{"name": "头痛", "type": "symptom"}]}',
            "根据分析，您的情况属于轻度头痛，建议休息并多喝水。",
        ]

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {
            "guidelines": [{"content": "头痛指南内容", "metadata": {}}],
            "kg_subgraph": {},
        }

        mock_kg = MagicMock()
        mock_kg.query.return_value = {"nodes": [], "relations": []}

        mock_detector = MagicMock()
        mock_detector.detect.return_value = {
            "level": "low", "reason": "mild", "emergency_alert": False
        }

        graph = MedicalConsultantGraph(
            llm_service=mock_llm_service,
            retriever=mock_retriever,
            kg_connector=mock_kg,
            severity_detector=mock_detector,
        )
        compiled = graph.compile()
        result = compiled.invoke({"symptoms": "轻微头痛", "messages": []})

        assert result["severity_level"] == "low"
        assert result["need_emergency_alert"] is False
        assert result["final_response"] != ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_agent_graph.py -v`
Expected: FAIL

- [ ] **Step 3: Implement MedicalConsultantGraph**

```python
# backend/agent/graph.py
import json
from typing import Dict, List, Literal
from langgraph.graph import StateGraph, END
from backend.agent.state import AgentState
from backend.llm.base import LLMService
from backend.rag.retriever import HybridRetriever
from backend.rag.kg_connector import KGConnector
from backend.severity.detector import SeverityDetector
from backend.agent.tools import (
    create_search_guidelines_tool,
    create_query_cmekg_tool,
    create_check_severity_tool,
)


class MedicalConsultantGraph:
    def __init__(
        self,
        llm_service: LLMService,
        retriever: HybridRetriever,
        kg_connector: KGConnector,
        severity_detector: SeverityDetector,
    ):
        self.llm = llm_service
        self.retriever = retriever
        self.kg = kg_connector
        self.detector = severity_detector

        self.search_guidelines = create_search_guidelines_tool(retriever)
        self.query_cmekg = create_query_cmekg_tool(kg_connector)
        self.check_severity = create_check_severity_tool(severity_detector)

    def compile(self):
        builder = StateGraph(AgentState)

        builder.add_node("analyze_symptoms", self._analyze_symptoms)
        builder.add_node("search_guidelines", self._search_guidelines)
        builder.add_node("query_cmekg", self._query_cmekg)
        builder.add_node("check_severity", self._check_severity)
        builder.add_node("synthesize", self._synthesize)

        builder.set_entry_point("analyze_symptoms")
        builder.add_edge("analyze_symptoms", "search_guidelines")
        builder.add_edge("analyze_symptoms", "query_cmekg")
        builder.add_edge("search_guidelines", "check_severity")
        builder.add_edge("query_cmekg", "check_severity")
        builder.add_edge("check_severity", "synthesize")
        builder.add_edge("synthesize", END)

        return builder.compile()

    def _analyze_symptoms(self, state: AgentState) -> Dict:
        prompt = f"""分析以下症状描述，提取医学实体和意图。

症状: {state.symptoms}

输出JSON格式:
{{"intent": "初步诊断|用药咨询|急救|健康建议", "entities": [{{"name": "...", "type": "symptom|disease|drug|measurement|duration"}}]}}"""

        try:
            response = self.llm.chat([{"role": "user", "content": prompt}])
            result = json.loads(response)
            return {"intent": result["intent"], "entities": result["entities"]}
        except Exception:
            return {"intent": "初步诊断", "entities": []}

    def _search_guidelines(self, state: AgentState) -> Dict:
        result = self.search_guidelines(
            query=state.symptoms,
            top_k=5,
        )
        return {"guidelines_docs": result.split("\n\n") if result else []}

    def _query_cmekg(self, state: AgentState) -> Dict:
        symptoms = [e["name"] for e in state.entities if e.get("type") == "symptom"]
        subgraph = self.query_cmekg(symptoms=symptoms)
        return {"cmekg_subgraph": subgraph}

    def _check_severity(self, state: AgentState) -> Dict:
        result = self.check_severity(
            symptoms=state.symptoms,
            entities=state.entities,
            guidelines_context="\n".join(state.guidelines_docs),
            kg_context=state.cmekg_subgraph,
        )
        return {
            "severity_level": result["level"],
            "severity_reason": result["reason"],
            "need_emergency_alert": result["emergency_alert"],
        }

    def _synthesize(self, state: AgentState) -> Dict:
        prompt = f"""你是医疗问诊助手。根据以下信息综合分析并给出个性化健康建议。

**患者症状**: {state.symptoms}
**医学实体**: {state.entities}
**诊疗指南参考**: {chr(10).join(state.guidelines_docs) if state.guidelines_docs else "暂无相关指南"}
**知识图谱关联**: {state.cmekg_subgraph}
**严重度**: {state.severity_level} — {state.severity_reason}

请给出:
1. 可能的疾病方向 (列出2-3种可能性)
2. 健康建议 (生活/饮食/用药提醒)
3. 就医指导 (是否需要就医, 看哪个科室)

{self._get_emergency_note(state)}

请用通俗易懂的中文回答, 分段清晰。"""
        response = self.llm.chat([{"role": "user", "content": prompt}])
        return {"final_response": response}

    def _get_emergency_note(self, state: AgentState) -> str:
        if state.need_emergency_alert:
            return "\n【重要】需要紧急提醒用户立即就医！"
        return ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_agent_graph.py -v`
Expected: PASS (all 5 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/agent/graph.py tests/test_agent_graph.py
git commit -m "feat: add LangGraph MedicalConsultantGraph with full symptom analysis pipeline"
```

---

### Task 11: FastAPI Endpoints

**Files:**
- Create: `backend/api/consult.py`
- Create: `backend/main.py`
- Create: `tests/test_api_consult.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_api_consult.py
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def mock_graph():
    graph = MagicMock()
    compiled = MagicMock()
    compiled.invoke.return_value = {
        "intent": "初步诊断",
        "entities": [{"name": "头痛", "type": "symptom"}],
        "guidelines_docs": ["指南内容"],
        "cmekg_subgraph": {"nodes": [], "relations": []},
        "severity_level": "medium",
        "severity_reason": "moderate",
        "need_emergency_alert": False,
        "final_response": "根据分析，您可能患有紧张性头痛。",
    }
    graph.compile.return_value = compiled
    return graph


@pytest.fixture
def test_client(mock_graph):
    with patch("backend.api.consult.build_graph", return_value=mock_graph):
        from backend.main import app
        yield TestClient(app)


class TestConsultAPI:
    def test_health_check_returns_ok(self, test_client):
        response = test_client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_consult_returns_analysis(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "头痛三天",
            "age": 30,
            "gender": "male",
        })
        assert response.status_code == 200
        data = response.json()
        assert "analysis" in data
        assert "severity" in data
        assert "session_id" in data

    def test_consult_severity_in_response(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "剧烈头痛加呕吐",
            "age": 45,
            "gender": "female",
            "medical_history": ["高血压"],
        })
        assert response.status_code == 200
        data = response.json()
        assert data["severity"]["level"] in ("low", "medium", "high", "critical")

    def test_consult_empty_symptoms_returns_400(self, test_client):
        response = test_client.post("/api/consult", json={
            "symptoms": "",
            "age": 30,
            "gender": "male",
        })
        assert response.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_api_consult.py -v`
Expected: FAIL

- [ ] **Step 3: Implement API endpoint and FastAPI app**

```python
# backend/api/consult.py
from typing import List, Optional
from pydantic import BaseModel, Field
from backend.agent.state import AgentState


class ConsultRequest(BaseModel):
    symptoms: str = Field(..., min_length=1, description="症状描述")
    age: Optional[int] = Field(None, ge=0, le=150, description="年龄")
    gender: Optional[str] = Field(None, pattern="^(male|female|other)$")
    medical_history: List[str] = Field(default_factory=list, description="既往病史")
    session_id: Optional[str] = Field(None, description="会话ID")


class ConsultResponse(BaseModel):
    session_id: str
    analysis: dict
    severity: dict
    sources: list


async def handle_consult(request: ConsultRequest, graph):
    import uuid
    session_id = request.session_id or str(uuid.uuid4())[:8]

    symptoms_text = request.symptoms
    if request.age:
        symptoms_text += f"，年龄{request.age}岁"
    if request.gender:
        symptoms_text += f"，性别{'男' if request.gender == 'male' else '女'}"
    if request.medical_history:
        symptoms_text += f"，既往病史: {', '.join(request.medical_history)}"

    state = AgentState(symptoms=symptoms_text)
    compiled = graph.compile()
    result = compiled.invoke(state.__dict__)

    return ConsultResponse(
        session_id=session_id,
        analysis={
            "entities": result.get("entities", []),
            "intent": result.get("intent", ""),
            "health_advice": result.get("final_response", ""),
        },
        severity={
            "level": result.get("severity_level", "low"),
            "reason": result.get("severity_reason", ""),
            "emergency_alert": result.get("need_emergency_alert", False),
        },
        sources=[
            {"type": "guideline", "count": len(result.get("guidelines_docs", []))},
            {"type": "cmekg", "count": len(result.get("cmekg_subgraph", {}).get("nodes", []))},
        ],
    )
```

```python
# backend/main.py
from fastapi import FastAPI
from backend.api.consult import ConsultRequest, ConsultResponse, handle_consult
from backend.agent.graph import MedicalConsultantGraph
from backend.llm.deepseek import DeepSeekService
from backend.rag.retriever import HybridRetriever
from backend.rag.kg_connector import KGConnector
from backend.severity.detector import SeverityDetector
from backend.config import config

app = FastAPI(title="智能医疗问诊助手", version="0.1.0")


def build_graph():
    llm = DeepSeekService(config.llm)
    retriever = HybridRetriever(
        vector_store_dir=config.rag.vector_store_dir,
        embedding_model=config.rag.embedding_model,
    )
    kg = KGConnector(
        uri=config.kg.neo4j_uri,
        user=config.kg.neo4j_user,
        password=config.kg.neo4j_password,
    )
    detector = SeverityDetector(llm_service=llm)
    return MedicalConsultantGraph(
        llm_service=llm,
        retriever=retriever,
        kg_connector=kg,
        severity_detector=detector,
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "medical-consultant"}


@app.post("/api/consult", response_model=ConsultResponse)
async def consult(request: ConsultRequest):
    graph = build_graph()
    return await handle_consult(request, graph)


@app.get("/api/history")
async def history():
    return {"sessions": []}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_api_consult.py -v`
Expected: PASS (all 4 tests)

- [ ] **Step 5: Commit**

```bash
git add backend/api/consult.py backend/main.py tests/test_api_consult.py
git commit -m "feat: add FastAPI endpoints for health check and consultation"
```

---

### Task 12: Streamlit Frontend

**Files:**
- Create: `frontend/api_client.py`
- Create: `frontend/components/chat.py`
- Create: `frontend/components/result.py`
- Create: `frontend/components/alert.py`
- Create: `frontend/app.py`

- [ ] **Step 1: Implement API client**

```python
# frontend/api_client.py
import requests
from typing import Dict, Optional


class APIClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def consult(
        self,
        symptoms: str,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        medical_history: Optional[list] = None,
    ) -> Dict:
        response = requests.post(
            f"{self.base_url}/api/consult",
            json={
                "symptoms": symptoms,
                "age": age,
                "gender": gender,
                "medical_history": medical_history or [],
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def health_check(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False
```

- [ ] **Step 2: Implement chat component**

```python
# frontend/components/chat.py
import streamlit as st
from typing import Optional


def render_chat_input() -> tuple:
    with st.container():
        symptoms = st.text_area(
            "请描述您的症状",
            placeholder="例如: 头痛发烧三天，体温38.5度，伴有咳嗽...",
            height=100,
            key="symptoms_input",
        )
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("年龄", min_value=0, max_value=150, value=30, step=1)
        with col2:
            gender = st.selectbox("性别", ["male", "female", "other"], format_func=lambda x: {"male": "男", "female": "女", "other": "其他"}[x])

        medical_history = st.multiselect(
            "既往病史",
            ["高血压", "糖尿病", "冠心病", "哮喘", "肝炎", "肾炎", "甲亢", "甲减", "无"],
            default=["无"],
        )

        submitted = st.button("开始分析", type="primary", use_container_width=True)

    return symptoms, age, gender, medical_history, submitted
```

- [ ] **Step 3: Implement result component**

```python
# frontend/components/result.py
import streamlit as st


def render_result(analysis: dict):
    st.markdown("### 分析结果")

    entities = analysis.get("entities", [])
    if entities:
        entity_names = [e["name"] for e in entities]
        st.markdown(f"**识别症状**: {'、'.join(entity_names)}")

    intent = analysis.get("intent", "")
    if intent:
        st.caption(f"分析意图: {intent}")

    st.markdown("---")
    st.markdown(analysis.get("health_advice", "暂无分析结果"))
```

- [ ] **Step 4: Implement alert component**

```python
# frontend/components/alert.py
import streamlit as st


def render_alert(severity: dict):
    level = severity.get("level", "low")
    emergency = severity.get("emergency_alert", False)

    if level == "critical" or emergency:
        st.markdown("""
        <div style="background:#d32f2f;color:white;padding:16px;border-radius:8px;margin:12px 0;">
            <h3 style="margin:0;color:white;">🚨 紧急提醒：请立即就医！</h3>
            <p style="margin:8px 0 0 0;font-size:14px;">您的症状需要紧急医疗关注，请立即前往最近医院急诊科或拨打120。</p>
        </div>
        """, unsafe_allow_html=True)
        st.error(f"严重度: {level.upper()} — {severity.get('reason', '')}")

    elif level == "high":
        st.warning(f"⚠️ 高风险 — {severity.get('reason', '')}，建议尽快就医。")
    elif level == "medium":
        st.info(f"中等风险 — {severity.get('reason', '')}，建议近期就诊。")
    else:
        st.success(f"低风险 — {severity.get('reason', '')}")

    st.caption("⚠️ 本建议仅供参考，不能替代专业医疗诊断。如有不适请及时就医。")
```

- [ ] **Step 5: Implement main Streamlit app**

```python
# frontend/app.py
import streamlit as st
from frontend.api_client import APIClient
from frontend.components.chat import render_chat_input
from frontend.components.result import render_result
from frontend.components.alert import render_alert


st.set_page_config(
    page_title="智能医疗问诊助手",
    page_icon="🏥",
    layout="wide",
)

st.title("🩺 智能医疗问诊助手")
st.caption("基于 AI 的智能症状分析系统 — 输入您的症状，获取个性化健康建议")

client = APIClient(base_url="http://localhost:8000")

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.header("📋 历史记录")
    for idx, item in enumerate(reversed(st.session_state.history[-10:])):
        with st.expander(f"{item['symptoms'][:20]}...", expanded=False):
            st.write(f"**严重度**: {item.get('severity', 'N/A')}")
            if st.button("查看详情", key=f"hist_{idx}"):
                st.session_state.last_result = item
                st.rerun()

symptoms, age, gender, medical_history, submitted = render_chat_input()

if submitted and symptoms.strip():
    with st.spinner("正在分析您的症状..."):
        try:
            result = client.consult(
                symptoms=symptoms,
                age=age,
                gender=gender,
                medical_history=[h for h in medical_history if h != "无"],
            )
            st.session_state.last_result = {
                "symptoms": symptoms[:100],
                "severity": result["severity"]["level"],
                "analysis": result["analysis"],
                "severity_detail": result["severity"],
            }
            st.session_state.history.append(st.session_state.last_result)
            st.rerun()
        except Exception as e:
            st.error(f"分析失败: {e}")

if st.session_state.last_result:
    severity_detail = st.session_state.last_result.get("severity_detail", {})
    render_alert(severity_detail)
    render_result(st.session_state.last_result.get("analysis", {}))
```

- [ ] **Step 6: Commit**

```bash
git add frontend/api_client.py frontend/components/chat.py frontend/components/result.py frontend/components/alert.py frontend/app.py
git commit -m "feat: add Streamlit frontend with chat input, result display, and emergency alerts"
```

---

### Task 13: Scripts & Final Wiring

**Files:**
- Create: `scripts/start.sh`
- Create: `scripts/ingest.sh`

- [ ] **Step 1: Create start script**

```bash
# scripts/start.sh
#!/bin/bash
set -e

echo "Starting Medical Consultant System..."
echo "======================================"

echo "[1/2] Starting FastAPI backend (port 8000)..."
cd "$(dirname "$0")/.."
PYTHONPATH=. uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

sleep 2

echo "[2/2] Starting Streamlit frontend (port 8501)..."
PYTHONPATH=. streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0 &
FRONTEND_PID=$!

echo ""
echo "Backend:  http://localhost:8000 (API docs: http://localhost:8000/docs)"
echo "Frontend: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop both services"

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" SIGINT SIGTERM
wait
```

```bash
# scripts/ingest.sh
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
```

```bash
chmod +x scripts/start.sh scripts/ingest.sh
```

- [ ] **Step 2: Commit**

```bash
git add scripts/start.sh scripts/ingest.sh
git commit -m "chore: add startup and ingestion scripts"
```

---

## 验证计划

完成所有 Task 后，按以下顺序验证：

1. **单元测试**: `python -m pytest tests/ -v` — 预期全部通过
2. **启动后端**: `PYTHONPATH=. uvicorn backend.main:app --port 8000` — 预期健康检查返回 OK
3. **API 测试**: `curl -X POST http://localhost:8000/api/consult -H 'Content-Type: application/json' -d '{"symptoms":"头痛发烧三天","age":30,"gender":"male"}'` — 预期返回分析结果 JSON
4. **启动前端**: `PYTHONPATH=. streamlit run frontend/app.py` — 预期浏览器可访问
5. **知识摄入**: 放置诊疗指南 PDF 到 `data/guidelines/`，运行 `./scripts/ingest.sh` — 预期输出摄入的 chunk 数量
