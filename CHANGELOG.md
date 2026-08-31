# Changelog

## [2026-06-03] - 技术实现文档
- 类型: docs
- 描述: 为项目所有技术点编写完整实现文档，涵盖整体架构、LangGraph编排、Agent状态管理、工具系统、LLM适配层、RAG摄入流水线、文档分割器、混合检索、Embedding API、知识图谱连接器、严重度检测、多轮对话、API层、前端UI、配置管理、测试策略共16个技术领域。
- 影响: docs/technical-implementation.md (新)

## [2026-05-31] - 知识库摄入完成 & 检索修复
- 类型: feat
- 描述: 3本医学教材（实用内科学上下册+外科学）摄入 ChromaDB，共 24,637 chunks。修复摄入脚本实际写入 ChromaDB 的问题，添加批量添加、文本截断、413重试机制。修复 HybridRetriever 使用 embed_query 替代 query_texts 解决维度不匹配。
- 影响: backend/rag/ingestion.py, backend/rag/retriever.py, tests/test_rag_retriever.py

## [2026-05-31] - 多轮对话支持
- 类型: feat
- 描述: 添加多轮对话能力。新增 SessionStore 管理会话历史，Agent 综合分析时注入对话上下文，Streamlit 前端改为 Chat UI 支持连续追问。
- 影响: backend/api/session_store.py (新), backend/api/consult.py, backend/agent/graph.py, frontend/app.py, frontend/api_client.py

## [2026-05-31] - 加载 .env 文件
- 类型: fix
- 描述: 添加 python-dotenv 在 config.py 中自动加载 .env 文件，解决用户配置在 .env 中不生效的问题。
- 影响: backend/config.py

## [2026-05-31] - APIEmbeddingFunction 兼容 ChromaDB 0.5.x
- 类型: fix
- 描述: 添加 embed_query/embed_documents 方法以兼容 ChromaDB 0.5.x 的新 EmbeddingFunction 接口。同时修正 __call__ 参数名 texts→input。
- 影响: backend/rag/retriever.py

## [2026-05-31] - Embedding API 支持
- 类型: feat
- 描述: 支持通过 API 方式调用 BGE-M3 Embedding（SiliconFlow 等），不再强制下载本地模型。新增 .env-example 说明所有需要的 API Key。
- 影响: backend/config.py, backend/rag/retriever.py, .env-example

## [2026-05-31] - 项目初始化
- 类型: feat
- 描述: 基于 LangGraph + Agentic RAG 的智能医疗问诊系统初始实现。包含 FastAPI 后端、Streamlit 前端、DeepSeek/Ollama LLM 适配、ChromaDB 向量检索、Neo4j CMeKG 知识图谱、规则+LLM 双重严重度检测。
- 影响: 全部文件
