# 智能医疗问诊助手 — 设计规格书

**日期**: 2026-05-30
**状态**: 已确认

## 1. 项目概述

基于 LangGraph 的智能问诊系统，用户通过自然语言描述症状，系统进行智能化症状分析并输出个性化健康建议和就医指导。使用 Agentic RAG 技术检索诊疗指南和 CMeKG 知识图谱，在 Ollama 平台运行的微调医疗 LLM 作为备用通道。

## 2. 技术选型

| 决策项 | 选择 | 说明 |
|--------|------|------|
| 用户交互 | Web 全栈 (FastAPI + Streamlit) | 双进程架构，核心引擎与 UI 解耦 |
| RAG 方案 | Agentic RAG | Agent 自主规划检索策略，多步迭代 |
| 知识源 | 诊疗指南 PDF + CMeKG 知识图谱 | 向量检索 + 图谱查询双通道 |
| 主力 LLM | DeepSeek API (deepseek-chat) | 强推理能力，支持 function calling |
| 备用 LLM | Ollama 本地 Qwen 1.6B (医患对话微调) | 可替换通道，适配器模式一键切换 |
| 文档切块 | Parent Document Retriever | Section 层级切分，小chunk检索+父文档上下文 |
| 严重度检测 | 规则引擎 + LLM 双重判断 | 安全优先，取更高级别 |
| 前端 | Streamlit | Python 全栈，快速原型 |

## 3. 系统架构

### 3.1 架构图 (文字描述)

```
Streamlit (8501) ← HTTP → FastAPI (8000)
                              ├── LangGraph Agent (编排中枢)
                              ├── RAG Engine (向量+图谱)
                              ├── LLM Adapter (DeepSeek/Ollama)
                              └── Severity Detector (规则+LLM)

外部依赖: DeepSeek API | Ollama | ChromaDB | Neo4j (CMeKG)
```

### 3.2 数据流 (一次问诊)

1. 用户在 Streamlit 输入症状
2. Streamlit → POST /api/consult (症状 + 年龄性别病史)
3. LangGraph Agent 启动: analyze_symptoms (实体抽取 + 意图理解)
4. 并行检索: search_guidelines (向量) + query_cmekg (图谱)
5. check_severity: 基于检索到的医学知识进行严重度检测
6. synthesize: 综合所有信息 → LLM 生成个性化回答
7. JSON 响应返回 Streamlit
8. 渲染结果 + 紧急警报横幅 (如触发)

## 4. LangGraph Agent 设计

### 4.1 StateGraph 流程

```
START → Phase1: analyze_symptoms → Phase2: [search_guidelines | query_cmekg] (并行)
     → Phase3: check_severity → Phase4: synthesize → END
```

### 4.2 AgentState

```python
class AgentState(TypedDict):
    messages: List[BaseMessage]
    symptoms: str                    # 用户原始症状描述
    intent: str                      # 分析意图
    entities: List[Dict]             # 医学实体

    guidelines_docs: List[str]       # 诊疗指南检索结果
    cmekg_subgraph: Dict             # 知识图谱查询结果

    severity_level: str              # low | medium | high | critical
    severity_reason: str
    need_emergency_alert: bool

    final_response: str
```

### 4.3 工具定义

| 工具 | 功能 | 输入 | 输出 |
|------|------|------|------|
| search_guidelines | 向量检索诊疗指南 | query + top_k | List[Document] |
| query_cmekg | 查询知识图谱症状-疾病-药物关联 | symptoms: List[str] | subgraph: Dict |
| check_severity | 规则+LLM双重检测 | symptoms + entities + RAG知识 | level + reason + alert |

### 4.4 Router 路由逻辑

- 总是调用 search_guidelines (症状分析必查指南)
- 有医学实体时调用 query_cmekg (实体链接+子图遍历)
- 知识检索完成后调用 check_severity (需要RAG知识上下文)
- 最后 synthesize 综合所有信息生成回答

## 5. RAG 检索引擎

### 5.1 通道A: 诊疗指南向量检索

- **摄入流水线**: PDF → PyMuPDF解析 → MedicalSectionSplitter → Parent Document Chunking → BGE-M3 Embedding → ChromaDB
- **切块策略**: Parent Document Retriever
  - Section 层级切分: 解析文档 Heading 结构，按最小完整语义单元切分
  - 子chunk (~200 tokens): 存入向量库用于检索匹配，句子级 overlap
  - 父文档 (完整 Section): 作为 LLM 上下文，保证药物-禁忌症等关联信息完整性
  - Metadata 增强: 章节路径 + 提取的药品名 + 疾病名
- **检索**: 同 Embedding 模型编码 query → 向量相似度 top_k=5 → 返回父文档

### 5.2 通道B: CMeKG 知识图谱查询

- **部署**: Docker Neo4j:5 → 导入 CMeKG 三元组 → 在 Symptom/Disease/Drug.name 上建索引
- **查询**: 医学实体 → Cypher 2跳邻居遍历 → 返回关联子图 (疾病-症状-药物-检查)
- **CMeKG 数据获取**: cmekg.pcl.ac.cn

### 5.3 检索合并

HybridRetriever.retrieve() 合并两个通道结果，去重排序后返回给 Agent。

## 6. LLM 服务适配层

### 6.1 适配器模式

```
LLMService (抽象基类)
  ├── DeepSeekService (主力: deepseek-chat, 支持 tool_calls)
  └── OllamaService (备用: qwen-medical:1.6b, 支持 tool_calls)
```

### 6.2 切换方式

```python
LLM_PROVIDER = "deepseek"  # 改为 "ollama" 即切换
```

### 6.3 两阶段调用策略

- **Tool Planning**: 只用 DeepSeek (小模型 function calling 不够可靠)
- **Response Gen**: DeepSeek / Ollama 均可 (context 较大但推理链固定)

### 6.4 接口兼容

DeepSeek 和 Ollama 都兼容 OpenAI chat/completions 格式，底层共用同一套 SDK。

## 7. 严重度检测

### 7.1 双通道 + 合并

- **通道1: 规则引擎** — 高危关键词、危险组合模式、生命体征阈值，毫秒级
- **通道2: LLM 分析** — 综合症状 + RAG 知识推理，识别隐式危险信号
- **合并策略**: 安全优先，规则 immediate 信号不可被 LLM 降级，争议时取更高级别

### 7.2 等级定义

| 等级 | 含义 | 动作 |
|------|------|------|
| critical | 危及生命 | 红色横幅 + 提示立即拨打120 |
| high | 高风险 | 橙色警告 + 建议尽快就医 |
| medium | 中等风险 | 黄色提示 + 建议近期就诊 |
| low | 低风险 | 绿色 + 健康建议 |

## 8. API 设计

### 8.1 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | /api/consult | 问诊主接口 |
| GET | /api/health | 健康检查 |
| GET | /api/history | 历史记录 (内存) |

### 8.2 核心 Schema

**Request**:
```json
{"symptoms": "头痛发烧三天", "age": 35, "gender": "male",
 "medical_history": ["高血压"], "session_id": "abc123"}
```

**Response**:
```json
{"session_id": "abc123",
 "analysis": {"entities": [...], "possible_conditions": [...],
              "health_advice": "...", "medical_guidance": "..."},
 "severity": {"level": "medium", "reason": "...", "emergency_alert": false},
 "sources": [{"type": "guideline", "ref": "..."}, {"type": "cmekg", "ref": "..."}]}
```

### 8.3 流式 (可选)

POST /api/consult/stream — SSE 流式返回 Agent 各阶段进度。

## 9. Streamlit 前端

### 9.1 组件

| 组件 | 文件 | 功能 |
|------|------|------|
| 对话输入 | frontend/components/chat.py | 症状输入 + 年龄性别病史 + 发送 |
| 结果展示 | frontend/components/result.py | 疾病分析 + 建议 + 来源引用 |
| 紧急警报 | frontend/components/alert.py | 红色横幅 + 就医建议 + 免责声明 |
| 历史侧栏 | frontend/app.py (sidebar) | st.sidebar 展示历史，点击查看详情 |

### 9.2 布局

顶部标题栏 → 左侧历史侧栏 → 中央对话区 → 底部输入框 → 紧急警报横幅 (条件触发)

## 10. 项目目录结构

```
medical_consualtant/
├── backend/
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 全局配置
│   ├── api/consult.py       # /api/consult 问诊接口
│   ├── agent/
│   │   ├── graph.py         # StateGraph 定义
│   │   ├── state.py         # AgentState
│   │   └── tools.py         # 工具定义
│   ├── rag/
│   │   ├── retriever.py     # HybridRetriever
│   │   ├── ingestion.py     # PDF摄入+ParentDoc分割
│   │   └── kg_connector.py  # Neo4j CMeKG 查询
│   ├── llm/
│   │   ├── base.py          # LLMService 抽象基类
│   │   ├── deepseek.py      # DeepSeek 实现
│   │   └── ollama.py        # Ollama 实现
│   └── severity/
│       ├── rules.py         # 规则引擎
│       └── detector.py      # 综合检测器
├── frontend/
│   ├── app.py               # Streamlit 主入口
│   ├── api_client.py        # FastAPI 调用封装
│   └── components/
│       ├── chat.py
│       ├── result.py
│       └── alert.py
├── data/
│   ├── guidelines/          # 诊疗指南 PDF
│   ├── vector_store/        # ChromaDB 持久化
│   └── cmekg/               # CMeKG 导入脚本
├── scripts/
│   ├── start.sh             # 一键启动
│   └── ingest.sh            # 知识摄入
├── requirements.txt
└── README.md
```

## 11. 免责声明

系统所有输出仅供参考，不能替代专业医疗诊断。对于 critical 级别症状，系统会强制显示"请立即就医"提示和免责声明。
