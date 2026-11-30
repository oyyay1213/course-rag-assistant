# CourseRAG：课程资料RAG智能问答系统

基于开源项目 [Langchain-Chatchat](https://github.com/chatchat-space/Langchain-Chatchat) 架构思想的**独立二次开发实现**，面向课程资料（讲义/笔记/PDF）的检索增强生成（RAG）问答系统。

> 作者：曹江涛（北方工业大学·计算机技术硕士在读）
> 定位：个人学习与研究项目，持续开发中。

## 项目背景

通用大模型直接回答课程问题时存在两个痛点：**幻觉**（编造教材中不存在的结论）与**不可溯源**（无法定位到具体章节）。本项目参考Langchain-Chatchat的本地知识库问答架构，针对课程资料场景做了轻量化重写与功能改进，代码为独立实现，未复制原项目源码（见[开源致谢](#开源致谢与许可)）。

## 核心特性

| 特性 | 说明 |
| --- | --- |
| 混合检索 | FAISS向量召回 + BM25关键词召回（jieba中文分词），RRF融合排序 |
| 课程/章节元数据 | 按`课程/章节文件`目录组织知识库，分块携带课程与章节信息 |
| 可选重排 | BGE Reranker（`bge-reranker-v2-m3`）交叉编码器精排，配置开关 |
| 来源引用 | 回答中以`[编号]`标注引用，返回课程·章节·原文片段 |
| 低相关拒答 | 向量相似度与关键词命中双阈值判断，资料不足时明确拒答，抑制幻觉 |
| 多轮问题改写 | 结合对话历史把指代性追问改写为独立检索问题，改写失败自动降级 |
| OpenAI兼容接入 | LLM与Embedding均走OpenAI兼容接口，支持SiliconFlow/DashScope/Ollama等 |
| YAML配置 | 模型、分块、检索、重排、拒答阈值全部配置化，环境变量可覆盖 |
| 双端交付 | FastAPI后端（上传/问答/健康检查）+ Streamlit聊天界面 |
| 检索评测 | 分块大小×Top-K网格对比Hit@K与MRR，内置样例QA集，离线可跑 |
| 容器化 | Dockerfile + docker-compose一键起API与UI |

## 系统架构

```
文档(.md/.txt/.pdf)
   │  解析 + 课程/章节元数据
   ▼
RecursiveCharacterTextSplitter 分块
   │
   ├── Embedding(OpenAI兼容API) ──► FAISS 向量索引
   └── jieba 分词 ──────────────► BM25 索引
                                      │
用户问题 ──► 多轮改写(LLM) ──► 混合检索 ──► RRF融合 ──► [可选]BGE重排
                                                        │
                                              低相关？──► 拒答
                                                        │
                                     上下文+引用约束Prompt ──► LLM生成
                                                        │
                                              回答 + 来源列表
```

## 快速开始

### 1. 安装

```bash
git clone https://github.com/<your-name>/course-rag-assistant.git
cd course-rag-assistant
python -m venv .venv
.venv\Scripts\activate        # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置模型接口

```bash
copy .env.example .env        # Linux/macOS 用 cp
```

编辑`.env`填入任意OpenAI兼容服务的Key（SiliconFlow的BGE系列有免费额度；本地Ollama无需真实Key）。环境变量`OPENAI_API_KEY`/`OPENAI_BASE_URL`/`LLM_MODEL`/`EMBEDDING_MODEL`会覆盖`config/config.yaml`。

### 3. 构建知识库

```bash
# 使用仓库自带的计算机网络/操作系统样例讲义
python scripts/ingest.py --docs data/sample_docs

# 无API环境仅体验流程（哈希向量，无语义能力，不建议正式使用）
python scripts/ingest.py --docs data/sample_docs --offline
```

自己的资料按`data/knowledge/<课程名>/<章节>.md|.txt|.pdf`放置后，把`--docs`指向`data/knowledge`即可。

### 4. 启动服务

```bash
# FastAPI 后端（http://localhost:8000/docs 查看交互式API文档）
uvicorn app.api:app --host 0.0.0.0 --port 8000

# Streamlit 聊天界面（http://localhost:8501）
streamlit run app/ui.py
```

### 5. Docker部署

```bash
docker compose up -d --build
```

## API一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 服务与索引状态 |
| POST | `/kb/upload` | multipart上传文档（`file`+`course`），自动重建索引 |
| POST | `/ask` | 问答，入参`question`与`history`，返回回答、改写后问题、拒答标记与来源 |

问答示例：

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "常见的页面置换算法有哪些？", "history": []}'
```

返回的`sources`包含每条引用的课程、章节、文件路径、原文片段与各路检索得分，便于前端展示与调试。

## 检索评测

内置10条样例QA（`evaluation/qa_sample.json`），对比不同分块大小与Top-K下的检索质量：

```bash
python evaluation/evaluate.py --mode bm25                      # 完全离线
python evaluation/evaluate.py --mode hybrid --embeddings hashing  # 离线混合检索
python evaluation/evaluate.py --mode hybrid --embeddings api      # 真实Embedding
```

输出Hit@K与MRR指标表格，结果写入`evaluation/results.json`。接入真实Embedding后可用同一脚本量化对比改进前后的效果。

## 测试

```bash
pip install -r requirements-dev.txt
pytest
```

测试全部离线运行（确定性哈希向量+LLM替身），覆盖：文档分块与元数据、RRF融合排序、FAISS持久化、混合检索命中、拒答逻辑、多轮改写与降级。

## 配置说明

核心配置见`config/config.yaml`：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `chunking.chunk_size` | 512 | 分块字符数 |
| `chunking.chunk_overlap` | 80 | 相邻块重叠 |
| `retrieval.vector_top_k` / `bm25_top_k` | 8/8 | 两路召回条数 |
| `retrieval.rrf_k` | 60 | RRF平滑系数 |
| `retrieval.final_top_k` | 4 | 送入LLM的条数 |
| `retrieval.min_similarity` | 0.30 | 拒答向量相似度阈值 |
| `rerank.enabled` | false | BGE重排开关 |
| `rewrite.enabled` | true | 多轮问题改写开关 |

启用重排需额外安装：`pip install FlagEmbedding`（依赖PyTorch，体积较大，故不放入默认依赖）。

## 项目结构

```
course-rag-assistant/
├── app/
│   ├── settings.py      # YAML配置加载与环境变量覆盖
│   ├── ingestion.py     # 文档解析、课程/章节元数据、分块
│   ├── embeddings.py    # OpenAI兼容Embedding + 离线哈希向量
│   ├── vector_store.py  # FAISS索引构建/检索/持久化
│   ├── bm25_store.py    # BM25关键词检索（jieba分词）
│   ├── fusion.py        # RRF多路融合
│   ├── reranker.py      # 可选BGE重排
│   ├── rewrite.py       # 多轮问题改写
│   ├── generator.py     # 引用约束Prompt与LLM生成
│   ├── pipeline.py      # RAG主流程与拒答判断
│   ├── indexing.py      # 索引构建
│   ├── api.py           # FastAPI服务
│   └── ui.py            # Streamlit界面
├── config/config.yaml
├── scripts/ingest.py
├── evaluation/          # 评测脚本与样例QA
├── data/sample_docs/    # 样例课程讲义
├── tests/               # 离线单元测试
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

## 开发路线

- [x] 混合检索（BM25+向量）与RRF融合
- [x] 来源引用与低相关拒答
- [x] 多轮问题改写
- [x] 可选BGE重排
- [x] 检索评测脚本（Hit@K/MRR）
- [ ] 流式输出（SSE）
- [ ] 增量索引（避免全量重建）
- [ ] 表格型PDF解析增强
- [ ] 基于真实Embedding的完整评测报告

## 开源致谢与许可

本项目架构设计参考了 [Langchain-Chatchat](https://github.com/chatchat-space/Langchain-Chatchat)（Apache-2.0）：RAG流程组织、混合检索思路、OpenAI兼容模型接入与YAML配置化设计均受其启发。**本项目代码为独立实现，未复制其源码**，详见`NOTICE`。

本项目以 [Apache License 2.0](LICENSE) 开源。
