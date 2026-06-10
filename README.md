# RAG 本地知识库问答系统

基于 **本地 Embedding + 云端 LLM API** 的 RAG（检索增强生成）问答系统。

## 技术栈

- **Embedding**: BAAI/bge-large-zh-v1.5（本地运行）
- **向量数据库**: ChromaDB
- **LLM**: DeepSeek API（兼容所有 OpenAI 接口）
- **框架**: LangChain + FastAPI

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

复制 `.env.example` 为 `.env`，填入你的 LLM API Key：

```bash
cp .env.example .env
```

编辑 `.env`：

```
LLM_API_KEY=sk-your-api-key
LLM_API_BASE=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

### 3. 添加文档

将 `.txt`、`.md`、`.pdf`、`.docx` 文件放入 `docs/` 目录。

### 4. 构建索引

```bash
python main.py index
```

### 5. 开始问答

```bash
# 交互式问答
python main.py chat

# 单次查询
python main.py query 你的问题

# 查看检索详情
python main.py query 你的问题 -v
```

## API 服务

启动 FastAPI 服务，提供文档上传和问答接口：

```bash
python api.py
```

启动后访问 http://localhost:8000/docs 查看 Swagger 交互文档。

### 接口列表

| 方法 | 路径 | 功能 |
|------|------|------|
| `GET` | `/` | 服务信息 |
| `GET` | `/docs` | 列出已上传文档 |
| `POST` | `/upload` | 上传文档 |
| `POST` | `/upload/batch` | 批量上传 |
| `DELETE` | `/docs/{filename}` | 删除文档 |
| `POST` | `/index` | 构建向量索引 |
| `GET` | `/index/status` | 索引状态 |
| `POST` | `/query` | RAG 问答 |

## 项目结构

```
├── config.py              # 全局配置
├── main.py                # CLI 入口
├── api.py                 # FastAPI 接口服务
├── requirements.txt       # 依赖
├── .env.example           # API Key 配置模板
├── docs/                  # 文档目录
└── rag/
    ├── document_loader.py # 文档加载与分块
    └── rag_chain.py       # 向量存储与问答链
```
