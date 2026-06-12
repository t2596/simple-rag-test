# RAG 本地知识库问答系统

基于 **本地 Embedding + 云端 LLM API** 的 RAG（检索增强生成）问答系统。

## 技术栈

- **Embedding**: BAAI/bge-small-zh-v1.5（本地运行，已通过 ModelScope 下载到本地）
- **向量数据库**: ChromaDB
- **LLM**: DeepSeek API（兼容所有 OpenAI 接口）
- **框架**: LangChain + FastAPI

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

> macOS 建议使用 Python 3.11+：`python3.11 -m venv venv && ./venv/bin/pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org`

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

### 4. 下载 Embedding 模型（如需）

默认模型 `BAAI/bge-small-zh-v1.5`（约 91MB）。国内用户推荐使用 ModelScope 下载：

```bash
./venv/bin/python -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', cache_dir='./model_cache')"
```

### 5. 构建索引

```bash
./venv/bin/python main.py index
```

### 6. 开始问答

```bash
# 交互式问答
./venv/bin/python main.py chat

# 单次查询
./venv/bin/python main.py query 你的问题

# 查看检索详情
./venv/bin/python main.py query 你的问题 -v
```

## API 服务

启动 FastAPI 服务，提供文档上传和问答接口：

```bash
./venv/bin/python api.py
```

启动后访问：
- **Web UI**: http://localhost:8000/ui
- **Swagger 文档**: http://localhost:8000/docs

### 启动命令速查

| 操作 | 命令 |
|------|------|
| 启动 API + UI | `./venv/bin/python api.py` |
| 构建索引 | `./venv/bin/python main.py index` |
| 交互式问答 | `./venv/bin/python main.py chat` |
| 单次查询 | `./venv/bin/python main.py query <问题>` |
| 下载模型（ModelScope） | `./venv/bin/python -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', cache_dir='./model_cache')"` |

> 如果端口 8000 被占用，可以修改 `api.py` 最后一行更换端口，或手动杀掉冲突进程：`lsof -ti :8000 | xargs kill -9`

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

## Web UI

项目内置了一个完整的 Web 聊天界面（`ui.html`），提供了：
- 聊天式问答
- 文件上传与删除
- 索引构建与状态查看
- 答案来源展示

启动 API 服务后，在浏览器中打开 **http://localhost:8000/ui** 即可使用。

> 如果端口不是 8000，改为对应的端口号即可。

## 项目结构

```
├── config.py              # 全局配置
├── main.py                # CLI 入口
├── api.py                 # FastAPI 接口服务
├── requirements.txt       # 依赖
├── ui.html                 # Web UI 前端页面
├── model_cache/            # Embedding 模型本地缓存
├── chroma_db/              # 向量数据库
├── venv/                   # Python 虚拟环境
├── .env.example           # API Key 配置模板
├── docs/                  # 文档目录
└── rag/
    ├── document_loader.py # 文档加载与分块
    └── rag_chain.py       # 向量存储与问答链
```
