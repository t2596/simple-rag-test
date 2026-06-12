"""RAG 项目配置"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 项目路径
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Embedding 模型（本地运行）
EMBEDDING_MODEL = "/Users/wod/Desktop/Ai-pro/simple-rag-test/model_cache/BAAI/bge-small-zh-v1.5"  # 轻量版（本地路径，通过 ModelScope 下载），CPU 也很快
# EMBEDDING_MODEL = "/Users/wod/Desktop/Ai-pro/simple-rag-test/model_cache/BAAI/bge-small-zh-v1.5"  # 轻量版（本地路径，通过 ModelScope 下载），CPU 也很快

# 文档分块参数
CHUNK_SIZE = 500        # 每块最大字符数
CHUNK_OVERLAP = 50      # 块之间重叠字符数

# 检索参数
TOP_K = 5               # 返回最相关的文档块数量

# LLM 配置（从 .env 读取）
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_TEMPERATURE = 0.0   # RAG 场景建议低温度，回答更准确
