"""RAG API 接口服务"""
import sys
import shutil
from pathlib import Path
from typing import Optional

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DOCS_DIR, CHROMA_DIR, LLM_MODEL, LLM_API_BASE, EMBEDDING_MODEL, TOP_K
from rag.document_loader import load_documents, split_documents, LOADER_MAPPING
from rag.rag_chain import build_vectorstore, load_vectorstore, query

app = FastAPI(title="RAG 知识库 API", version="1.0.0")

# 允许跨域（方便前端调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 缓存向量库实例
_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


def invalidate_vectorstore():
    global _vectorstore
    _vectorstore = None


# ─── 数据模型 ───────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    relevant_chunks: list[dict]


# ─── 文档管理 ───────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "RAG 知识库 API",
        "supported_formats": list(LOADER_MAPPING.keys()),
        "docs_dir": str(DOCS_DIR),
    }


@app.get("/docs", summary="列出所有已上传的文档")
def list_docs():
    if not DOCS_DIR.exists():
        return {"files": []}

    files = []
    for f in sorted(DOCS_DIR.iterdir()):
        if f.is_file():
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "suffix": f.suffix,
                "supported": f.suffix.lower() in LOADER_MAPPING,
            })
    return {"count": len(files), "files": files}


@app.post("/upload", summary="上传文档")
async def upload_file(file: UploadFile = File(...)):
    """上传文档到知识库（支持 .txt .md .pdf）"""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in LOADER_MAPPING:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {suffix}，支持: {list(LOADER_MAPPING.keys())}",
        )

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = DOCS_DIR / file.filename

    # 保存文件
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    # 使缓存失效，需重新索引
    invalidate_vectorstore()

    return {
        "message": f"文件 {file.filename} 上传成功",
        "path": str(save_path),
        "size": len(content),
        "hint": "请调用 POST /index 构建索引后才能查询",
    }


@app.post("/upload/batch", summary="批量上传文档")
async def upload_batch(files: list[UploadFile] = File(...)):
    """批量上传多个文档"""
    results = []
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in LOADER_MAPPING:
            results.append({"file": file.filename, "status": "skipped", "reason": f"不支持的格式: {suffix}"})
            continue

        save_path = DOCS_DIR / file.filename
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)
        results.append({"file": file.filename, "status": "ok", "size": len(content)})

    invalidate_vectorstore()
    return {"uploaded": len([r for r in results if r["status"] == "ok"]), "results": results}


@app.delete("/docs/{filename}", summary="删除文档")
def delete_doc(filename: str):
    file_path = DOCS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"文件不存在: {filename}")

    file_path.unlink()
    invalidate_vectorstore()
    return {"message": f"已删除: {filename}", "hint": "请调用 POST /index 重建索引"}


# ─── 索引与查询 ──────────────────────────────────────

@app.post("/index", summary="构建/重建向量索引")
def build_index():
    """扫描 docs/ 目录，构建向量索引（首次运行需下载 Embedding 模型）"""
    docs = load_documents()
    if not docs:
        raise HTTPException(status_code=400, detail="docs/ 目录下没有找到可处理的文档")

    chunks = split_documents(docs)
    build_vectorstore(chunks)
    invalidate_vectorstore()

    return {
        "message": "索引构建完成",
        "chunks": len(chunks),
        "db_path": str(CHROMA_DIR),
    }


@app.get("/index/status", summary="查看索引状态")
def index_status():
    if not CHROMA_DIR.exists():
        return {"indexed": False, "message": "尚未构建索引"}

    try:
        vs = load_vectorstore()
        count = vs._collection.count() if vs else 0
        return {"indexed": True, "vectors": count, "db_path": str(CHROMA_DIR)}
    except Exception:
        return {"indexed": False, "message": "索引加载失败，请重建"}


@app.post("/query", summary="问答查询", response_model=QueryResponse)
def query_knowledge_base(req: QueryRequest):
    """基于知识库的 RAG 问答"""
    vs = get_vectorstore()
    if not vs:
        raise HTTPException(status_code=400, detail="向量库未构建，请先调用 POST /index")

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    result = query(vs, req.question)
    return result



# ─── 前端静态页面 ──────────────────────────────────

from fastapi.responses import HTMLResponse

@app.get("/ui", include_in_schema=False)
def ui_page():
    ui_path = Path(__file__).parent / "ui.html"
    if ui_path.exists():
        return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))
    return HTMLResponse(status_code=404, content="UI not found")


# ─── 启动入口 ────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("🚀 RAG API 服务启动")
    print(f"   Embedding: {EMBEDDING_MODEL} (本地)")
    print(f"   LLM: {LLM_MODEL} @ {LLM_API_BASE}")
    print(f"   文档目录: {DOCS_DIR}")
    print(f"   接口文档: http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)

