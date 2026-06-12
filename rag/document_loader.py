"""文档加载与分块处理"""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    DirectoryLoader,
)

from config import DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP


class DocxLoader:
    """自定义 .docx 文件加载器"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Document]:
        from docx import Document as DocxDocument
        doc = DocxDocument(self.file_path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if not text.strip():
            return []
        return [Document(page_content=text, metadata={"source": Path(self.file_path).name})]


# 支持的文件格式及对应 Loader
LOADER_MAPPING = {
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".pdf": PyPDFLoader,
    ".docx": DocxLoader,
}


def load_single_file(file_path: Path) -> List[Document]:
    """加载单个文件"""
    suffix = file_path.suffix.lower()
    if suffix not in LOADER_MAPPING:
        print(f"  [跳过] 不支持的格式: {file_path.name}")
        return []

    loader_cls = LOADER_MAPPING[suffix]
    try:
        loader = loader_cls(str(file_path))
        docs = loader.load()
        # 添加来源元数据
        for doc in docs:
            doc.metadata["source"] = file_path.name
        print(f"  [加载] {file_path.name} -> {len(docs)} 页/段")
        return docs
    except Exception as e:
        print(f"  [错误] {file_path.name}: {e}")
        return []


def load_documents(docs_dir: Path = None) -> List[Document]:
    """加载目录下所有支持的文件"""
    docs_dir = docs_dir or DOCS_DIR
    if not docs_dir.exists():
        print(f"文档目录不存在: {docs_dir}")
        return []

    all_docs = []
    files = [f for f in docs_dir.iterdir() if f.is_file()]
    print(f"扫描文档目录: {docs_dir} (找到 {len(files)} 个文件)")

    for file_path in files:
        all_docs.extend(load_single_file(file_path))

    print(f"共加载 {len(all_docs)} 个文档段")
    return all_docs


def split_documents(docs: List[Document]) -> List[Document]:
    """将文档分块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"文档分块完成: {len(docs)} 段 -> {len(chunks)} 块")
    return chunks
