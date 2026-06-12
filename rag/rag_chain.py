"""RAG 核心：向量存储 + 检索问答链"""
from typing import List, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    TOP_K,
    LLM_API_KEY,
    LLM_API_BASE,
    LLM_MODEL,
    LLM_TEMPERATURE,
)


# RAG 系统提示词
RAG_PROMPT_TEMPLATE = """你是一个基于知识库的问答助手。请根据以下检索到的上下文来回答用户的问题。
如果上下文中没有相关信息，请明确告知用户你无法从已有资料中找到答案，不要编造信息。

检索到的上下文：
{context}

用户问题：{question}

请用中文回答："""


def get_embeddings() -> HuggingFaceEmbeddings:
    """获取本地 Embedding 模型（首次运行会自动下载）"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # 有 GPU 可改为 "cuda"
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm() -> ChatOpenAI:
    """获取云端 LLM（兼容 OpenAI 接口）"""
    return ChatOpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_API_BASE,
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
    )


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """将文档块向量化并存入 ChromaDB"""
    print(f"正在向量化 {len(chunks)} 个文档块（首次运行需下载 Embedding 模型）...")
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"向量库已保存到: {CHROMA_DIR}")
    return vectorstore


def load_vectorstore() -> Optional[Chroma]:
    """加载已有的向量库"""
    if not CHROMA_DIR.exists():
        print(f"向量库不存在: {CHROMA_DIR}，请先构建索引")
        return None
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    count = vectorstore._collection.count()
    print(f"已加载向量库: {CHROMA_DIR}（{count} 条向量）")
    return vectorstore


def format_docs(docs: List[Document]) -> str:
    """将检索到的文档格式化为上下文字符串"""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知")
        formatted.append(f"[{i}] (来源: {source})\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore: Chroma):
    """构建 RAG 问答链"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


def query(vectorstore: Chroma, question: str) -> dict:
    """执行 RAG 查询，返回答案和参考来源"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # 先检索
    relevant_docs = retriever.invoke(question)
    context = format_docs(relevant_docs)

    # 再生成
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"context": context, "question": question})

    # 收集来源
    sources = list({doc.metadata.get("source", "未知") for doc in relevant_docs})

    return {
        "answer": answer,
        "sources": sources,
        "relevant_chunks": [
            {"content": doc.page_content, "source": doc.metadata.get("source", "")}
            for doc in relevant_docs
        ],
    }
