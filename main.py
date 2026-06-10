"""RAG 问答系统 - 主入口"""
import sys
import argparse
from pathlib import Path

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent))

from rag.document_loader import load_documents, split_documents
from rag.rag_chain import build_vectorstore, load_vectorstore, query
from config import LLM_MODEL, LLM_API_BASE, EMBEDDING_MODEL


def cmd_index(args):
    """构建/重建向量索引"""
    print("=" * 50)
    print("📚 构建向量索引")
    print("=" * 50)
    print(f"Embedding 模型: {EMBEDDING_MODEL} (本地)")
    print(f"文档目录: {args.docs or 'docs/'}")

    docs_dir = Path(args.docs) if args.docs else None
    docs = load_documents(docs_dir)
    if not docs:
        print("未找到任何文档，请将 .txt/.md/.pdf 文件放入 docs/ 目录")
        return

    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("✅ 索引构建完成！")


def cmd_query(args):
    """单次查询"""
    vectorstore = load_vectorstore()
    if not vectorstore:
        return

    question = " ".join(args.question)
    if not question.strip():
        print("请输入问题")
        return

    print(f"\n🔍 问题: {question}")
    print(f"🤖 LLM: {LLM_MODEL} @ {LLM_API_BASE}")
    print("-" * 50)

    result = query(vectorstore, question)

    print(f"\n💡 回答:\n{result['answer']}")
    print(f"\n📖 参考来源: {', '.join(result['sources'])}")

    if args.verbose:
        print("\n📄 检索到的文档块:")
        for i, chunk in enumerate(result["relevant_chunks"], 1):
            print(f"\n  [{i}] {chunk['source']}")
            print(f"      {chunk['content'][:200]}...")


def cmd_chat(args):
    """交互式问答模式"""
    vectorstore = load_vectorstore()
    if not vectorstore:
        return

    print("=" * 50)
    print("🤖 RAG 交互式问答")
    print(f"   LLM: {LLM_MODEL}")
    print(f"   输入 'quit' 或 'q' 退出")
    print(f"   输入 'sources' 查看上次检索来源")
    print("=" * 50)

    last_result = None
    while True:
        try:
            question = input("\n❓ 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "q", "exit"):
            print("再见！")
            break
        if question.lower() == "sources" and last_result:
            print(f"\n📖 参考来源: {', '.join(last_result['sources'])}")
            for i, chunk in enumerate(last_result["relevant_chunks"], 1):
                print(f"\n  [{i}] {chunk['source']}")
                print(f"      {chunk['content'][:300]}")
            continue

        print("⏳ 正在检索并生成回答...")
        last_result = query(vectorstore, question)
        print(f"\n💡 {last_result['answer']}")


def main():
    parser = argparse.ArgumentParser(description="RAG 本地知识库问答系统")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # index 命令
    p_index = subparsers.add_parser("index", help="构建向量索引")
    p_index.add_argument("--docs", type=str, help="文档目录路径（默认 docs/）")

    # query 命令
    p_query = subparsers.add_parser("query", help="单次查询")
    p_query.add_argument("question", nargs="+", help="问题内容")
    p_query.add_argument("-v", "--verbose", action="store_true", help="显示检索到的文档块")

    # chat 命令
    p_chat = subparsers.add_parser("chat", help="交互式问答")

    args = parser.parse_args()

    if args.command == "index":
        cmd_index(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "chat":
        cmd_chat(args)
    else:
        parser.print_help()
        print("\n快速开始:")
        print("  1. 将文档放入 docs/ 目录")
        print("  2. 复制 .env.example 为 .env 并填写 API Key")
        print("  3. python main.py index          # 构建索引")
        print("  4. python main.py chat           # 交互式问答")
        print("  5. python main.py query 你的问题  # 单次查询")


if __name__ == "__main__":
    main()
