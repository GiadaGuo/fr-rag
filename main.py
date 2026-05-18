"""
财报分析 RAG 系统主程序
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv

from config import RAGConfig, DEFAULT_CONFIG
from rag_modules import (
    FinancialReportDataPreparation,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class FinancialRAGSystem:
    """财报分析 RAG 系统"""

    def __init__(self, config: RAGConfig = None):
        self.config = config or DEFAULT_CONFIG

        if not Path(self.config.pdf_path).exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.config.pdf_path}")
        if not os.getenv("MOONSHOT_API_KEY"):
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量")

        self.data_module: FinancialReportDataPreparation = None
        self.index_module: IndexConstructionModule = None
        self.retrieval_module: RetrievalOptimizationModule = None
        self.generation_module: GenerationIntegrationModule = None

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def initialize_system(self):
        """初始化所有模块"""
        print("正在初始化财报 RAG 系统...")

        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_path_for_strategy(),
        )

        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        # data_module 需要 embeddings（semantic 策略），延迟到 build_knowledge_base 时初始化
        print("系统初始化完成")

    # ------------------------------------------------------------------
    # 构建知识库
    # ------------------------------------------------------------------

    def build_knowledge_base(self):
        """解析 PDF、分块、构建向量索引"""
        print(f"\n构建知识库 [策略={self.config.chunk_strategy}, "
              f"chunk_size={self.config.chunk_size}]...")

        # 初始化数据准备模块（semantic 策略需要 embeddings）
        embeddings = self.index_module.embeddings if self.config.chunk_strategy == "semantic" else None
        self.data_module = FinancialReportDataPreparation(
            pdf_path=self.config.pdf_path,
            chunk_strategy=self.config.chunk_strategy,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            embeddings=embeddings,
        )

        # 尝试加载已保存的索引
        index_path = self.config.index_path_for_strategy()
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("加载已有向量索引...")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
        else:
            print("构建新向量索引...")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        stats = self.data_module.get_statistics()
        print(f"\n知识库统计:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        print("知识库构建完成\n")

    # ------------------------------------------------------------------
    # 问答
    # ------------------------------------------------------------------

    def ask_question(self, question: str, stream: bool = False):
        """问答入口"""
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先调用 build_knowledge_base()")

        print(f"\n问题: {question}")

        # 查询重写
        rewritten = self.generation_module.query_rewrite(question)

        # 检索
        print("检索相关段落...")
        chunks = self.retrieval_module.hybrid_search(rewritten, top_k=self.config.top_k)

        if not chunks:
            return "未在年报中找到相关内容，请换一种提问方式。"

        # 父子模式：用父文档作为上下文
        context_docs = self.data_module.get_parent_documents(chunks)
        page_info = [str(c.metadata.get("page", "?")) for c in chunks]
        print(f"找到 {len(chunks)} 个相关片段（页码: {', '.join(page_info)}）")

        # 生成回答
        if stream:
            return self.generation_module.generate_answer_stream(question, context_docs)
        else:
            return self.generation_module.generate_answer(question, context_docs)

    # ------------------------------------------------------------------
    # 交互式问答
    # ------------------------------------------------------------------

    def run_interactive(self):
        """交互式命令行问答"""
        print("=" * 60)
        print("  财报分析 RAG 系统")
        print(f"  策略: {self.config.chunk_strategy}  chunk_size: {self.config.chunk_size}")
        print("=" * 60)

        self.initialize_system()
        self.build_knowledge_base()

        print("\n输入问题开始分析（输入 '退出' 结束）:")
        while True:
            try:
                q = input("\n您的问题: ").strip()
                if q.lower() in ["退出", "quit", "exit", ""]:
                    break
                stream_choice = input("流式输出? (y/n, 默认 y): ").strip().lower()
                use_stream = stream_choice != "n"
                print("\n回答:")
                if use_stream:
                    for chunk in self.ask_question(q, stream=True):
                        print(chunk, end="", flush=True)
                    print()
                else:
                    print(self.ask_question(q, stream=False))
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"处理问题时出错: {e}", exc_info=True)
                print(f"出错: {e}")

        print("\n感谢使用财报分析 RAG 系统！")


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="财报分析 RAG 系统")
    parser.add_argument("--pdf", type=str, default=None, help="PDF 文件路径")
    parser.add_argument(
        "--strategy",
        type=str,
        default="fixed",
        choices=["fixed", "semantic", "structural", "parent_child"],
        help="分块策略",
    )
    parser.add_argument("--chunk_size", type=int, default=512, help="chunk 大小（字符数）")
    parser.add_argument("--chunk_overlap", type=int, default=50, help="chunk 重叠（字符数）")
    parser.add_argument("--top_k", type=int, default=3, help="检索 top-k")
    return parser.parse_args()


def main():
    args = parse_args()
    config = RAGConfig(
        chunk_strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
    )
    if args.pdf:
        config.pdf_path = args.pdf

    try:
        system = FinancialRAGSystem(config)
        system.run_interactive()
    except Exception as e:
        logger.error(f"系统运行出错: {e}", exc_info=True)
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
