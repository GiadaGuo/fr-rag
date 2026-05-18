"""
A/B 实验框架 — 评估不同分块策略和 chunk_size 对召回的影响

用法：
    conda run -n fr-rag-1 python ab_experiment.py
    conda run -n fr-rag-1 python ab_experiment.py --strategies fixed structural --sizes 256 512 1024
    conda run -n fr-rag-1 python ab_experiment.py --top_k 5 --eval_file eval_questions.json
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------

def keyword_hit(retrieved_chunks, keywords: List[str]) -> float:
    """关键词命中：检索结果中是否包含任一 golden keyword"""
    if not keywords:
        return 0.0
    combined = " ".join(c.page_content for c in retrieved_chunks)
    return 1.0 if any(kw in combined for kw in keywords) else 0.0


def hit_at_k(retrieved_pages: List[int], golden_pages: List[int], k: int) -> float:
    """Hit@K：top-k 中是否包含任一 golden page"""
    top_k_pages = set(retrieved_pages[:k])
    return 1.0 if top_k_pages & set(golden_pages) else 0.0


def mrr(retrieved_pages: List[int], golden_pages: List[int]) -> float:
    """MRR：第一个命中 golden page 的排名倒数"""
    golden_set = set(golden_pages)
    for rank, page in enumerate(retrieved_pages, 1):
        if page in golden_set:
            return 1.0 / rank
    return 0.0


def avg_rrf_score(chunks) -> float:
    """检索结果平均 RRF 分数"""
    scores = [c.metadata.get("rrf_score", 0.0) for c in chunks]
    return sum(scores) / len(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# 单次实验
# ---------------------------------------------------------------------------

def run_single_experiment(
    strategy: str,
    chunk_size: int,
    eval_questions: List[Dict],
    top_k: int = 3,
    pdf_path: str = "./files/1225028389.PDF",
) -> Dict[str, Any]:
    """
    构建一套索引，对所有评估问题跑检索（不调 LLM），返回汇总指标。
    """
    from config import RAGConfig
    from rag_modules.data_preparation import FinancialReportDataPreparation
    from rag_modules.index_construction import IndexConstructionModule
    from rag_modules.retrieval_optimization import RetrievalOptimizationModule

    config = RAGConfig(
        pdf_path=pdf_path,
        chunk_strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=max(chunk_size // 10, 20),
    )

    print(f"\n  [实验] strategy={strategy:<15} chunk_size={chunk_size:<5} ", end="", flush=True)
    t0 = time.time()

    # 索引构建
    index_module = IndexConstructionModule(
        model_name=config.embedding_model,
        index_save_path=config.index_path_for_strategy(),
    )
    embeddings = index_module.embeddings if strategy == "semantic" else None
    data_module = FinancialReportDataPreparation(
        pdf_path=pdf_path,
        chunk_strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=config.chunk_overlap,
        embeddings=embeddings,
    )

    # 尝试加载已有索引
    vectorstore = index_module.load_index()
    if vectorstore is None:
        data_module.load_documents()
        chunks = data_module.chunk_documents()
        vectorstore = index_module.build_vector_index(chunks)
        index_module.save_index()
    else:
        data_module.load_documents()
        chunks = data_module.chunk_documents()

    retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)
    build_time = time.time() - t0

    stats = data_module.get_statistics()

    # 对每个问题跑检索
    question_results = []
    for q in eval_questions:
        try:
            retrieved = retrieval_module.hybrid_search(q["question"], top_k=top_k)
            retrieved_pages = [int(c.metadata.get("page", -1)) for c in retrieved]
            golden = q.get("golden_pages", [])
            keywords = q.get("keywords", [])

            q_result = {
                "id": q["id"],
                "question": q["question"],
                "retrieved_pages": retrieved_pages,
                "golden_pages": golden,
                "hit_at_k": hit_at_k(retrieved_pages, golden, top_k),
                "keyword_hit": keyword_hit(retrieved, keywords),
                "mrr": mrr(retrieved_pages, golden),
                "avg_rrf": avg_rrf_score(retrieved),
            }
            question_results.append(q_result)
        except Exception as e:
            logger.error(f"问题 {q['id']} 检索出错: {e}")

    n = len(question_results)
    hit_avg = sum(r["hit_at_k"] for r in question_results) / n if n else 0
    kw_avg = sum(r["keyword_hit"] for r in question_results) / n if n else 0
    mrr_avg = sum(r["mrr"] for r in question_results) / n if n else 0
    rrf_avg = sum(r["avg_rrf"] for r in question_results) / n if n else 0

    print(f"Hit@{top_k}={hit_avg:.3f}  KW={kw_avg:.3f}  MRR={mrr_avg:.3f}  chunks={stats.get('total_chunks', '?')}  t={build_time:.1f}s")

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "total_chunks": stats.get("total_chunks", 0),
        "avg_chunk_chars": stats.get("avg_chunk_chars", 0),
        "build_time_s": round(build_time, 2),
        f"hit_at_{top_k}": round(hit_avg, 4),
        "keyword_hit": round(kw_avg, 4),
        "mrr": round(mrr_avg, 4),
        "avg_rrf_score": round(rrf_avg, 6),
        "question_results": question_results,
    }


# ---------------------------------------------------------------------------
# 报告输出
# ---------------------------------------------------------------------------

def print_markdown_table(results: List[Dict], top_k: int):
    """打印 Markdown 格式汇总表"""
    header = f"| 策略 | chunk_size | total_chunks | avg_chars | Hit@{top_k} | KW_Hit | MRR | avg_rrf |"
    sep = "|---|---|---|---|---|---|---|---|"
    print("\n## A/B 实验结果汇总\n")
    print(header)
    print(sep)
    for r in results:
        print(
            f"| {r['strategy']} | {r['chunk_size']} | {r['total_chunks']} "
            f"| {r['avg_chunk_chars']} | {r[f'hit_at_{top_k}']:.3f} "
            f"| {r.get('keyword_hit', 0):.3f} | {r['mrr']:.3f} | {r['avg_rrf_score']:.6f} |"
        )

    # 找最优（以关键词命中率为主指标，兼顾 MRR）
    best = max(results, key=lambda x: (x.get("keyword_hit", 0), x[f"hit_at_{top_k}"], x["mrr"]))
    print(f"\n**最优配置**: strategy={best['strategy']}, chunk_size={best['chunk_size']}, "
          f"Hit@{top_k}={best[f'hit_at_{top_k}']:.3f}, KW_Hit={best.get('keyword_hit',0):.3f}, MRR={best['mrr']:.3f}")


def save_results(results: List[Dict], output_path: str = "experiment_results.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n完整结果已保存到: {output_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="分块策略 A/B 实验")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["fixed", "structural", "parent_child"],
        choices=["fixed", "semantic", "structural", "parent_child"],
        help="要测试的策略列表（semantic 耗时较长，默认不含）",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[256, 512, 1024],
        help="chunk_size 列表",
    )
    parser.add_argument("--top_k", type=int, default=3, help="检索 top-k")
    parser.add_argument(
        "--eval_file", type=str, default="eval_questions.json", help="评估集路径"
    )
    parser.add_argument("--pdf", type=str, default="./files/1225028389.PDF", help="PDF 路径")
    parser.add_argument(
        "--output", type=str, default="experiment_results.json", help="结果输出路径"
    )
    args = parser.parse_args()

    # 加载评估集
    eval_path = Path(args.eval_file)
    if not eval_path.exists():
        print(f"评估集文件不存在: {eval_path}")
        sys.exit(1)
    with open(eval_path, encoding="utf-8") as f:
        eval_questions = json.load(f)
    print(f"加载评估集: {len(eval_questions)} 条问题")
    print(f"策略矩阵: {args.strategies} x chunk_sizes={args.sizes}")
    print(f"top_k={args.top_k}")

    # semantic 策略不依赖 chunk_size 参数（SemanticChunker 自适应），仅运行一次
    all_results = []
    for strategy in args.strategies:
        if strategy == "semantic":
            sizes_to_run = [args.sizes[0]]  # semantic 只跑一次
        else:
            sizes_to_run = args.sizes

        for chunk_size in sizes_to_run:
            result = run_single_experiment(
                strategy=strategy,
                chunk_size=chunk_size,
                eval_questions=eval_questions,
                top_k=args.top_k,
                pdf_path=args.pdf,
            )
            all_results.append(result)

    # 输出报告
    summary = [
        {k: v for k, v in r.items() if k != "question_results"}
        for r in all_results
    ]
    print_markdown_table(summary, args.top_k)
    save_results(all_results, args.output)


if __name__ == "__main__":
    main()
