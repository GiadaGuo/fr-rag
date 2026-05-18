"""
数据准备模块 — 财报 PDF 解析 + 多策略分块

PDF 解析策略：
  - 财务报表页（资产负债表、利润表等）：用 pdfplumber extract_words() 按坐标重组行，
    序列化为 Markdown 表格，整页作为单个 Document 不再切割（no_split=True）。
  - 普通文本页：用 pdfplumber extract_text() 提取，后续按策略分块。
"""

import logging
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 财务表格关键词 — 命中则整页不切割
# ---------------------------------------------------------------------------

_TABLE_KEYWORDS = [
    "合并资产负债表",
    "合并利润表",
    "合并现金流量表",
    "合并股东权益变动表",
    "母公司资产负债表",
    "母公司利润表",
    "母公司现金流量表",
    "母公司股东权益变动表",
]


def _is_table_page(text: str) -> bool:
    """判断页面文本是否包含财务报表关键词"""
    return any(kw in text for kw in _TABLE_KEYWORDS)


# ---------------------------------------------------------------------------
# 按坐标重组 pdfplumber words → Markdown 表格
# ---------------------------------------------------------------------------

def _words_to_markdown_table(words: list, y_tolerance: int = 6) -> str:
    """
    将 pdfplumber extract_words() 返回的 word 列表按行列坐标重组为
    Markdown 表格字符串。

    Args:
        words: pdfplumber word 对象列表，每项含 x0, top, text 字段
        y_tolerance: 同行判定的纵向容差（pt）

    Returns:
        Markdown 表格字符串，每行格式为 "| cell1 | cell2 | ... |"
    """
    if not words:
        return ""

    # 按行分组：row_key = round(top / y_tolerance) * y_tolerance
    rows: dict = defaultdict(list)
    for w in words:
        row_key = round(w["top"] / y_tolerance) * y_tolerance
        rows[row_key].append(w)

    # 按 top 排序各行，行内按 x0 排序
    sorted_row_keys = sorted(rows.keys())

    lines = []
    for key in sorted_row_keys:
        cells = [w["text"] for w in sorted(rows[key], key=lambda w: w["x0"])]
        # 过滤全空行
        if not any(c.strip() for c in cells):
            continue
        lines.append("| " + " | ".join(cells) + " |")

    if not lines:
        return ""

    # 在第一行后插入 Markdown 分隔行（使其成为合法表格）
    col_count = lines[0].count("|") - 1
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    lines.insert(1, separator)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PDF 加载（pdfplumber）
# ---------------------------------------------------------------------------

def load_pdf_pages(pdf_path: str) -> List[Document]:
    """
    用 pdfplumber 逐页提取文本，每页一个 Document。
    - 财务报表页（命中 _TABLE_KEYWORDS）：用坐标重组为 Markdown 表格，
      metadata["no_split"] = True 保护整页不被后续分块切割。
    - 普通文本页：直接 extract_text()。
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("请安装 pdfplumber: pip install pdfplumber")

    pages: List[Document] = []

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            # 先提取普通文本用于关键词判断
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue

            if _is_table_page(raw_text):
                # 财务报表页：坐标重组为 Markdown 表格
                words = page.extract_words(
                    x_tolerance=3,
                    y_tolerance=6,
                    keep_blank_chars=False,
                )
                md_table = _words_to_markdown_table(words, y_tolerance=6)
                # 若表格重组失败则退回纯文本
                content = md_table if md_table else raw_text
                no_split = bool(md_table)
            else:
                content = raw_text
                no_split = False

            pages.append(Document(
                page_content=content,
                metadata={
                    "source": str(pdf_path),
                    "page": i + 1,
                    "total_pages": total,
                    "no_split": no_split,
                    "page_type": "table" if no_split else "text",
                },
            ))

    table_pages = sum(1 for p in pages if p.metadata.get("no_split"))
    logger.info(
        f"从 {pdf_path} 解析出 {len(pages)} 页有效文本 "
        f"（其中财务表格页 {table_pages} 页，整页保护）"
    )
    return pages


# ---------------------------------------------------------------------------
# 分块策略工厂
# ---------------------------------------------------------------------------

class ChunkStrategyFactory:
    """根据策略名称返回对应的 splitter 或分块函数"""

    @staticmethod
    def create(strategy: str, chunk_size: int, chunk_overlap: int, embeddings=None):
        """
        返回 (splitter_or_func, is_parent_child)
        is_parent_child=True 时 splitter 为 (parent_splitter, child_splitter)
        """
        if strategy == "fixed":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            )
            return splitter, False

        elif strategy == "semantic":
            try:
                from langchain_experimental.text_splitter import SemanticChunker
            except ImportError:
                raise ImportError("请安装 langchain-experimental: pip install langchain-experimental")
            if embeddings is None:
                raise ValueError("semantic 策略需要传入 embeddings 对象")
            splitter = SemanticChunker(
                embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=85,
            )
            return splitter, False

        elif strategy == "structural":
            return _structural_split, False

        elif strategy == "parent_child":
            parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=max(chunk_size * 3, 1500),
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", "。", "；", " ", ""],
            )
            child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            )
            return (parent_splitter, child_splitter), True

        else:
            raise ValueError(f"未知策略: {strategy}")


# ---------------------------------------------------------------------------
# 结构化分块（按财报章节标题）
# ---------------------------------------------------------------------------

_SECTION_PATTERN = re.compile(
    r"(?m)^(?:"
    r"第[一二三四五六七八九十百零\d]+[节章]"
    r"|[一二三四五六七八九十]+、"
    r"|\d+\.\s"
    r"|（[一二三四五六七八九十\d]+）"
    r")",
)


def _build_page_offset_map(pages: List[Document]):
    """构建字符偏移 → 页码的映射列表"""
    offset_map = []
    pos = 0
    for p in pages:
        text_len = len(p.page_content)
        offset_map.append((pos, pos + text_len, p.metadata.get("page", -1)))
        pos += text_len + 1  # +1 for the "\n" separator
    return offset_map


def _page_at_offset(offset: int, offset_map) -> int:
    """给定字符偏移，返回对应页码"""
    for start, end, page_no in offset_map:
        if start <= offset < end:
            return page_no
    return -1


def _structural_split(
    pages: List[Document], chunk_size: int = 512, chunk_overlap: int = 50
) -> List[Document]:
    """
    按财报章节标题切分；若某节过长再做二次切分。
    跳过 no_split=True 的页面（由调用方预先过滤）。
    """
    full_text = "\n".join(p.page_content for p in pages)
    source = pages[0].metadata.get("source", "") if pages else ""
    offset_map = _build_page_offset_map(pages)

    matches = list(_SECTION_PATTERN.finditer(full_text))

    if not matches:
        logger.warning("未识别到财报章节标题，退化为定长分块")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        raw = splitter.create_documents([full_text])
        pos = 0
        for i, doc in enumerate(raw):
            pg = _page_at_offset(pos, offset_map)
            doc.metadata.update({"source": source, "section": "unknown", "chunk_index": i, "page": pg})
            pos += len(doc.page_content)
        return raw

    boundaries = [(m.start(), m.group().strip()) for m in matches]
    boundaries.append((len(full_text), "__end__"))

    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )

    chunks: List[Document] = []
    for idx, (start, section_title) in enumerate(boundaries[:-1]):
        end = boundaries[idx + 1][0]
        section_text = full_text[start:end].strip()
        if not section_text:
            continue

        start_page = _page_at_offset(start, offset_map)

        if len(section_text) <= chunk_size:
            chunks.append(Document(
                page_content=section_text,
                metadata={
                    "source": source,
                    "section": section_title,
                    "chunk_index": len(chunks),
                    "page": start_page,
                },
            ))
        else:
            sub_chunks = sub_splitter.create_documents([section_text])
            sub_pos = start
            for sc in sub_chunks:
                sc_page = _page_at_offset(sub_pos, offset_map)
                sc.metadata.update({
                    "source": source,
                    "section": section_title,
                    "chunk_index": len(chunks),
                    "page": sc_page,
                })
                sub_pos += len(sc.page_content)
                chunks.append(sc)

    return chunks


# ---------------------------------------------------------------------------
# 主模块
# ---------------------------------------------------------------------------

class FinancialReportDataPreparation:
    """财报数据准备模块 — 负责 PDF 解析、分块、父子映射"""

    def __init__(self, pdf_path: str, chunk_strategy: str = "fixed",
                 chunk_size: int = 512, chunk_overlap: int = 50,
                 embeddings=None):
        self.pdf_path = pdf_path
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embeddings = embeddings

        self.pages: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_docs: List[Document] = []
        self.parent_child_map: dict = {}

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def load_documents(self) -> List[Document]:
        """加载 PDF，返回页面列表"""
        self.pages = load_pdf_pages(self.pdf_path)
        return self.pages

    def chunk_documents(self) -> List[Document]:
        """按当前策略分块，返回用于检索的 chunk 列表。
        no_split=True 的页面（财务报表页）直接保留为完整 chunk，不参与分块。
        """
        if not self.pages:
            raise ValueError("请先调用 load_documents()")

        logger.info(f"使用策略 [{self.chunk_strategy}] 分块，chunk_size={self.chunk_size}")

        # 分离保护页和普通页
        protected_pages = [p for p in self.pages if p.metadata.get("no_split")]
        normal_pages = [p for p in self.pages if not p.metadata.get("no_split")]

        logger.info(
            f"页面分类：普通文本页 {len(normal_pages)} 页，"
            f"财务表格保护页 {len(protected_pages)} 页"
        )

        splitter_or_func, is_parent_child = ChunkStrategyFactory.create(
            self.chunk_strategy,
            self.chunk_size,
            self.chunk_overlap,
            self.embeddings,
        )

        # 对普通页执行分块策略
        if normal_pages:
            if is_parent_child:
                normal_chunks = self._parent_child_chunk(splitter_or_func, normal_pages)
            elif self.chunk_strategy == "structural":
                normal_chunks = splitter_or_func(normal_pages, self.chunk_size, self.chunk_overlap)
            elif self.chunk_strategy == "semantic":
                full_text = "\n".join(p.page_content for p in normal_pages)
                raw = splitter_or_func.create_documents([full_text])
                source = normal_pages[0].metadata.get("source", "")
                offset_map = _build_page_offset_map(normal_pages)
                normal_chunks = []
                pos = 0
                for i, doc in enumerate(raw):
                    pg = _page_at_offset(pos, offset_map)
                    doc.metadata.update({"source": source, "chunk_index": i, "page": pg})
                    pos += len(doc.page_content)
                    normal_chunks.append(doc)
            else:
                # fixed
                normal_chunks = splitter_or_func.split_documents(normal_pages)
        else:
            normal_chunks = []

        # 合并：普通分块 + 财务表格保护页（整页作为 chunk）
        all_chunks = normal_chunks + protected_pages

        # 按页码排序，保持文档顺序
        all_chunks.sort(key=lambda c: (c.metadata.get("page", 0), c.metadata.get("batch_index", 0)))

        all_chunks = self._enrich_metadata(all_chunks)
        self.chunks = all_chunks
        logger.info(
            f"分块完成，共 {len(all_chunks)} 个 chunk "
            f"（分块策略产生 {len(normal_chunks)} 个，表格保护页 {len(protected_pages)} 个）"
        )
        return all_chunks

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        """给定检索到的子块，返回去重后的父文档（parent_child 模式），其他模式返回原块。"""
        if self.chunk_strategy != "parent_child" or not self.parent_docs:
            return child_chunks

        parent_hits: dict = {}
        for chunk in child_chunks:
            pid = chunk.metadata.get("parent_id")
            if pid:
                parent_hits[pid] = parent_hits.get(pid, 0) + 1

        sorted_pids = sorted(parent_hits, key=lambda x: parent_hits[x], reverse=True)
        pid_to_doc = {d.metadata["parent_id"]: d for d in self.parent_docs}
        return [pid_to_doc[pid] for pid in sorted_pids if pid in pid_to_doc]

    def get_statistics(self) -> dict:
        """返回基本统计信息"""
        if not self.chunks:
            return {}
        sizes = [len(c.page_content) for c in self.chunks]
        protected = sum(1 for c in self.chunks if c.metadata.get("no_split"))
        return {
            "total_pages": len(self.pages),
            "total_chunks": len(self.chunks),
            "protected_table_chunks": protected,
            "chunk_strategy": self.chunk_strategy,
            "chunk_size_config": self.chunk_size,
            "avg_chunk_chars": round(sum(sizes) / len(sizes), 1),
            "min_chunk_chars": min(sizes),
            "max_chunk_chars": max(sizes),
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _parent_child_chunk(self, splitters, pages: List[Document]) -> List[Document]:
        """父子文档分块，保留页码。"""
        parent_splitter, child_splitter = splitters
        source = pages[0].metadata.get("source", "") if pages else ""
        full_text = "\n".join(p.page_content for p in pages)
        offset_map = _build_page_offset_map(pages)

        parent_raw = parent_splitter.create_documents([full_text])
        self.parent_docs = []
        child_chunks: List[Document] = []

        parent_pos = 0
        for parent_doc in parent_raw:
            parent_id = str(uuid.uuid4())
            parent_page = _page_at_offset(parent_pos, offset_map)
            parent_doc.metadata.update({
                "source": source,
                "parent_id": parent_id,
                "doc_type": "parent",
                "page": parent_page,
            })
            self.parent_docs.append(parent_doc)

            children = child_splitter.create_documents([parent_doc.page_content])
            child_pos = parent_pos
            for child in children:
                child_id = str(uuid.uuid4())
                child_page = _page_at_offset(child_pos, offset_map)
                child.metadata.update({
                    "source": source,
                    "parent_id": parent_id,
                    "child_id": child_id,
                    "doc_type": "child",
                    "page": child_page,
                })
                self.parent_child_map[child_id] = parent_id
                child_pos += len(child.page_content)
                child_chunks.append(child)

            parent_pos += len(parent_doc.page_content)

        logger.info(
            f"parent_child 分块：{len(self.parent_docs)} 个父块, "
            f"{len(child_chunks)} 个子块"
        )
        return child_chunks

    def _enrich_metadata(self, chunks: List[Document]) -> List[Document]:
        """统一补充 chunk_strategy / chunk_size / chunk_id 元数据"""
        for i, chunk in enumerate(chunks):
            chunk.metadata.setdefault("chunk_id", str(uuid.uuid4()))
            chunk.metadata["chunk_strategy"] = self.chunk_strategy
            chunk.metadata["chunk_size_config"] = self.chunk_size
            chunk.metadata["batch_index"] = i
            chunk.metadata["chunk_chars"] = len(chunk.page_content)
        return chunks
