"""
生成集成模块 — 财报问答场景
"""

import os
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


class GenerationIntegrationModule:
    """生成集成模块 — 负责 LLM 集成和财报问答生成"""

    def __init__(self, model_name: str = "kimi-k2-0711-preview",
                 temperature: float = 0.1, max_tokens: int = 2048):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        """初始化大语言模型"""
        logger.info(f"正在初始化LLM: {self.model_name}")
        api_key = os.getenv("MOONSHOT_API_KEY")
        if not api_key:
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量")
        self.llm = MoonshotChat(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            moonshot_api_key=api_key,
        )
        logger.info("LLM初始化完成")

    # ------------------------------------------------------------------
    # 财报问答
    # ------------------------------------------------------------------

    def generate_answer(self, query: str, context_docs: List[Document]) -> str:
        """生成财报分析回答（非流式）"""
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template(
            "你是一位专业的财报分析师。请根据以下年报摘录内容，准确回答用户问题。\n"
            "若摘录中没有足够信息，请如实说明，不要捏造数据。\n\n"
            "用户问题：{question}\n\n"
            "年报摘录：\n{context}\n\n"
            "回答："
        )
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    def generate_answer_stream(self, query: str, context_docs: List[Document]):
        """生成财报分析回答（流式）"""
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template(
            "你是一位专业的财报分析师。请根据以下年报摘录内容，准确回答用户问题。\n"
            "若摘录中没有足够信息，请如实说明，不要捏造数据。\n\n"
            "用户问题：{question}\n\n"
            "年报摘录：\n{context}\n\n"
            "回答："
        )
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        for chunk in chain.stream(query):
            yield chunk

    # ------------------------------------------------------------------
    # 查询重写
    # ------------------------------------------------------------------

    def query_rewrite(self, query: str) -> str:
        """将口语化财报问题改写为更适合检索的形式"""
        prompt = PromptTemplate(
            template=(
                "你是财报检索助手。请将用户问题改写为更适合在年报文本中检索的形式，"
                "保留核心意图，补充必要的财务术语。\n"
                "若问题已经足够明确，直接返回原问题。\n\n"
                "原始问题：{query}\n"
                "改写结果："
            ),
            input_variables=["query"],
        )
        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        result = chain.invoke(query).strip()
        if result != query:
            logger.info(f"查询改写: '{query}' → '{result}'")
        return result

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _build_context(self, docs: List[Document], max_chars: int = 3000) -> str:
        """将检索到的文档拼成上下文字符串"""
        if not docs:
            return "（未找到相关年报内容）"
        parts = []
        total = 0
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            header = f"【摘录 {i}】"
            if meta.get("page"):
                header += f" 第{meta['page']}页"
            if meta.get("section"):
                header += f" / {meta['section']}"
            text = f"{header}\n{doc.page_content}\n"
            if total + len(text) > max_chars:
                break
            parts.append(text)
            total += len(text)
        return "\n" + "=" * 50 + "\n" + ("\n" + "=" * 50 + "\n").join(parts)
