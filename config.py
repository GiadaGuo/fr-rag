"""
RAG系统配置文件
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class RAGConfig:
    """RAG系统配置类"""

    # 路径配置
    pdf_path: str = "./files/1225028389.PDF"
    index_save_path: str = "./vector_index"

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "kimi-k2-0711-preview"

    # 分块策略配置
    # 可选值: fixed / semantic / structural / parent_child
    chunk_strategy: str = "fixed"
    chunk_size: int = 512
    chunk_overlap: int = 50

    # 检索配置
    top_k: int = 3

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048

    def __post_init__(self):
        """初始化后的处理"""
        valid_strategies = {"fixed", "semantic", "structural", "parent_child"}
        if self.chunk_strategy not in valid_strategies:
            raise ValueError(
                f"chunk_strategy 必须是 {valid_strategies} 之一，当前值: {self.chunk_strategy}"
            )

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'pdf_path': self.pdf_path,
            'index_save_path': self.index_save_path,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'chunk_strategy': self.chunk_strategy,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'top_k': self.top_k,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
        }

    def index_path_for_strategy(self) -> str:
        """为不同策略/参数生成独立的索引路径，避免互相覆盖"""
        return f"{self.index_save_path}_{self.chunk_strategy}_{self.chunk_size}"


# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
