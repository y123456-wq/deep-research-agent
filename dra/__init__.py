"""DeepResearch Agent — 多节点研究智能体（零依赖，可离线复现）。"""

__version__ = "0.1.0"

from .config import Config
from .graph import run_research

__all__ = ["Config", "run_research", "__version__"]
