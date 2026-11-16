"""运行配置：全部支持环境变量覆盖，默认离线确定性模式。"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """研究智能体运行配置。

    mode="offline" 时所有 LLM 调用降级为确定性本地实现，无 API Key 可完整复现；
    mode="api" 时通过 OpenAI 兼容接口调用真实大模型。
    """

    mode: str = "offline"            # offline | api
    api_base: str = ""               # 例如 https://api.deepseek.com/v1
    api_key: str = ""
    model: str = ""
    max_subquestions: int = 4
    top_k: int = 3
    max_iterations: int = 2          # 合成-自检重试上限
    request_timeout: float = 30.0

    @classmethod
    def from_env(cls) -> "Config":
        mode = os.getenv("DRA_MODE", "offline").strip().lower()
        if mode not in ("offline", "api"):
            raise ValueError(f"DRA_MODE 仅支持 offline/api，当前为 {mode!r}")
        return cls(
            mode=mode,
            api_base=os.getenv("DRA_API_BASE", "").rstrip("/"),
            api_key=os.getenv("DRA_API_KEY", ""),
            model=os.getenv("DRA_MODEL", ""),
            max_subquestions=int(os.getenv("DRA_MAX_SUBQUESTIONS", "4")),
            top_k=int(os.getenv("DRA_TOP_K", "3")),
            max_iterations=int(os.getenv("DRA_MAX_ITERATIONS", "2")),
        )

    def validate(self) -> None:
        if self.mode == "api":
            missing = [name for name, value in
                       (("DRA_API_BASE", self.api_base), ("DRA_API_KEY", self.api_key),
                        ("DRA_MODEL", self.model)) if not value]
            if missing:
                raise ValueError(f"api 模式缺少配置: {', '.join(missing)}")
