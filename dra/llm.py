"""LLM 客户端抽象：OpenAI 兼容接口 + 离线确定性降级。

设计要点：调用方不直接依赖任何 SDK；离线模式下 complete() 抛出 LLMUnavailable，
由各节点自行降级为规则/抽取式实现，保证整条链路无 API Key 可复现。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import Config


class LLMUnavailable(Exception):
    """离线模式或网络失败时抛出，调用方应降级处理。"""


class LLMClient:
    def __init__(self, config: Config):
        self._config = config

    @classmethod
    def from_config(cls, config: Config) -> "LLMClient":
        config.validate()
        return cls(config)

    @property
    def is_offline(self) -> bool:
        return self._config.mode == "offline"

    def complete(self, system: str, user: str) -> str:
        if self._config.mode == "offline":
            raise LLMUnavailable("offline 模式：未配置 LLM，调用方应降级")
        payload = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        request = urllib.request.Request(
            url=f"{self._config.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._config.request_timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            raise LLMUnavailable(f"LLM 调用失败: {exc}") from exc
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMUnavailable(f"LLM 返回结构异常: {body!r}") from exc
