"""Run 级 Trace：span 级状态/耗时/输入输出指纹落盘，支持降级标记。

与 TraceKit 一致的可观测理念：静默降级比崩溃更可怕，每次降级必须显式记录。
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


def digest(obj) -> str:
    """输入/输出指纹：sha256 前 12 位，避免 Trace 膨胀。"""
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class RunTrace:
    def __init__(self, run_dir: str | Path = "runs", run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.run_dir = Path(run_dir) / self.run_id
        self._spans: list[dict] = []

    @contextmanager
    def span(self, node: str) -> Iterator[dict]:
        span = {"node": node, "status": "ok", "detail": ""}
        self._spans.append(span)
        started = time.perf_counter()
        try:
            yield span
        finally:
            span["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)

    @property
    def spans(self) -> list[dict]:
        return list(self._spans)

    def summary(self) -> dict:
        degraded = [s for s in self._spans if s["status"] == "degraded"]
        failed = [s for s in self._spans if s["status"] == "error"]
        status = "ok" if not degraded and not failed else ("error" if failed else "degraded")
        return {
            "run_id": self.run_id,
            "status": status,
            "span_count": len(self._spans),
            "degraded_count": len(degraded),
            "total_duration_ms": round(sum(s.get("duration_ms", 0.0) for s in self._spans), 2),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def save(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.run_dir / "trace.jsonl"
        with trace_path.open("w", encoding="utf-8") as fh:
            for span in self._spans:
                fh.write(json.dumps(span, ensure_ascii=False) + "\n")
        summary_path = self.run_dir / "summary.json"
        summary_path.write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.run_dir

    def render(self) -> str:
        lines = [f"run {self.run_id} · {self.summary()['status']} · {len(self._spans)} spans"]
        for span in self._spans:
            mark = {"ok": "✓", "degraded": "!", "error": "✗"}.get(span["status"], "?")
            lines.append(
                f"  {mark} {span['node']:<22} {span.get('duration_ms', 0):>8.2f} ms"
                + (f"  [{span['detail']}]" if span.get("detail") else "")
            )
        return "\n".join(lines)
