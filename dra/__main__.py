"""命令行入口：python -m dra "研究问题" [--out 报告路径]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import Config
from .corpus import Corpus
from .graph import run_research
from .trace import RunTrace

_DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
_DEMO_QUESTION = "RAG 和 ReAct 有什么区别，如何评估一个 Agent 的质量？"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dra", description="DeepResearch Agent 多节点研究智能体")
    parser.add_argument("question", nargs="?", default=None, help="研究问题（缺省运行内置演示）")
    parser.add_argument("--corpus", default=str(_DEFAULT_CORPUS), help="语料目录（.md 文件）")
    parser.add_argument("--out", default=None, help="报告输出路径（缺省只打印）")
    parser.add_argument("--trace-dir", default="runs", help="Trace 落盘目录")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    question = args.question or _DEMO_QUESTION
    try:
        config = Config.from_env()
        corpus = Corpus.from_directory(args.corpus)
    except ValueError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2

    trace = RunTrace(run_dir=args.trace_dir)
    report = run_research(question, config, corpus, trace=trace)

    print(report.render_markdown())
    print(trace.render())
    trace.save()
    if args.out:
        path = report.write(args.out)
        print(f"\n报告已写入: {path}")
    print(f"Trace 目录: {trace.run_dir}")
    return 0 if report.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
