# DeepResearch Agent

**多节点研究智能体：查询拆解 → 多路检索 → 来源聚合 → 引用约束合成 → 质量自检重试 → 报告导出。**

零第三方依赖（纯 Python 标准库），默认离线确定性模式，**无 API Key 可完整复现**；配置 OpenAI 兼容接口后自动切换真实 LLM。

```bash
python -m dra                        # 内置演示问题
python -m dra "RAG 和 ReAct 有什么区别" --out report.md
python -m unittest discover -s tests # 22 个用例
```

## 为什么做这个项目

单轮问答工具回答不了"研究型"问题。这个项目把一个研究任务拆成可独立测试的节点，
每个节点有清晰的输入输出契约；合成结果强制携带 `[n]` 引用，自检不过就带着问题清单重试——
让"结论可溯源"成为流水线的硬约束，而不是提示词里的客气话。

## 架构

![架构图](docs/architecture.svg)

<details>
<summary>文本版架构图</summary>

```
                ┌─────────┐
                │  plan   │  查询拆解：LLM 语义拆解 / 离线标点拆解
                └────┬────┘
                     ▼
                ┌─────────┐
                │ retrieve│  每个子问题独立 TF-IDF 检索（中文 CJK 二元组切分）
                └────┬────┘
                     ▼
                ┌─────────┐
                │aggregate│  按"覆盖子问题数"加权聚合去重
                └────┬────┘
                     ▼
        ┌────────►┌───────────┐   反馈: 问题清单
        │         │ synthesize │◄──────────────┐
        │         └─────┬─────┘                │
        │               ▼                      │
        │         ┌──────────┐  不通过          │
        └─────────│ critique │─────────────────┘
                  └─────┬────┘   (≤ max_iterations)
                        ▼ 通过
                  ┌──────────┐
                  │  report  │  Markdown 报告 + Run 级 Trace 落盘
                  └──────────┘
```

</details>

## 设计决策

| 决定 | 理由 |
|---|---|
| 零依赖，检索自实现 TF-IDF + CJK 二元组 | 不引 jieba/sklearn；短文档检索足够有效，且行为完全确定、可复现 |
| LLM 走抽象接口，离线模式确定性降级 | 无 API Key 也能跑通全流程并演示；降级显式记录进 Trace，不静默 |
| 合成强制 `[n]` 引用，自检失败带反馈重试 | 引用合法性 + 子问题覆盖度双检查；重试有上限，超限以 degraded 状态产出而非假装成功 |
| 聚合得分 = 最高相似度 × (1 + 0.25 × 覆盖数-1) | 能回答更多子问题的文档理应排更前，公式简单可解释 |
| Trace 存 span 状态/耗时/指纹而非原文 | 避免 Trace 膨胀；span 标记 degraded/error，运行健康度一目了然 |

注意两个 status 的语义不同：**report.status 是质量门禁结果**（引用与覆盖是否通过），
**trace.status 是运行健康度**（是否发生离线降级）。演示运行中 trace 为 degraded 是预期行为——
它诚实地告诉你"这次是离线降级跑出来的"。

## 演示输出（真实运行结果）

```
### 1. RAG 和 ReAct 有什么区别
- ReAct 的核心价值在于把"想"和"做"交织起来：推理让行动有依据，观察让推理有反馈。[2]
- RAG（Retrieval-Augmented Generation）在生成前先从外部知识库检索相关文档，把文档片段注入提示词，让模型基于检索到的事实作答。[5]

### 2. 如何评估一个 Agent 的质量
- Agent 的评估比单轮问答更难：输出不是一段文本，而是一条包含多步决策的轨迹。[1]
- 常见拓扑有：流水线（阶段依次传递）、主管-工人（一个调度器分派子任务）、辩论式（多个智能体互相质疑后收敛）。[3]
- 工具描述的质量直接决定调用成功率，需要写清用途、参数语义与边界，并配套测试覆盖异常输入。[4]

run 9dfeae90 · degraded · 5 spans
  ! plan            0.01 ms  [planner 离线降级]
  ✓ retrieve        0.22 ms
  ! synthesize#1    0.32 ms  [synthesizer 离线降级]
  ✓ critique#1      0.01 ms
  ✓ report          0.02 ms
```

## 切换真实 LLM

```bash
set DRA_MODE=api
set DRA_API_BASE=https://api.deepseek.com/v1
set DRA_API_KEY=sk-...
set DRA_MODEL=deepseek-chat
python -m dra "你的研究问题"
```

规划与合成两个节点会走真实 LLM；网络失败时同样降级为离线实现并在 Trace 中标记。

## 引用覆盖率

报告末尾会输出可归档、可对比的引用覆盖指标（由 `critic.citation_stats` 计算）：

```
- citation_coverage: 2/2（100% 子问题有引用覆盖）
- cited_sources: 4/4
```

- `covered_subquestions / total_subquestions`：至少有一条检索结果被合法引用到的子问题占比；
- `cited_sources / total_sources`：被合法引用到的去重来源占比；
- 越界引用编号不计入统计。真实运行示例见 `docs/sample-report.md`。

## 测试

26 个用例，覆盖正常流程与异常路径：引用编号非法、子问题覆盖不足、空/过短内容、
重试一轮后恢复、达到重试上限降级、两次运行结果一致、引用覆盖率统计、Trace 必须记录降级。

```bash
python -m unittest discover -s tests -v
```

## 目录结构

```
deep-research-agent/
├── dra/
│   ├── config.py       # 环境变量配置（DRA_ 前缀）
│   ├── llm.py          # LLM 抽象：OpenAI 兼容 / 离线降级
│   ├── corpus.py       # 语料加载 + TF-IDF + CJK 二元组切分
│   ├── planner.py      # 查询拆解
│   ├── retriever.py    # 检索 + 覆盖度加权聚合
│   ├── synthesizer.py  # 引用约束合成 / 离线抽取式合成
│   ├── critic.py       # 质量自检：引用合法性 + 覆盖度 + 引用覆盖率统计
│   ├── report.py       # Markdown 报告组装与落盘
│   ├── trace.py        # Run 级 Trace（span/状态/指纹）
│   ├── graph.py        # 编排与重试策略
│   └── __main__.py     # CLI
├── data/corpus/        # 6 篇 Agent 工程主题离线语料
├── docs/sample-report.md  # 真实离线运行归档（含引用覆盖率）
└── tests/              # 26 个单元测试
```

## 路线图

- [ ] 接入 LangGraph 适配器，验证同一编排逻辑在标准框架下的行为
- [ ] 检索层增加本地 Embedding 模型选项（sentence-transformers 可选依赖）
- [ ] Trace 增加 HTML 时间线渲染，与 TraceKit 打通
- [ ] 评测集扩充到 20+ 用例并接入 CI

## License

MIT

## 开源与验证

### 本地复现

- `python -m unittest discover -s tests -v`
- `python -m dra --help`

持续集成配置见本仓库 Actions 页。

### 适用边界

默认零第三方依赖、离线确定性降级模式；配置 OpenAI 兼容接口后切换真实 LLM，检索为自实现 TF-IDF + CJK 二元组。
