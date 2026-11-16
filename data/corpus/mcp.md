# MCP 模型上下文协议

MCP（Model Context Protocol）是 Anthropic 于 2024 年 11 月推出的开放协议，用统一的 JSON-RPC 规范连接 AI 客户端与外部工具、数据源。它把"每个应用各自对接每个模型"的 M×N 问题，收敛为"应用实现一次 MCP Server、客户端实现一次 MCP Client"的 M+N 结构。

协议核心抽象包括：工具（Tools，可被模型调用的函数）、资源（Resources，可读取的数据）、提示词（Prompts，预设模板）。传输层支持 stdio 本地进程与 HTTP 远程服务两种方式。

对开发者的意义：一次实现的 MCP Server 可以同时被 Claude Desktop、Cursor、各类 Agent 框架复用。工具描述的质量直接决定调用成功率，需要写清用途、参数语义与边界，并配套测试覆盖异常输入。
