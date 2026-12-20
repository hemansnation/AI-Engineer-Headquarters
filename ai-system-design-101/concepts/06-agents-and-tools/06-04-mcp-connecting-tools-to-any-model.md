# 6.4 MCP: connecting tools to any model

How the Model Context Protocol lets you write a tool integration once and use it in any AI application that supports it.

[DIAGRAM: one host application with 3 MCP clients, each connected to one MCP server (a file server and a database server running locally over stdio, and a remote service over Streamable HTTP), with the host passing the combined tool list to the model.]

Without a shared protocol, every AI application has its own way of defining and calling tools, so you write the same GitHub or database integration again for each one.

MCP is an open protocol that standardizes this connection.

An MCP server is a program that exposes tools (actions the model can call), resources (data like files or records) and prompts (reusable templates).

The host is the AI application, for example Claude Code or VS Code, and it creates one MCP client for each server it connects to.

The client asks the server for its tools with tools/list, the host passes those definitions to the model, and when the model asks for a tool, the client sends tools/call to the server and returns the result.

Messages use JSON-RPC 2.0, over stdio for a local server running on the same machine, or over Streamable HTTP for a remote server.

The model itself never speaks MCP, it still sees ordinary tool definitions, so the same server works with whichever model the host uses.

The protocol still changes between versions, so check which version your host and your server support.

## What breaks in production

- an MCP server from an unknown source connected to your files, when its tool descriptions or results can carry instructions meant to hijack the agent
- so many servers connected that the model sees dozens of tools and picks the wrong one
- a remote server without proper authorization, so anyone with its URL can call its tools

## Try it

Wrap 2 read-only endpoints of an internal API you already use in a small MCP server built with an official SDK, and connect it to an MCP host you already work with.

Sources: [MCP architecture overview](https://modelcontextprotocol.io/docs/learn/architecture), [MCP specification](https://modelcontextprotocol.io/specification/latest/architecture)

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.3 Designing a tool](./06-03-designing-a-tool.md) | Next: [6.5 Planning patterns: ReAct and plan-and-execute](./06-05-planning-patterns-react-and-plan-and-execute.md)

Related: [U8 How MCP connects an agent to tools and data](../../under-the-hood/08-how-mcp-connects-an-agent-to-tools-and-data.md), [C6 MCP vs function calling](../../which-one-to-choose/06-mcp-vs-function-calling.md), [C7 MCP vs A2A](../../which-one-to-choose/07-mcp-vs-a2a.md)

Go deeper: [Model Context Protocol](https://www.masterdexter.io/learn/agents-and-tool-use/model-context-protocol)
