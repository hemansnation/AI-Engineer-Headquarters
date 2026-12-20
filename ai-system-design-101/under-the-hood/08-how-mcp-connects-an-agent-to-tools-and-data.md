# U8 How MCP connects an agent to tools and data

How an AI app finds and calls tools on a separate server through one standard protocol.

[DIAGRAM: a host app like a chat app or an IDE running one MCP client per server, connected over stdio to a local server and over Streamable HTTP to a remote server, listing tools, calling one, and the result going into the model's context.]

MCP (Model Context Protocol) is an open protocol where a host application runs MCP clients that talk to MCP servers with JSON-RPC 2.0 messages, and each server can offer tools, resources (data) and prompts (templates).

## Step by step

1. the host starts or connects to each server, over stdio for a local process or Streamable HTTP for a remote one
2. the client and server agree on a protocol version and capabilities (since revision 2026-07-28 every request carries them, while older revisions start with an `initialize` handshake)
3. the client calls `tools/list` and gets each tool's name, description and input JSON Schema
4. the host passes those tool definitions to the model with the user's message
5. when the model asks for a tool, the host checks the user's consent and the client sends `tools/call` with the arguments
6. the server runs the tool, and the host adds the result to the model's context

## Why it matters

MCP standardizes the connection between the app and the tool, so one server works with any host that speaks MCP instead of you writing the same integration for every app.

The spec says tool descriptions from untrusted servers should be treated as untrusted, so connecting a server is a security decision.

## What breaks in production

- a third-party server whose tool descriptions carry hidden instructions for the model
- so many servers connected that the model gets dozens of similar tools and picks the wrong one
- a remote server holding broad credentials, so any connected agent can read data its user shouldn't see

Sources: [MCP specification](https://modelcontextprotocol.io/specification/latest), [MCP changelog for revision 2026-07-28](https://modelcontextprotocol.io/specification/latest/changelog)

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U7 How function calling works under the hood](./07-how-function-calling-works-under-the-hood.md) | Next: [U9 How the A2A protocol lets agents talk to other agents](./09-how-the-a2a-protocol-lets-agents-talk-to-other-agents.md)

Related: [6.4 MCP: connecting tools to any model](../concepts/06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md), [C6 MCP vs function calling](../which-one-to-choose/06-mcp-vs-function-calling.md), [U7 How function calling works under the hood](./07-how-function-calling-works-under-the-hood.md)

Go deeper: [Model Context Protocol](https://www.masterdexter.io/learn/agents-and-tool-use/model-context-protocol)
