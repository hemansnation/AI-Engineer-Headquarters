# C6 MCP vs function calling

Whether you define tools inside your app or connect to them through a shared protocol.

[DIAGRAM: On one side, an app sending tool definitions straight to the model API and running the functions itself, and on the other side, an MCP client in the app connecting to several MCP servers that each expose tools.]

Function calling is the model API feature where you send tool definitions with the request, the model returns a tool name with arguments, and your code runs the function and sends back the result.

MCP (Model Context Protocol) is an open protocol where tools, resources and prompts live in an MCP server, and any MCP client, like your agent or a desktop assistant, can discover and call them.

MCP doesn't replace function calling, because the model still receives tool definitions and returns calls through its API, and MCP decides where those tools come from and where they run.

An MCP tool is code that runs on someone's server, so the MCP specification asks hosts to get the user's consent before calling a tool and to treat tool descriptions as untrusted unless the server is trusted.

## How they differ

| | Function calling | MCP |
|---|---|---|
| Where tools are defined | in your app's code | in an MCP server |
| Reuse across apps | copy the code | any MCP client can connect |
| Discovery | the fixed list you send | the client lists tools from the server |
| Extra parts to run | none | a server and a client connection |

## Pick function calling when

- a few tools are used by one app only
- you want the fewest moving parts and full control over each function

## Pick MCP when

- the same tools should work across several agents, apps or teams
- the team that owns a system should update its tools without redeploying every agent
- you want to connect to MCP servers that already exist for the systems you use, after checking who runs them

Sources: [MCP specification](https://modelcontextprotocol.io/specification/latest)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C5 Single agent vs multi-agent](./05-single-agent-vs-multi-agent.md) | Next: [C7 MCP vs A2A](./07-mcp-vs-a2a.md)

Related: [3.5 Function calling](../concepts/03-prompts-and-structured-output/03-05-function-calling.md), [6.4 MCP: connecting tools to any model](../concepts/06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md), [U8 How MCP connects an agent to tools and data](../under-the-hood/08-how-mcp-connects-an-agent-to-tools-and-data.md)

Go deeper: [MCP vs function calling](https://www.masterdexter.io/learn/compare/mcp-vs-function-calling)
