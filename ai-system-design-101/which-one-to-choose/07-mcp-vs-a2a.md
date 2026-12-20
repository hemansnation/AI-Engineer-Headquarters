# C7 MCP vs A2A

Whether you are connecting an agent to tools or connecting agents to each other.

[DIAGRAM: An agent connected downward to MCP servers for a database and a file store, and sideways over A2A to another team's agent that it hands a task to.]

MCP connects an AI application to tools and data, where the application calls a tool through an MCP server and decides what to do with the result.

A2A (Agent2Agent) connects one agent to another, where a client agent sends a task to a remote agent that works on it with its own model, tools and logic, without exposing how it is built.

So MCP is for using a capability, and A2A is for handing work to another agent that plans the work on its own.

## How they differ

| | MCP | A2A |
|---|---|---|
| Connects | an application to tools and data | an agent to another agent |
| Unit of work | a tool call or a resource read | a task with its own state |
| Discovery | the client lists the server's tools | an Agent Card describes the remote agent's skills, endpoint and authentication |
| Long-running work | through the optional Tasks extension | built in, a task can wait for input or stream updates |

## Pick MCP when

- your agent needs to read data or take actions in systems you control
- the capability is a function with clear inputs and outputs

## Pick A2A when

- another team or vendor runs an agent and you want to send it work without knowing how it is built
- the work can take a long time and may come back asking for more input

## You can use both

An agent can use MCP for its own tools and A2A to hand tasks to other agents, so the two protocols sit at different layers of the same system.

Sources: [A2A specification](https://a2a-protocol.org/latest/specification/), [MCP specification](https://modelcontextprotocol.io/specification/latest)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C6 MCP vs function calling](./06-mcp-vs-function-calling.md) | Next: [C8 Keyword search (BM25) vs vector search vs hybrid](./08-keyword-search-bm25-vs-vector-search-vs-hybrid.md)

Related: [U9 How the A2A protocol lets agents talk to other agents](../under-the-hood/09-how-the-a2a-protocol-lets-agents-talk-to-other-agents.md), [6.4 MCP: connecting tools to any model](../concepts/06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md), [C6 MCP vs function calling](./06-mcp-vs-function-calling.md)

Go deeper: [Model Context Protocol](https://www.masterdexter.io/learn/agents-and-tool-use/model-context-protocol)
