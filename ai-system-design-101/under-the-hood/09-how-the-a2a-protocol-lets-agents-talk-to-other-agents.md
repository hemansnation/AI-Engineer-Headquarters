# U9 How the A2A protocol lets agents talk to other agents

How one agent finds another agent, hands it a task and gets the result back.

[DIAGRAM: a client agent fetching a remote agent's Agent Card, sending a message, and receiving a task that moves from working to completed with an artifact, with streaming updates in between.]

A2A (Agent2Agent) is an open protocol, now hosted by the Linux Foundation, where a client agent sends work to a remote agent without seeing its memory, tools or internal logic.

## Step by step

1. the client fetches the remote agent's Agent Card, a JSON document usually served at `/.well-known/agent-card.json` that lists its skills, endpoints, capabilities and authentication
2. the client sends a message (`SendMessage`) made of parts, such as text, a file or structured data
3. the remote agent replies with a direct message, or with a task that has an ID and a state like working
4. for long work, the client streams updates over SSE, polls with `GetTask`, or registers a webhook for push notifications
5. if the remote agent needs more information, the task moves to input required and the client sends another message on the same task
6. the task ends as completed, failed, canceled or rejected, and its outputs come back as artifacts

## Why it matters

MCP connects an agent to tools and data, while A2A connects an agent to another agent that does its own reasoning and may run for a long time, which is why A2A is built around tasks with states instead of single calls.

The spec defines the same operations over JSON-RPC, gRPC and HTTP+JSON, so the binding you pick depends on your infrastructure.

## What breaks in production

- treating a remote agent's output as trusted data, when its prompt and tools are outside your control
- a task stuck in input required because the client never handles that state

Sources: [A2A specification, version 1.0](https://a2a-protocol.org/latest/specification/), [A2A repository](https://github.com/a2aproject/A2A)

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U8 How MCP connects an agent to tools and data](./08-how-mcp-connects-an-agent-to-tools-and-data.md) | Next: [U10 How an embedding turns text into numbers you can search](./10-how-an-embedding-turns-text-into-numbers-you-can-search.md)

Related: [C7 MCP vs A2A](../which-one-to-choose/07-mcp-vs-a2a.md), [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [U8 How MCP connects an agent to tools and data](./08-how-mcp-connects-an-agent-to-tools-and-data.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
