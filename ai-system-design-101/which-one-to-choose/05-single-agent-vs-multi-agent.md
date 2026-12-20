# C5 Single agent vs multi-agent

Whether one agent with good tools is enough or the task needs several agents working together.

[DIAGRAM: One agent with a set of tools in a loop, next to a planner agent handing subtasks to 3 worker agents and a reviewer agent that merges their results.]

A single agent is one LLM loop with one context and a set of tools, and it handles the whole task.

A multi-agent system splits the task across several agents, often a planner that hands subtasks to workers, each with its own context, prompt and tools.

Multiple agents can work in parallel and keep each context focused, but every hand-off between agents is a place where information gets lost, and you pay for the tokens of every agent.

## How they differ

| | Single agent | Multi-agent |
|---|---|---|
| Context | one shared context | one per agent, passed through messages |
| Token cost | lower | higher, each agent uses its own tokens |
| Debugging | one trace | traces across agents and hand-offs |
| Parallel work | no | yes |

## Pick a single agent when

- the task is mostly sequential, where each step needs the result of the previous one
- all the tools fit in one prompt without the model picking the wrong one
- you are building the first version and need to see where it fails

## Pick multi-agent when

- the task splits into independent parts that can run in parallel, like researching several sources
- one context can't hold all the instructions and tools without the model getting confused
- separate roles need separate permissions, like a reviewer that can't write to production

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C4 Workflow vs agent](./04-workflow-vs-agent.md) | Next: [C6 MCP vs function calling](./06-mcp-vs-function-calling.md)

Related: [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [P1 How Anthropic built a multi-agent research system](../inside-real-ai-products/01-how-anthropic-built-a-multi-agent-research-system.md), [C4 Workflow vs agent](./04-workflow-vs-agent.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
