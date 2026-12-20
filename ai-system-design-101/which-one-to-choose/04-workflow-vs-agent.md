# C4 Workflow vs agent

Whether your code decides the steps or the model decides them.

[DIAGRAM: A fixed chain of boxes (classify, retrieve, draft, check) with arrows in one direction, beside a loop where the model picks a tool, reads the result and decides the next step until it stops.]

A workflow is a fixed sequence of steps written in your code, where an LLM may run inside some steps but you decide the order.

An agent is an LLM in a loop that decides which tool to call next and when to stop, so the path can be different on every request.

Agents can handle open-ended tasks, but every decision the model makes is a place where it can go wrong, and cost and latency become harder to predict.

And if a script or a normal workflow without any LLM solves the problem, start there, because less software means less to maintain.

## How they differ

| | Workflow | Agent |
|---|---|---|
| Who decides the next step | your code | the model |
| Cost and latency | predictable | varies per request |
| Testing | test each step | test whole runs and their tool calls |
| Fits | steps you know in advance | steps you can't list in advance |

## Pick a workflow when

- you can draw the steps on a whiteboard before the request arrives
- the same input should follow the same path every time, for audits or compliance
- cost and latency per request must stay within a fixed budget

## Pick an agent when

- the number and order of steps depend on what the model finds along the way, like debugging or research
- the task needs many tools and you can't list every path
- a slower and more expensive answer is acceptable for the value of the task

## You can use both

A workflow with one agent step inside it, only for the part that is open-ended, keeps the rest of the system predictable.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C3 Prompt engineering vs context engineering](./03-prompt-engineering-vs-context-engineering.md) | Next: [C5 Single agent vs multi-agent](./05-single-agent-vs-multi-agent.md)

Related: [6.1 Agent: an LLM that decides its own next step](../concepts/06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md), [C5 Single agent vs multi-agent](./05-single-agent-vs-multi-agent.md), [12.7 Cheatsheet: which pattern for which problem](../concepts/12-design-patterns/12-07-cheatsheet-which-pattern-for-which-problem.md)

Go deeper: [Workflows vs agents](https://www.masterdexter.io/learn/agents-and-tool-use/workflows-vs-agents)
